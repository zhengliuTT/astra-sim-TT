/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "astra-sim/system/TTCosimCompute.hh"

#include <sys/wait.h>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>

namespace AstraSim {

std::unordered_map<std::string, TTCosimCompute::OpStats> TTCosimCompute::stats_;
bool TTCosimCompute::cache_loaded_ = false;
std::unordered_map<std::string, std::FILE*> TTCosimCompute::timelines_;

namespace {

std::string env_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return (v != nullptr && *v != '\0') ? std::string(v) : fallback;
}

std::string capture(const std::string& cmd, int* status) {
    std::string out;
    FILE* p = popen(cmd.c_str(), "r");
    if (p == nullptr) {
        *status = -1;
        return out;
    }
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), p)) > 0) {
        out.append(buf, n);
    }
    *status = pclose(p);
    return out;
}

std::string quote(const std::string& s) {
    std::string q = "'";
    for (char c : s) {
        q += (c == '\'') ? std::string("'\\''") : std::string(1, c);
    }
    return q + "'";
}

std::string commit(const std::string& dir) {
    int status = 0;
    std::string out = capture(
        "env -u LD_LIBRARY_PATH git -C " + quote(dir) + " rev-parse HEAD 2>/dev/null",
        &status);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) {
        out.pop_back();
    }
    if (status != 0 || out.empty()) {
        throw std::runtime_error("tt-cosim: no git commit for " + dir);
    }
    return out;
}

// The line of the runner's output that starts with `prefix`, empty if none.
std::string line_of(const std::string& out, const std::string& prefix) {
    const size_t at = out.find(prefix);
    if (at == std::string::npos) {
        return "";
    }
    return out.substr(at, out.find('\n', at + 1) - at);
}

// The number after `field` in the runner's output, 0 if it is not there.
uint64_t field_of(const std::string& out, const std::string& field) {
    const size_t at = out.find(field);
    if (at == std::string::npos) {
        return 0;
    }
    return std::strtoull(out.c_str() + at + field.size(), nullptr, 10);
}

}  // namespace

TTCosimCompute::TTCosimCompute(const Config& config) : config_(config) {
    if (config_.root.empty()) {
        // astra-sim/system/TTCosimCompute.cc -> the checkout
        std::string here = __FILE__;
        here = here.substr(0, here.rfind('/'));
        config_.root = env_or("TT_COSIM_ROOT", here + "/../..");
    }
    if (config_.nocsim_prefix.empty()) {
        config_.nocsim_prefix =
            env_or("NOCSIM_PREFIX", env_or("CONDA_PREFIX", ""));
    }
    if (config_.cache.empty()) {
        config_.cache =
            config_.root + "/build/astra_htsim/build_tt_cosim/op_cache.csv";
    }
    if (config_.fabric != "bank" && config_.fabric != "noc" &&
        config_.fabric != "int") {
        throw std::runtime_error("tt-cosim-fabric must be bank, noc or int, not " +
                                 config_.fabric);
    }
    if (config_.fabric != "int" && config_.nocsim_prefix.empty()) {
        throw std::runtime_error(
            "tt-cosim: set tt-cosim-nocsim-prefix or NOCSIM_PREFIX to "
            "tt-nocsim's conda environment");
    }
    if (!config_.hbm_hub.empty() && config_.fabric == "int") {
        throw std::runtime_error(
            "tt-cosim-hbm-hub needs the bank or noc fabric");
    }
    std::ostringstream k;
    k << "|aiclk=" << config_.aiclk_mhz << "|nocclk=" << config_.nocclk_mhz
      << "|fabric=" << config_.fabric << "|die=" << config_.die
      << "|noc=" << config_.noc;
    if (!config_.hbm_hub.empty()) {
        k << "|hbm_hub=" << config_.hbm_hub;
    }
    k
      << "|ttsim=" << commit(config_.root + "/extern/compute_backend/ttsim")
      << "|nocsim=" << commit(config_.root + "/extern/noc_backend/tt-nocsim");
    key_suffix_ = k.str();
    load_cache();
}

void TTCosimCompute::load_cache() {
    if (cache_loaded_) {
        return;
    }
    cache_loaded_ = true;
    // key,clocks,busy,hbm_bytes,l1_bytes; lines without the stats are older
    // results and run again
    std::ifstream in(config_.cache);
    std::string line;
    while (std::getline(in, line)) {
        const size_t comma = line.find(',');
        if (comma == std::string::npos) {
            continue;
        }
        std::istringstream fields(line.substr(comma + 1));
        OpStats s;
        char c1 = 0, c2 = 0, c3 = 0;
        if (fields >> s.clocks >> c1 >> s.busy >> c2 >> s.hbm_bytes >> c3 >>
                s.l1_bytes &&
            c1 == ',' && c2 == ',' && c3 == ',') {
            stats_[line.substr(0, comma)] = s;
        }
    }
}

uint64_t TTCosimCompute::get_runtime_ns(const std::string& op_args,
                                        OpStats* stats_out) {
    const std::string key = op_args + key_suffix_;
    auto it = stats_.find(key);
    OpStats s;
    if (it != stats_.end()) {
        s = it->second;
    } else {
        s = run(op_args);
        runs_++;
        stats_[key] = s;
        std::ofstream out(config_.cache, std::ios::app);
        out << key << "," << s.clocks << "," << s.busy << "," << s.hbm_bytes
            << "," << s.l1_bytes << "\n";
    }
    if (stats_out != nullptr) {
        *stats_out = s;
    }
    return (s.clocks * 1000 + config_.aiclk_mhz - 1) / config_.aiclk_mhz;
}

void TTCosimCompute::record(int rank, uint64_t node_id, const std::string& name,
                            const std::string& op_args, uint64_t start_ns,
                            uint64_t runtime_ns, const OpStats& stats) {
    if (config_.timeline.empty()) {
        return;
    }
    std::FILE*& f = timelines_[config_.timeline];
    if (f == nullptr) {
        f = std::fopen(config_.timeline.c_str(), "w");
        if (f == nullptr) {
            throw std::runtime_error("tt-cosim: cannot write " +
                                     config_.timeline);
        }
        std::fprintf(f, "rank,node_id,name,op,start_ns,end_ns,runtime_ns,"
                        "clocks,aiclk_mhz,fabric,busy,hbm_bytes,l1_bytes\n");
    }
    std::string quoted = "\"";
    for (char c : name) {
        quoted += (c == '"') ? std::string("\"\"") : std::string(1, c);
    }
    quoted += "\"";
    std::fprintf(f, "%d,%llu,%s,%s,%llu,%llu,%llu,%llu,%u,%s,%llu,%llu,%llu\n",
                 rank, static_cast<unsigned long long>(node_id),
                 quoted.c_str(), op_args.c_str(),
                 static_cast<unsigned long long>(start_ns),
                 static_cast<unsigned long long>(start_ns + runtime_ns),
                 static_cast<unsigned long long>(runtime_ns),
                 static_cast<unsigned long long>(stats.clocks),
                 config_.aiclk_mhz, config_.fabric.c_str(),
                 static_cast<unsigned long long>(stats.busy),
                 static_cast<unsigned long long>(stats.hbm_bytes),
                 static_cast<unsigned long long>(stats.l1_bytes));
}

TTCosimCompute::OpStats TTCosimCompute::run(const std::string& op_args) const {
    for (char c : op_args) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == ' ' ||
              c == '-' || c == ':' || c == '_')) {
            throw std::runtime_error("tt-cosim: bad op \"" + op_args + "\"");
        }
    }
    const std::string ttsim = config_.root + "/extern/compute_backend/ttsim";
    const std::string nocsim = config_.root + "/extern/noc_backend/tt-nocsim";
    std::string cmd = "env -u LD_LIBRARY_PATH";
    if (config_.fabric != "int") {
        cmd += " LD_LIBRARY_PATH=" + quote(config_.nocsim_prefix + "/lib");
    }
    cmd += " " + quote(ttsim + "/tests/_out/tt_op") + " --aiclk-mhz " +
           std::to_string(config_.aiclk_mhz) + " " + op_args + " --sim " +
           quote(ttsim + "/src/_out/tzr_c32_cosim/libttsim.so");
    if (config_.fabric != "int") {
        std::string fargs = "config=" + nocsim + "/" + config_.die +
                            ";noc=" + nocsim + "/" + config_.noc +
                            ";xoff=1;yoff=1;aiclk=" +
                            std::to_string(config_.aiclk_mhz) +
                            ";nocclk=" + std::to_string(config_.nocclk_mhz);
        if (config_.fabric == "bank") {
            fargs += ";arg=-p;arg=top.l1_endpoint*.params.l1_bank_model;arg=qsr";
        }
        if (!config_.hbm_hub.empty()) {
            fargs += ";hbm_hub=" + nocsim + "/" + config_.hbm_hub;
        }
        cmd += " --noc-fabric " +
               quote(config_.root +
                     "/build/astra_htsim/build_tt_cosim/tt-nocsim/"
                     "libtt_nocsim_ttsim_fabric.so") +
               " --noc-fabric-args " + quote(fargs);
    }
    cmd += " 2>&1";
    int status = 0;
    const std::string out = "\n" + capture(cmd, &status);
    const size_t at = out.find("\nclocks ");
    if (status != 0 || at == std::string::npos ||
        out.find("tt_op PASSED") == std::string::npos) {
        throw std::runtime_error("tt-cosim: " + op_args + " failed (status " +
                                 std::to_string(status) + "): " +
                                 out.substr(out.size() > 2000 ? out.size() - 2000 : 0));
    }
    // An HBM hub request is hbm_stream_lanes (4) 64-byte lines; an L1 bank
    // word is 16 bytes (tt-nocsim's L1BankModel::WORD_BYTES).
    OpStats s;
    s.clocks = std::stoull(out.substr(at + 8));
    s.busy = field_of(out, "\nbusy ");
    s.hbm_bytes = 256 * field_of(line_of(out, "\nhbm_hub "), " requests=");
    s.l1_bytes = 16 * field_of(line_of(out, "\nl1_bank "), " stream_words=");
    return s;
}

}  // namespace AstraSim
