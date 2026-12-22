/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#ifndef __TT_COSIM_COMPUTE_HH__
#define __TT_COSIM_COMPUTE_HH__

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace AstraSim {

/**
 * tt-cosim compute backend: a COMP node's runtime from ttsim and tt-nocsim
 * co-simulating it on a Tenstorrent die (ttsim's tt_op runner, one process per
 * op signature, with the tt-nocsim fabric loaded).
 *
 * A node is priced when it carries the string attribute tt_op:
 *   "matmul"   tt_blocks, tt_cols, tt_kt (output tiles and tiles along K),
 *              tt_a_bits, tt_b_bits (16, 8 or 4), tt_b_mem ("l1", "l1_3d",
 *              "hbm")
 *   "eltwise"  tt_kernel (a Vector Unit kernel name), tt_vectors
 *
 * Results are kept per signature in memory and in an on-disk cache (key:
 * signature, AICLK, NoC clock, fabric, die config and the two submodules'
 * commits), shared by every Sys. A result is the op's clocks, its engine's
 * busy cycles (Uno's math or the Vector Units'), the bytes its tile read from
 * HBM (with an HBM hub; else 0) and the bytes its streams moved through L1
 * (bank fabric; else 0).
 *
 * System JSON:
 *   "tt-cosim-enabled": 1
 *   "tt-cosim-aiclk-mhz": 1550           "tt-cosim-nocclk-mhz": 1500
 *   "tt-cosim-fabric": "bank" | "noc" | "int" (ttsim's internal NoC)
 *   "tt-cosim-die": tt-nocsim config, relative to its submodule
 *                   (configs/trizor/trizor_tzr6_c32_die.yaml)
 *   "tt-cosim-noc": (configs/trizor/noc_trizor.yaml)
 *   "tt-cosim-root": astra-sim-TT checkout (default: $TT_COSIM_ROOT, else
 *                    the one this was built from)
 *   "tt-cosim-nocsim-prefix": tt-nocsim's conda environment (default:
 *                    $NOCSIM_PREFIX, else $CONDA_PREFIX)
 *   "tt-cosim-cache": on-disk cache (build/astra_htsim/build_tt_cosim/
 *                    op_cache.csv under the root)
 *   "tt-cosim-timeline": per-op timeline CSV, one line per priced or
 *                    replayed (op "replay") node of every rank (default: none)
 *   "tt-cosim-hbm-hub": Trizor cluster config, relative to the tt-nocsim
 *                    submodule (configs/trizor/cluster/neo_cluster.yaml):
 *                    each tile gets its HBM hub on DRAMSys and an op's B
 *                    stream from HBM is timed on it (bank or noc fabric, a
 *                    fabric built with DRAMSYS_PREFIX; default: none)
 */
class TTCosimCompute {
  public:
    struct Config {
        uint32_t aiclk_mhz = 1550;
        uint32_t nocclk_mhz = 1500;
        std::string fabric = "bank";
        std::string die = "configs/trizor/trizor_tzr6_c32_die.yaml";
        std::string noc = "configs/trizor/noc_trizor.yaml";
        std::string root;
        std::string nocsim_prefix;
        std::string cache;
        std::string timeline;
        std::string hbm_hub;
    };

    struct OpStats {
        uint64_t clocks = 0;
        uint64_t busy = 0;
        uint64_t hbm_bytes = 0;
        uint64_t l1_bytes = 0;
    };

    explicit TTCosimCompute(const Config& config);

    // A runner argument for the op the node's tt_* attributes describe
    // ("--matmul ..." or "--eltwise ..."), empty if it has no tt_op.
    template <typename Node>
    static std::string op_args(const Node& node);

    // The op's runtime in nanoseconds at the configured AICLK.
    uint64_t get_runtime_ns(const std::string& op_args,
                            OpStats* stats = nullptr);

    // A timeline line for a node priced at start_ns, if a timeline is set.
    void record(int rank, uint64_t node_id, const std::string& name,
                const std::string& op_args, uint64_t start_ns,
                uint64_t runtime_ns, const OpStats& stats);

    uint32_t aiclk_mhz() const {
        return config_.aiclk_mhz;
    }
    size_t runs() const {
        return runs_;
    }

  private:
    OpStats run(const std::string& op_args) const;
    void load_cache();

    Config config_;
    std::string key_suffix_;
    size_t runs_ = 0;
    static std::unordered_map<std::string, OpStats> stats_;
    static bool cache_loaded_;
    static std::unordered_map<std::string, std::FILE*> timelines_;
};

template <typename Node>
std::string TTCosimCompute::op_args(const Node& node) {
    if (!node->has_attr("tt_op")) {
        return "";
    }
    const std::string op = node->template get_attr<std::string>("tt_op");
    if (op == "matmul") {
        return "--matmul " +
               std::to_string(node->template get_attr<uint64_t>("tt_blocks")) +
               "x" +
               std::to_string(node->template get_attr<uint64_t>("tt_cols")) +
               "x" + std::to_string(node->template get_attr<uint64_t>("tt_kt")) +
               ":" +
               std::to_string(node->template get_attr<uint64_t>("tt_a_bits")) +
               ":" +
               std::to_string(node->template get_attr<uint64_t>("tt_b_bits")) +
               ":" + node->template get_attr<std::string>("tt_b_mem");
    }
    if (op == "eltwise") {
        return "--eltwise " + node->template get_attr<std::string>("tt_kernel") +
               ":" +
               std::to_string(node->template get_attr<uint64_t>("tt_vectors"));
    }
    throw std::runtime_error("tt-cosim: node " + std::to_string(node->id()) +
                             " has tt_op \"" + op +
                             "\"; expected matmul or eltwise");
}

}  // namespace AstraSim

#endif /* __TT_COSIM_COMPUTE_HH__ */
