#!/bin/bash
set -e
set -x

# set paths
SCRIPT_DIR=$(dirname "$(realpath "$0")")
PROJECT_DIR="${SCRIPT_DIR:?}/../.."
BUILD_DIR="${SCRIPT_DIR:?}"/build
TT_COSIM_DIR="${SCRIPT_DIR:?}"/build_tt_cosim
CHAKRA_ET_DIR="${SCRIPT_DIR:?}"/../../extern/graph_frontend/chakra/schema/protobuf

# set functions
function compile_chakra_et() {
  # compile et_def.proto if one doesn't exist
  if [[ ! -f "${CHAKRA_ET_DIR:?}"/et_def.pb.h || ! -f "${CHAKRA_ET_DIR:?}"/et_def.pb.cc ]]; then
    protoc et_def.proto \
      --proto_path="${CHAKRA_ET_DIR:?}" \
      --cpp_out="${CHAKRA_ET_DIR:?}"
  fi

  if [[ ! -f "${CHAKRA_ET_DIR:?}"/et_def_pb2.py ]]; then
    protoc et_def.proto \
      --proto_path="${CHAKRA_ET_DIR:?}" \
      --python_out="${CHAKRA_ET_DIR:?}"
  fi
}

function setup() {
  # make build directory if one doesn't exist
  if [[ ! -d "${BUILD_DIR:?}" ]]; then
    mkdir -p "${BUILD_DIR:?}"
  fi

  # set concurrent build threads, capped at 16
  NUM_THREADS=$(nproc)
  if [[ ${NUM_THREADS} -ge 16 ]]; then
    NUM_THREADS=16
  fi
}

function patch_htsim() {
  patch -p1 -d "${SCRIPT_DIR:?}"/../../extern/network_backend/csg-htsim \
    --forward --reject-file=- -i "${SCRIPT_DIR:?}"/htsim_astrasim.patch && true
  ret=$?
  if [[ $ret -eq 0 ]]; then
    echo "HTSim patch applied successfully"
  elif [[ $ret -eq 1 ]]; then
    echo "HTSim patch skipped"
  else
    echo "HTSim patch failed"
    exit 1
  fi
}

function compile_astrasim_htsim() {
  # compile AstraSim
  cd "${BUILD_DIR:?}" || exit
  cmake ..
  cmake --build . -j "${NUM_THREADS:?}"
}

function compile_astrasim_htsim_as_debug() {
  # compile AstraSim
  cd "${BUILD_DIR:?}" || exit
  cmake .. -DCMAKE_BUILD_TYPE=Debug
  cmake --build . --config=Debug -j "${NUM_THREADS:?}"
}

# ttsim (TZR6.C32 co-sim library, moe_expert and tt_op) and the tt-nocsim fabric ttsim loads, from the submodules.
# NOCSIM_PREFIX: the toolchain and dependency prefix tt-nocsim builds with (default: $CONDA_PREFIX).
# SPARTA_BASE: a built Sparta checkout, map/sparta with release/ (default: the tt-nocsim submodule's extern/map/sparta).
# DRAMSYS_PREFIX: an out-of-tree build of the tt-nocsim submodule's DRAMSys (trizor/hbm4); builds the fabric with the
# tiles' HBM hubs (tt-cosim-hbm-hub). Default: none.
function compile_tt_cosim() {
  local ttsim="${PROJECT_DIR:?}"/extern/compute_backend/ttsim
  local nocsim="${PROJECT_DIR:?}"/extern/noc_backend/tt-nocsim
  local prefix="${NOCSIM_PREFIX:-${CONDA_PREFIX:-}}"
  local sparta="${SPARTA_BASE:-${nocsim}/extern/map/sparta}"
  if [[ ! -f "${ttsim}"/make.py || ! -f "${nocsim}"/CMakeLists.txt ]]; then
    echo "tt-cosim: run git submodule update --init extern/compute_backend/ttsim extern/noc_backend/tt-nocsim"
    exit 1
  fi
  if [[ -z "${prefix}" || ! -x "${prefix}"/bin/aarch64-conda-linux-gnu-c++ && ! -x "${prefix}"/bin/x86_64-conda-linux-gnu-c++ ]]; then
    echo "tt-cosim: set NOCSIM_PREFIX (or activate it) to tt-nocsim's conda environment"
    exit 1
  fi
  if [[ ! -f "${sparta}"/release/libsparta.a ]]; then
    echo "tt-cosim: set SPARTA_BASE to a built Sparta checkout (map/sparta with release/libsparta.a)"
    exit 1
  fi
  local hub=(-DTT_NOCSIM_ENABLE_HBM_HUB=OFF)
  if [[ -n "${DRAMSYS_PREFIX:-}" ]]; then
    if [[ ! -f "${DRAMSYS_PREFIX}"/lib/libdramsys.so ]]; then
      echo "tt-cosim: no lib/libdramsys.so under DRAMSYS_PREFIX=${DRAMSYS_PREFIX}"
      exit 1
    fi
    hub=(-DTT_NOCSIM_ENABLE_HBM_HUB=ON -DTT_NOCSIM_DRAMSYS_PREFIX="${DRAMSYS_PREFIX}")
  fi
  local cxx
  cxx=$(ls "${prefix}"/bin/*-conda-linux-gnu-c++ | head -1)

  (cd "${ttsim}" && env -u LD_LIBRARY_PATH ./make.py "${ttsim}"/src/_out/tzr_c32_cosim/libttsim.so \
    "${ttsim}"/tests/_out/moe_expert "${ttsim}"/tests/_out/tt_op -j "${NUM_THREADS:?}")

  cmake -S "${nocsim}" -B "${TT_COSIM_DIR:?}"/tt-nocsim -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_PREFIX_PATH="${prefix}" -DCMAKE_CXX_COMPILER="${cxx}" \
    -DTT_NOCSIM_ENABLE_SPARTA=ON -DSPARTA_BASE="${sparta}" -DTTSIM_SRC_DIR="${ttsim}"/src -DTT_NOCSIM_BUILD_TESTS=OFF \
    -DTT_NOCSIM_ENABLE_DRAMSYS=OFF "${hub[@]}"
  cmake --build "${TT_COSIM_DIR:?}"/tt-nocsim --target tt_nocsim_ttsim_fabric -j "${NUM_THREADS:?}"
  echo "tt-cosim: ${ttsim}/src/_out/tzr_c32_cosim/libttsim.so"
  echo "tt-cosim: ${TT_COSIM_DIR:?}/tt-nocsim/libtt_nocsim_ttsim_fabric.so"
}

function cleanup() {
  rm -rf "${BUILD_DIR:?}"
  rm -rf "${TT_COSIM_DIR:?}"
  rm -f "${CHAKRA_ET_DIR}/et_def.pb.cc"
  rm -f "${CHAKRA_ET_DIR}/et_def.pb.h"
  rm -f "${CHAKRA_ET_DIR}/et_def_pb2.py"
}

# set default option values
build_as_debug=false
should_clean=false
tt_cosim=false

# Process command-line options (-t, or --tt-cosim: also build ttsim and the tt-nocsim fabric)
args=()
for a in "$@"; do
  [[ "${a}" == "--tt-cosim" ]] && args+=("-t") || args+=("${a}")
done
set -- "${args[@]}"
while getopts "ldrt" OPT; do
  case "${OPT:?}" in
  l)
    should_clean=true
    ;;
  d)
    build_as_debug=true
    ;;
  t)
    tt_cosim=true
    ;;
  *)
    exit 1
    ;;
  esac
done

# run operations as required
if [[ ${should_clean:?} == true ]]; then
  cleanup
else
  # setup ASTRA-sim build
  setup
  compile_chakra_et
  patch_htsim

  # compile ASTRA-sim
  if [[ ${build_as_debug:?} == true ]]; then
    compile_astrasim_htsim_as_debug
  else
    compile_astrasim_htsim
  fi
  if [[ ${tt_cosim:?} == true ]]; then
    compile_tt_cosim
  fi
fi
