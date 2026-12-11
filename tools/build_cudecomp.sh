#!/usr/bin/env bash
# Reference build of NVIDIA cuDecomp for the EDC_WITH_CUDECOMP backend
# (NVSHMEM switch + MPI binding). Produces the install tree the
# configure flag consumes via -DEDC_CUDECOMP_ROOT=<prefix>. Validated
# 2026-07-17 on HPC SDK 26.3 (PCIe host-bridge reference host) and 2026-08-18
# on HPC SDK 26.5 (NVLink reference host, plain + NVSHMEM).
#
# Usage:
#   tools/build_cudecomp.sh <install-prefix> [source-dir] [cc-list] [nvshmem]
#
#   install-prefix  where lib/ + include/ land (required)
#   source-dir      existing clone to reuse, or a path to clone into
#                   (default: <install-prefix>-src)
#   cc-list         CUDECOMP_CUDA_CC_LIST value (default "80;120").
#                   NOTE: cuDecomp's own CUDA-13 default omits cc120 —
#                   on sm_120 GPUs it MUST be given explicitly.
#   nvshmem         literal 4th arg 'nvshmem' (or env EDC_CUDECOMP_NVSHMEM=1)
#                   -> -DCUDECOMP_ENABLE_NVSHMEM=ON. Such a build uses a
#                   SEPARATE build dir (<source-dir>/build-edc-nvshmem) so
#                   the cached option can never leak into a later plain
#                   build from the same clone; give it its OWN prefix,
#                   by convention ending in -nvshmem (e.g.
#                   $HOME/opt/cudecomp-nvshmem), and configure edc with
#                   -DEDC_CUDECOMP_ROOT=<that prefix> -DEDC_CUDECOMP_NVSHMEM=ON
#                   -DEDC_NVSHMEM_ROOT=<sdk>/comm_libs/nvshmem.
#
# MPI binding: cuDecomp must bind the SAME MPI edc links.
# The script forwards -DMPI_HOME to cmake from, in order: env MPI_HOME,
# else the HPC SDK's comm_libs/mpi next to the nvfortran on PATH (derived
# from `which nvfortran`: <sdk>/compilers/bin/nvfortran ->
# <sdk>/comm_libs/mpi), else nothing (cuDecomp's FindMPI picks whatever
# mpicc is first on PATH — verify it is the HPC SDK one).
#
# Requires on PATH: cmake >= 3.16, and the HPC SDK's compilers/bin,
# comm_libs/mpi/bin, cuda/bin (nvc++, nvfortran, nvcc, mpicc). The
# cudecomp.mod produced is nvfortran-version-bound: build with the SAME
# HPC SDK you build edc with. An NVSHMEM build additionally needs the
# SDK's comm_libs/nvshmem (cuDecomp finds it via NVSHMEM_HOME or the
# HPC SDK layout; export NVSHMEM_HOME=<sdk>/comm_libs/nvshmem if not).
set -euo pipefail

PIN_COMMIT=2fbb33bcdbf9ca16d2ff9f38d66a229665784b56  # validated 2026-07-17 (26.3), 2026-08-18 (26.5)
REPO_URL=https://github.com/NVIDIA/cuDecomp.git

PREFIX=${1:?usage: build_cudecomp.sh <install-prefix> [source-dir] [cc-list] [nvshmem]}
SRC=${2:-${PREFIX}-src}
CCLIST=${3:-80;120}
NVSHMEM_ARG=${4:-}

NVSHMEM=OFF
if [ "${EDC_CUDECOMP_NVSHMEM:-0}" = "1" ] || [ "$NVSHMEM_ARG" = "nvshmem" ]; then
  NVSHMEM=ON
elif [ -n "$NVSHMEM_ARG" ]; then
  echo "unknown 4th argument '$NVSHMEM_ARG' (only 'nvshmem' is recognized)"; exit 2
fi

if [ "$NVSHMEM" = ON ]; then
  BUILD="$SRC/build-edc-nvshmem"
  case "$PREFIX" in
    *-nvshmem|*-nvshmem/) ;;
    *) echo "WARNING: NVSHMEM build into a prefix not ending in -nvshmem ($PREFIX);"
       echo "         convention is a separate -nvshmem prefix so the plain and"
       echo "         NVSHMEM installs never overwrite each other." ;;
  esac
else
  BUILD="$SRC/build-edc"
fi

# ---- MPI binding: the SAME provider edc is configured
# against — EDC_OMPI_DIR (edc's knob) or MPI_HOME from the environment,
# else the SDK's HPC-X (what edc's own default seed resolves to). The
# realpath and the libmpi SONAME are logged so edc's two-libmpi check
# (configure FATAL on mismatch) can be read against this build.
MPI_HOME_ARG=()
MPI_HOME_EFF=${EDC_OMPI_DIR:-${MPI_HOME:-}}
if [ -z "$MPI_HOME_EFF" ]; then
  NVF=$(command -v nvfortran || true)
  if [ -n "$NVF" ]; then
    SDK=$(cd "$(dirname "$(readlink -f "$NVF")")/../.." && pwd)
    HPCX_OMPI=$(ls -d "$SDK"/comm_libs/*/hpcx/hpcx-*/ompi 2>/dev/null | head -1)
    [ -n "$HPCX_OMPI" ] && MPI_HOME_EFF=$(readlink -f "$HPCX_OMPI")
  fi
fi
if [ -z "$MPI_HOME_EFF" ]; then
  NVF=$(command -v nvfortran || true)
  if [ -n "$NVF" ]; then
    SDK=$(cd "$(dirname "$(readlink -f "$NVF")")/../.." && pwd)   # <sdk>/compilers/bin -> <sdk>
    if [ -d "$SDK/comm_libs/mpi" ]; then
      MPI_HOME_EFF=$(readlink -f "$SDK/comm_libs/mpi")
    fi
  fi
fi
if [ -n "$MPI_HOME_EFF" ]; then
  MPI_HOME_EFF=$(readlink -f "$MPI_HOME_EFF")
  MPI_HOME_ARG=(-DMPI_HOME="$MPI_HOME_EFF")
  SONAME=$(readelf -d "$MPI_HOME_EFF"/lib/libmpi.so 2>/dev/null | sed -n 's/.*SONAME.*\[\(.*\)\].*/\1/p')
  echo "== MPI_HOME=$MPI_HOME_EFF (realpath; libmpi SONAME ${SONAME:-unknown}) — cuDecomp binds this MPI; configure edc with -DEDC_OMPI_DIR=$MPI_HOME_EFF"
else
  echo "== MPI_HOME not set and no HPC SDK comm_libs/mpi found next to nvfortran; cuDecomp's FindMPI will use PATH"
fi

if [ ! -e "$SRC/CMakeLists.txt" ]; then
  git clone "$REPO_URL" "$SRC"
  git -C "$SRC" checkout "$PIN_COMMIT"
else
  echo "== reusing existing source at $SRC (commit $(git -C "$SRC" rev-parse --short HEAD 2>/dev/null || echo unknown))"
  echo "   validated pin is $PIN_COMMIT — differing sources are yours to validate"
fi

echo "== build dir $BUILD (NVSHMEM=$NVSHMEM), install prefix $PREFIX"
cmake -S "$SRC" -B "$BUILD" \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCUDECOMP_CUDA_CC_LIST="$CCLIST" \
  -DCUDECOMP_BUILD_FORTRAN=ON \
  -DCUDECOMP_ENABLE_NVSHMEM="$NVSHMEM" \
  ${MPI_HOME_ARG[@]+"${MPI_HOME_ARG[@]}"}
cmake --build "$BUILD" -j "$(nproc)"
cmake --install "$BUILD"

echo
echo "== cuDecomp installed to $PREFIX (NVSHMEM=$NVSHMEM)"
for f in include/cudecomp.h include/cudecomp.mod lib/libcudecomp.so lib/libcudecomp_fort.so; do
  [ -e "$PREFIX/$f" ] || { echo "MISSING: $PREFIX/$f"; exit 1; }
  echo "   $PREFIX/$f"
done
echo "== configure edc with: -DEDC_WITH_CUDECOMP=ON -DEDC_CUDECOMP_ROOT=$PREFIX"
