cmake_minimum_required(VERSION 3.20)

# ---- version single source: the VERSION file at the repository root ----
# One line, `MAJOR.MINOR.PATCH[-prerelease]` (e.g. 1.1.0-rc1).  Everything else
# (project(VERSION), edc_version(), TUNE_LIBRARY, the doctor banner, bench
# headers, ConfigVersion, edc.mk's header, the installed share/edc/VERSION that
# dependants such as quicfire-cuda-cluster check) derives from it.
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/VERSION _edc_version_line LIMIT_COUNT 1)
string(STRIP "${_edc_version_line}" _edc_version_line)
if(NOT _edc_version_line MATCHES "^([0-9]+\\.[0-9]+\\.[0-9]+)(-([A-Za-z0-9.]+))?$")
  message(FATAL_ERROR "edc: VERSION must read MAJOR.MINOR.PATCH[-prerelease], got '${_edc_version_line}'")
endif()
set(_edc_version_core ${CMAKE_MATCH_1})
set(_edc_version_pre  "${CMAKE_MATCH_3}")
project(easy-distributed-cuf VERSION ${_edc_version_core} LANGUAGES Fortran)

# The prerelease tag comes from the file; EDC_VERSION_PRERELEASE_OVERRIDE (cache)
# replaces it for a one-off build ('' = a release build of the same core).
set(EDC_VERSION_PRERELEASE_OVERRIDE "" CACHE STRING
    "Override the VERSION file's prerelease tag for this build ('' = keep the file's)")
set(EDC_VERSION_PRERELEASE "${_edc_version_pre}")
if(NOT "${EDC_VERSION_PRERELEASE_OVERRIDE}" STREQUAL "")
  set(EDC_VERSION_PRERELEASE "${EDC_VERSION_PRERELEASE_OVERRIDE}")
endif()
if(EDC_VERSION_PRERELEASE)
  set(EDC_VERSION_STRING "${PROJECT_VERSION}-${EDC_VERSION_PRERELEASE}")
else()
  set(EDC_VERSION_STRING "${PROJECT_VERSION}")
endif()

# nvfortran (NVHPC) is required: CUDA Fortran + -cudalib=nccl.
if(NOT CMAKE_Fortran_COMPILER_ID MATCHES "NVHPC|PGI")
  message(FATAL_ERROR
    "easy-distributed-cuf requires nvfortran. Configure with "
    "-DCMAKE_Fortran_COMPILER=nvfortran (HPC SDK compilers/bin on PATH).")
endif()
# Toolchain floor: the nccl.mod symbol set the wrapper uses was
# verified on HPC SDK 26.5, which is also the highest validated release
# (26.3 was the floor through 1.1.0-rc2). Below the floor is a hard
# failure; above the validated version is a warning (README 'validated vs
# supported').
set(EDC_NVFORTRAN_FLOOR "26.5")
set(EDC_NVFORTRAN_VALIDATED "26.5")
if(CMAKE_Fortran_COMPILER_VERSION VERSION_LESS EDC_NVFORTRAN_FLOOR)
  message(FATAL_ERROR
    "easy-distributed-cuf requires nvfortran >= ${EDC_NVFORTRAN_FLOOR} "
    "(found ${CMAKE_Fortran_COMPILER_VERSION}): the SDK nccl.mod symbol set "
    "was verified from 26.5 upward — see README Requirements.")
elseif(CMAKE_Fortran_COMPILER_VERSION VERSION_GREATER EDC_NVFORTRAN_VALIDATED)
  message(WARNING
    "easy-distributed-cuf: nvfortran ${CMAKE_Fortran_COMPILER_VERSION} is above "
    "the highest validated release (${EDC_NVFORTRAN_VALIDATED}); the build is "
    "expected to work but is outside the validated matrix.")
endif()
message(STATUS "edc: nvfortran ${CMAKE_Fortran_COMPILER_VERSION} (floor ${EDC_NVFORTRAN_FLOOR}, validated ${EDC_NVFORTRAN_VALIDATED})")

# NCCL version codes the release depends on (2.29.3): floor = validated in 1.0.
set(EDC_NCCL_FLOOR 22903)
set(EDC_NCCL_VALIDATED 22903)

# Build provenance recorded into edc_version: git describe (secondary,
# can go stale between configures) and the build type as an explicit token.
find_package(Git QUIET)
set(EDC_GIT_DESCRIBE "unknown")
if(GIT_FOUND AND EXISTS ${PROJECT_SOURCE_DIR}/.git)
  execute_process(COMMAND ${GIT_EXECUTABLE} describe --tags --dirty --always
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    OUTPUT_VARIABLE _edc_desc RESULT_VARIABLE _edc_rc
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(_edc_rc EQUAL 0 AND _edc_desc)
    set(EDC_GIT_DESCRIBE "${_edc_desc}")
  endif()
  # Re-run configure (and thus regenerate edc_version) whenever HEAD moves,
  # so the recorded describe does not go stale across commits.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/.git/HEAD ${PROJECT_SOURCE_DIR}/.git/logs/HEAD)
endif()
if(CMAKE_BUILD_TYPE)
  set(EDC_BUILD_TYPE_TOKEN "${CMAKE_BUILD_TYPE}")
else()
  set(EDC_BUILD_TYPE_TOKEN "default")
endif()

# GPU targets: default = every cc in cc80..cc130 the compiler accepts.
set(EDC_GPU_ARCHS "auto" CACHE STRING
    "Comma-separated GPU compute capabilities passed to -gpu= ('auto' = every cc80..cc130 the compiler accepts)")
include(${PROJECT_SOURCE_DIR}/cmake/EdcGpuArchs.cmake)

option(EDC_DEBUG
    "Enable debug guards (error stop on API misuse, bounds/size guards)" OFF)
set(EDC_HALO_COPY_NTHREADS 128 CACHE STRING
    "Threads per block of the halo pack/unpack kernels (128 is the measured best; see bench_pack_probe)")
option(EDC_WITH_MPI
    "Build the MPI bootstrap module (needs an Open MPI mpi_f08 for nvfortran; HPC-X in the SDK is auto-detected, or set EDC_OMPI_DIR)" ON)
set(EDC_OMPI_DIR "" CACHE PATH
    "Open MPI prefix providing lib/mpi_f08.mod for nvfortran (HPC-X's ompi dir). Empty = auto-detect the SDK's HPC-X. Only consulted when EDC_WITH_MPI=ON.")
# The tree is add_subdirectory-safe. Tests/bench/tools are
# built by default only when this project is the top level.
if(CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR)
  set(_edc_top ON)
else()
  set(_edc_top OFF)
endif()
# The library build needs only src/, cmake/, tools/, VERSION, LICENSE,
# NOTICE and this file. The ctest suite and the benches live under
# developer/ (with the release records and the change log), which
# a release hand-off may omit: their options then default OFF, and asking
# for them explicitly is a configure error naming the missing directory.
set(EDC_DEVELOPER_DIR ${PROJECT_SOURCE_DIR}/developer)
set(_edc_dev_test OFF)
set(_edc_dev_bench OFF)
if(_edc_top AND EXISTS ${EDC_DEVELOPER_DIR}/test/CMakeLists.txt)
  set(_edc_dev_test ON)
endif()
if(_edc_top AND EXISTS ${EDC_DEVELOPER_DIR}/bench/CMakeLists.txt)
  set(_edc_dev_bench ON)
endif()
option(EDC_BUILD_TESTING "Build and register the ctest suite (developer/test)" ${_edc_dev_test})
option(EDC_BUILD_BENCH   "Build the developer/bench programs (bench_pipeline registers a ctest)" ${_edc_dev_bench})
option(EDC_BUILD_TOOLS   "Build tools/doctor (t25 needs it); edc_probe is always built" ${_edc_top})
foreach(_edc_dev_opt TESTING:test BENCH:bench)
  string(REPLACE ":" ";" _edc_dev_pair "${_edc_dev_opt}")
  list(GET _edc_dev_pair 0 _edc_dev_flag)
  list(GET _edc_dev_pair 1 _edc_dev_sub)
  if(EDC_BUILD_${_edc_dev_flag} AND NOT EXISTS ${EDC_DEVELOPER_DIR}/${_edc_dev_sub}/CMakeLists.txt)
    message(FATAL_ERROR
      "EDC_BUILD_${_edc_dev_flag}=ON but ${EDC_DEVELOPER_DIR}/${_edc_dev_sub}/ is not in this "
      "source tree (a release hand-off ships without developer/). Configure with "
      "-DEDC_BUILD_${_edc_dev_flag}=OFF, or build from a full checkout.")
  endif()
endforeach()
if(_edc_top AND NOT EXISTS ${EDC_DEVELOPER_DIR})
  message(STATUS "edc: no developer/ directory — library-only build (tests and benches unavailable)")
endif()
option(EDC_WITH_CUDECOMP
    "Build the optional cuDecomp pencil/transpose backend (needs a prebuilt cuDecomp install at EDC_CUDECOMP_ROOT; see tools/build_cudecomp.sh)" OFF)
set(EDC_CUDECOMP_ROOT "" CACHE PATH
    "Install prefix of a prebuilt cuDecomp (include/cudecomp.{h,mod}, lib/libcudecomp{,_fort}.so)")
option(EDC_CUDECOMP_NVSHMEM
    "Register the NVSHMEM-backend pencil tests (t75; needs an NVSHMEM-enabled cuDecomp at EDC_CUDECOMP_ROOT + EDC_NVSHMEM_ROOT). The library source is identical either way; linking keys off the install automatically." OFF)
set(EDC_NVSHMEM_ROOT "" CACHE PATH
    "NVSHMEM install prefix (lib/libnvshmem_host.so.3); required when EDC_CUDECOMP_ROOT was built with NVSHMEM")

# The pencil surface is MPI-mode only (cuDecomp's bootstrap is
# MPI), and it needs a prebuilt install. Fail configure loudly, not at build.
if(EDC_WITH_CUDECOMP)
  if(NOT EDC_WITH_MPI)
    message(FATAL_ERROR
      "EDC_WITH_CUDECOMP=ON requires EDC_WITH_MPI=ON "
      "(cuDecomp's bootstrap is MPI-only; there is no single-process pencil mode).")
  endif()
  if(NOT EDC_CUDECOMP_ROOT)
    message(FATAL_ERROR
      "EDC_WITH_CUDECOMP=ON needs -DEDC_CUDECOMP_ROOT=<prefix>. "
      "Build one with tools/build_cudecomp.sh <prefix> (pinned known-good commit).")
  endif()
  foreach(f include/cudecomp.h include/cudecomp.mod
            lib/libcudecomp.so lib/libcudecomp_fort.so)
    if(NOT EXISTS ${EDC_CUDECOMP_ROOT}/${f})
      message(FATAL_ERROR
        "EDC_CUDECOMP_ROOT=${EDC_CUDECOMP_ROOT} is missing ${f}. "
        "Expected a cuDecomp install prefix (tools/build_cudecomp.sh produces one). "
        "NOTE: cudecomp.mod is nvfortran-version-bound — build cuDecomp with the "
        "same HPC SDK used here.")
    endif()
  endforeach()
  message(STATUS "edc: cuDecomp backend enabled (${EDC_CUDECOMP_ROOT})")
endif()

# All of this project's Fortran modules land in ONE directory (relative to
# THIS project's binary dir, so an add_subdirectory consumer's modules do
# not mix with ours); target `edc` exports it as a build-interface include.
set(CMAKE_Fortran_MODULE_DIRECTORY ${PROJECT_BINARY_DIR}/modules)
set(EDC_MODULE_DIR ${PROJECT_BINARY_DIR}/modules)

# No directory-wide compile/link options. The CUDA
# Fortran flags are PUBLIC usage requirements of target `edc` (src/), so
# `target_link_libraries(app PRIVATE edc::edc)` gives a consumer -cuda,
# -cudalib=nccl and -gpu=<archs> on its own Fortran compile and link lines
# with no flags of its own; -Mpreprocess (lowercase .cuf/.f90 with #ifdef)
# stays PRIVATE on every in-tree target (edc_add_test etc.).
# EDC_GPU_OPTS (1.1): extra -gpu= sub-options appended to the arch list, e.g.
# "flushz,nofma".  A consumer whose results are byte-gated needs edc's FP
# kernels (the reverse-halo ADD) compiled under ITS floating-point identity;
# copies and integer geometry are unaffected.  Propagates to the usage
# requirements and to edc.mk exactly like the arch list.
set(EDC_GPU_OPTS "" CACHE STRING
    "Extra -gpu= sub-options appended to the arch list (e.g. flushz,nofma); empty = none")
if(EDC_GPU_OPTS)
  set(EDC_GPU_FLAG_STR "${EDC_GPU_ARCHS},${EDC_GPU_OPTS}")
else()
  set(EDC_GPU_FLAG_STR "${EDC_GPU_ARCHS}")
endif()
set(EDC_CUDA_FLAGS -cuda -cudalib=nccl "-gpu=${EDC_GPU_FLAG_STR}")
message(STATUS "edc: -gpu=${EDC_GPU_FLAG_STR}")

if(EDC_DEBUG)
  set(EDC_DEBUG_LOGICAL ".true.")
else()
  set(EDC_DEBUG_LOGICAL ".false.")
endif()

# The generated version module. It also records where the edc_probe child
# lives (build tree first, then the configured install prefix).
set(EDC_BUILD_BIN_DIR "${PROJECT_BINARY_DIR}/tools")
set(EDC_INSTALL_BIN_DIR "${CMAKE_INSTALL_PREFIX}/bin")
configure_file(${PROJECT_SOURCE_DIR}/src/edc_version.cuf.in
               ${PROJECT_BINARY_DIR}/generated/edc_version.cuf @ONLY)
set(EDC_VERSION_SOURCE ${PROJECT_BINARY_DIR}/generated/edc_version.cuf)
message(STATUS "edc: version ${EDC_VERSION_STRING} (git ${EDC_GIT_DESCRIBE}; build type ${EDC_BUILD_TYPE_TOKEN})")

# ---- HPC SDK root and the MPI provider: resolved ONCE here, before
# src/. EDC_WITH_MPI=ON with no usable provider is a configure FATAL
# naming both ways out (never a silent downgrade).
get_filename_component(NVHPC_BIN_DIR ${CMAKE_Fortran_COMPILER} DIRECTORY)
get_filename_component(NVHPC_ROOT ${NVHPC_BIN_DIR}/../.. REALPATH)   # never the SDK's year symlink
# Static-only library. BUILD_SHARED_LIBS is ignored by our
# add_library(STATIC) calls; say so loudly at top level, quietly below.
if(BUILD_SHARED_LIBS)
  if(_edc_top)
    message(FATAL_ERROR "easy-distributed-cuf builds STATIC libraries only (device code + NCCL/NVML in one archive); do not set BUILD_SHARED_LIBS=ON for this project.")
  else()
    message(WARNING "easy-distributed-cuf: BUILD_SHARED_LIBS=ON is ignored — edc, edc_mpi and edc_pencil are always static.")
  endif()
endif()
# Install layout is `lib/` on every host (RHEL's lib64 default would
# break the documented -L line and edc.mk).
set(CMAKE_INSTALL_LIBDIR lib)
include(GNUInstallDirs)
set(EDC_INSTALL_MODULE_DIR ${CMAKE_INSTALL_INCLUDEDIR}/edc)   # <prefix>/include/edc
set(EDC_MPI_ENABLED FALSE)
if(EDC_WITH_MPI)
  # ---- The provider is resolved by FindMPI. The HPC-X
  # glob survives only as the DEFAULT SEED (MPI_HOME + MPI_Fortran_COMPILER)
  # when the user seeded nothing; EDC_OMPI_DIR is a provider prefix that
  # seeds the same way. Everything below is REALPATH (the SDK's year
  # symlink and the hpcx `ompi -> ompi5` link never leak into the record).
  if(EDC_OMPI_DIR)
    get_filename_component(_edc_seed "${EDC_OMPI_DIR}" REALPATH)
    if(NOT EXISTS "${_edc_seed}/lib/mpi_f08.mod")
      message(FATAL_ERROR
        "EDC_WITH_MPI=ON but EDC_OMPI_DIR='${EDC_OMPI_DIR}' is not an MPI provider: "
        "no lib/mpi_f08.mod there (need an nvfortran-built Open MPI prefix such as the "
        "HPC SDK's comm_libs/<cuda>/hpcx/hpcx-*/ompi). Either pass -DEDC_OMPI_DIR=<ompi prefix> "
        "(or leave it empty to auto-detect the SDK's HPC-X) or configure with "
        "-DEDC_WITH_MPI=OFF (single-process API only; no create_from_mpi, no pencil backend).")
    endif()
  elseif(DEFINED MPI_HOME OR DEFINED MPI_Fortran_COMPILER OR DEFINED ENV{MPI_HOME})
    set(_edc_seed "")
  else()
    file(GLOB _edc_hpcx_dirs ${NVHPC_ROOT}/comm_libs/*/hpcx/hpcx-*/ompi)
    if(_edc_hpcx_dirs)
      list(GET _edc_hpcx_dirs 0 _edc_seed)
      get_filename_component(_edc_seed "${_edc_seed}" REALPATH)
    else()
      set(_edc_seed "")
    endif()
  endif()
  if(_edc_seed)
    set(MPI_HOME "${_edc_seed}")
    if(EXISTS "${_edc_seed}/bin/mpifort" AND NOT DEFINED MPI_Fortran_COMPILER)
      set(MPI_Fortran_COMPILER "${_edc_seed}/bin/mpifort" CACHE FILEPATH "MPI Fortran wrapper (seeded by edc from ${_edc_seed})")
    endif()
  endif()
  find_package(MPI COMPONENTS Fortran)
  if(NOT MPI_Fortran_FOUND OR NOT MPI_Fortran_HAVE_F08_MODULE)
    message(FATAL_ERROR
      "EDC_WITH_MPI=ON but no usable MPI provider: FindMPI "
      "(seed EDC_OMPI_DIR='${EDC_OMPI_DIR}', MPI_HOME='${MPI_HOME}') found "
      "MPI_Fortran_FOUND=${MPI_Fortran_FOUND}, mpi_f08 module=${MPI_Fortran_HAVE_F08_MODULE}. "
      "edc needs an nvfortran-built Open MPI with mpi_f08.mod (the HPC SDK's "
      "comm_libs/<cuda>/hpcx/hpcx-*/ompi). Either pass -DEDC_OMPI_DIR=<ompi prefix> "
      "(or -DMPI_HOME=…) or configure with -DEDC_WITH_MPI=OFF (single-process API "
      "only; no create_from_mpi, no pencil backend). Use a FRESH build dir when "
      "changing the provider (FindMPI results are cached).")
  endif()
  # Provider identity: prefix = parent of the module dir; libmpi must live
  # under it (ompi4 and ompi5 share SONAME libmpi.so.40 — only realpaths tell).
  get_filename_component(EDC_MPI_PREFIX "${MPI_Fortran_MODULE_DIR}" DIRECTORY)
  get_filename_component(EDC_MPI_PREFIX "${EDC_MPI_PREFIX}" REALPATH)
  get_filename_component(EDC_MPI_LIBMPI "${MPI_mpi_LIBRARY}" REALPATH)
  string(FIND "${EDC_MPI_LIBMPI}" "${EDC_MPI_PREFIX}/" _edc_under)
  if(NOT _edc_under EQUAL 0)
    message(FATAL_ERROR "edc: MPI provider inconsistency: mpi_f08.mod comes from ${MPI_Fortran_MODULE_DIR} but libmpi is ${EDC_MPI_LIBMPI} (not under ${EDC_MPI_PREFIX}). Two MPI installations are mixed; seed ONE provider with -DEDC_OMPI_DIR=<prefix> in a fresh build dir.")
  endif()
  # Stale-cache guard: FindMPI caches its results; a provider change in an
  # existing build dir would be silently ignored — refuse when the REQUESTED
  # provider (EDC_OMPI_DIR) is not the one FindMPI resolved, or when it
  # differs from the first configure of this build dir.
  if(EDC_OMPI_DIR)
    get_filename_component(_edc_req "${EDC_OMPI_DIR}" REALPATH)
    if(NOT _edc_req STREQUAL EDC_MPI_PREFIX)
      message(FATAL_ERROR "edc: EDC_OMPI_DIR requests ${_edc_req} but FindMPI resolved ${EDC_MPI_PREFIX} — either FindMPI's results are cached from an earlier configure of this build dir (use a FRESH build dir to change the provider) or the requested prefix has no usable mpifort and another MPI on PATH won.")
    endif()
  endif()
  if(DEFINED EDC_MPI_PROVIDER_LAST AND NOT EDC_MPI_PROVIDER_LAST STREQUAL EDC_MPI_PREFIX)
    message(FATAL_ERROR "edc: MPI provider changed (${EDC_MPI_PROVIDER_LAST} -> ${EDC_MPI_PREFIX}); FindMPI results are cached per build dir — use a fresh build dir.")
  endif()
  set(EDC_MPI_PROVIDER_LAST "${EDC_MPI_PREFIX}" CACHE INTERNAL "provider recorded at first configure")
  set(EDC_OMPI_DIR_REAL "${EDC_MPI_PREFIX}")
  set(EDC_MPI_FORTRAN_COMPILER "${MPI_Fortran_COMPILER}")
  set(EDC_MPI_ENABLED TRUE)
  set(EDC_MPI_PROVIDER_MODE findmpi)
  # The seam: ONE interface target carries the MPI include + link set —
  # the target name only, no absolute paths, no variable expansions.
  add_library(edc_mpi_provider INTERFACE)
  add_library(edc::mpi_provider ALIAS edc_mpi_provider)
  set_target_properties(edc_mpi_provider PROPERTIES EXPORT_NAME mpi_provider)
  target_link_libraries(edc_mpi_provider INTERFACE MPI::MPI_Fortran)
  # Launcher = the provider's own mpirun (an MPIEXEC found on PATH could be
  # a trampoline into another HPC-X flavour); version cross-checked.
  if(EXISTS "${EDC_MPI_PREFIX}/bin/mpirun")
    set(EDC_MPIRUN "${EDC_MPI_PREFIX}/bin/mpirun" CACHE FILEPATH "MPI launcher (the provider's mpirun)")
  else()
    set(EDC_MPIRUN "${MPIEXEC_EXECUTABLE}" CACHE FILEPATH "MPI launcher (MPIEXEC_EXECUTABLE — provider has no bin/mpirun)")
    message(WARNING "edc: ${EDC_MPI_PREFIX} has no bin/mpirun; using MPIEXEC_EXECUTABLE=${MPIEXEC_EXECUTABLE} — verify it launches the same MPI.")
  endif()
  # Family + version cross-check. FindMPI leaves MPI_Fortran_LIBRARY_VERSION_STRING
  # empty for the Fortran component with HPC-X, so the library version is read
  # from libmpi itself (its embedded "Open MPI vX.Y.Z" ident string) and
  # compared with the launcher's --version.
  set(EDC_MPI_IS_OPENMPI FALSE)
  execute_process(COMMAND ${EDC_MPIRUN} --version OUTPUT_VARIABLE _edc_runver ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(_edc_runver MATCHES "Open MPI")
    set(EDC_MPI_IS_OPENMPI TRUE)
    execute_process(COMMAND sh -c "strings '${EDC_MPI_LIBMPI}' | grep -m1 -oE 'compiled out of [0-9]+\\.[0-9]+\\.[0-9]+[A-Za-z0-9]*' | sed 's/compiled out of //'"
      OUTPUT_VARIABLE _edc_libver ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(_edc_libver AND NOT _edc_runver MATCHES "${_edc_libver}")
      message(FATAL_ERROR "edc: launcher ${EDC_MPIRUN} ('${_edc_runver}') does not match the linked libmpi (Open MPI ${_edc_libver}) — launcher/provider mismatch (two HPC-X flavours?).")
    endif()
    set(EDC_MPI_VERSION_STRING "Open MPI ${_edc_libver}")
  else()
    set(EDC_MPI_VERSION_STRING "${MPI_Fortran_LIBRARY_VERSION_STRING}")
  endif()
  # Launcher flags used by the tests: Open MPI syntax; a site MPI gets the
  # generic MPIEXEC_NUMPROC_FLAG and no oversubscription.
  if(EDC_MPI_IS_OPENMPI)
    set(EDC_MPIRUN_NP -np)
    set(EDC_MPIRUN_OVERSUB "--map-by;:OVERSUBSCRIBE")
  else()
    set(EDC_MPIRUN_NP "${MPIEXEC_NUMPROC_FLAG}")
    set(EDC_MPIRUN_OVERSUB "")
  endif()
  message(STATUS "edc: MPI bootstrap enabled (FindMPI: provider ${EDC_MPI_PREFIX}, ${EDC_MPI_VERSION_STRING}; libmpi ${EDC_MPI_LIBMPI}; launcher ${EDC_MPIRUN} ${EDC_MPIRUN_NP} ${EDC_MPIRUN_OVERSUB})")
endif()

add_subdirectory(src)

# ---- Package config, Makefile flag line, share/edc.
include(CMakePackageConfigHelpers)
if(EDC_WITH_CUDECOMP)
  get_filename_component(EDC_CUDECOMP_ROOT_REAL ${EDC_CUDECOMP_ROOT} REALPATH)
else()
  set(EDC_CUDECOMP_ROOT_REAL "")
endif()
if(EDC_NVSHMEM_ROOT)
  get_filename_component(EDC_NVSHMEM_ROOT_REAL ${EDC_NVSHMEM_ROOT} REALPATH)
else()
  set(EDC_NVSHMEM_ROOT_REAL "")
endif()
if(NOT EDC_MPI_ENABLED)
  set(EDC_OMPI_DIR_REAL "")
  set(EDC_MPI_PROVIDER_MODE none)
  set(EDC_MPIRUN "")
endif()
string(REPLACE ";" " " EDC_CUDA_FLAGS_STR "${EDC_CUDA_FLAGS}")
# Facts for the Config and edc.mk (filled from FindMPI).
set(EDC_MK_MPI_FCFLAGS "")
set(EDC_MK_MPI_LIBS "")
set(EDC_MK_PENCIL_LIBS "")
if(NOT EDC_MPI_ENABLED)
  set(EDC_MPI_FORTRAN_COMPILER "")
  set(EDC_MPI_LIBMPI "")
endif()
if(EDC_MPI_ENABLED)
  # edc.mk gets the FindMPI answer (include dirs incl. the module dir at
  # COMPILE time; link flags + full library paths at link time).
  set(_edc_mk_inc "")
  foreach(_d ${MPI_Fortran_INCLUDE_DIRS} ${MPI_Fortran_MODULE_DIR})
    string(APPEND _edc_mk_inc " -I${_d}")
  endforeach()
  string(STRIP "${_edc_mk_inc}" EDC_MK_MPI_FCFLAGS)
  set(_edc_mk_libs "-ledc_mpi ${MPI_Fortran_LINK_FLAGS}")
  foreach(_l ${MPI_Fortran_LIBRARIES})
    string(APPEND _edc_mk_libs " ${_l}")
  endforeach()
  set(EDC_MK_MPI_LIBS "${_edc_mk_libs}")
endif()
if(EDC_WITH_CUDECOMP)
  set(EDC_MK_PENCIL_LIBS "-ledc_pencil -L${EDC_CUDECOMP_ROOT_REAL}/lib -Wl,-rpath,${EDC_CUDECOMP_ROOT_REAL}/lib -lcudecomp_fort -lcudecomp -cudalib=cutensor")
  if(EDC_NVSHMEM_LINKED)
    string(APPEND EDC_MK_PENCIL_LIBS " -Wl,--push-state,--no-as-needed -L${EDC_NVSHMEM_ROOT_REAL}/lib -lnvshmem_host -Wl,--pop-state -Wl,-rpath,${EDC_NVSHMEM_ROOT_REAL}/lib")
  endif()
endif()
configure_package_config_file(${PROJECT_SOURCE_DIR}/cmake/edcConfig.cmake.in
  ${PROJECT_BINARY_DIR}/edcConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/edc
  NO_SET_AND_CHECK_MACRO NO_CHECK_REQUIRED_COMPONENTS_MACRO)
write_basic_package_version_file(${PROJECT_BINARY_DIR}/edcConfigVersion.cmake
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES ${PROJECT_BINARY_DIR}/edcConfig.cmake ${PROJECT_BINARY_DIR}/edcConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/edc)
configure_file(${PROJECT_SOURCE_DIR}/cmake/edc.mk.in ${PROJECT_BINARY_DIR}/edc.mk @ONLY)
install(FILES ${PROJECT_BINARY_DIR}/edc.mk DESTINATION ${CMAKE_INSTALL_DATADIR}/edc)
install(FILES ${PROJECT_SOURCE_DIR}/VERSION DESTINATION ${CMAKE_INSTALL_DATADIR}/edc)   # the version, for dependants' checks
install(PROGRAMS ${PROJECT_SOURCE_DIR}/tools/build_cudecomp.sh DESTINATION ${CMAKE_INSTALL_DATADIR}/edc)
# The library build itself never reads docs/. When docs/quickstart is
# present, its example programs are installed together with
# smoke_installed.sh, which builds them against the install to check it;
# without the examples the smoke script could not run, so neither is installed.
if(EXISTS ${PROJECT_SOURCE_DIR}/docs/quickstart/CMakeLists.txt)
  configure_file(${PROJECT_SOURCE_DIR}/tools/smoke_installed.sh.in ${PROJECT_BINARY_DIR}/smoke_installed.sh @ONLY)
  install(PROGRAMS ${PROJECT_BINARY_DIR}/smoke_installed.sh DESTINATION ${CMAKE_INSTALL_DATADIR}/edc)
  install(DIRECTORY ${PROJECT_SOURCE_DIR}/docs/quickstart/ DESTINATION ${CMAKE_INSTALL_DATADIR}/edc/quickstart)
endif()

if(EDC_BUILD_TESTING OR EDC_BUILD_BENCH)
  enable_testing()
endif()
if(EDC_BUILD_TESTING)
  # Independent tier oracle for the tier tests (EDC_TEST_EXPECT_TIER).
  include(${PROJECT_SOURCE_DIR}/cmake/EdcTestTier.cmake)
  # Configure-time lint of the stat map.
  include(${PROJECT_SOURCE_DIR}/cmake/EdcStatLint.cmake)
endif()
# tools/ always: edc_probe is part of the library's runtime (the pre-init
# hazard probe child); the doctor is gated by EDC_BUILD_TOOLS inside.
add_subdirectory(tools)
# developer/bench and developer/test build into <build>/bench and
# <build>/test (the explicit binary dirs keep the build-tree layout the
# docs, soak and release-matrix scripts use).
if(EDC_BUILD_BENCH)
  add_subdirectory(${EDC_DEVELOPER_DIR}/bench ${PROJECT_BINARY_DIR}/bench)
endif()
if(EDC_BUILD_TESTING)
  add_subdirectory(${EDC_DEVELOPER_DIR}/test ${PROJECT_BINARY_DIR}/test)
endif()
