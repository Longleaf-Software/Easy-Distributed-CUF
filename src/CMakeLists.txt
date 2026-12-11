# Library sources are pure CUDA Fortran (.cuf marked as Fortran so CMake's
# dependency scanner orders modules correctly).
set(EDC_SOURCES
  ${EDC_VERSION_SOURCE}
  edc_kinds.cuf
  edc_bands.cuf
  edc_halo_grid.cuf
  edc_halo_pack.cuf
  edc_halo_integrity.cuf
  edc_env.cuf
  edc_nvml.cuf
  edc_discovery.cuf
  edc_probe.cuf
  edc_host.cuf
  edc_comm.cuf
  edc_collectives.cuf
  edc_halo_tune.cuf
  edc_halo.cuf
  edc_config.cuf
  edc.cuf
)

set_source_files_properties(${EDC_SOURCES} PROPERTIES LANGUAGE Fortran)
add_library(edc STATIC ${EDC_SOURCES})
add_library(edc::edc ALIAS edc)
# The CUDA Fortran flags are PUBLIC usage requirements —
# a consumer that links edc::edc compiles/links its Fortran with them and
# needs none of its own (Fortran-only guards keep them off other languages).
target_compile_options(edc PUBLIC "$<$<COMPILE_LANGUAGE:Fortran>:${EDC_CUDA_FLAGS}>")
target_link_options(edc PUBLIC "$<$<LINK_LANGUAGE:Fortran>:${EDC_CUDA_FLAGS}>")
# lowercase .cuf with #ifdef needs the preprocessor: PRIVATE, never exported.
target_compile_options(edc PRIVATE -Mpreprocess)
# EDC_DEBUG is PUBLIC (t74 and debug-tree tests key off it);
# EDC_HALO_COPY_NTHREADS is the library's own knob (PRIVATE).
if(EDC_DEBUG)
  target_compile_definitions(edc PUBLIC EDC_DEBUG)
endif()
target_compile_definitions(edc PRIVATE EDC_HALO_COPY_NTHREADS=${EDC_HALO_COPY_NTHREADS})
# The collectives module #includes its fpp templates from this directory.
target_include_directories(edc PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# The .mod files (build interface; the install interface is set below).
target_include_directories(edc INTERFACE $<BUILD_INTERFACE:${EDC_MODULE_DIR}>)

# NVML (Tier-2 discovery): link against the SDK's stub (SONAME
# libnvidia-ml.so.1 -> the driver's real library at runtime); the driver
# ships no .so dev symlink. Runtime init failure degrades to Tier 1.
# (NVHPC_ROOT is resolved by the top-level CMakeLists.)
# Configure-time echo of the SDK components the build binds to.
file(GLOB _edc_nccl_h ${NVHPC_ROOT}/comm_libs/*/nccl/include/nccl.h)
if(_edc_nccl_h)
  list(GET _edc_nccl_h 0 _edc_nccl_h)
  file(STRINGS ${_edc_nccl_h} _edc_nccl_ver REGEX "^#define NCCL_(MAJOR|MINOR|PATCH) ")
  string(REGEX REPLACE "#define NCCL_[A-Z]+ ([0-9]+)" "\\1" _edc_nccl_ver "${_edc_nccl_ver}")
  string(REPLACE ";" "." _edc_nccl_ver "${_edc_nccl_ver}")
  message(STATUS "edc: NCCL ${_edc_nccl_ver} (${_edc_nccl_h}); floor code ${EDC_NCCL_FLOOR}, validated ${EDC_NCCL_VALIDATED}")
endif()
file(GLOB _edc_cuda_dirs LIST_DIRECTORIES true ${NVHPC_ROOT}/cuda/[0-9]*)
message(STATUS "edc: HPC SDK root ${NVHPC_ROOT}; CUDA dirs: ${_edc_cuda_dirs}")
file(GLOB NVML_STUB_DIRS ${NVHPC_ROOT}/cuda/*/targets/x86_64-linux/lib/stubs)
find_library(NVML_LIBRARY NAMES nvidia-ml HINTS ${NVML_STUB_DIRS})
if(NOT NVML_LIBRARY)
  message(FATAL_ERROR "libnvidia-ml stub not found under ${NVHPC_ROOT}/cuda/*/targets/x86_64-linux/lib/stubs")
endif()
# Link directory + -lnvidia-ml (not the absolute stub path), so
# no stub dir is rpath'ed into binaries and the export carries a recorded
# root instead of a file path. REALPATH: never the SDK's year symlink.
get_filename_component(EDC_NVML_STUB_DIR ${NVML_LIBRARY} DIRECTORY)
get_filename_component(EDC_NVML_STUB_DIR ${EDC_NVML_STUB_DIR} REALPATH)
set(EDC_NVML_STUB_DIR ${EDC_NVML_STUB_DIR} PARENT_SCOPE)
# (raw -L, not target_link_directories: CMake would rpath the stub dir)
target_link_libraries(edc PUBLIC -L${EDC_NVML_STUB_DIR} -lnvidia-ml)

# ---- MPI bootstrap (edc_mpi.f90 — the only MPI compilation unit).
# The provider (include + link set) is the top-level INTERFACE target
# edc::mpi_provider (populated from FindMPI by the top-level CMakeLists).
# HPC-X mpifort is nvfortran + those flags (verified via -show), so we
# compile with the project compiler plus the provider.
if(EDC_MPI_ENABLED)
  set_source_files_properties(edc_mpi.f90 PROPERTIES LANGUAGE Fortran)
  add_library(edc_mpi STATIC edc_mpi.f90)
  add_library(edc::mpi ALIAS edc_mpi)
  set_target_properties(edc_mpi PROPERTIES EXPORT_NAME mpi)
  target_link_libraries(edc_mpi PUBLIC edc edc_mpi_provider)
endif()

# ---- Optional cuDecomp pencil/transpose backend.
# Compiles ONLY under EDC_WITH_CUDECOMP; the native path above is
# untouched in either flag state (hard invariant).
if(EDC_WITH_CUDECOMP)
  # Two-libmpi guard: libcudecomp.so must NEED the provider's
  # libmpi SONAME and, when it carries an RPATH/RUNPATH, that entry must
  # realpath-equal the provider's libdir (ompi4/ompi5 share the SONAME).
  execute_process(COMMAND readelf -d ${EDC_MPI_LIBMPI}
    OUTPUT_VARIABLE _edc_mpi_dyn ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  string(REGEX MATCH "SONAME[^\n]*\\[([^]]+)\\]" _m "${_edc_mpi_dyn}")
  set(_edc_mpi_soname "${CMAKE_MATCH_1}")
  execute_process(COMMAND readelf -d ${EDC_CUDECOMP_ROOT}/lib/libcudecomp.so
    OUTPUT_VARIABLE _edc_cd_dyn ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(_edc_mpi_soname)
    if(NOT _edc_cd_dyn MATCHES "NEEDED[^\n]*\\[${_edc_mpi_soname}\\]")
      message(FATAL_ERROR "edc: ${EDC_CUDECOMP_ROOT}/lib/libcudecomp.so does not NEED the provider's libmpi (${_edc_mpi_soname}) — cuDecomp was built against a different MPI family than edc's provider ${EDC_OMPI_DIR_REAL}. Rebuild cuDecomp with tools/build_cudecomp.sh (EDC_OMPI_DIR=${EDC_OMPI_DIR_REAL}).")
    endif()
    string(REGEX MATCH "R(UN)?PATH[^\n]*\\[([^]]+)\\]" _m "${_edc_cd_dyn}")
    set(_edc_cd_rpath "${CMAKE_MATCH_2}")
    if(_edc_cd_rpath)
      get_filename_component(_edc_prov_libdir "${EDC_MPI_LIBMPI}" DIRECTORY)
      set(_edc_cd_ok FALSE)
      string(REPLACE ":" ";" _edc_cd_rpath_list "${_edc_cd_rpath}")
      foreach(_e ${_edc_cd_rpath_list})
        if(EXISTS "${_e}/${_edc_mpi_soname}")
          get_filename_component(_e_real "${_e}" REALPATH)
          if(_e_real STREQUAL _edc_prov_libdir)
            set(_edc_cd_ok TRUE)
          else()
            message(FATAL_ERROR "edc: two-libmpi hazard: libcudecomp.so resolves ${_edc_mpi_soname} from ${_e_real} but edc's provider libmpi is ${EDC_MPI_LIBMPI}. Rebuild cuDecomp against the same provider (EDC_OMPI_DIR=${EDC_OMPI_DIR_REAL} tools/build_cudecomp.sh …) or configure edc with -DEDC_OMPI_DIR=<the MPI cuDecomp used>.")
          endif()
        endif()
      endforeach()
      if(NOT _edc_cd_ok)
        message(WARNING "edc: libcudecomp.so RPATH/RUNPATH does not contain ${_edc_mpi_soname} — provider binding unverifiable (loader will use LD_LIBRARY_PATH/system paths).")
      endif()
    else()
      message(WARNING "edc: libcudecomp.so carries no RPATH/RUNPATH — its libmpi binding is unverifiable at configure time.")
    endif()
    message(STATUS "edc: cuDecomp libmpi binding checked (${_edc_mpi_soname} from ${EDC_OMPI_DIR_REAL})")
  endif()
  set_source_files_properties(edc_pencil.cuf PROPERTIES LANGUAGE Fortran)
  add_library(edc_pencil STATIC edc_pencil.cuf)
  add_library(edc::pencil ALIAS edc_pencil)
  set_target_properties(edc_pencil PROPERTIES EXPORT_NAME pencil)
  target_compile_options(edc_pencil PRIVATE -Mpreprocess)
  # cudecomp include is PUBLIC: units that `use edc_pencil` need
  # cudecomp.mod transitively (nvfortran resolves used-module references).
  target_include_directories(edc_pencil PUBLIC
    ${EDC_CUDECOMP_ROOT}/include)
  # edc_mpi carries the OMPI + edc link set; cuDecomp's own
  # libs need cuTENSOR (SDK, via -cudalib) and an rpath (its install
  # strips rpaths, P0 evidence).
  target_link_libraries(edc_pencil PUBLIC edc_mpi
    -L${EDC_CUDECOMP_ROOT}/lib -Wl,-rpath,${EDC_CUDECOMP_ROOT}/lib
    -lcudecomp_fort -lcudecomp -cudalib=cutensor)
  # An NVSHMEM-enabled cuDecomp install
  # carries DT_NEEDED libnvshmem_host.so.3 with NO rpath (the stripped-
  # rpath class), so the NVSHMEM link surface must key off the INSTALL,
  # not the test flag — otherwise a flag-OFF tree pointed at such an
  # install cannot link at all.
  execute_process(
    COMMAND sh -c "readelf -d '${EDC_CUDECOMP_ROOT}/lib/libcudecomp.so' 2>/dev/null | grep -c nvshmem_host"
    OUTPUT_VARIABLE _edc_nvshmem_needed OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
  if(_edc_nvshmem_needed AND _edc_nvshmem_needed GREATER 0)
    if(NOT EDC_NVSHMEM_ROOT)
      message(FATAL_ERROR "EDC_CUDECOMP_ROOT (${EDC_CUDECOMP_ROOT}) is an "
        "NVSHMEM-enabled cuDecomp build; pass -DEDC_NVSHMEM_ROOT=<prefix> "
        "(the SDK's <hpc_sdk>/comm_libs/<cuda-version>/nvshmem, e.g. ${NVHPC_ROOT}/comm_libs/nvshmem) so libnvshmem_host can be "
        "linked and rpathed (cuDecomp installs strip rpaths).")
    endif()
    # push/pop-state bracket — restores the linker's prior
    # as-needed state instead of forcing --as-needed onto everything that
    # follows (nvfortran's implicit runtime libs, later consumer libs).
    target_link_libraries(edc_pencil PUBLIC
      -Wl,--push-state,--no-as-needed -L${EDC_NVSHMEM_ROOT}/lib -lnvshmem_host
      -Wl,--pop-state -Wl,-rpath,${EDC_NVSHMEM_ROOT}/lib)
    message(STATUS "edc: NVSHMEM-enabled cuDecomp detected — linking "
      "libnvshmem_host from ${EDC_NVSHMEM_ROOT}")
    set(EDC_NVSHMEM_LINKED TRUE PARENT_SCOPE)
  endif()
  set(EDC_PENCIL_ENABLED TRUE PARENT_SCOPE)
else()
  set(EDC_PENCIL_ENABLED FALSE PARENT_SCOPE)
endif()

# ---- Install + export. Never relocatable: the exported
# interface and the Config record absolute roots (SDK, provider, cuDecomp,
# NVSHMEM). Module files are installed by NAME LIST (test/bench modules
# never ship); only edc / edc_mpi / edc_pencil are supported `use` targets.
target_include_directories(edc INTERFACE $<INSTALL_INTERFACE:${EDC_INSTALL_MODULE_DIR}>)
set(_edc_install_targets edc)
set(EDC_MODULE_NAMES edc edc_kinds edc_bands edc_halo_grid edc_halo_pack edc_halo_integrity edc_env edc_nvml
    edc_discovery edc_probe edc_host edc_comm edc_collectives edc_halo_tune edc_halo
    edc_config edc_version_info)
if(EDC_MPI_ENABLED)
  list(APPEND _edc_install_targets edc_mpi edc_mpi_provider)
  list(APPEND EDC_MODULE_NAMES edc_mpi)
endif()
if(EDC_WITH_CUDECOMP)
  list(APPEND _edc_install_targets edc_pencil)
  list(APPEND EDC_MODULE_NAMES edc_pencil)
endif()
set(EDC_MODULE_NAMES ${EDC_MODULE_NAMES} PARENT_SCOPE)
set(_edc_mod_files "")
foreach(_m ${EDC_MODULE_NAMES})
  list(APPEND _edc_mod_files ${EDC_MODULE_DIR}/${_m}.mod)
endforeach()
install(TARGETS ${_edc_install_targets} EXPORT edcTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${_edc_mod_files} DESTINATION ${EDC_INSTALL_MODULE_DIR})
install(EXPORT edcTargets NAMESPACE edc:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/edc)
