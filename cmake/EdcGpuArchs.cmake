# The supported GPU targets are cc80 through cc130. Because the accepted
# ccXY set depends on the HPC SDK version (26.5/CUDA 13.2 accepts up to
# cc121; cc130 is rejected), the default -gpu= list is PROBED at
# configure time: every ccXY in [80,130] the configured nvfortran
# accepts. An explicit -DEDC_GPU_ARCHS=... always wins. PTX is embedded
# only for the highest arch, so devices newer than the list JIT from it.
#
# Result: EDC_GPU_ARCHS (cache) resolved to a comma list; EDC_GPU_ARCHS_PROBED
# records what the probe found for provenance.
set(EDC_GPU_ARCH_CANDIDATES cc80 cc86 cc87 cc88 cc89 cc90 cc100 cc103 cc110
    cc120 cc121 cc130 CACHE INTERNAL "cc80..cc130 candidate list")

function(edc_probe_gpu_archs outvar)
  set(_probe_dir ${PROJECT_BINARY_DIR}/edc_gpu_arch_probe)
  file(MAKE_DIRECTORY ${_probe_dir})
  file(WRITE ${_probe_dir}/probe.cuf
"module edc_arch_probe
contains
  attributes(global) subroutine k(a)
    real, device :: a(*)
    a(threadIdx%x) = 1.0
  end subroutine k
end module edc_arch_probe
")
  set(_ok "")
  foreach(cc IN LISTS EDC_GPU_ARCH_CANDIDATES)
    execute_process(
      COMMAND ${CMAKE_Fortran_COMPILER} -cuda -gpu=${cc} -c probe.cuf
              -o probe_${cc}.o -module ${_probe_dir}
      WORKING_DIRECTORY ${_probe_dir}
      RESULT_VARIABLE _rc OUTPUT_QUIET ERROR_QUIET)
    if(_rc EQUAL 0)
      list(APPEND _ok ${cc})
    endif()
  endforeach()
  if(NOT _ok)
    message(FATAL_ERROR "edc: no GPU compute capability in cc80..cc130 is "
      "accepted by ${CMAKE_Fortran_COMPILER}; set EDC_GPU_ARCHS explicitly.")
  endif()
  string(REPLACE ";" "," _ok "${_ok}")
  set(${outvar} "${_ok}" PARENT_SCOPE)
endfunction()

if(NOT EDC_GPU_ARCHS OR EDC_GPU_ARCHS STREQUAL "auto")
  if(NOT EDC_GPU_ARCHS_PROBED)
    edc_probe_gpu_archs(_probed)
    set(EDC_GPU_ARCHS_PROBED "${_probed}" CACHE INTERNAL
        "cc list accepted by the configured nvfortran within cc80..cc130")
  endif()
  set(EDC_GPU_ARCHS "${EDC_GPU_ARCHS_PROBED}" CACHE STRING
      "Comma-separated GPU compute capabilities passed to -gpu= (default: probed cc80..cc130)" FORCE)
  message(STATUS "edc: GPU archs (probed cc80..cc130): ${EDC_GPU_ARCHS}")
else()
  message(STATUS "edc: GPU archs (explicit): ${EDC_GPU_ARCHS}")
endif()
