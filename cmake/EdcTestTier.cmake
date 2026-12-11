# An INDEPENDENT tier oracle for the tier tests, derived at configure
# time from `nvidia-smi topo -m` (the GPU0->GPU1 cell), so the tests do not
# merely assert the library's classifier against its own discovery.
#   NV#         -> NVLINK
#   PIX / PXB   -> PCIE_SWITCH
#   PHB/NODE/SYS-> PCIE_HOSTBRIDGE
# Result: EDC_TEST_EXPECT_TIER (cache; empty when nvidia-smi is absent or
# fewer than 2 GPUs are listed -> the tests fall back to consistency
# assertions and print WEAK ORACLE). A user may pin it explicitly.
if(NOT DEFINED EDC_TEST_EXPECT_TIER)
  set(_expect "")
  find_program(EDC_NVIDIA_SMI nvidia-smi)
  if(EDC_NVIDIA_SMI)
    execute_process(COMMAND ${EDC_NVIDIA_SMI} topo -m
      OUTPUT_VARIABLE _topo RESULT_VARIABLE _rc ERROR_QUIET
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(_rc EQUAL 0)
      # nvidia-smi decorates the header with ANSI escapes ("[4m"): strip
      # them (unbalanced brackets would otherwise break CMake list
      # splitting) before splitting into lines.
      string(REGEX REPLACE "\\[[0-9;]*m" "" _topo "${_topo}")
      string(ASCII 27 _esc)
      string(REPLACE "${_esc}" "" _topo "${_topo}")
      string(REGEX REPLACE "\r" "" _topo "${_topo}")
      string(REPLACE "\n" ";" _lines "${_topo}")
      foreach(_l IN LISTS _lines)
        if(_l MATCHES "^GPU0[ \t]+X[ \t]+([A-Za-z#0-9]+)")
          set(_cell "${CMAKE_MATCH_1}")
          if(_cell MATCHES "^NV[0-9]+")
            set(_expect "NVLINK")
          elseif(_cell MATCHES "^(PIX|PXB)$")
            set(_expect "PCIE_SWITCH")
          elseif(_cell MATCHES "^(PHB|NODE|SYS)$")
            set(_expect "PCIE_HOSTBRIDGE")
          endif()
          break()
        endif()
      endforeach()
    endif()
  endif()
  set(EDC_TEST_EXPECT_TIER "${_expect}" CACHE STRING
      "Independent tier oracle for the tier tests (from nvidia-smi topo -m GPU0->GPU1 cell); empty = weak oracle")
endif()
if(EDC_TEST_EXPECT_TIER)
  message(STATUS "edc: test tier oracle EDC_TEST_EXPECT_TIER=${EDC_TEST_EXPECT_TIER}")
else()
  message(STATUS "edc: test tier oracle unavailable (nvidia-smi/2 GPUs) — tier tests use consistency assertions")
endif()

# Configure-time GPU count (nvidia-smi -L), reported so the
# expected-skip roster is explicit: the >=4-GPU arms (t53b_multiaxis,
# t59_halo_np4, t30_np4, t70_np4) are ALWAYS registered and SKIP (77,
# "Not Run") below 4 GPUs.
if(NOT DEFINED EDC_TEST_GPU_COUNT)
  set(_ngpu 0)
  if(EDC_NVIDIA_SMI)
    execute_process(COMMAND ${EDC_NVIDIA_SMI} -L OUTPUT_VARIABLE _smil RESULT_VARIABLE _rc ERROR_QUIET)
    if(_rc EQUAL 0)
      string(REGEX MATCHALL "GPU [0-9]+:" _gpus "${_smil}")
      list(LENGTH _gpus _ngpu)
    endif()
  endif()
  set(EDC_TEST_GPU_COUNT ${_ngpu} CACHE STRING "GPUs visible at configure (nvidia-smi -L); drives the expected-skip roster message")
endif()
if(EDC_TEST_GPU_COUNT LESS 4)
  message(STATUS "edc: ${EDC_TEST_GPU_COUNT} GPU(s) at configure — expected SKIPs (Not Run): t53b_multiaxis, t59_halo_np4, t30_np4, t81_np4, t82_np4, t84_np4, t70_np4 (the >=4-GPU arms)")
else()
  message(STATUS "edc: ${EDC_TEST_GPU_COUNT} GPUs at configure — the >=4-GPU arms are expected to RUN")
endif()
