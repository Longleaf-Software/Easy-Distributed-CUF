# EdcStatLint.cmake — configure-time lint of the edc stat map.
# Every `integer, parameter :: EDC_<X>E<NAME> = n` in src/ must be
#   * unique (no two names share a number),
#   * >= 20001 (below is the raw NCCL/CUDA channel),
#   * inside its family block: EDC_HALO_E* 20001-20999, EDC_PEN_E*
#     21001-21999, EDC_MPI_E* 22001-22999 (22001-22099 agreed pre-agreement,
#     22101-22199 rank-local post-agreement), core EDC_E* 23001-23999,
#   * EDC_MPI_E* pre-agreement codes strictly increasing in the source
#     order they are declared (pipeline order: MPI_MAX keeps the latest
#     stage), and none of them equal to a raw code.
# Tree-independent: it reads the sources, so an unlisted constant cannot
# hide from it. FATAL_ERROR on any violation.
file(GLOB _edc_stat_srcs ${PROJECT_SOURCE_DIR}/src/*.cuf ${PROJECT_SOURCE_DIR}/src/*.f90
     ${PROJECT_SOURCE_DIR}/src/*.inc)
set(_edc_stat_names "")
set(_edc_stat_values "")
set(_edc_mpi_pre_last 0)
foreach(_f ${_edc_stat_srcs})
  file(STRINGS ${_f} _lines REGEX "integer, *parameter *:: *EDC_[A-Z_]*E[A-Z]+ *= *[0-9]+")
  foreach(_l ${_lines})
    string(REGEX MATCH "(EDC_[A-Z_]*E[A-Z]+) *= *([0-9]+)" _m "${_l}")
    set(_name ${CMAKE_MATCH_1})
    set(_val ${CMAKE_MATCH_2})
    if(_val LESS 20001)
      message(FATAL_ERROR "edc stat lint: ${_name} = ${_val} is below 20001 (raw NCCL/CUDA channel)")
    endif()
    list(FIND _edc_stat_values ${_val} _dup)
    if(NOT _dup EQUAL -1)
      list(GET _edc_stat_names ${_dup} _other)
      message(FATAL_ERROR "edc stat lint: ${_name} and ${_other} both = ${_val}")
    endif()
    if(_name MATCHES "^EDC_HALO_E")
      if(_val LESS 20001 OR _val GREATER 20999)
        message(FATAL_ERROR "edc stat lint: ${_name} = ${_val} outside the halo block 20001-20999")
      endif()
    elseif(_name MATCHES "^EDC_PEN_E")
      if(_val LESS 21001 OR _val GREATER 21999)
        message(FATAL_ERROR "edc stat lint: ${_name} = ${_val} outside the pencil block 21001-21999")
      endif()
    elseif(_name MATCHES "^EDC_MPI_E")
      if(_val LESS 22001 OR _val GREATER 22999)
        message(FATAL_ERROR "edc stat lint: ${_name} = ${_val} outside the mpi block 22001-22999")
      endif()
      if(_val LESS 22100)
        if(NOT _val GREATER _edc_mpi_pre_last)
          message(FATAL_ERROR "edc stat lint: ${_name} = ${_val} breaks the strictly increasing pipeline order of the agreed EDC_MPI_E* codes (previous ${_edc_mpi_pre_last})")
        endif()
        set(_edc_mpi_pre_last ${_val})
      elseif(_val EQUAL 22100 OR _val GREATER 22199)
        message(FATAL_ERROR "edc stat lint: ${_name} = ${_val} is outside both mpi sub-ranges (22001-22099 agreed, 22101-22199 post-agreement)")
      endif()
    elseif(_name MATCHES "^EDC_E")
      if(_val LESS 23001 OR _val GREATER 23999)
        message(FATAL_ERROR "edc stat lint: ${_name} = ${_val} outside the core block 23001-23999")
      endif()
    else()
      message(FATAL_ERROR "edc stat lint: ${_name} belongs to no known family (EDC_HALO_E*, EDC_PEN_E*, EDC_MPI_E*, EDC_E*)")
    endif()
    list(APPEND _edc_stat_names ${_name})
    list(APPEND _edc_stat_values ${_val})
  endforeach()
endforeach()
list(LENGTH _edc_stat_names _n)
message(STATUS "edc stat lint: ${_n} EDC_*E* constants checked (unique, in-block, mpi order)")
