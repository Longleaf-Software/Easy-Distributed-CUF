# The README's "Using edc from your own CMake project" consumer, verbatim:
# find_package against an installed prefix (pass -DCMAKE_PREFIX_PATH=<prefix>
# or -Dedc_DIR=<prefix>/lib/cmake/edc) — also installed to
# <prefix>/share/edc/quickstart for smoke_installed.sh.
cmake_minimum_required(VERSION 3.20)
project(edc_quickstart LANGUAGES Fortran)
find_package(edc CONFIG REQUIRED)               # + COMPONENTS mpi pencil as needed
add_executable(quickstart_single quickstart_single.f90)
target_link_libraries(quickstart_single PRIVATE edc::edc)
if(edc_HAVE_MPI)
  add_executable(quickstart_mpi quickstart_mpi.f90)
  target_link_libraries(quickstart_mpi PRIVATE edc::mpi)
  add_executable(quickstart_halo quickstart_halo.f90)
  target_link_libraries(quickstart_halo PRIVATE edc::mpi)
endif()
