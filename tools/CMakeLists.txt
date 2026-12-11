# edc_probe: the pre-init hazard probe the library runs as a child process
# (src/edc_host.cuf). Always built and installed next to the library.
set_source_files_properties(edc_probe.cuf PROPERTIES LANGUAGE Fortran)
add_executable(edc_probe edc_probe.cuf)
target_compile_options(edc_probe PRIVATE -Mpreprocess)
target_link_libraries(edc_probe PRIVATE edc)
# install(PROGRAMS ...) rather than install(TARGETS): a stage install through
# `cmake --install` must not need the relink step a TARGETS rule schedules.
install(PROGRAMS $<TARGET_FILE:edc_probe> DESTINATION ${CMAKE_INSTALL_BINDIR})

if(EDC_BUILD_TOOLS)
  set_source_files_properties(doctor.cuf PROPERTIES LANGUAGE Fortran)
  add_executable(doctor doctor.cuf)
  target_compile_options(doctor PRIVATE -Mpreprocess)
  target_link_libraries(doctor PRIVATE edc)
  # installed as edc_doctor (install(TARGETS) cannot rename).
  install(PROGRAMS $<TARGET_FILE:doctor> DESTINATION ${CMAKE_INSTALL_BINDIR} RENAME edc_doctor)
endif()
