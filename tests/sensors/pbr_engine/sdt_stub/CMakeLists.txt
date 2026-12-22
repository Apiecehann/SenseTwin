cmake_minimum_required(VERSION 3.20)
project(pbr_sdt_stub LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(PBR_FIXED_PARALLELISM 8 CACHE STRING "Compiled native scheduler width")
if(NOT PBR_FIXED_PARALLELISM EQUAL 8)
  message(FATAL_ERROR "PBR_FIXED_PARALLELISM is fixed at 8")
endif()

# Static stub of the SDT C API, linked into the optional PBR bridge by the
# build gate so the bridge compiles without the external SDT sources.
add_library(sdt_stub STATIC
  sdt_stub_common.cpp
  sdt_stub_resonators.cpp
  sdt_stub_interactors.cpp
  sdt_stub_liquids.cpp
)
set_target_properties(sdt_stub PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(sdt_stub PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# The generic dispatcher references every executor at link time, even when a
# focused test submits only SDT jobs. Mirror the production source partition;
# only the friction translation unit is replaceable by DSP mutation tests.
set(PBR_RELATIVE_NATIVE_DIR
  "../../../../sensetwin/sensors/audio/pbr_engine/native"
)
set(PBR_NATIVE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${PBR_RELATIVE_NATIVE_DIR}"
    CACHE PATH "PBR native sources")
set(PBR_FRICTION_SOURCE "${PBR_NATIVE_DIR}/sdt_friction.cpp"
    CACHE FILEPATH "Friction source, overridable only for mutation tests")
set(PBR_KERNEL_SOURCES
  continuous_bank.cpp
  forced_bank.cpp
  forced_energy.cpp
  forced_summary.cpp
  modal_energy.cpp
  moving_distance.cpp
  moving_pose.cpp
  port_work.cpp
  reconstruction.cpp
  principled_kernel.cpp
  principled_pulse_internal.cpp
  contact_pulse.cpp
  modal_bank.cpp
  string_solver.cpp
  job_dispatch.cpp
  job_execute.cpp
  job_numeric.cpp
  job_alias.cpp
  job_layout.cpp
  job_layout_descriptors.cpp
  job_scratch.cpp
  job_status.cpp
  job_transaction.cpp
  pbr_parallel.cpp
)
set(PBR_SDT_SOURCES
  sdt_runtime.cpp
  sdt_fluid.cpp
  fluid_voice.cpp
  fluid_bands.cpp
  sdt_friction_jobs.cpp
)
list(TRANSFORM PBR_KERNEL_SOURCES PREPEND "${PBR_NATIVE_DIR}/")
list(TRANSFORM PBR_SDT_SOURCES PREPEND "${PBR_NATIVE_DIR}/")
add_library(pbr_friction_instrumented SHARED
  "${PBR_FRICTION_SOURCE}"
  ${PBR_KERNEL_SOURCES}
  ${PBR_SDT_SOURCES}
)
target_include_directories(pbr_friction_instrumented PRIVATE
  "${PBR_NATIVE_DIR}"
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_definitions(pbr_friction_instrumented PRIVATE
  PBR_WITH_SDT
  PBR_FIXED_PARALLELISM=${PBR_FIXED_PARALLELISM}
)
target_link_libraries(pbr_friction_instrumented PRIVATE sdt_stub)
if(MSVC)
  target_link_options(pbr_friction_instrumented PRIVATE
    /EXPORT:sdt_pbr_run_jobs
    /EXPORT:SDTStub_ResetTrace
    /EXPORT:SDTStub_TraceCount
    /EXPORT:SDTStub_TraceAt
    /EXPORT:SDTStub_LastDspCount
    /EXPORT:SDTStub_LastVelocity
    /EXPORT:SDTStub_LastForce)
elseif(UNIX)
  set(export_map "${CMAKE_CURRENT_BINARY_DIR}/instrumented.map")
  file(WRITE ${export_map}
    "{ global: sdt_pbr_run_jobs; SDTStub_*; local: *; };")
  target_link_options(pbr_friction_instrumented PRIVATE
    "-Wl,--version-script=${export_map}")
endif()
if(MSVC)
  target_compile_definitions(pbr_friction_instrumented PRIVATE
    _CRT_SECURE_NO_WARNINGS)
  target_compile_options(pbr_friction_instrumented PRIVATE
    /O2 /W3 /EHsc /fp:strict)
else()
  target_compile_options(pbr_friction_instrumented PRIVATE
    -O2 -Wall -ffp-contract=off)
  target_link_libraries(pbr_friction_instrumented PRIVATE m)
endif()
