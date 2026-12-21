cmake_minimum_required(VERSION 3.20)
project(pbr_acoustic_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(PBR_ENABLE_TBB "Require and link oneTBB" ON)
option(PBR_ENABLE_PARALLEL_INSTRUMENTATION "Expose test-only TBB counters" OFF)
set(PBR_FIXED_PARALLELISM 8 CACHE STRING "Compiled native scheduler width")
if(NOT PBR_FIXED_PARALLELISM EQUAL 8)
  message(FATAL_ERROR "PBR_FIXED_PARALLELISM is fixed at 8")
endif()

if(PBR_ENABLE_TBB)
  if(NOT TBB_DIR AND DEFINED ENV{TBBROOT})
    list(APPEND CMAKE_PREFIX_PATH "$ENV{TBBROOT}")
  endif()
  find_package(TBB CONFIG REQUIRED)
endif()

# One source list per responsibility. The SDT bridge also links the kernel
# sources so both production libraries expose only the generic PBR ABI.
set(PBR_KERNEL_SOURCES
  continuous_bank.cpp
  port_work.cpp
  reconstruction.cpp
  forced_bank.cpp
  forced_energy.cpp
  forced_summary.cpp
  modal_energy.cpp
  moving_distance.cpp
  moving_pose.cpp
  principled_kernel.cpp
  principled_pulse_internal.cpp
  contact_pulse.cpp
  modal_bank.cpp
  job_dispatch.cpp
  job_execute.cpp
  string_solver.cpp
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
  sdt_friction.cpp
  sdt_friction_jobs.cpp
)

function(pbr_optimize target)
  if(MSVC)
    target_compile_options(${target} PRIVATE
      $<$<NOT:$<CONFIG:Debug>>:/O2> /W3 /EHsc /fp:strict)
  else()
    target_compile_options(${target} PRIVATE
      $<$<CONFIG:Debug>:-O0;-g>
      $<$<NOT:$<CONFIG:Debug>>:-O3> -Wall -ffp-contract=off)
    target_link_libraries(${target} PRIVATE m)
  endif()
endfunction()

function(pbr_configure target)
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_compile_definitions(${target} PRIVATE
    PBR_FIXED_PARALLELISM=${PBR_FIXED_PARALLELISM})
  if(MSVC)
    target_compile_definitions(${target} PRIVATE _CRT_SECURE_NO_WARNINGS)
  endif()
  if(PBR_ENABLE_TBB)
    target_compile_definitions(${target} PRIVATE PBR_ENABLE_TBB)
    target_link_libraries(${target} PRIVATE TBB::tbb)
  endif()
  if(PBR_ENABLE_PARALLEL_INSTRUMENTATION)
    target_compile_definitions(${target} PRIVATE PBR_PARALLEL_INSTRUMENTATION)
  endif()
  pbr_optimize(${target})
endfunction()

function(pbr_restrict_exports target)
  if(MSVC)
    target_link_options(${target} PRIVATE /EXPORT:sdt_pbr_run_jobs)
    if(PBR_ENABLE_PARALLEL_INSTRUMENTATION)
      target_link_options(${target} PRIVATE
        /EXPORT:sdt_pbr_test_parallel_waves
        /EXPORT:sdt_pbr_test_parallel_fallbacks
        /EXPORT:sdt_pbr_test_parallel_max_active)
    endif()
  elseif(UNIX)
    set(export_names "sdt_pbr_run_jobs")
    if(PBR_ENABLE_PARALLEL_INSTRUMENTATION)
      string(APPEND export_names
        " sdt_pbr_test_parallel_waves; sdt_pbr_test_parallel_fallbacks;"
        " sdt_pbr_test_parallel_max_active")
    endif()
    set(export_map "${CMAKE_CURRENT_BINARY_DIR}/${target}.map")
    file(WRITE ${export_map} "{ global: ${export_names}; local: *; };")
    target_link_options(${target} PRIVATE
      "-Wl,--version-script=${export_map}")
  endif()
endfunction()

function(pbr_stage_tbb_runtime target)
  if(WIN32 AND PBR_ENABLE_TBB)
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:TBB::tbb> $<TARGET_FILE_DIR:${target}>
      VERBATIM)
  endif()
endfunction()

add_library(pbr_principled SHARED ${PBR_KERNEL_SOURCES})
set_target_properties(pbr_principled PROPERTIES
  OUTPUT_NAME pbr_principled
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
pbr_configure(pbr_principled)
pbr_stage_tbb_runtime(pbr_principled)

option(PBR_BUILD_NATIVE_TESTS "Build focused native diagnostics" OFF)
if(PBR_BUILD_NATIVE_TESTS)
  enable_testing()
  add_executable(pbr_native_d2_test
    ../../../../../tests/sensors/pbr_engine/native_d2_test.cpp
    ${PBR_KERNEL_SOURCES})
  pbr_configure(pbr_native_d2_test)
  target_compile_definitions(pbr_native_d2_test PRIVATE
    PBR_PARALLEL_INSTRUMENTATION)
  pbr_stage_tbb_runtime(pbr_native_d2_test)
  add_test(NAME pbr_native_d2 COMMAND pbr_native_d2_test)

  add_executable(pbr_native_d3_test
    ../../../../../tests/sensors/pbr_engine/native_d3_test.cpp
    ${PBR_KERNEL_SOURCES})
  pbr_configure(pbr_native_d3_test)
  target_compile_definitions(pbr_native_d3_test PRIVATE
    PBR_PARALLEL_INSTRUMENTATION)
  pbr_stage_tbb_runtime(pbr_native_d3_test)
  add_test(NAME pbr_native_d3 COMMAND pbr_native_d3_test)
endif()

option(PBR_BUILD_SDT_BRIDGE "Build the SDT liquid and friction voices" OFF)
set(PBR_SDT_INCLUDE_DIRS "" CACHE STRING "SDT source include directories")
set(PBR_SDT_LIBRARIES "" CACHE STRING "Prebuilt SDT objects or libraries")
if(PBR_BUILD_SDT_BRIDGE)
  add_library(pbr_sdt SHARED ${PBR_KERNEL_SOURCES} ${PBR_SDT_SOURCES})
  set_target_properties(pbr_sdt PROPERTIES
    OUTPUT_NAME pbr_sdt
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
  )
  target_compile_definitions(pbr_sdt PRIVATE PBR_WITH_SDT)
  if(PBR_SDT_INCLUDE_DIRS)
    target_include_directories(pbr_sdt PRIVATE ${PBR_SDT_INCLUDE_DIRS})
  endif()
  if(PBR_SDT_LIBRARIES)
    target_link_libraries(pbr_sdt PRIVATE ${PBR_SDT_LIBRARIES})
  endif()
  pbr_configure(pbr_sdt)
  pbr_restrict_exports(pbr_sdt)
  pbr_stage_tbb_runtime(pbr_sdt)
endif()

option(PBR_BUILD_GRAPH_BENCH "Build local rotation diagnostics" OFF)
if(PBR_BUILD_GRAPH_BENCH)
  add_library(graph_bench SHARED graph_bench.cpp graph_driven.cpp)
  pbr_optimize(graph_bench)
  if(MSVC)
    target_compile_options(graph_bench PRIVATE /Qvec-report:2)
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(graph_bench PRIVATE -fopt-info-vec)
  endif()
endif()
