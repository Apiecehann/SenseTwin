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

find_package(Eigen3 3.4.0 EXACT QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
  include(FetchContent)
  if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
  endif()
  set(root "https://gitlab.com/libeigen/eigen/-/archive/3.4.0")
  set(sha "8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72")
  FetchContent_Declare(eigen
    URL "${root}/eigen-3.4.0.tar.gz"
    URL_HASH "SHA256=${sha}"
    SOURCE_SUBDIR headers_only)
  FetchContent_MakeAvailable(eigen)
  add_library(Eigen3::Eigen INTERFACE IMPORTED)
  target_include_directories(Eigen3::Eigen INTERFACE "${eigen_SOURCE_DIR}")
endif()

set(numeric_sources
  compiled_calibration.cpp
  compiled_model.cpp
  numeric_calibration.cpp
  numeric_device_geometry.cpp
  numeric_device_radiation.cpp
  numeric_device.cpp
  numeric_drive.cpp
  numeric_element_boundary.cpp
  numeric_element_drive.cpp
  numeric_element_frame.cpp
  numeric_element_lumped.cpp
  numeric_element_modes.cpp
  numeric_element_plate.cpp
  numeric_element_rod.cpp
  numeric_filter_contact.cpp
  numeric_filter_design.cpp
  numeric_filter_pose.cpp
  numeric_filter_spectrum.cpp
  numeric_filter_wet.cpp
  numeric_filter.cpp
  numeric_graph_assembly.cpp
  numeric_graph_junction.cpp
  numeric_graph_modes.cpp
  numeric_graph_radiation.cpp
  numeric_graph_svd.cpp
  numeric_material_evidence.cpp
  numeric_material_geometry.cpp
  numeric_material_inference.cpp
  numeric_material_si.cpp
  numeric_material_strip.cpp
  numeric_material_transform.cpp
  numeric_physical_bem.cpp
  numeric_physical_disk.cpp
  numeric_physical_impact.cpp
  numeric_physical_mesh.cpp
  numeric_physical_modes.cpp
  numeric_physical_patch.cpp
  numeric_physical_piston.cpp
  numeric_box.cpp
  numeric_instrument.cpp
  numeric_physical_rotation.cpp
  numeric_physical_step.cpp
  response_drive.cpp
  session_render.cpp
)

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
  job_numeric.cpp
  ${numeric_sources}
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
      $<$<NOT:$<CONFIG:Debug>>:-O3> -Wall -fno-fast-math
      -ffp-contract=off)
    target_link_libraries(${target} PRIVATE m)
  endif()
endfunction()

if(WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND
   NOT CMAKE_SYSTEM_PROCESSOR MATCHES "[Aa][Rr][Mm]")
  include(FetchContent)
  set(ver "0.3.34.237.2")
  set(host "https://files.pythonhosted.org/packages/71/1e")
  set(key "90cff9dea1abe310a2e1c783d2a2b681379a93a11aa7783862393bbc3e85")
  set(pkg "scipy_openblas32-${ver}")
  set(sum "a36f1f23fcd9c27cdfd5b4b1c02fe663d3008ef9e88c26edb65d276115c6541c")
  FetchContent_Declare(pbr_blas
    URL "${host}/${key}/${pkg}-py3-none-win_amd64.whl"
    URL_HASH "SHA256=${sum}")
  FetchContent_MakeAvailable(pbr_blas)
  set(blas "${pbr_blas_SOURCE_DIR}/scipy_openblas32/lib/libscipy_openblas")
  set(notice "${pbr_blas_SOURCE_DIR}/${pkg}.dist-info/licenses/LICENSE.txt")
  set_source_files_properties(numeric_graph_modes.cpp numeric_graph_svd.cpp
    PROPERTIES COMPILE_DEFINITIONS PBR_OPENBLAS)
endif()

function(pbr_configure target)
  if(blas)
    target_link_libraries(${target} PRIVATE "${blas}.lib")
    set(dest "$<TARGET_FILE_DIR:${target}>")
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${blas}.dll" "${dest}"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${notice}" "${dest}/OpenBLAS-LICENSE.txt" VERBATIM)
  endif()
  target_link_libraries(${target} PRIVATE Eigen3::Eigen)
  target_compile_definitions(${target} PRIVATE EIGEN_DONT_PARALLELIZE)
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
  add_executable(pbr_response_test
    ../../../../../tests/sensors/pbr_engine/native_response_test.cpp
    response_drive.cpp)
  target_include_directories(pbr_response_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR})
  pbr_optimize(pbr_response_test)
  add_test(NAME pbr_response COMMAND pbr_response_test)

  add_executable(pbr_numeric_test
    ../../../../../tests/sensors/pbr_engine/native_numeric_test.cpp
    ${PBR_KERNEL_SOURCES})
  pbr_configure(pbr_numeric_test)
  pbr_stage_tbb_runtime(pbr_numeric_test)
  add_test(NAME pbr_numeric COMMAND pbr_numeric_test)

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
