cmake_minimum_required(VERSION 3.20)
project(pbr_acoustic_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# One source list per responsibility. The SDT bridge also links the kernel
# sources, because Python opens a single library and binds the impact export
# and the two SDT exports from that one handle.
set(PBR_KERNEL_SOURCES
  continuous_bank.cpp
  forced_bank.cpp
  forced_energy.cpp
  forced_summary.cpp
  modal_energy.cpp
  principled_kernel.cpp
  contact_pulse.cpp
  modal_bank.cpp
  principled_exports.cpp
)
set(PBR_SDT_SOURCES
  sdt_runtime.cpp
  sdt_fluid.cpp
  fluid_voice.cpp
  fluid_bands.cpp
  sdt_friction.cpp
)

# Keep MSVC Debug runtime checks compatible with the optimization level.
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

# SDT-free kernel: the single principled impact solver used by the renderer.
add_library(pbr_principled SHARED ${PBR_KERNEL_SOURCES})
target_include_directories(pbr_principled PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(pbr_principled PROPERTIES
  OUTPUT_NAME pbr_principled
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
pbr_optimize(pbr_principled)

# Optional SDT-backed voices: the liquid stream and the LuGre friction contact.
# Off by default, because the engine renders the principled mechanisms without
# them and the SDT sources live outside this repository.
option(PBR_BUILD_SDT_BRIDGE "Build the SDT liquid and friction voices" OFF)
set(PBR_SDT_INCLUDE_DIRS "" CACHE STRING "SDT source include directories")
set(PBR_SDT_LIBRARIES "" CACHE STRING "Prebuilt SDT objects or libraries")
if(PBR_BUILD_SDT_BRIDGE)
  add_library(pbr_sdt SHARED ${PBR_KERNEL_SOURCES} ${PBR_SDT_SOURCES})
  target_include_directories(pbr_sdt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  if(PBR_SDT_INCLUDE_DIRS)
    target_include_directories(pbr_sdt PRIVATE ${PBR_SDT_INCLUDE_DIRS})
  endif()
  if(PBR_SDT_LIBRARIES)
    target_link_libraries(pbr_sdt PRIVATE ${PBR_SDT_LIBRARIES})
  endif()
  pbr_optimize(pbr_sdt)
endif()
