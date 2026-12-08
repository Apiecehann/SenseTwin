cmake_minimum_required(VERSION 3.20)
project(pbr_acoustic_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# SDT-free kernel: the single principled impact solver used by the renderer.
add_library(pbr_principled SHARED
  principled_kernel.cpp
  principled_exports.cpp
)
target_include_directories(pbr_principled PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(pbr_principled PROPERTIES
  OUTPUT_NAME pbr_principled
  POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
if(MSVC)
  target_compile_options(pbr_principled PRIVATE /O2 /W3 /EHsc)
else()
  target_compile_options(pbr_principled PRIVATE -O3 -Wall)
  target_link_libraries(pbr_principled PRIVATE m)
endif()

# Optional SDT-backed voices. Off by default: the engine never needs them to
# render the principled mechanisms and the SDT sources live outside this repo.
option(PBR_BUILD_SDT_BRIDGE "Build the SDT-backed fluid and friction bridge" OFF)
set(PBR_SDT_INCLUDE_DIRS "" CACHE STRING "SDT source include directories")
set(PBR_SDT_LIBRARIES "" CACHE STRING "Prebuilt SDT objects or libraries")
if(PBR_BUILD_SDT_BRIDGE)
  add_library(pbr_sdt SHARED sdt_bridge.cpp)
  target_include_directories(pbr_sdt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  if(PBR_SDT_INCLUDE_DIRS)
    target_include_directories(pbr_sdt PRIVATE ${PBR_SDT_INCLUDE_DIRS})
  endif()
  if(PBR_SDT_LIBRARIES)
    target_link_libraries(pbr_sdt PRIVATE ${PBR_SDT_LIBRARIES})
  endif()
  if(MSVC)
    target_compile_options(pbr_sdt PRIVATE /O2 /W3 /EHsc)
  else()
    target_compile_options(pbr_sdt PRIVATE -O3 -Wall)
    target_link_libraries(pbr_sdt PRIVATE m)
  endif()
endif()
