cmake_minimum_required(VERSION 3.20)
project(pbr_sdt_stub LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Static stub of the SDT C API, linked into the optional PBR bridge by the
# build gate so the bridge compiles without the external SDT sources.
add_library(sdt_stub STATIC
  sdt_stub_common.cpp
  sdt_stub_resonators.cpp
  sdt_stub_interactors.cpp
  sdt_stub_liquids.cpp
)
target_include_directories(sdt_stub PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
