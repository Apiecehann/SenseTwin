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

# Focused bridge target: only the production friction/runtime translation units
# and the deterministic stubs they call. No impact or fluid code is involved.
set(PBR_RELATIVE_NATIVE_DIR
  "../../../../sensetwin/sensors/audio/pbr_engine/native"
)
set(PBR_NATIVE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/${PBR_RELATIVE_NATIVE_DIR}"
    CACHE PATH "PBR native sources")
set(PBR_FRICTION_SOURCE "${PBR_NATIVE_DIR}/sdt_friction.cpp"
    CACHE FILEPATH "Friction source, overridable only for mutation tests")
add_library(pbr_friction_instrumented SHARED
  "${PBR_FRICTION_SOURCE}"
  "${PBR_NATIVE_DIR}/sdt_runtime.cpp"
  sdt_stub_common.cpp
  sdt_stub_resonators.cpp
  sdt_stub_interactors.cpp
)
target_include_directories(pbr_friction_instrumented PRIVATE
  "${PBR_NATIVE_DIR}"
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(pbr_friction_instrumented PRIVATE sdt_stub)
if(MSVC)
  target_compile_options(pbr_friction_instrumented PRIVATE /O2 /W3 /EHsc)
else()
  target_compile_options(pbr_friction_instrumented PRIVATE -O2 -Wall)
  target_link_libraries(pbr_friction_instrumented PRIVATE m)
endif()
