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
