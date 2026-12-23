cmake_minimum_required(VERSION 3.26)
project(formfactory_kernels LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE NB_DIR)
list(APPEND CMAKE_PREFIX_PATH "${NB_DIR}")
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_kernels NB_STATIC src/formfactory/_kernels_src/kernels.cpp)

find_package(OpenMP COMPONENTS CXX)
if(APPLE)
  # Apple Clang ships no OpenMP runtime, and a second libomp next to torch's aborts at run time,
  # so link the one torch ships (torch/include/omp.h, torch/lib/libomp.dylib) through @rpath.
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
      "import importlib.util as u; print(u.find_spec('torch').submodule_search_locations[0])"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE TORCH_DIR ERROR_QUIET)
  set(TORCH_OMP "${TORCH_DIR}/lib/libomp.dylib")
  if(TORCH_DIR AND EXISTS "${TORCH_OMP}" AND EXISTS "${TORCH_DIR}/include/omp.h")
    file(COPY "${TORCH_DIR}/include/omp.h" DESTINATION "${CMAKE_BINARY_DIR}/torch_omp")
    execute_process(COMMAND otool -D "${TORCH_OMP}" OUTPUT_VARIABLE OTOOL_D)
    # otool -D prints the file path, then its install name on the second line
    string(REGEX MATCH "\n([^\n]+)" OMP_ID "${OTOOL_D}")
    string(STRIP "${CMAKE_MATCH_1}" OMP_ID)
    target_compile_options(_kernels PRIVATE -Xpreprocessor -fopenmp)
    target_include_directories(_kernels SYSTEM PRIVATE "${CMAKE_BINARY_DIR}/torch_omp")
    target_link_libraries(_kernels PRIVATE "${TORCH_OMP}")
    set_target_properties(_kernels PROPERTIES INSTALL_RPATH "@loader_path/../torch/lib")
    add_custom_command(TARGET _kernels POST_BUILD
      COMMAND install_name_tool -change "${OMP_ID}" "@rpath/libomp.dylib" "$<TARGET_FILE:_kernels>")
    message(STATUS "OpenMP: torch's libomp (${TORCH_OMP})")
  else()
    message(STATUS "torch's libomp not found: _kernels will build single-threaded")
  endif()
elseif(OpenMP_CXX_FOUND)
  target_link_libraries(_kernels PRIVATE OpenMP::OpenMP_CXX)
  # torch ships libgomp.so.1 in torch/lib and the wheel leaves it out (pyproject.toml), so the
  # extension finds the runtime that torch loads
  set_target_properties(_kernels PROPERTIES INSTALL_RPATH "\$ORIGIN/../torch/lib")
else()
  message(STATUS "OpenMP not found: _kernels will build single-threaded")
endif()

install(TARGETS _kernels LIBRARY DESTINATION formfactory)
