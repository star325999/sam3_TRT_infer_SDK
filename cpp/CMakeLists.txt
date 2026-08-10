cmake_minimum_required(VERSION 3.24)
project(sam3_native_sdk VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8 /EHsc)
endif()

set(SAM3_TRT_ROOT "$ENV{SAM3_TRT_ROOT}" CACHE PATH "TensorRT 10.16.1.11 root")
set(SAM3_CUDA_ROOT "$ENV{SAM3_CUDA_ROOT}" CACHE PATH "CUDA 12.8 development root")
set(SAM3_OPENCV_ROOT "${CMAKE_SOURCE_DIR}/.artifacts/deps/opencv-install" CACHE PATH "OpenCV static install root")
set(SAM3_TOKENIZERS_ROOT "${CMAKE_SOURCE_DIR}/third_party/tokenizers-cpp" CACHE PATH "tokenizers-cpp root")
set(CMAKE_POLICY_VERSION_MINIMUM 3.5 CACHE STRING "Compatibility floor for bundled dependencies" FORCE)

if(NOT SAM3_TRT_ROOT OR NOT EXISTS "${SAM3_TRT_ROOT}/include/NvInfer.h")
  message(FATAL_ERROR "Set SAM3_TRT_ROOT to TensorRT-10.16.1.11 (Full Runtime/Builder package)")
endif()
if(NOT SAM3_CUDA_ROOT)
  set(SAM3_CUDA_ROOT "$ENV{CUDA_PATH}" CACHE PATH "CUDA 12.8 development root" FORCE)
endif()
if(NOT EXISTS "${SAM3_CUDA_ROOT}/include/cuda_runtime_api.h")
  message(FATAL_ERROR "Set SAM3_CUDA_ROOT or CUDA_PATH to a CUDA 12.8 development root")
endif()
find_program(CARGO_EXECUTABLE cargo REQUIRED)

if(EXISTS "${SAM3_CUDA_ROOT}/lib/cudart_static.lib")
  set(_cuda_lib_dir "${SAM3_CUDA_ROOT}/lib")
else()
  set(_cuda_lib_dir "${SAM3_CUDA_ROOT}/lib/x64")
endif()

set(MLC_ENABLE_SENTENCEPIECE_TOKENIZER OFF CACHE BOOL "" FORCE)
set(SPM_ENABLE_SHARED OFF CACHE BOOL "" FORCE)
set(SPM_ENABLE_TCMALLOC OFF CACHE BOOL "" FORCE)
set(SPM_BUILD_TEST OFF CACHE BOOL "" FORCE)
set(TOKENIZERS_CPP_RUST_FLAGS "-C target-feature=+crt-static" CACHE STRING "" FORCE)
add_subdirectory("${SAM3_TOKENIZERS_ROOT}" "${CMAKE_BINARY_DIR}/tokenizers-cpp" EXCLUDE_FROM_ALL)

add_library(sam3_protocol STATIC src/common.cpp)
target_include_directories(sam3_protocol PUBLIC include src)
target_link_libraries(sam3_protocol PUBLIC bcrypt ole32)

add_library(sam3_client SHARED src/client.cpp)
target_compile_definitions(sam3_client PRIVATE SAM3_CLIENT_EXPORTS)
target_include_directories(sam3_client PUBLIC include PRIVATE src)
target_link_libraries(sam3_client PRIVATE sam3_protocol)
set_target_properties(sam3_client PROPERTIES OUTPUT_NAME sam3_client)

add_executable(sam3_engine_builder src/engine_builder.cpp)
target_include_directories(sam3_engine_builder PRIVATE include src "${SAM3_TRT_ROOT}/include" "${SAM3_CUDA_ROOT}/include")
target_link_directories(sam3_engine_builder PRIVATE "${SAM3_TRT_ROOT}/lib" "${_cuda_lib_dir}")
target_link_libraries(sam3_engine_builder PRIVATE sam3_protocol nvinfer_10 cuda.lib cudart_static.lib)
if(MSVC)
  target_link_libraries(sam3_engine_builder PRIVATE delayimp)
  target_link_options(sam3_engine_builder PRIVATE /DELAYLOAD:nvinfer_10.dll)
endif()

add_executable(sam3_tokenizer_cli src/tokenizer_cli.cpp src/tokenizer.cpp)
target_include_directories(sam3_tokenizer_cli PRIVATE include src)
target_link_libraries(sam3_tokenizer_cli PRIVATE sam3_protocol tokenizers_cpp)

add_executable(sam3_preprocess_cli src/preprocess_cli.cpp src/preprocess.cpp)
target_include_directories(sam3_preprocess_cli PRIVATE include src)

if(EXISTS "${SAM3_OPENCV_ROOT}/x64/vc17/staticlib/opencv_core4110.lib")
  # The SDK ships no OpenCV runtime DLL.  Only core/imgproc and zlib are linked
  # from our minimal /MT OpenCV build.
  set(_opencv_lib
    "${SAM3_OPENCV_ROOT}/x64/vc17/staticlib/opencv_imgproc4110.lib"
    "${SAM3_OPENCV_ROOT}/x64/vc17/staticlib/opencv_core4110.lib"
    "${SAM3_OPENCV_ROOT}/x64/vc17/staticlib/zlib.lib")
  set(_opencv_include "${SAM3_OPENCV_ROOT}/include")
elseif(EXISTS "${SAM3_OPENCV_ROOT}/cmake/OpenCVConfig.cmake")
  find_package(OpenCV 4.11 REQUIRED COMPONENTS core imgproc PATHS "${SAM3_OPENCV_ROOT}/cmake" NO_DEFAULT_PATH)
  set(_opencv_lib ${OpenCV_LIBS})
  set(_opencv_include ${OpenCV_INCLUDE_DIRS})
elseif(EXISTS "${SAM3_OPENCV_ROOT}/x64/vc16/lib/opencv_world4110.lib")
  set(_opencv_lib "${SAM3_OPENCV_ROOT}/x64/vc16/lib/opencv_world4110.lib")
  set(_opencv_include "${SAM3_OPENCV_ROOT}/include")
elseif(EXISTS "${SAM3_OPENCV_ROOT}/x64/vc17/lib/opencv_world4110.lib")
  set(_opencv_lib "${SAM3_OPENCV_ROOT}/x64/vc17/lib/opencv_world4110.lib")
  set(_opencv_include "${SAM3_OPENCV_ROOT}/include")
else()
  set(_opencv_lib "")
endif()

if(_opencv_lib)
  add_library(sam3_tiling STATIC src/tiled_inference.cpp)
  target_include_directories(sam3_tiling PUBLIC include src "${_opencv_include}")
  target_link_libraries(sam3_tiling PUBLIC "${_opencv_lib}")

  add_executable(sam3_worker
    src/worker.cpp src/runtime.cpp src/tokenizer.cpp src/preprocess.cpp src/postprocess.cpp)
  target_include_directories(sam3_worker PRIVATE include src "${SAM3_TRT_ROOT}/include"
    "${SAM3_CUDA_ROOT}/include" "${_opencv_include}")
  target_link_directories(sam3_worker PRIVATE "${SAM3_TRT_ROOT}/lib" "${_cuda_lib_dir}")
  target_link_libraries(sam3_worker PRIVATE sam3_protocol sam3_tiling nvinfer_10 nvinfer_plugin_10 cuda.lib cudart_static.lib
    windowscodecs tokenizers_cpp "${_opencv_lib}")

  add_executable(sam3_tiled_inference_test tests/tiled_inference_test.cpp)
  target_include_directories(sam3_tiled_inference_test PRIVATE include src "${_opencv_include}")
  target_link_libraries(sam3_tiled_inference_test PRIVATE sam3_tiling "${_opencv_lib}")
else()
  message(WARNING "OpenCV 4.11 C++ package not found; sam3_worker target is disabled")
endif()

install(TARGETS sam3_client sam3_engine_builder
  RUNTIME DESTINATION . LIBRARY DESTINATION . ARCHIVE DESTINATION lib)
if(TARGET sam3_worker)
  install(TARGETS sam3_worker RUNTIME DESTINATION worker)
endif()
install(FILES include/sam3_c_api.h DESTINATION include)
