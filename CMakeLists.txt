cmake_minimum_required(VERSION 3.20.0)
project(inference-from-scratch VERSION 0.0.0)

set(CMAKE_CXX_STANDARD 17)

# Write build/compile_commands.json so editors (clangd) know the include paths and flags
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(FetchContent)
FetchContent_Declare(json
  URL https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(json)

add_library(engine src/tensor.cpp src/loader.cpp src/tokenizer.cpp src/ops.cpp)
target_include_directories(engine PUBLIC src)
target_link_libraries(engine PUBLIC nlohmann_json::nlohmann_json)

add_executable(${PROJECT_NAME} src/main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE engine)

enable_testing()
add_executable(test_tensor tests/test_tensor.cpp)
target_link_libraries(test_tensor PRIVATE engine)
add_test(NAME tensor COMMAND test_tensor)

install(TARGETS ${PROJECT_NAME})
