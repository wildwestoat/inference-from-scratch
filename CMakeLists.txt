cmake_minimum_required(VERSION 3.20.0)
project(inference-from-scratch VERSION 0.0.0)

set(CMAKE_CXX_STANDARD 17)

file(GLOB_RECURSE SRC_FILES ./src/*.cpp)

add_executable(${PROJECT_NAME} ${SRC_FILES})

install(TARGETS ${PROJECT_NAME})
