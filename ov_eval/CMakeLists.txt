cmake_minimum_required(VERSION 3.3)
project(ov_eval)

# Avoid Conda's Boost/other libraries shadowing ROS system libraries
if(EXISTS "$ENV{HOME}/anaconda3")
    list(APPEND CMAKE_IGNORE_PATH "$ENV{HOME}/anaconda3")
endif()

# Include libraries
find_package(Eigen3 REQUIRED)
find_package(Boost REQUIRED COMPONENTS system filesystem thread date_time)

# By default we build with ROS, but you can disable this and just build as a library
option(ENABLE_ROS "Enable or disable building with ROS (if it is found)" ON)

# C++14
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable compile optimizations
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -fsee -fomit-frame-pointer -fno-signed-zeros -fno-math-errno -funroll-loops")

# Enable debug flags (use if you want to debug in gdb)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g3 -Wall -Wuninitialized -Wmaybe-uninitialized")

# Find ROS 1 (the package also builds as a plain library without it)
find_package(catkin QUIET COMPONENTS roscpp)
if (catkin_FOUND AND ENABLE_ROS)
    message(STATUS "ROS 1 found, building ROS1.cmake")
else ()
    message(STATUS "ROS 1 not found or building with ROS disabled, building ROS1.cmake without ROS")
endif ()
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ROS1.cmake)

