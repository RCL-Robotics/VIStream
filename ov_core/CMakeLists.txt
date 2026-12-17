cmake_minimum_required(VERSION 3.3)
project(ov_core)

# Avoid Conda's Boost/other libraries shadowing ROS system libraries
if(EXISTS "$ENV{HOME}/anaconda3")
    list(APPEND CMAKE_IGNORE_PATH "$ENV{HOME}/anaconda3")
endif()

# Include libraries (if we don't have opencv 4, then fallback to opencv 3)
# The OpenCV version needs to match the one used by cv_bridge otherwise you will get a segmentation fault!
find_package(Eigen3 REQUIRED)
find_package(OpenCV 3 QUIET)
if (NOT OpenCV_FOUND)
    # set(OpenCV_DIR "/usr/lib/x86_64-linux-gnu/cmake/opencv4")
    find_package(OpenCV 4 REQUIRED)
endif ()
find_package(Boost REQUIRED COMPONENTS system filesystem thread date_time)
message(STATUS "OPENCV: " ${OpenCV_VERSION} " | BOOST: " ${Boost_VERSION})

# By default we build with ROS, but you can disable this and just build as a library
option(ENABLE_ROS "Enable or disable building with ROS (if it is found)" ON)


# C++14
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(OV_ENABLE_NATIVE_CPU "Optimize runtime binaries for the build CPU" OFF)
if(OV_ENABLE_NATIVE_CPU)
    add_compile_options(-march=native -mtune=native -faligned-new)
endif()


# Enable compile optimizations
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -fsee -fomit-frame-pointer -fno-signed-zeros -fno-math-errno -funroll-loops")

# Enable debug flags (use if you want to debug in gdb)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g3 -Wall -Wuninitialized -Wmaybe-uninitialized -fno-omit-frame-pointer")

# Find ROS 1 (the packages also build as plain libraries without it)
find_package(catkin QUIET COMPONENTS roscpp)
if (catkin_FOUND AND ENABLE_ROS)
    message(STATUS "ROS 1 found, building ROS1.cmake")
else ()
    message(STATUS "ROS 1 not found or building with ROS disabled, building ROS1.cmake without ROS")
endif ()
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ROS1.cmake)
