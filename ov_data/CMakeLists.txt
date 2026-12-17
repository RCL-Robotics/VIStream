cmake_minimum_required(VERSION 3.3)
project(ov_data)

# Find ROS 1
find_package(catkin QUIET COMPONENTS roscpp)
if (catkin_FOUND)
    message(STATUS "ROS 1 found")
    catkin_package()
else ()
    message(STATUS "No ROS versions found, doing nothing...")
endif ()
