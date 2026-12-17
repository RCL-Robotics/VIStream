cmake_minimum_required(VERSION 3.3)

# Find ROS build system
find_package(catkin QUIET COMPONENTS roscpp std_msgs sensor_msgs ov_core)

# Describe ROS project
if (catkin_FOUND AND ENABLE_ROS)
    add_definitions(-DROS_AVAILABLE=1)
    catkin_package(
            CATKIN_DEPENDS roscpp std_msgs sensor_msgs ov_core
            INCLUDE_DIRS src/
            LIBRARIES ov_init_lib
    )
else ()
    add_definitions(-DROS_AVAILABLE=0)
    message(WARNING "BUILDING WITHOUT ROS!")
    include(GNUInstallDirs)
    set(CATKIN_PACKAGE_LIB_DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    set(CATKIN_PACKAGE_BIN_DESTINATION "${CMAKE_INSTALL_BINDIR}")
    set(CATKIN_GLOBAL_INCLUDE_DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/open_vins/")
endif ()

# Include our header files
include_directories(
        src
        ${EIGEN3_INCLUDE_DIR}
        ${Boost_INCLUDE_DIRS}
        ${CERES_INCLUDE_DIRS}
        ${catkin_INCLUDE_DIRS}
)

# Set link libraries used by all binaries
list(APPEND thirdparty_libraries
        ${Boost_LIBRARIES}
        ${OpenCV_LIBRARIES}
        ${CERES_LIBRARIES}
        ${catkin_LIBRARIES}
)

# If we are not building with ROS then we need to manually link to its headers
# This isn't that elegant of a way, but this at least allows for building without ROS
# See this stackoverflow answer: https://stackoverflow.com/a/11217008/7718197
if (NOT catkin_FOUND OR NOT ENABLE_ROS)

    message(STATUS "MANUALLY LINKING TO OV_CORE LIBRARY....")
    file(GLOB_RECURSE OVCORE_LIBRARY_SOURCES "${CMAKE_SOURCE_DIR}/../ov_core/src/*.cpp")
    list(FILTER OVCORE_LIBRARY_SOURCES EXCLUDE REGEX ".*/test_[^/]*\\.cpp$")
    list(APPEND LIBRARY_SOURCES ${OVCORE_LIBRARY_SOURCES})
    include_directories(${CMAKE_SOURCE_DIR}/../ov_core/src/)
    install(DIRECTORY ${CMAKE_SOURCE_DIR}/../ov_core/src/
            DESTINATION ${CATKIN_GLOBAL_INCLUDE_DESTINATION}
            FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
    )

endif ()

##################################################
# Make the shared library
##################################################

list(APPEND LIBRARY_SOURCES
        src/ceres/Factor_GenericPrior.cpp
        src/ceres/Factor_ImageReprojCalib.cpp
        src/ceres/Factor_ImageReprojSim3.cpp
        src/ceres/Factor_ImuCPIv1.cpp
        src/ceres/State_JPLQuatLocal.cpp
        src/init/InitializationResult.cpp
        src/init/InertialInitializer.cpp
        src/ff3d/FF3DInitializer.cpp
)
file(GLOB_RECURSE LIBRARY_HEADERS "src/*.h")
add_library(ov_init_lib SHARED ${LIBRARY_SOURCES} ${LIBRARY_HEADERS})
target_link_libraries(ov_init_lib ${thirdparty_libraries})
target_include_directories(ov_init_lib PUBLIC src/)
install(TARGETS ov_init_lib
        ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
        LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
        RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
install(DIRECTORY src/
        DESTINATION ${CATKIN_GLOBAL_INCLUDE_DESTINATION}
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
)

if (CATKIN_ENABLE_TESTING)
    catkin_add_gtest(test_initialization_result src/test_initialization_result.cpp)
    if (TARGET test_initialization_result)
        target_link_libraries(test_initialization_result ov_init_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_factor_image_reproj_sim3 src/test_factor_image_reproj_sim3.cpp)
    if (TARGET test_factor_image_reproj_sim3)
        target_link_libraries(test_factor_image_reproj_sim3 ov_init_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_initializer_options src/test_initializer_options.cpp)
    if (TARGET test_initializer_options)
        target_link_libraries(test_initializer_options ov_init_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_ff3d_pointcloud_shape src/test_ff3d_pointcloud_shape.cpp)
    if (TARGET test_ff3d_pointcloud_shape)
        target_link_libraries(test_ff3d_pointcloud_shape ov_init_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_ff3d_ransac_candidate src/test_ff3d_ransac_candidate.cpp)
    if (TARGET test_ff3d_ransac_candidate)
        target_link_libraries(test_ff3d_ransac_candidate ov_init_lib ${thirdparty_libraries})
    endif ()
endif ()
