cmake_minimum_required(VERSION 3.3)

# Find ROS build system
find_package(catkin QUIET COMPONENTS roscpp)

# Describe ROS project
if (catkin_FOUND AND ENABLE_ROS)
    add_definitions(-DROS_AVAILABLE=1)
    catkin_package(
            CATKIN_DEPENDS roscpp
            INCLUDE_DIRS src/
            LIBRARIES ov_core_lib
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
        ${catkin_INCLUDE_DIRS}
)

# Set link libraries used by all binaries
list(APPEND thirdparty_libraries
        ${Boost_LIBRARIES}
        ${OpenCV_LIBRARIES}
        ${catkin_LIBRARIES}
)

##################################################
# Make the core library
##################################################

list(APPEND LIBRARY_SOURCES
        src/cpi/CpiV1.cpp
        src/track/TrackBase.cpp
        src/track/TrackKLT.cpp
        src/types/Landmark.cpp
        src/feat/Feature.cpp
        src/feat/FeatureDatabase.cpp
        src/utils/print.cpp
        src/utils/ff3d_preprocessing.cpp
)
file(GLOB_RECURSE LIBRARY_HEADERS "src/*.h")
add_library(ov_core_lib SHARED ${LIBRARY_SOURCES} ${LIBRARY_HEADERS})
target_link_libraries(ov_core_lib ${thirdparty_libraries})
target_include_directories(ov_core_lib PUBLIC src/)
install(TARGETS ov_core_lib
        ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
        LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
        RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
install(DIRECTORY src/
        DESTINATION ${CATKIN_GLOBAL_INCLUDE_DESTINATION}
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
)

if (CATKIN_ENABLE_TESTING)
    catkin_add_gtest(test_feature_database_slide src/feat/test_feature_database_slide.cpp)
    if (TARGET test_feature_database_slide)
        target_link_libraries(test_feature_database_slide ov_core_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_track_klt_runtime src/track/test_track_klt_runtime.cpp)
    if (TARGET test_track_klt_runtime)
        target_link_libraries(test_track_klt_runtime ov_core_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_ff3d_preprocessing src/test_ff3d_preprocessing.cpp)
    if (TARGET test_ff3d_preprocessing)
        target_link_libraries(test_ff3d_preprocessing ov_core_lib ${thirdparty_libraries})
    endif ()
endif ()
