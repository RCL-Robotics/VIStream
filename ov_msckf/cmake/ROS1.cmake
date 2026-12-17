cmake_minimum_required(VERSION 3.3)

# Find ROS build system (ov_msckf is only built as a ROS 1 package)
find_package(catkin REQUIRED COMPONENTS roscpp rosbag tf std_msgs geometry_msgs sensor_msgs nav_msgs image_transport cv_bridge ov_core ov_init)

# Describe ROS project
add_definitions(-DROS_AVAILABLE=1)
catkin_package(
        CATKIN_DEPENDS roscpp rosbag tf std_msgs geometry_msgs sensor_msgs nav_msgs image_transport cv_bridge ov_core ov_init
        INCLUDE_DIRS src/
        LIBRARIES ov_msckf_lib
)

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
        ${LAPACK_LIBRARIES}
        ${CMAKE_DL_LIBS}
        ${catkin_LIBRARIES}
)

##################################################
# Make the shared library
##################################################

list(APPEND LIBRARY_SOURCES
        src/state/State.cpp
        src/state/Propagator.cpp
        src/core/VioManager.cpp
        src/core/VioManagerHelper.cpp
        src/update/Factor_MarginalPrior.cpp
        src/update/Factor_ImageReprojAnchoredInverseDepth.cpp
        src/update/Factor_ImageReprojAnchoredInverseDepthTd.cpp
        src/update/MarginInfo.cpp
        src/update/StreamModelChunkFrame.cpp
        src/update/StreamModelInferenceScheduler.cpp
        src/utils/SensorTimeCadenceGate.cpp
        src/update/StreamVinsKeyframeSelector.cpp
        src/update/UpdaterOptimize.cpp
        src/update/FF3DStreamClient.cpp
        src/ros/ROS1Visualizer.cpp
        src/ros/ROSVisualizerHelper.cpp
)
file(GLOB_RECURSE LIBRARY_HEADERS "src/*.h")
add_library(ov_msckf_lib SHARED ${LIBRARY_SOURCES} ${LIBRARY_HEADERS})
target_link_libraries(ov_msckf_lib ${thirdparty_libraries})
target_include_directories(ov_msckf_lib PUBLIC src/)
install(TARGETS ov_msckf_lib
        ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
        LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
        RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
install(DIRECTORY src/
        DESTINATION ${CATKIN_GLOBAL_INCLUDE_DESTINATION}
        FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
)

##################################################
# Make binary files!
##################################################

add_executable(vistream_estimator src/vistream_estimator.cpp)
target_link_libraries(vistream_estimator ov_msckf_lib ${thirdparty_libraries})
install(TARGETS vistream_estimator
        ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
        LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
        RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

if (CATKIN_ENABLE_TESTING)
    catkin_add_gtest(test_vio_manager_options src/core/test_vio_manager_options.cpp)
    if (TARGET test_vio_manager_options)
        target_link_libraries(test_vio_manager_options ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_camera_update_scheduler src/ros/test_camera_update_scheduler.cpp)

    catkin_add_gtest(test_serial_image_decoder src/ros/test_serial_image_decoder.cpp)
    if (TARGET test_serial_image_decoder)
        target_link_libraries(test_serial_image_decoder ${OpenCV_LIBRARIES} ${catkin_LIBRARIES})
    endif ()

    catkin_add_gtest(test_model_relative_translation src/update/test_model_relative_translation.cpp)
    if (TARGET test_model_relative_translation)
        target_link_libraries(test_model_relative_translation ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_stream_pose_depth_scale src/update/test_stream_pose_depth_scale.cpp)
    if (TARGET test_stream_pose_depth_scale)
        target_link_libraries(test_stream_pose_depth_scale ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_stream_depth_scale src/update/test_stream_depth_scale.cpp)
    if (TARGET test_stream_depth_scale)
        target_link_libraries(test_stream_depth_scale ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_stream_depth_sampler src/update/test_stream_depth_sampler.cpp)
    if (TARGET test_stream_depth_sampler)
        target_link_libraries(test_stream_depth_sampler ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_odom_inverse_depth_reprojection
            src/update/test_factor_image_reproj_anchored_inverse_depth.cpp)
    if (TARGET test_odom_inverse_depth_reprojection)
        target_link_libraries(test_odom_inverse_depth_reprojection ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_stream_vins_keyframe_selector src/update/test_stream_vins_keyframe_selector.cpp)
    if (TARGET test_stream_vins_keyframe_selector)
        target_link_libraries(test_stream_vins_keyframe_selector ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_stream_model_inference_scheduler src/update/test_stream_model_inference_scheduler.cpp)
    if (TARGET test_stream_model_inference_scheduler)
        target_link_libraries(test_stream_model_inference_scheduler ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_stream_async_inference_policy src/update/test_stream_async_inference_policy.cpp)

    catkin_add_gtest(test_stream_model_chunk_frame src/update/test_stream_model_chunk_frame.cpp)
    if (TARGET test_stream_model_chunk_frame)
        target_link_libraries(test_stream_model_chunk_frame ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_updater_optimize_klt_observations src/update/test_updater_optimize_klt_observations.cpp)
    if (TARGET test_updater_optimize_klt_observations)
        target_link_libraries(test_updater_optimize_klt_observations ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_optimizer_state_view src/update/test_optimizer_state_view.cpp)
    if (TARGET test_optimizer_state_view)
        target_link_libraries(test_optimizer_state_view ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_updater_optimize_initialization src/update/test_updater_optimize_initialization.cpp)
    if (TARGET test_updater_optimize_initialization)
        target_link_libraries(test_updater_optimize_initialization ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_margin_info src/update/test_margin_info.cpp)
    if (TARGET test_margin_info)
        target_link_libraries(test_margin_info ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_propagator_fast_mean src/state/test_propagator_fast_mean.cpp)
    if (TARGET test_propagator_fast_mean)
        target_link_libraries(test_propagator_fast_mean ov_msckf_lib ${thirdparty_libraries})
    endif ()

    catkin_add_gtest(test_ff3d_stream_pointcloud_shape src/update/test_ff3d_stream_pointcloud_shape.cpp)
    if (TARGET test_ff3d_stream_pointcloud_shape)
        target_link_libraries(test_ff3d_stream_pointcloud_shape ov_msckf_lib ${thirdparty_libraries})
    endif ()
endif ()
