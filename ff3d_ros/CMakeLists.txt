cmake_minimum_required(VERSION 3.0.2)
project(ff3d_ros)

find_package(catkin REQUIRED COMPONENTS
  rospy
  sensor_msgs
  std_msgs
)

catkin_package(
  CATKIN_DEPENDS rospy sensor_msgs std_msgs
)

if(CATKIN_ENABLE_TESTING)
  set(FF3D_ROS_TEST_PYTHON_EXECUTABLE "${PYTHON_EXECUTABLE}" CACHE FILEPATH
      "Python interpreter containing the model runtime and pytest dependencies")
  if(NOT EXISTS "${FF3D_ROS_TEST_PYTHON_EXECUTABLE}")
    message(FATAL_ERROR
      "FF3D_ROS_TEST_PYTHON_EXECUTABLE does not exist: ${FF3D_ROS_TEST_PYTHON_EXECUTABLE}")
  endif()

  set(_ff3d_ros_test_results_dir "${CATKIN_TEST_RESULTS_DIR}/${PROJECT_NAME}")
  set(_ff3d_ros_pytest_result "${_ff3d_ros_test_results_dir}/pytest-inference.xml")
  file(MAKE_DIRECTORY "${_ff3d_ros_test_results_dir}")
  set(_ff3d_ros_test_pythonpath
      "${CMAKE_CURRENT_SOURCE_DIR}/ros:${CATKIN_DEVEL_PREFIX}/${CATKIN_GLOBAL_PYTHON_DESTINATION}:$ENV{PYTHONPATH}")
  set(_ff3d_ros_pytest_command
      "\"${CMAKE_COMMAND}\" -E env \"PYTHONPATH=${_ff3d_ros_test_pythonpath}\" \"${FF3D_ROS_TEST_PYTHON_EXECUTABLE}\" -m pytest -q --junitxml=\"${_ff3d_ros_pytest_result}\" \"${CMAKE_CURRENT_SOURCE_DIR}/test\"")
  catkin_run_tests_target(pytest inference pytest-inference.xml
    COMMAND "${_ff3d_ros_pytest_command}"
    DEPENDENCIES ${catkin_EXPORTED_TARGETS}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  )
endif()

catkin_install_python(PROGRAMS
  ros/inference_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY ros/inference/
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}/inference
  FILES_MATCHING PATTERN "*.py"
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
