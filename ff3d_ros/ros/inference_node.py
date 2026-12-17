#!/usr/bin/env python3
"""Entry point of the streaming model node (HorizonStream adapter); run it with the model's own environment."""

import os
import sys

_ROS_NOETIC = "/opt/ros/noetic/lib/python3/dist-packages"
if _ROS_NOETIC not in sys.path:
    sys.path.append(_ROS_NOETIC)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import rospy

from inference.adapter_horizonstream import HorizonStreamAdapter
from inference.base_node import BaseInferenceNode


def main() -> None:
    rospy.init_node("inference_node")
    rospy.loginfo("Starting HorizonStream inference node")
    adapter = HorizonStreamAdapter()
    BaseInferenceNode(adapter=adapter, model_label="HS")
    rospy.loginfo("[HS] inference node ready")
    rospy.spin()


if __name__ == "__main__":
    main()
