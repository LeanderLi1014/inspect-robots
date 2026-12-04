""" Static transform publisher acquired via MoveIt 2 hand-eye calibration """
""" EYE-IN-HAND: left_tool_link -> left_d405_color_optical_frame """
from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            output="log",
            arguments=[
                "--frame-id", "left_tool_link",
                "--child-frame-id", "left_d405_color_optical_frame",
                "--x", "0.0510114",
                "--y", "-0.00948017",
                "--z", "-0.0543533",
                "--qx", "-0.240405",
                "--qy", "-0.245055",
                "--qz", "0.665474",
                "--qw", "0.662796",
            ],
        ),
    ])
