from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():

    node_right = Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='right_camera_tf_publisher',
            arguments=[
                '--x', '-0.0600528',
                '--y', '-0.0298076',
                '--z', '0.00579509',
                '--qx', '-0.70710678',
                '--qy', '0.0',
                '--qz', '0.0',
                '--qw', '0.70710678',
                '--frame-id', 'r_gripper_base_link',
                '--child-frame-id', 'right_camera_link'
            ]
        )
    node_left = Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='left_camera_tf_publisher',
            arguments=[
                '--x', '-0.0530307',
                '--y', '0.0391529',
                '--z', '-0.0101192',
                '--qx', '0.292628',
                '--qy', '-0.580672',
                '--qz', '0.737427',
                '--qw', '-0.18273',
                '--frame-id', 'l_gripper_base_link',
                '--child-frame-id', 'left_camera_link'
            ]
        )
    node_chest = Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name='chest_camera_tf_publisher',
            arguments=[
                "--frame-id",
                "waist_tilt_link",
                "--child-frame-id",
                "chest_camera_link",
                "--x",
                "-0.27013734",
                "--y",
                "-0.11128262",
                "--z",
                "0.00108950",
                "--qx",
                "0.57180513",
                "--qy",
                "-0.44459719",
                "--qz",
                "-0.41073728",
                "--qw",
                "0.55377533",
            ]
        )
    return LaunchDescription([
            node_right,
            node_left,
            node_chest
    ])
