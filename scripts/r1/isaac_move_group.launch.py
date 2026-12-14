"""move_group for the Isaac Sim backend.

Same MoveIt config as ``r1_motion``'s ``move_group.launch.py`` (SRDF,
kinematics, joint limits, OMPL) but the robot description is the
kinematics-only URDF generated from the Isaac USD physics payload by
``scripts/r1/gen_isaac_urdf.py``. The baseline cuff URDF does not match the
asset's joint translations, which would put every ``/compute_ik`` solution
centimetres away from the simulated arm.

Run ``gen_isaac_urdf.py`` first (``r1_isaac_ros.sh`` does this)::

    ros2 launch scripts/r1/isaac_move_group.launch.py
"""

import os

from launch import LaunchDescription
from launch_ros.actions import SetRemap
from moveit_configs_utils import MoveItConfigsBuilder
from moveit_configs_utils.launches import generate_move_group_launch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ISAAC_URDF = os.path.join(REPO_ROOT, "logs", "r1_isaac_ros", "r1_isaac_kinematic.urdf")


def generate_launch_description():
    moveit_config = (
        MoveItConfigsBuilder("r1_robot_description", package_name="r1_motion")
        .robot_description(file_path=ISAAC_URDF)
        .robot_description_semantic(
            file_path="config/r1_robot_description.srdf",
            mappings={"model": "cuff"},
        )
        .planning_pipelines(default_planning_pipeline="ompl")
        .to_moveit_configs()
    )
    generated = generate_move_group_launch(moveit_config)
    return LaunchDescription(
        [
            SetRemap(src="/joint_states", dst="/joint_states_combined"),
            SetRemap(src="joint_states", dst="/joint_states_combined"),
            *generated.entities,
        ]
    )
