"""Start the full pipeline.

  ros2 launch greet_bot bringup.launch.py policy:=everyone
  ros2 launch greet_bot bringup.launch.py policy:=predictive sim:=true
  ros2 launch greet_bot bringup.launch.py source:=test.mp4 face:=false

Arguments:
  policy   baseline | everyone | predictive   (study phase)
  sim      true = synthetic people instead of camera + perception
  source   webcam index or video file
  face     show the face window and speak
  record   also write a rosbag (mcap) of /people /engagement /greeting
  note     free-text session note stored in meta.json
  show_window  OpenCV window with skeletons, IDs and distances (display only)
"""
import datetime as dt
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch_ros.actions import Node


def setup(context):
    a = {k: context.launch_configurations[k] for k in
         ("policy", "sim", "source", "face", "record", "note", "params", "model_path", "out_dir", "show_window")}
    params = a["params"]
    sim = a["sim"].lower() == "true"
    nodes = []
    if sim:
        nodes.append(Node(package="greet_bot", executable="sim_people", name="sim_people", parameters=[params]))
    else:
        nodes += [
            Node(package="greet_bot", executable="camera", name="camera",
                 parameters=[params, {"source": a["source"]}]),
            Node(package="greet_bot", executable="perception", name="perception",
                 parameters=[params, {"show_window": a["show_window"].lower() == "true"}]),
        ]
    nodes += [
        Node(package="greet_bot", executable="engagement", name="engagement",
             parameters=[params, {"model_path": a["model_path"]}]),
        Node(package="greet_bot", executable="policy", name="policy",
             parameters=[params, {"policy": a["policy"]}]),
        Node(package="greet_bot", executable="logger", name="logger",
             parameters=[params, {"policy": a["policy"], "note": a["note"], "out_dir": a["out_dir"]}]),
    ]
    if a["face"].lower() == "true":
        nodes.append(Node(package="greet_bot", executable="face", name="face", parameters=[params]))
    if a["record"].lower() == "true":
        bag = os.path.join("data", "bags", f"{dt.datetime.now():%Y%m%d_%H%M%S}_{a['policy']}")
        nodes.append(ExecuteProcess(
            cmd=["ros2", "bag", "record", "-s", "mcap", "-o", bag, "/people", "/engagement", "/greeting"],
            output="screen"))
    return nodes


def generate_launch_description():
    default_params = os.path.join(get_package_share_directory("greet_bot"), "config", "params.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("policy", default_value="everyone"),
        DeclareLaunchArgument("sim", default_value="false"),
        DeclareLaunchArgument("source", default_value="0"),
        DeclareLaunchArgument("face", default_value="true"),
        DeclareLaunchArgument("record", default_value="false"),
        DeclareLaunchArgument("note", default_value=""),
        DeclareLaunchArgument("model_path", default_value=""),
        DeclareLaunchArgument("out_dir", default_value="data/sessions"),
        DeclareLaunchArgument("show_window", default_value="false"),
        DeclareLaunchArgument("params", default_value=default_params),
        OpaqueFunction(function=setup),
    ])
