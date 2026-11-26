# Sourced by pixi on activation: overlay our colcon workspace if it has been built.
if [ -f "$PIXI_PROJECT_ROOT/ros2_ws/install/local_setup.bash" ] && [ -n "$BASH_VERSION" ]; then
  . "$PIXI_PROJECT_ROOT/ros2_ws/install/local_setup.bash"
elif [ -f "$PIXI_PROJECT_ROOT/ros2_ws/install/local_setup.sh" ]; then
  COLCON_CURRENT_PREFIX="$PIXI_PROJECT_ROOT/ros2_ws/install" . "$PIXI_PROJECT_ROOT/ros2_ws/install/local_setup.sh"
fi
# Keep DDS traffic on this machine (avoids picking up other groups' robots on the lab network).
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
