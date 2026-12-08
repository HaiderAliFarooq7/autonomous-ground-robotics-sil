CV track (Haider Ali): Gazebo Fortress + YOLOv8n + ByteTrack, ROS 2 Humble.
Run: T1 cd worlds && LIBGL_ALWAYS_SOFTWARE=1 ign gazebo camera_world.sdf (Play)
T2 ros2 run ros_gz_bridge parameter_bridge /camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image /camera_right/image_raw@sensor_msgs/msg/Image[gz.msgs.Image /camera_back/image_raw@sensor_msgs/msg/Image[gz.msgs.Image /camera_left/image_raw@sensor_msgs/msg/Image[gz.msgs.Image /camera_thermal/image_raw@sensor_msgs/msg/Image[gz.msgs.Image
T3 python3 scripts/panorama_360.py
Needs: torch+torchvision (CPU), ultralytics, numpy==1.26.4, cv_bridge.
