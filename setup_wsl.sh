#!/usr/bin/env bash
set -e
sudo apt update && sudo apt install -y software-properties-common curl unzip python3-pip
sudo add-apt-repository -y universe
if [ ! -f /usr/share/keyrings/ros-archive-keyring.gpg ]; then
  sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
fi
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
sudo apt update
sudo apt install -y ros-humble-desktop ros-humble-navigation2 ros-humble-nav2-bringup 'ros-humble-turtlebot3*' ros-humble-gazebo-ros-pkgs ros-humble-twist-mux ros-humble-teleop-twist-keyboard
grep -q "opt/ros/humble" ~/.bashrc || echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
grep -q TURTLEBOT3_MODEL ~/.bashrc || echo "export TURTLEBOT3_MODEL=burger" >> ~/.bashrc
pip3 install --user torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip3 install --user ultralytics matplotlib pyyaml
pip3 install --user "numpy==1.26.4" "scipy==1.10.1"
cd ~
unzip -oq /mnt/c/Users/OTS/Desktop/DEPT/FYP/IMP/sil_integration.zip -d ~
cd ~/sil_integration && python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
source /opt/ros/humble/setup.bash
python3 ~/sil_integration/make_sil_world.py
echo "--- CHECK ---"
nvidia-smi -L || echo "NO GPU in WSL: update NVIDIA Windows driver"
for c in "ros2 --version" "gazebo --version" "python3 -c 'import torch,ultralytics,numpy,scipy,cv2;print(numpy.__version__,scipy.__version__,torch.cuda.is_available())'" "ls /opt/ros/humble/share/nav2_bringup /opt/ros/humble/share/twist_mux >/dev/null && echo nav2+twist_mux ok" "ls ~/sil_integration/sil_world.world"; do echo ">> $c"; bash -c "source /opt/ros/humble/setup.bash; $c" || echo "FAILED: $c"; done
ls ~/tb3_loop >/dev/null 2>&1 && echo "tb3_loop present" || echo "MISSING: ~/tb3_loop (unpack Ahmad's control_handover.tar.gz into ~)"
