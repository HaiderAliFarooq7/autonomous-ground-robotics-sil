# Autonomous Ground Robotics for Tactical Operations Using Software-in-the-Loop

Final Year Project, Department of Computer Engineering, College of E&ME, NUST.

**Team:** Haider Ali (Group Leader), Abdul Ahad, Muhammad Ahmad
**Supervisor:** Dr. Aatif · **Co-Supervisor:** Dr. Asim

An unarmed reconnaissance quadruped (DEEP Robotics Lite3) that maps an unknown building, navigates autonomously, finds people with a 360° and thermal camera, and can be taken over by an operator wearing a Meta Quest VR headset. The full software stack is validated in simulation (Gazebo Harmonic + ROS 2 Humble) and uses the same ROS 2 topics as the real robot, so moving to hardware only replaces the simulated robot and sensors.

![Lite3 walking in Gazebo](docs/media/lite3_walking.gif)

## Features

- **Lite3 in Gazebo**, built from the manufacturer's MuJoCo model and walking with the manufacturer's own policy (`policy.onnx`, 50 Hz).
- **Speed layer**: the walking policy's dead zone is modelled and inverted, so Nav2's speed commands are followed (0.40 m/s asked → 0.39–0.41 m/s).
- **Mapping and navigation**: LiDAR mapper + Nav2 (NavFn + Regulated Pure Pursuit).
- **Perception**: 4-camera 360° panorama, simulated thermal view, YOLOv8 person detection, overhead camera with homography.
- **Human-aware planning**: people's velocities are tracked and their positions predicted 0.5–2.5 s ahead, so the planner re-routes before paths cross.
- **Safety guardian**: fall detection and SDK stand-up, collision brake, stuck recovery, return home at 20 % battery, command watchdog.
- **Offline language planner**: Qwen 2.5 (1.5B) via Ollama turns plain-language orders into fixed, checked commands.
- **Operator interface**: web mission dashboard and WebXR 360° VR viewer with manual driving (twist_mux, operator has priority).

## Screenshots

| Mission dashboard | 360° VR viewer |
|---|---|
| ![](docs/media/dashboard.png) | ![](docs/media/vr_view.png) |
| 360° panorama with person detection | Thermal view |
| ![](docs/media/pano.jpg) | ![](docs/media/thermal.jpg) |

## Repository layout

| Path | Contents |
|---|---|
| `m20_bringup.sh` | Starts the whole system (simulation, Nav2, perception, guardian, planner, dashboard) |
| `m20_sim/` | Robot model, walking policy, brain, guardian, human tracker, world generator, Nav2 parameters |
| `sil_integration/` | Dashboard + VR viewer, robot perception (360°, thermal, YOLO), LiDAR mapper, overhead camera |
| `lite3_mjcf/` | Lite3 MuJoCo model, meshes and walking policy from the DEEP Robotics SDK |
| `cv_ahad/` | Computer-vision track: Gazebo camera world, 360° stitching, YOLOv8 + ByteTrack |
| `tb3_loop/` | Control track (MIL/SIL): A*, path pruning, B-spline, PID vs LTV-MPC, ROS 2 nodes |
| `tools/` | Test and recording tools (navigation tests, step-response tests, demo capture) |
| `results/` | Trial results (success rate, timings, plots) |
| `maps/` | Saved maps and named locations |
| `setup_wsl.sh`, `install_llm.sh` | One-time setup of the toolchain and the local language model |

## Requirements

- Windows 11 + WSL2 Ubuntu 22.04 (or native Ubuntu 22.04), NVIDIA GPU recommended
- ROS 2 Humble, Gazebo Harmonic (`ros-humble-ros-gzharmonic`), Nav2, twist_mux, slam_toolbox
- Python: numpy, scipy, opencv-python, onnxruntime, ultralytics (YOLOv8 weights download automatically)
- Optional: Ollama with the Qwen 2.5 1.5B model (`install_llm.sh`)
- DEEP Robotics robot description models (only needed for the M20 variant):
  ```
  git clone https://github.com/DeepRoboticsLab/deep_robotics_model.git ~/deep_robotics_model
  ```

## Quick start

```bash
cp -r m20_sim sil_integration lite3_mjcf cv_ahad tb3_loop *.sh ~/
bash ~/setup_wsl.sh          # once
GUI=true bash ~/m20_bringup.sh
```

When the terminal prints `READY`:

- Dashboard: <http://localhost:8080>
- VR viewer (Meta Quest browser): `https://<laptop-ip>:8443/xr`

Type orders in the dashboard, for example `go to the doorway`, `explore`, `follow me` or `go home`. Stop the system with `Ctrl+C` in the bringup terminal.

## Moving to the real robot

The laptop connects to the Lite3 over its built-in Wi-Fi or Ethernet. Speed commands go to the robot's own walking controller, and the camera streams come back over the same network. The simulated robot and sensors are switched off; every other node runs unchanged. Heavy processing can later move to an on-board Jetson computer.

## Results (simulation)

- Six autonomous navigation goals, 89 m walked, all reached
- Stance sag after the physics fix: 5.1 cm → 0.4 cm; full-command speed 0.50 m/s, matching the SDK model
- Fall to walking again: about 10 s
- Rough plain-language requests: 3/10 understood by fixed rules, 9/10 with the Qwen planner
