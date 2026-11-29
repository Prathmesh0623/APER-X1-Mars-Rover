# APER-X1 — Autonomous Mars Rover Simulation

APER-X1 is a software-based Mars rover simulation developed with **Python** and **PyBullet**. It brings together rover mobility, environmental perception, autonomous navigation, and robotic science-exploration operations in a simulated planetary environment.

> **Note:** APER-X1 is a computer simulation. It is not a physical rover and has not been tested on Mars.

## Project Highlights

### Rover Mobility and Control
- Four-wheel-drive rover model
- Forward and reverse movement
- Left and right steering
- Suspension and terrain interaction

### Simulated Hardware Components
- Rover chassis
- Four wheels and drive joints
- Suspension and steering mechanisms
- Robotic arms and grippers
- Drilling mechanism
- Sensor mast and LiDAR
- Simulated GPS and wheel odometry

### Environmental Perception
- LiDAR-based obstacle detection
- Ground and terrain detection
- 3D sensor-data processing
- Obstacle assessment and avoidance

### Autonomous Navigation
- 2D terrain mapping
- Waypoint navigation
- A* path planning
- Dynamic obstacle avoidance
- Path replanning
- Terrain-aware speed control
- Simulated localization using GPS and wheel odometry

### Autonomous Science Exploration
- Science-target detection and selection
- Navigation to selected targets
- Simulated sample collection and drilling
- Sample identification and tracking
- Return-to-base operation
- Mission-report generation

## Engineering Challenges

Some of the key challenges addressed during development were:

1. **Robotic-arm inverse kinematics:** Improving joint coordination and end-effector positioning to reach target locations.
2. **Rover stability and suspension:** Investigating suspension joints, wheel connections, joint limits, and physics settings.
3. **Steering and wheel coordination:** Improving turning behaviour through coordinated steering and wheel control using Ackermann steering principles.
4. **Path planning with dynamic obstacles:** Combining A* planning, obstacle avoidance, and path replanning when the route becomes blocked.

## Simulation Training and Testing

The rover was tested and tuned across different simulated scenarios, including:
- Different terrain conditions
- Forward, reverse, and turning movements
- Suspension and stability behaviour
- Obstacles at different distances and sizes
- Dynamic obstacles and route replanning
- Robotic-arm positioning and object manipulation
- Drilling, sample collection, and return-to-base missions

These tests were used to identify issues, adjust configurations, and evaluate system behaviour.

## Technologies

- **Language:** Python
- **Physics and robotics simulation:** PyBullet
- **Robotics concepts:** Inverse kinematics, robotic manipulation, suspension, and steering
- **Autonomy concepts:** LiDAR perception, localization, A* path planning, and obstacle avoidance

## Getting Started

### Prerequisites

- Windows, Linux, or another environment that supports Python and PyBullet
- Python installed and available from the command line
- Required Python packages for this project

If the project contains a `requirements.txt` file, install its dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

If there is no `requirements.txt`, install the dependencies documented by the project. PyBullet can be installed with:

```bash
python -m pip install pybullet
```

## Run the Project

Open a terminal in the project directory. The commands below assume the project folder is named `VAR` and that you are starting from its parent directory.

### 1. Start the main rover simulation

```powershell
cd .\VAR\simulation\
python main_aper_mars.py
```

### 2. Run autonomous mode in real time with a dropped obstacle

```powershell
python main_aper_mars.py --autonomy-only --realtime --drop-obstacle
```

This runs the autonomy-only scenario in real time and enables the dropped-obstacle test.

### 3. Run autonomous mode in real time with a blocked route

```powershell
python main_aper_mars.py --autonomy-only --realtime --block-route
```

This runs the autonomy-only scenario in real time and enables the blocked-route test.

### 4. Run mars Science exploration 

```powershell
 python main2_mars_exploration.py
 ```
these runs the science exploration and rturn back to base with self navigation

> Run each command separately. The two obstacle options are separate test scenarios.

## Running Notes

- Run the commands from the `simulation` directory as shown above.
- Keep the project's folder structure intact so that relative asset and module paths continue to resolve.
- If Python reports a missing module, install the required package in the same Python environment used to run the project.
- If a command-line option is rejected, check the argument names supported by the current `main_aper_mars.py` version.

## Project Purpose

APER-X1 was created as a hands-on learning project to explore how rover mechanics, sensors, perception, localization, path planning, manipulation, and mission-level autonomy can work together in a simulated planetary exploration task.

The project focuses on simulation, integration, experimentation, and problem-solving in robotics and Physical AI.


