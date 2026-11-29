
"""
APER-X1 — Mechanical Dimensions
Autonomous Planetary Exploration Robot

All dimensions are in meters (m).
Coordinate system:
    X = Forward / Backward
    Y = Left / Right
    Z = Up / Down
"""

# ==================================================
# 1. MAIN CHASSIS
# ==================================================

CHASSIS_LENGTH = 1.20
CHASSIS_WIDTH = 0.75
CHASSIS_HEIGHT = 0.30

CHASSIS_GROUND_CLEARANCE = 0.35


# ==================================================
# 2. SIX-WHEEL DRIVE SYSTEM
# ==================================================

TOTAL_WHEELS = 6

WHEEL_RADIUS = 0.22
WHEEL_DIAMETER = WHEEL_RADIUS * 2
WHEEL_WIDTH = 0.14

WHEEL_X_POSITIONS = [0.48, 0.0, -0.48]
WHEEL_Y_POSITIONS = [0.48, -0.48]

WHEEL_TREAD_DEPTH = 0.015
WHEEL_HUB_RADIUS = 0.07


# ==================================================
# 3. ROCKER-BOGIE SUSPENSION
# ==================================================

ROCKER_LENGTH = 0.65
BOGIE_LENGTH = 0.50

ROCKER_WIDTH = 0.08
BOGIE_WIDTH = 0.07

SUSPENSION_PIVOT_RADIUS = 0.035

ROCKER_COUNT = 2
BOGIE_COUNT = 2


# ==================================================
# 4. SENSOR MAST
# ==================================================

MAST_HEIGHT = 0.65

MAST_BASE_RADIUS = 0.09
MAST_BASE_HEIGHT = 0.12

MAST_COLUMN_WIDTH = 0.08
MAST_COLUMN_DEPTH = 0.08

MAST_ROTATION_AXIS = "z"
MAST_ROTATION_RANGE = 360


# ==================================================
# 5. ROTATING SENSOR HEAD
# ==================================================

SENSOR_HEAD_WIDTH = 0.22
SENSOR_HEAD_DEPTH = 0.18
SENSOR_HEAD_HEIGHT = 0.12

SENSOR_HEAD_ROTATION_RANGE = 360


# ==================================================
# 6. STEREO CAMERA SYSTEM
# ==================================================

CAMERA_COUNT = 2

CAMERA_WIDTH = 0.05
CAMERA_HEIGHT = 0.05
CAMERA_DEPTH = 0.06

CAMERA_BASELINE = 0.10

CAMERA_RESOLUTION_WIDTH = 320
CAMERA_RESOLUTION_HEIGHT = 240

CAMERA_FIELD_OF_VIEW = 70


# ==================================================
# 7. LIDAR SYSTEM
# ==================================================

LIDAR_RADIUS = 0.045
LIDAR_HEIGHT = 0.07

LIDAR_SCAN_RANGE = 8.0
LIDAR_HORIZONTAL_SAMPLES = 360

LIDAR_ROTATION_RANGE = 360


# ==================================================
# 8. IMU SENSOR
# ==================================================

IMU_LENGTH = 0.04
IMU_WIDTH = 0.03
IMU_HEIGHT = 0.015


# ==================================================
# 9. ENVIRONMENTAL SENSOR MODULE
# ==================================================

ENV_SENSOR_WIDTH = 0.08
ENV_SENSOR_DEPTH = 0.06
ENV_SENSOR_HEIGHT = 0.05

TEMPERATURE_SENSOR_ENABLED = True
PRESSURE_SENSOR_ENABLED = True


# ==================================================
# 10. ROBOTIC ARM BASE
# ==================================================

ARM_BASE_DIAMETER = 0.20
ARM_BASE_RADIUS = ARM_BASE_DIAMETER / 2

ARM_BASE_HEIGHT = 0.12

ARM_BASE_ROTATION = 360
ARM_BASE_ROTATION_AXIS = "z"


# ==================================================
# 11. ROBOTIC ARM LINKS
# ==================================================

ARM_UPPER_LENGTH = 0.40
ARM_FOREARM_LENGTH = 0.35
ARM_WRIST_LENGTH = 0.15

ARM_LINK_WIDTH = 0.08
ARM_LINK_DEPTH = 0.07

ARM_MAX_REACH = (
    ARM_UPPER_LENGTH
    + ARM_FOREARM_LENGTH
    + ARM_WRIST_LENGTH
)


# ==================================================
# 12. ROBOTIC ARM JOINTS
# ==================================================

ARM_JOINT_COUNT = 4

ARM_SHOULDER_RANGE = 180
ARM_ELBOW_RANGE = 150
ARM_WRIST_RANGE = 180

ARM_JOINT_FORCE = 100
ARM_JOINT_VELOCITY = 1.0


# ==================================================
# 13. ROBOTIC GRIPPER
# ==================================================

GRIPPER_LENGTH = 0.12

GRIPPER_FINGER_COUNT = 2

GRIPPER_FINGER_LENGTH = 0.10
GRIPPER_FINGER_WIDTH = 0.025

GRIPPER_MAX_OPENING = 0.12

GRIPPER_JOINT_COUNT = 2


# ==================================================
# 14. SURFACE DRILL
# ==================================================

DRILL_LENGTH = 0.18
DRILL_RADIUS = 0.025

DRILL_ROTATION_ENABLED = True

DRILL_MAX_DEPTH = 0.15
DRILL_ROTATION_SPEED = 5.0


# ==================================================
# 15. ROBOTIC ARM CAMERA
# ==================================================

ARM_CAMERA_WIDTH = 0.06
ARM_CAMERA_HEIGHT = 0.04
ARM_CAMERA_DEPTH = 0.04

ARM_CAMERA_RESOLUTION_WIDTH = 320
ARM_CAMERA_RESOLUTION_HEIGHT = 240

ARM_CAMERA_FIELD_OF_VIEW = 70

ARM_CAMERA_MOUNT_POSITION = "wrist"


# ==================================================
# 16. TOOL ATTACHMENT SYSTEM
# ==================================================

TOOL_CHANGE_ENABLED = True

AVAILABLE_ARM_TOOLS = [
    "robotic_gripper",
    "surface_drill"
]


# ==================================================
# 17. ROBOT OVERALL SPECIFICATIONS
# ==================================================

ROBOT_NAME = "APER-X1"

ROBOT_TYPE = "Autonomous Planetary Exploration Robot"

ROBOT_WHEEL_COUNT = TOTAL_WHEELS

ROBOT_HAS_ROBOTIC_ARM = True

ROBOT_HAS_SENSOR_MAST = True

ROBOT_HAS_AUTONOMOUS_NAVIGATION = True
