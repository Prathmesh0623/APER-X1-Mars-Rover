
"""
APER-X1 — Robot Component Definitions

Defines the major mechanical and electronic components
of the Autonomous Planetary Exploration Robot.

All dimensions are in meters.
"""

from design.dimensions import *


# ============================================================
# 1. MAIN CHASSIS
# ============================================================

CHASSIS = {
    "name": "main_chassis",
    "type": "structural_body",
    "length": CHASSIS_LENGTH,
    "width": CHASSIS_WIDTH,
    "height": CHASSIS_HEIGHT,
    "ground_clearance": CHASSIS_GROUND_CLEARANCE,
    "material": "aluminium_alloy",
    "description": "Main body supporting rover systems"
}


# ============================================================
# 2. SIX-WHEEL DRIVE SYSTEM
# ============================================================

WHEELS = {
    "name": "six_wheel_drive",
    "type": "independent_wheel_drive",
    "count": TOTAL_WHEELS,
    "radius": WHEEL_RADIUS,
    "diameter": WHEEL_DIAMETER,
    "width": WHEEL_WIDTH,
    "tread_depth": WHEEL_TREAD_DEPTH,
    "hub_radius": WHEEL_HUB_RADIUS,
    "x_positions": WHEEL_X_POSITIONS,
    "y_positions": WHEEL_Y_POSITIONS,
    "motor_control": "independent",
    "description": "Six independently controlled rover wheels"
}


# ============================================================
# 3. ROCKER-BOGIE SUSPENSION
# ============================================================

SUSPENSION = {
    "name": "rocker_bogie_suspension",
    "type": "rocker_bogie",
    "rocker_count": ROCKER_COUNT,
    "bogie_count": BOGIE_COUNT,
    "rocker_length": ROCKER_LENGTH,
    "bogie_length": BOGIE_LENGTH,
    "rocker_width": ROCKER_WIDTH,
    "bogie_width": BOGIE_WIDTH,
    "pivot_radius": SUSPENSION_PIVOT_RADIUS,
    "description": "Suspension system for uneven planetary terrain"
}


# ============================================================
# 4. ROTATING SENSOR MAST
# ============================================================

SENSOR_MAST = {
    "name": "sensor_mast",
    "type": "rotating_mast",
    "height": MAST_HEIGHT,
    "base_radius": MAST_BASE_RADIUS,
    "base_height": MAST_BASE_HEIGHT,
    "column_width": MAST_COLUMN_WIDTH,
    "column_depth": MAST_COLUMN_DEPTH,
    "rotation_axis": MAST_ROTATION_AXIS,
    "rotation_range": MAST_ROTATION_RANGE,
    "description": "Independent rotating mast carrying the sensor head"
}


# ============================================================
# 5. SENSOR HEAD
# ============================================================

SENSOR_HEAD = {
    "name": "sensor_head",
    "type": "sensor_platform",
    "width": SENSOR_HEAD_WIDTH,
    "depth": SENSOR_HEAD_DEPTH,
    "height": SENSOR_HEAD_HEIGHT,
    "rotation_range": SENSOR_HEAD_ROTATION_RANGE,
    "description": "Platform holding cameras and environmental sensors"
}


# ============================================================
# 6. STEREO CAMERA SYSTEM
# ============================================================

STEREO_CAMERAS = {
    "name": "stereo_camera_system",
    "type": "stereo_vision",
    "count": CAMERA_COUNT,
    "camera_width": CAMERA_WIDTH,
    "camera_height": CAMERA_HEIGHT,
    "camera_depth": CAMERA_DEPTH,
    "baseline": CAMERA_BASELINE,
    "resolution": (
        CAMERA_RESOLUTION_WIDTH,
        CAMERA_RESOLUTION_HEIGHT
    ),
    "field_of_view": CAMERA_FIELD_OF_VIEW,
    "description": "Two cameras for depth estimation and terrain observation"
}


# ============================================================
# 7. LIDAR SENSOR
# ============================================================

LIDAR = {
    "name": "lidar_sensor",
    "type": "360_degree_lidar",
    "radius": LIDAR_RADIUS,
    "height": LIDAR_HEIGHT,
    "scan_range": LIDAR_SCAN_RANGE,
    "horizontal_samples": LIDAR_HORIZONTAL_SAMPLES,
    "rotation_range": LIDAR_ROTATION_RANGE,
    "description": "Distance measurement for obstacle detection and mapping"
}


# ============================================================
# 8. IMU SENSOR
# ============================================================

IMU = {
    "name": "imu_sensor",
    "type": "inertial_measurement_unit",
    "length": IMU_LENGTH,
    "width": IMU_WIDTH,
    "height": IMU_HEIGHT,
    "measurements": [
        "linear_acceleration",
        "angular_velocity",
        "orientation"
    ],
    "description": "Measures rover movement and orientation"
}


# ============================================================
# 9. ENVIRONMENTAL SENSOR
# ============================================================

ENVIRONMENT_SENSOR = {
    "name": "environmental_sensor",
    "type": "environment_monitor",
    "width": ENV_SENSOR_WIDTH,
    "depth": ENV_SENSOR_DEPTH,
    "height": ENV_SENSOR_HEIGHT,
    "temperature_sensor": TEMPERATURE_SENSOR_ENABLED,
    "pressure_sensor": PRESSURE_SENSOR_ENABLED,
    "description": "Monitors simulated planetary environmental conditions"
}


# ============================================================
# 10. ROBOTIC ARM BASE
# ============================================================

ARM_BASE = {
    "name": "robotic_arm_base",
    "type": "continuous_rotation_base",
    "diameter": ARM_BASE_DIAMETER,
    "radius": ARM_BASE_RADIUS,
    "height": ARM_BASE_HEIGHT,
    "rotation": ARM_BASE_ROTATION,
    "rotation_axis": ARM_BASE_ROTATION_AXIS,
    "description": "Independent rotating base mounted on the rover chassis"
}


# ============================================================
# 11. ROBOTIC ARM LINKS
# ============================================================

ARM_LINKS = {
    "name": "robotic_arm_links",
    "type": "multi_link_manipulator",
    "upper_arm_length": ARM_UPPER_LENGTH,
    "forearm_length": ARM_FOREARM_LENGTH,
    "wrist_length": ARM_WRIST_LENGTH,
    "link_width": ARM_LINK_WIDTH,
    "link_depth": ARM_LINK_DEPTH,
    "nominal_max_reach": ARM_MAX_REACH,
    "description": "Upper arm, forearm and wrist assembly"
}


# ============================================================
# 12. ROBOTIC ARM JOINTS
# ============================================================

ARM_JOINTS = {
    "name": "robotic_arm_joints",
    "joint_count": ARM_JOINT_COUNT,
    "joints": [
        "base_rotation",
        "shoulder",
        "elbow",
        "wrist"
    ],
    "base_rotation_range": ARM_BASE_ROTATION,
    "shoulder_range": ARM_SHOULDER_RANGE,
    "elbow_range": ARM_ELBOW_RANGE,
    "wrist_range": ARM_WRIST_RANGE,
    "joint_force": ARM_JOINT_FORCE,
    "joint_velocity": ARM_JOINT_VELOCITY,
    "description": "Four independently controlled arm joints"
}


# ============================================================
# 13. ROBOTIC GRIPPER
# ============================================================

GRIPPER = {
    "name": "robotic_gripper",
    "type": "two_finger_gripper",
    "length": GRIPPER_LENGTH,
    "finger_count": GRIPPER_FINGER_COUNT,
    "finger_length": GRIPPER_FINGER_LENGTH,
    "finger_width": GRIPPER_FINGER_WIDTH,
    "maximum_opening": GRIPPER_MAX_OPENING,
    "joint_count": GRIPPER_JOINT_COUNT,
    "function": [
        "object_grasping",
        "sample_pickup",
        "object_placement"
    ],
    "description": "Two-finger tool for collecting and handling samples"
}


# ============================================================
# 14. SURFACE DRILL
# ============================================================

DRILL = {
    "name": "surface_drill",
    "type": "planetary_surface_drill",
    "length": DRILL_LENGTH,
    "radius": DRILL_RADIUS,
    "rotation_enabled": DRILL_ROTATION_ENABLED,
    "rotation_speed": DRILL_ROTATION_SPEED,
    "maximum_drilling_depth": DRILL_MAX_DEPTH,
    "function": [
        "surface_drilling",
        "sample_collection"
    ],
    "description": "Interchangeable drill tool for simulated surface sampling"
}


# ============================================================
# 15. WRIST-MOUNTED CAMERA
# ============================================================

ARM_CAMERA = {
    "name": "arm_wrist_camera",
    "type": "manipulation_camera",
    "width": ARM_CAMERA_WIDTH,
    "height": ARM_CAMERA_HEIGHT,
    "depth": ARM_CAMERA_DEPTH,
    "resolution": (
        ARM_CAMERA_RESOLUTION_WIDTH,
        ARM_CAMERA_RESOLUTION_HEIGHT
    ),
    "field_of_view": ARM_CAMERA_FIELD_OF_VIEW,
    "mount_position": ARM_CAMERA_MOUNT_POSITION,
    "function": [
        "target_observation",
        "gripper_alignment",
        "drill_positioning",
        "sample_inspection"
    ],
    "description": "Camera mounted near the wrist for precise tool positioning"
}


# ============================================================
# 16. INTERCHANGEABLE ARM TOOLS
# ============================================================

ARM_TOOLS = {
    "name": "interchangeable_arm_tools",
    "tool_change_enabled": TOOL_CHANGE_ENABLED,
    "available_tools": AVAILABLE_ARM_TOOLS,
    "default_tool": "robotic_gripper",
    "tools": {
        "robotic_gripper": GRIPPER,
        "surface_drill": DRILL
    },
    "description": "Allows the arm to use either the gripper or drill"
}


# ============================================================
# 17. COMPLETE ROBOT COMPONENT REGISTRY
# ============================================================

ROVER_COMPONENTS = {
    "chassis": CHASSIS,
    "wheels": WHEELS,
    "suspension": SUSPENSION,
    "sensor_mast": SENSOR_MAST,
    "sensor_head": SENSOR_HEAD,
    "stereo_cameras": STEREO_CAMERAS,
    "lidar": LIDAR,
    "imu": IMU,
    "environment_sensor": ENVIRONMENT_SENSOR,
    "arm_base": ARM_BASE,
    "arm_links": ARM_LINKS,
    "arm_joints": ARM_JOINTS,
    "gripper": GRIPPER,
    "drill": DRILL,
    "arm_camera": ARM_CAMERA,
    "arm_tools": ARM_TOOLS
}


# ============================================================
# 18. COMPONENT SUMMARY
# ============================================================

def get_component_summary():
    """Return a simple summary of the APER-X1 components."""

    return {
        "robot_name": ROBOT_NAME,
        "total_wheels": TOTAL_WHEELS,
        "suspension_type": SUSPENSION["type"],
        "sensor_mast_rotation": SENSOR_MAST["rotation_range"],
        "lidar_range": LIDAR["scan_range"],
        "robotic_arm_reach": ARM_MAX_REACH,
        "robotic_arm_joints": ARM_JOINT_COUNT,
        "arm_base_rotation": ARM_BASE_ROTATION,
        "available_arm_tools": ARM_TOOLS["available_tools"],
        "component_count": len(ROVER_COMPONENTS)
    }
