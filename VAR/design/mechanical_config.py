
"""
APER-X1 — Mechanical Configuration

Combines the mechanical dimensions and component definitions
of the Autonomous Planetary Exploration Robot.

All dimensions are in meters.
Coordinate system:
    X = Forward / Backward
    Y = Left / Right
    Z = Up / Down

The rover's front is the positive X direction.
The left side is positive Y.
"""

from design.dimensions import *
from design.components import ROVER_COMPONENTS


# ============================================================
# 1. ROBOT INFORMATION
# ============================================================

ROBOT_INFO = {
    "name": ROBOT_NAME,
    "type": ROBOT_TYPE,
    "model": "APER-X1",
    "wheel_count": TOTAL_WHEELS,
    "has_robotic_arm": ROBOT_HAS_ROBOTIC_ARM,
    "has_sensor_mast": ROBOT_HAS_SENSOR_MAST,
    "autonomous_navigation": ROBOT_HAS_AUTONOMOUS_NAVIGATION
}


# ============================================================
# 2. MAIN CHASSIS CONFIGURATION
# ============================================================

CHASSIS_CONFIG = {
    "component": "chassis",
    "dimensions": {
        "length": CHASSIS_LENGTH,
        "width": CHASSIS_WIDTH,
        "height": CHASSIS_HEIGHT
    },
    "position": {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0
    },
    "ground_clearance": CHASSIS_GROUND_CLEARANCE
}


# ============================================================
# 3. WHEEL POSITIONS
# ============================================================

# Wheel placement:
#
#                  FRONT (+X)
#
#        Left side       Right side
#          (+Y)             (-Y)
#
#       Front Left      Front Right
#       Middle Left     Middle Right
#       Rear Left       Rear Right
#
#                  REAR (-X)

WHEEL_POSITIONS = {
    "front_left": {
        "x": WHEEL_X_POSITIONS[0],
        "y": WHEEL_Y_POSITIONS[0],
        "z": -WHEEL_RADIUS
    },
    "middle_left": {
        "x": WHEEL_X_POSITIONS[1],
        "y": WHEEL_Y_POSITIONS[0],
        "z": -WHEEL_RADIUS
    },
    "rear_left": {
        "x": WHEEL_X_POSITIONS[2],
        "y": WHEEL_Y_POSITIONS[0],
        "z": -WHEEL_RADIUS
    },
    "front_right": {
        "x": WHEEL_X_POSITIONS[0],
        "y": WHEEL_Y_POSITIONS[1],
        "z": -WHEEL_RADIUS
    },
    "middle_right": {
        "x": WHEEL_X_POSITIONS[1],
        "y": WHEEL_Y_POSITIONS[1],
        "z": -WHEEL_RADIUS
    },
    "rear_right": {
        "x": WHEEL_X_POSITIONS[2],
        "y": WHEEL_Y_POSITIONS[1],
        "z": -WHEEL_RADIUS
    }
}


# ============================================================
# 4. SUSPENSION CONFIGURATION
# ============================================================

SUSPENSION_CONFIG = {
    "type": "rocker_bogie",
    "rocker_length": ROCKER_LENGTH,
    "bogie_length": BOGIE_LENGTH,
    "rocker_width": ROCKER_WIDTH,
    "bogie_width": BOGIE_WIDTH,
    "pivot_radius": SUSPENSION_PIVOT_RADIUS,
    "left_assembly": "left_rocker_bogie",
    "right_assembly": "right_rocker_bogie",
    "description": "Independent left and right rocker-bogie assemblies"
}


# ============================================================
# 5. SENSOR MAST CONFIGURATION
# ============================================================

SENSOR_MAST_CONFIG = {
    "base_position": {
        "x": 0.30,
        "y": 0.0,
        "z": CHASSIS_HEIGHT / 2
    },
    "height": MAST_HEIGHT,
    "rotation_axis": MAST_ROTATION_AXIS,
    "rotation_range": MAST_ROTATION_RANGE,
    "sensor_head": {
        "width": SENSOR_HEAD_WIDTH,
        "depth": SENSOR_HEAD_DEPTH,
        "height": SENSOR_HEAD_HEIGHT
    }
}


# ============================================================
# 6. STEREO CAMERA CONFIGURATION
# ============================================================

STEREO_CAMERA_CONFIG = {
    "count": CAMERA_COUNT,
    "baseline": CAMERA_BASELINE,
    "resolution": (
        CAMERA_RESOLUTION_WIDTH,
        CAMERA_RESOLUTION_HEIGHT
    ),
    "field_of_view": CAMERA_FIELD_OF_VIEW,
    "mounting": "sensor_head",
    "left_camera_position": {
        "x": 0.0,
        "y": CAMERA_BASELINE / 2,
        "z": 0.0
    },
    "right_camera_position": {
        "x": 0.0,
        "y": -CAMERA_BASELINE / 2,
        "z": 0.0
    }
}


# ============================================================
# 7. LIDAR CONFIGURATION
# ============================================================

LIDAR_CONFIG = {
    "mounting": "sensor_head",
    "position": {
        "x": 0.0,
        "y": 0.0,
        "z": SENSOR_HEAD_HEIGHT / 2
    },
    "radius": LIDAR_RADIUS,
    "height": LIDAR_HEIGHT,
    "range": LIDAR_SCAN_RANGE,
    "horizontal_samples": LIDAR_HORIZONTAL_SAMPLES,
    "rotation_range": LIDAR_ROTATION_RANGE
}


# ============================================================
# 8. IMU CONFIGURATION
# ============================================================

IMU_CONFIG = {
    "mounting": "main_chassis",
    "position": {
        "x": 0.0,
        "y": 0.0,
        "z": CHASSIS_HEIGHT / 2
    },
    "dimensions": {
        "length": IMU_LENGTH,
        "width": IMU_WIDTH,
        "height": IMU_HEIGHT
    }
}


# ============================================================
# 9. ENVIRONMENTAL SENSOR CONFIGURATION
# ============================================================

ENVIRONMENT_SENSOR_CONFIG = {
    "mounting": "main_chassis",
    "position": {
        "x": -0.35,
        "y": 0.0,
        "z": CHASSIS_HEIGHT / 2
    },
    "dimensions": {
        "width": ENV_SENSOR_WIDTH,
        "depth": ENV_SENSOR_DEPTH,
        "height": ENV_SENSOR_HEIGHT
    },
    "temperature_enabled": TEMPERATURE_SENSOR_ENABLED,
    "pressure_enabled": PRESSURE_SENSOR_ENABLED
}


# ============================================================
# 10. ROBOTIC ARM BASE CONFIGURATION
# ============================================================

# The robotic arm is mounted separately from the sensor mast.
# Only the arm base rotates; the rover chassis does not rotate.

ARM_BASE_CONFIG = {
    "mounting": "main_chassis",
    "position": {
        "x": -0.25,
        "y": 0.0,
        "z": CHASSIS_HEIGHT / 2
    },
    "diameter": ARM_BASE_DIAMETER,
    "height": ARM_BASE_HEIGHT,
    "rotation_axis": ARM_BASE_ROTATION_AXIS,
    "rotation_range": ARM_BASE_ROTATION,
    "rotation_type": "continuous"
}


# ============================================================
# 11. ROBOTIC ARM LINK CONFIGURATION
# ============================================================

ARM_CONFIG = {
    "base": ARM_BASE_CONFIG,

    "links": {
        "upper_arm": {
            "length": ARM_UPPER_LENGTH,
            "width": ARM_LINK_WIDTH,
            "depth": ARM_LINK_DEPTH
        },
        "forearm": {
            "length": ARM_FOREARM_LENGTH,
            "width": ARM_LINK_WIDTH,
            "depth": ARM_LINK_DEPTH
        },
        "wrist": {
            "length": ARM_WRIST_LENGTH,
            "width": ARM_LINK_WIDTH,
            "depth": ARM_LINK_DEPTH
        }
    },

    "joints": {
        "base_rotation": {
            "type": "continuous",
            "axis": "z"
        },
        "shoulder": {
            "type": "revolute",
            "range": ARM_SHOULDER_RANGE
        },
        "elbow": {
            "type": "revolute",
            "range": ARM_ELBOW_RANGE
        },
        "wrist": {
            "type": "revolute",
            "range": ARM_WRIST_RANGE
        }
    },

    "joint_count": ARM_JOINT_COUNT,
    "nominal_max_reach": ARM_MAX_REACH,
    "joint_force": ARM_JOINT_FORCE,
    "joint_velocity": ARM_JOINT_VELOCITY
}


# ============================================================
# 12. GRIPPER CONFIGURATION
# ============================================================

GRIPPER_CONFIG = {
    "type": "two_finger_gripper",
    "length": GRIPPER_LENGTH,
    "finger_count": GRIPPER_FINGER_COUNT,
    "finger_length": GRIPPER_FINGER_LENGTH,
    "finger_width": GRIPPER_FINGER_WIDTH,
    "maximum_opening": GRIPPER_MAX_OPENING,
    "joint_count": GRIPPER_JOINT_COUNT,
    "mounting": "arm_wrist"
}


# ============================================================
# 13. DRILL CONFIGURATION
# ============================================================

DRILL_CONFIG = {
    "type": "surface_drill",
    "length": DRILL_LENGTH,
    "radius": DRILL_RADIUS,
    "rotation_enabled": DRILL_ROTATION_ENABLED,
    "rotation_speed": DRILL_ROTATION_SPEED,
    "maximum_depth": DRILL_MAX_DEPTH,
    "mounting": "arm_wrist"
}


# ============================================================
# 14. ARM CAMERA CONFIGURATION
# ============================================================

ARM_CAMERA_CONFIG = {
    "mounting": "arm_wrist",
    "position": {
        "x": ARM_WRIST_LENGTH,
        "y": 0.0,
        "z": 0.0
    },
    "dimensions": {
        "width": ARM_CAMERA_WIDTH,
        "height": ARM_CAMERA_HEIGHT,
        "depth": ARM_CAMERA_DEPTH
    },
    "resolution": (
        ARM_CAMERA_RESOLUTION_WIDTH,
        ARM_CAMERA_RESOLUTION_HEIGHT
    ),
    "field_of_view": ARM_CAMERA_FIELD_OF_VIEW,
    "purpose": [
        "target_detection",
        "gripper_alignment",
        "drill_positioning",
        "sample_inspection"
    ]
}


# ============================================================
# 15. ARM TOOL CONFIGURATION
# ============================================================

ARM_TOOL_CONFIG = {
    "tool_change_enabled": TOOL_CHANGE_ENABLED,
    "available_tools": AVAILABLE_ARM_TOOLS,
    "default_tool": "robotic_gripper",
    "tools": {
        "robotic_gripper": GRIPPER_CONFIG,
        "surface_drill": DRILL_CONFIG
    }
}


# ============================================================
# 16. COMPLETE MECHANICAL CONFIGURATION
# ============================================================

APER_MECHANICAL_CONFIG = {
    "robot": ROBOT_INFO,
    "chassis": CHASSIS_CONFIG,
    "wheels": {
        "count": TOTAL_WHEELS,
        "radius": WHEEL_RADIUS,
        "width": WHEEL_WIDTH,
        "positions": WHEEL_POSITIONS
    },
    "suspension": SUSPENSION_CONFIG,
    "sensor_mast": SENSOR_MAST_CONFIG,
    "stereo_cameras": STEREO_CAMERA_CONFIG,
    "lidar": LIDAR_CONFIG,
    "imu": IMU_CONFIG,
    "environment_sensor": ENVIRONMENT_SENSOR_CONFIG,
    "robotic_arm": ARM_CONFIG,
    "gripper": GRIPPER_CONFIG,
    "drill": DRILL_CONFIG,
    "arm_camera": ARM_CAMERA_CONFIG,
    "arm_tools": ARM_TOOL_CONFIG,
    "component_registry": ROVER_COMPONENTS
}


# ============================================================
# 17. MECHANICAL VALIDATION
# ============================================================

def validate_mechanical_config():
    """
    Check basic configuration values.

    This is an initial configuration check, not a complete
    mechanical collision or engineering validation.
    """

    errors = []

    if TOTAL_WHEELS != 6:
        errors.append("APER-X1 must have six wheels.")

    if WHEEL_RADIUS <= 0:
        errors.append("Wheel radius must be greater than zero.")

    if CHASSIS_LENGTH <= 0 or CHASSIS_WIDTH <= 0:
        errors.append("Chassis dimensions must be positive.")

    if ARM_MAX_REACH <= 0:
        errors.append("Robotic arm reach must be positive.")

    if ARM_JOINT_COUNT != 4:
        errors.append("Robotic arm must have four main joints.")

    if ARM_BASE_ROTATION != 360:
        errors.append("Robotic arm base must support 360-degree rotation.")

    if not TOOL_CHANGE_ENABLED:
        errors.append("Arm tool changing must be enabled.")

    if len(AVAILABLE_ARM_TOOLS) < 2:
        errors.append("At least two arm tools must be available.")

    if LIDAR_SCAN_RANGE <= 0:
        errors.append("LiDAR range must be positive.")

    if errors:
        return {
            "valid": False,
            "errors": errors
        }

    return {
        "valid": True,
        "errors": [],
        "message": "Basic APER-X1 mechanical configuration checks passed."
    }


# ============================================================
# 18. CONFIGURATION SUMMARY
# ============================================================

def get_mechanical_summary():
    """Return important APER-X1 mechanical specifications."""

    return {
        "robot_name": ROBOT_NAME,
        "chassis_dimensions": (
            CHASSIS_LENGTH,
            CHASSIS_WIDTH,
            CHASSIS_HEIGHT
        ),
        "wheel_count": TOTAL_WHEELS,
        "wheel_radius": WHEEL_RADIUS,
        "suspension": SUSPENSION_CONFIG["type"],
        "sensor_mast_rotation": MAST_ROTATION_RANGE,
        "lidar_range": LIDAR_SCAN_RANGE,
        "arm_joint_count": ARM_JOINT_COUNT,
        "arm_base_rotation": ARM_BASE_ROTATION,
        "arm_nominal_reach": ARM_MAX_REACH,
        "available_tools": AVAILABLE_ARM_TOOLS,
        "registered_components": len(ROVER_COMPONENTS)
    }
