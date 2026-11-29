"""
APER-X1 Mars rover | Part 1 of 4 : rover body, drive and safety
===============================================================
This file holds everything the other parts build on.

Functionality in this file
    1. Configuration and small helpers (constants, clamp, wrap_angle, MissionAbort)
    2. URDF extension (telescopic drill and GPS antenna are added to a temp copy)
    3. Rover model and joint control (RoverModel)
    4. Wheel drive system (DriveSystem - speed ramps, forward / backward)
    5. Ackermann steering (DriveSystem - wheel angles and wheel speed factors)
    6. Suspension (Suspension - simulated spring / damper on the prismatic joints)
    7. Stability monitoring and safety limits (StabilityMonitor)

The Mars terrain itself is NOT here, it lives in simulation/mars_environment.py.
assets/rover/aper_rover.urdf is never modified.
"""

from __future__ import annotations
import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pybullet as p



PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
ROVER_URDF = PROJECT_ROOT / "assets" / "rover" / "aper_rover.urdf"


# ===========================================================================
# Configuration
# ===========================================================================

TIME_STEP = 1.0 / 240.0
DRIVE_DECIM = 4               # drive controller runs every 2nd step (motors persist)
MONITOR_DECIM = 8             # attitude / contact monitor every 4th step

# Drive
WHEEL_SPEED = 9.0              # rad/s, upper limit (about 1.3 m/s)
CRUISE_SPEED = 7.0             # rad/s used by navigation
SLOW_SPEED = 4.0
WHEEL_FORCE = 45.0             # N*m per wheel
ACCEL_LIMIT = 8.0              # rad/s^2
BRAKE_LIMIT = 10.0              # rad/s^2
WHEEL_RADIUS = 0.22

# Steering (checked against the URDF: joint limit is +/-0.55 rad = 31.5 deg)
WHEELBASE_M = 1.24             # URDF: wheel x = +/-0.62
TRACK_WIDTH_M = 1.80           # URDF: wheel centres at y = +/-0.90
KINGPIN_TRACK_M = 1.56         # URDF: steering pivots at y = +/-0.78
SCRUB_RADIUS_M = 0.12          # wheel centre outboard of its steering pivot
MAX_STEERING_DEG = 22.0        # limit for the inner wheel
STEER_RATE = math.radians(30)  # rad/s
STEERING_FORCE = 60.0

# Suspension: the URDF has prismatic joints but no spring, so one is simulated.
SUSPENSION_FREQ_HZ = 1.5
SUSPENSION_DAMPING_RATIO = 0.6
SUSPENSION_MAX_FORCE = 350.0   # URDF effort limit

# Arms (positive pitch angle points a link DOWN)
ARM_PREFIXES = ("fl", "fr", "rl", "rr")
ARM_PARTS = ("arm_base_rotation", "arm_shoulder", "arm_elbow", "arm_wrist")
ARM_FOLDED = (0.0, -1.35, 2.70, -1.35)   # about 6 cm clearance, 0.46 m reach
ARM_SPEED = 2.5                # rad/s
ARM_FORCE = (40.0, 80.0, 60.0, 25.0)
UPPER_ARM, FOREARM = 0.45, 0.45
TOOL_LENGTH = 0.12 + 0.10      # wrist joint -> point between the fingers
SHOULDER_HEIGHT = 0.18
GRIPPER_OPEN = 0.04            # finger gap 0.14 m
GRIPPER_CLOSED = 0.0           # finger gap 0.06 m
GRIPPER_FORCE = 15.0
# With this URDF the lowest collision-free grasp is about 0.15 m above flat
# ground: reaching lower drives the upper arm into the chassis top edge.
SAMPLE_LEDGE_HEIGHT = 0.16     # test fixture that holds the sample within reach

# Mast and LiDAR
MAST_SPEED = 1.8               # rad/s
MAST_FORCE = 12.0
LIDAR_RANGE = 12.0
LIDAR_MIN_RANGE = 0.12
LIDAR_AZIMUTHS = np.radians(np.arange(-45, 46, 3))
LIDAR_ELEVATIONS = np.radians([-45, -36, -29, -23, -18, -14, -11, -8, -5.5, -3, 0, 5])
LIDAR_PERIOD_STEPS = 48        # 10 Hz
PERCEPTION_PERIOD_STEPS = 192


# Perception
CELL = 0.30                    # grid cell size, m
SMALL_OBSTACLE_H = 0.12        # below: drive over (drawer clearance is 0.14 m)
LARGE_OBSTACLE_H = 0.30
DEPRESSION_DEPTH = 0.18
MAX_SLOPE_DEG = 22.0
CELL_MEMORY_S = 40.0

# Navigation (waypoints are x, y offsets from the spawn point, metres)
WAYPOINTS = [(4.5, 0.0), (8.0, 2.5)]
FINAL_WAYPOINT = (11.0, 5.0)
WAYPOINT_TOLERANCE = 0.9
CORRIDOR_HALF_WIDTH = 1.12     # wheel outer edge 0.97 m plus margin
LOOKAHEAD = 3.2
REQUIRED_CLEAR = 2.0

# Stability
WARN_TILT_DEG = 18.0
STOP_TILT_DEG = 28.0
STOP_ANG_VEL = 1.8             # rad/s
STOP_VERT_VEL = 0.8            # m/s

# Drill: stowed under the chassis, slides out of the right side between the wheels
DRILL_MOUNT = (0.0, -0.30, -0.29)
DRILL_DEPLOY = 0.75            # outward travel, m
TRAY_OFFSET_X = -0.20          # core tray position relative to the drill axis
CORE_HALF = (0.035, 0.035, 0.045)

# Landing and cameras
LANDING_HEIGHT = 0.7           # wheel clearance at start, m
LANDING_SPEED = 0.6            # m/s
SPAWN_CLEAR_RADIUS = 7.0       # rock-free area for the driving demonstration
CAMERA_SIZE = (240, 180)
DRILL_STROKE = 0.28
DRILL_FEED = 0.10              # m/s
DRILL_TIME = 2.0               # s of sustained drilling
DRILL_FORCE = 25.0             # N, far below the rover weight on Mars
DRILL_SPIN = 20.0              # rad/s
DRILL_TIP_OFFSET = 0.18        # retracted tip depth below the mount point

# GPS (simulated: Mars has no GPS constellation)
GPS_MOUNT = (-0.10, 0.0, 0.26)          # chassis top, behind the sensor mast
GPS_REF_LAT, GPS_REF_LON = 18.4447, 77.4508   # landing site (Jezero crater), deg
MARS_RADIUS_M = 3_389_500.0
GPS_PERIOD_STEPS = 120                  # 2 Hz
GPS_SIGMA_H, GPS_SIGMA_V = 0.25, 0.40   # fix noise, m
GPS_MIN_STEP = 1.0                      # track-length resolution, m
GPS_SMOOTH = 6                          # fixes averaged for the drawn / measured track

# Roaming task
ROAM_POINTS = 3
ROAM_RADIUS = (6.0, 10.0)
ROAM_TIMEOUT = 70.0

# Display refresh (wall-clock seconds, so rendering never slows the physics)
DASH_PERIOD_S, CAMERA_PERIOD_S, GPS_PANEL_PERIOD_S = 0.5, 2.0, 0.6

WHEELS = ("front_left", "front_right", "rear_left", "rear_right")


class MissionAbort(RuntimeError):
    """The simulation cannot continue safely."""


def clamp(value, low, high):
    return max(low, min(high, value))


def wrap_angle(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ===========================================================================
# Drill extension and URDF discovery
# ===========================================================================

def _add_link(root, name, mass, radius, length, z, rgba, collide):
    link = ET.SubElement(root, "link", name=name)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=f"0 0 {z}")
    ET.SubElement(inertial, "mass", value=str(mass))
    i_xy = mass * (3 * radius ** 2 + length ** 2) / 12.0
    i_z = mass * radius ** 2 / 2.0
    ET.SubElement(inertial, "inertia", ixx=f"{i_xy:.6f}", iyy=f"{i_xy:.6f}",
                  izz=f"{i_z:.6f}", ixy="0", ixz="0", iyz="0")
    tags = ("visual", "collision") if collide else ("visual",)
    for tag in tags:
        el = ET.SubElement(link, tag)
        ET.SubElement(el, "origin", xyz=f"0 0 {z}")
        geom = ET.SubElement(el, "geometry")
        ET.SubElement(geom, "cylinder", radius=str(radius), length=str(length))
        if tag == "visual":
            mat = ET.SubElement(el, "material", name=f"{name}_mat")
            ET.SubElement(mat, "color", rgba=rgba)


def _add_joint(root, name, kind, parent, child, xyz, axis=None, limit=None):
    joint = ET.SubElement(root, "joint", name=name, type=kind)
    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)
    ET.SubElement(joint, "origin", xyz=" ".join(str(v) for v in xyz))
    if axis:
        ET.SubElement(joint, "axis", xyz=axis)
    if limit:
        ET.SubElement(joint, "limit", **limit)


def _add_box_visual(link, name, size, xyz, rgba):
    vis = ET.SubElement(link, "visual")
    ET.SubElement(vis, "origin", xyz=" ".join(str(v) for v in xyz))
    ET.SubElement(ET.SubElement(vis, "geometry"), "box",
                  size=" ".join(str(v) for v in size))
    ET.SubElement(ET.SubElement(vis, "material", name=name), "color", rgba=rgba)


def _add_gps_antenna(root):
    link = ET.SubElement(root, "link", name="gps_antenna")
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz="0 0 0.08")
    ET.SubElement(inertial, "mass", value="0.2")
    ET.SubElement(inertial, "inertia", ixx="0.0002", iyy="0.0002", izz="0.0002",
                  ixy="0", ixz="0", iyz="0")
    for radius, length, z, rgba in ((0.012, 0.10, 0.05, "0.7 0.7 0.72 1"),
                                    (0.06, 0.03, 0.115, "0.1 0.75 0.95 1")):
        for tag in ("visual", "collision"):
            el = ET.SubElement(link, tag)
            ET.SubElement(el, "origin", xyz=f"0 0 {z}")
            ET.SubElement(ET.SubElement(el, "geometry"), "cylinder",
                          radius=str(radius), length=str(length))
            if tag == "visual":
                mat = ET.SubElement(el, "material", name=f"gps_mat_{z}")
                ET.SubElement(mat, "color", rgba=rgba)
    _add_joint(root, "gps_antenna_fixed", "fixed", "base_link", "gps_antenna", GPS_MOUNT)


def build_extended_urdf(source: Path) -> Path:
    """Return a temporary URDF = original rover + drill. Source is not changed."""
    tree = ET.parse(source)
    root = tree.getroot()
    if any("drill" in j.get("name", "") for j in root.findall("joint")):
        if not any(j.get("name") == "gps_antenna_fixed" for j in root.findall("joint")):
            raise RuntimeError("URDF already has a drill but no gps_antenna link.")
        return source
    if root.find(".//mesh") is not None:
        raise RuntimeError("URDF uses mesh files; a temporary copy would break paths.")
    _add_link(root, "drill_boom", 0.4, 0.015, 0.03, 0.02, "0.5 0.5 0.55 1", False)
    _add_joint(root, "drill_deploy_joint", "prismatic", "base_link", "drill_boom",
               DRILL_MOUNT, "0 -1 0",
               {"lower": "0", "upper": str(DRILL_DEPLOY), "effort": "80", "velocity": "0.4"})
    # Visible telescopic boom (runs inward from the drill) and cross-bar to the tray,
    # plus a guide rail under the chassis, so the drill never looks detached.
    boom = root.find("link[@name='drill_boom']")
    boom_len = 0.55
    _add_box_visual(boom, "drill_boom_mat", (0.07, boom_len, 0.035),
                    (0, boom_len / 2, 0.0), "0.85 0.48 0.16 1")
    _add_box_visual(boom, "drill_bar_mat", (abs(TRAY_OFFSET_X) + 0.06, 0.05, 0.035),
                    (TRAY_OFFSET_X / 2, 0.0, 0.0), "0.85 0.48 0.16 1")
    base = root.find("link[@name='base_link']")
    _add_box_visual(base, "drill_guide_mat", (0.11, 0.94, 0.07),
                    (DRILL_MOUNT[0], DRILL_MOUNT[1] + 0.15, DRILL_MOUNT[2]),
                    "0.22 0.25 0.30 1")
    _add_gps_antenna(root)
    _add_link(root, "drill_housing", 0.8, 0.055, 0.16, -0.08, "0.25 0.27 0.30 1", True)
    _add_joint(root, "drill_mount_joint", "fixed", "drill_boom", "drill_housing", (0, 0, 0))
    tray = ET.SubElement(root, "link", name="drill_tray")
    inertial = ET.SubElement(tray, "inertial")
    ET.SubElement(inertial, "mass", value="0.15")
    ET.SubElement(inertial, "inertia", ixx="0.0002", iyy="0.0002", izz="0.0004",
                  ixy="0", ixz="0", iyz="0")
    for tag in ("visual", "collision"):
        el = ET.SubElement(tray, tag)
        ET.SubElement(el, "origin", xyz="0 0 -0.01")
        ET.SubElement(ET.SubElement(el, "geometry"), "box", size="0.12 0.12 0.02")
    _add_joint(root, "drill_tray_joint", "fixed", "drill_boom", "drill_tray",
               (TRAY_OFFSET_X, 0, 0))
    _add_link(root, "drill_carriage", 0.5, 0.025, 0.14, -0.07, "0.72 0.72 0.75 1", False)
    _add_joint(root, "drill_extension_joint", "prismatic", "drill_housing",
               "drill_carriage", (0, 0, -0.01), "0 0 -1",
               {"lower": "0", "upper": str(DRILL_STROKE),
                "effort": "60", "velocity": "0.25"})
    _add_link(root, "drill_bit", 0.2, 0.018, 0.08, -0.04, "0.9 0.72 0.25 1", True)
    _add_joint(root, "drill_spin_joint", "continuous", "drill_carriage", "drill_bit",
               (0, 0, -(DRILL_TIP_OFFSET - 0.09)), "0 0 1")
    out_dir = Path(tempfile.mkdtemp(prefix="aper_x1_"))
    out = out_dir / "aper_rover_with_drill.urdf"
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return out


class RoverModel:
    """Joint and link indices looked up by name, with missing names reported."""

    def __init__(self, body, cid=0):
        self.body, self.cid = body, cid
        self.joints, self.links, self.info = {}, {"base_link": -1}, {}
        for j in range(p.getNumJoints(body, physicsClientId=cid)):
            info = p.getJointInfo(body, j, physicsClientId=cid)
            self.joints[info[1].decode()] = j
            self.links[info[12].decode()] = j
            self.info[j] = info
        self._check()

    def _check(self):
        need = [f"{w}_{kind}_joint" for w in WHEELS for kind in ("wheel", "suspension")]
        need += ["front_left_steering_joint", "front_right_steering_joint",
                 "sensor_mast_rotation_joint", "sample_bay_slide_joint",
                 "drill_extension_joint", "drill_spin_joint", "drill_deploy_joint"]
        for a in ARM_PREFIXES:
            need += [f"{a}_{part}_joint" for part in ARM_PARTS]
            need += [f"{a}_gripper_left_joint", f"{a}_gripper_right_joint"]
        missing = [n for n in need if n not in self.joints]
        cameras = [f"{a}_arm_camera_{s}" for a in ARM_PREFIXES for s in ("left", "right")]
        for n in ["lidar_sensor", "sensor_head", "drill_bit", "drill_tray", "gps_antenna",
                  "sample_bay_drawer", "left_stereo_camera"] + cameras:
            if n not in self.links:
                missing.append(n)
        if missing:
            raise RuntimeError(f"Rover URDF is missing required items: {missing}")

    def j(self, name):
        return self.joints[name]

    def q(self, name):
        return p.getJointState(self.body, self.joints[name], physicsClientId=self.cid)[0]

    def qd(self, name):
        return p.getJointState(self.body, self.joints[name], physicsClientId=self.cid)[1]

    def base_pose(self):
        """Pose of the URDF base_link frame (PyBullet reports the centre of mass)."""
        pos, orn = p.getBasePositionAndOrientation(self.body, physicsClientId=self.cid)
        info = p.getDynamicsInfo(self.body, -1, physicsClientId=self.cid)
        inv_pos, inv_orn = p.invertTransform(info[3], info[4])
        return p.multiplyTransforms(pos, orn, inv_pos, inv_orn)

    def link_pose(self, name):
        if name == "base_link":
            return self.base_pose()
        s = p.getLinkState(self.body, self.links[name], computeForwardKinematics=True,
                           physicsClientId=self.cid)
        return s[4], s[5]

    def limits(self, name):
        info = self.info[self.joints[name]]
        low, high = info[8], info[9]
        return (low, high) if low < high else (-math.inf, math.inf)

    def position_control(self, name, target, force, max_vel=1.0):
        low, high = self.limits(name)
        p.setJointMotorControl2(self.body, self.joints[name], p.POSITION_CONTROL,
                                targetPosition=clamp(target, low, high), force=force,
                                maxVelocity=max_vel, physicsClientId=self.cid)

    def position_control_many(self, names, targets, forces):
        """One API call for several joints (used inside the per-step arm loops)."""
        ids, goals = [], []
        for n, t in zip(names, targets):
            low, high = self.limits(n)
            ids.append(self.joints[n])
            goals.append(clamp(t, low, high))
        p.setJointMotorControlArray(self.body, ids, p.POSITION_CONTROL,
                                    targetPositions=goals, forces=list(forces),
                                    physicsClientId=self.cid)

    def velocity_control(self, name, velocity, force):
        p.setJointMotorControl2(self.body, self.joints[name], p.VELOCITY_CONTROL,
                                targetVelocity=velocity, force=force,
                                physicsClientId=self.cid)


# ===========================================================================
# Wheels, steering, suspension
# ===========================================================================

class DriveSystem:
    """Four independent wheels with ramped speed and Ackermann steering."""

    def __init__(self, model: RoverModel):
        self.m = model
        self.forward_sign = 1.0     # verified by calibrate()
        self.target = 0.0           # rad/s, + = forward
        self.speed = 0.0
        self.curv_target = 0.0      # 1/m, + = left
        self.curv = 0.0
        self.max_curv = self.curvature_for_inner(math.radians(MAX_STEERING_DEG))
        self._wheel_ids = [model.j(f"{w}_wheel_joint") for w in WHEELS]
        self._steer_cmd = self._wheel_cmd = None

    @staticmethod
    def curvature_for_inner(delta):
        t = math.tan(delta)
        return t / (WHEELBASE_M + t * KINGPIN_TRACK_M / 2)

    def set_wheel_speed(self, speed):
        self.target = clamp(speed, -WHEEL_SPEED, WHEEL_SPEED)

    def drive_forward(self, speed=CRUISE_SPEED):
        self.set_wheel_speed(abs(speed))

    def drive_backward(self, speed=SLOW_SPEED):
        self.set_wheel_speed(-abs(speed))

    def stop_rover(self):
        self.set_wheel_speed(0.0)

    def set_curvature(self, curvature):
        self.curv_target = clamp(curvature, -self.max_curv, self.max_curv)

    def wheel_angles(self, curv):
        """Steering angle of the (left, right) front wheels."""
        out = []
        for side in (1.0, -1.0):
            y = side * KINGPIN_TRACK_M / 2
            out.append(math.atan2(WHEELBASE_M * curv, 1.0 - curv * y))
        return tuple(out)

    def speed_factors(self, curv):
        """Rolling speed of each wheel relative to the rear axle centre."""
        factors = {}
        for side, name in ((1.0, "left"), (-1.0, "right")):
            pivot = math.hypot(1.0 - curv * side * KINGPIN_TRACK_M / 2,
                               curv * WHEELBASE_M)
            factors[f"front_{name}"] = pivot - curv * side * SCRUB_RADIUS_M
            factors[f"rear_{name}"] = 1.0 - curv * side * TRACK_WIDTH_M / 2
        return factors

    def update(self, dt):
        # A direction change always passes through zero at the braking rate.
        goal = self.target
        if self.speed * goal < 0:
            goal = 0.0
        rate = ACCEL_LIMIT if abs(goal) > abs(self.speed) else BRAKE_LIMIT
        self.speed += clamp(goal - self.speed, -rate * dt, rate * dt)

        step = STEER_RATE * dt / WHEELBASE_M   # curvature change per update
        self.curv += clamp(self.curv_target - self.curv, -step, step)

        # Motor commands persist in PyBullet, so only send them when they change.
        angles = self.wheel_angles(self.curv)
        if self._steer_cmd is None or max(abs(x - y) for x, y in zip(angles, self._steer_cmd)) > 1e-4:
            for name, angle in zip(("front_left", "front_right"), angles):
                self.m.position_control(f"{name}_steering_joint", angle, STEERING_FORCE, 1.2)
            self._steer_cmd = angles
        factors = self.speed_factors(self.curv)
        speeds = [self.forward_sign * self.speed * factors[w] for w in WHEELS]
        if self._wheel_cmd is None or max(abs(x - y) for x, y in zip(speeds, self._wheel_cmd)) > 1e-3:
            p.setJointMotorControlArray(
                self.m.body, self._wheel_ids, p.VELOCITY_CONTROL,
                targetVelocities=speeds, forces=[WHEEL_FORCE] * len(WHEELS))
            self._wheel_cmd = speeds


class Suspension:
    """Passive spring-damper applied as a joint force on each prismatic joint.

    q > 0 means the wheel has moved up towards the chassis (compression). A
    preload equal to the static corner load keeps the ride height near q = 0
    without ever locking the joint.
    """

    def __init__(self, model: RoverModel, gravity):
        self.m = model
        mass, mx, my = 0.0, 0.0, 0.0
        base_pos, base_orn = p.getBasePositionAndOrientation(model.body)
        inv_pos, inv_orn = p.invertTransform(base_pos, base_orn)
        unsprung = ("_suspension_carrier", "_control_arm", "_steering_knuckle", "_wheel")
        for name, index in model.links.items():
            if name.startswith(("front_", "rear_")) and name.endswith(unsprung):
                continue
            m_link = p.getDynamicsInfo(model.body, index)[0]
            if index < 0:
                com = base_pos      # base COM; its small z offset is irrelevant here
            else:
                com = p.getLinkState(model.body, index, computeForwardKinematics=True)[0]
            local, _ = p.multiplyTransforms(inv_pos, inv_orn, com, (0, 0, 0, 1))
            mass += m_link
            mx += m_link * local[0]
            my += m_link * local[1]
        x_com, y_com = mx / mass, my / mass
        front = clamp(0.5 + x_com / WHEELBASE_M, 0.2, 0.8)
        left = clamp(0.5 + y_com / TRACK_WIDTH_M, 0.2, 0.8)
        self.params = {}
        omega = 2 * math.pi * SUSPENSION_FREQ_HZ
        for wheel in WHEELS:
            share = (front if wheel.startswith("front") else 1 - front)
            share *= (left if wheel.endswith("left") else 1 - left)
            corner = mass * share
            k = corner * omega ** 2
            c = 2 * SUSPENSION_DAMPING_RATIO * math.sqrt(k * corner)
            self.params[wheel] = (k, c, corner * abs(gravity))
            # Release PyBullet's default joint motor so the spring can act.
            model.velocity_control(f"{wheel}_suspension_joint", 0.0, 0.0)
        self.sprung_mass = mass
        self._ids = [model.j(f"{w}_suspension_joint") for w in WHEELS]

    def update(self):
        # Joint torques are cleared after every step, so this must run every step.
        states = p.getJointStates(self.m.body, self._ids)
        forces = [clamp(-pre - k * st[0] - c * st[1], -SUSPENSION_MAX_FORCE, SUSPENSION_MAX_FORCE)
                  for (k, c, pre), st in zip(self.params.values(), states)]
        p.setJointMotorControlArray(self.m.body, self._ids, p.TORQUE_CONTROL, forces=forces)

    def positions(self):
        return {w: self.m.q(f"{w}_suspension_joint") for w in WHEELS}


# ===========================================================================
# Stability monitoring
# ===========================================================================

class StabilityMonitor:
    def __init__(self, model, height_at):
        self.m, self.height_at = model, height_at
        self.data = {}
        self.max_roll = self.max_pitch = 0.0
        self.unsafe_reason = None
        self.warnings = []
        self._bad_steps = 0
        self._need = max(2, round(0.1 / (TIME_STEP * MONITOR_DECIM)))
        self._wheel_links = {model.links[f"{w}_wheel"]: w for w in WHEELS}

    def update(self):
        pos, orn = p.getBasePositionAndOrientation(self.m.body)
        lin, ang = p.getBaseVelocity(self.m.body)
        roll, pitch, yaw = p.getEulerFromQuaternion(orn)
        contacts = {w: False for w in WHEELS}
        for c in p.getContactPoints(bodyA=self.m.body):
            if c[2] != self.m.body and c[3] in self._wheel_links:
                contacts[self._wheel_links[c[3]]] = True
        d = dict(pos=pos, yaw=yaw, roll=math.degrees(roll), pitch=math.degrees(pitch),
                 speed=math.hypot(lin[0], lin[1]), vz=lin[2],
                 ang=math.sqrt(sum(v * v for v in ang)), contacts=contacts,
                 clearance=pos[2] - float(self.height_at(pos[0], pos[1])))
        self.data = d
        self.max_roll = max(self.max_roll, abs(d["roll"]))
        self.max_pitch = max(self.max_pitch, abs(d["pitch"]))

        reason = None
        if max(abs(d["roll"]), abs(d["pitch"])) > STOP_TILT_DEG:
            reason = f"tilt roll={d['roll']:.1f} pitch={d['pitch']:.1f} deg"
        elif d["ang"] > STOP_ANG_VEL:
            reason = f"angular velocity {d['ang']:.2f} rad/s"
        elif abs(d["vz"]) > STOP_VERT_VEL:
            reason = f"vertical velocity {d['vz']:.2f} m/s"
        # Require 0.1 s of persistence to ignore single-step contact spikes.
        self._bad_steps = self._bad_steps + 1 if reason else 0
        if self._bad_steps >= self._need and self.unsafe_reason is None:
            self.unsafe_reason = reason
            self.warnings.append(reason)
            print(f"[SAFETY] WARNING: {reason}")

    def calm(self):
        d = self.data
        return bool(d) and d["speed"] < 0.04 and d["ang"] < 0.08 and abs(d["vz"]) < 0.03 \
            and max(abs(d["roll"]), abs(d["pitch"])) < WARN_TILT_DEG

    def report(self):
        d = self.data
        return (f"roll={d['roll']:.1f} pitch={d['pitch']:.1f} deg, speed={d['speed']:.2f} m/s, "
                f"vz={d['vz']:.2f}, ang={d['ang']:.2f}, chassis={d['clearance']:.2f} m, "
                f"wheels on ground={sum(d['contacts'].values())}/4")
