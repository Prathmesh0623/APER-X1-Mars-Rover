"""
APER-X1 Mars rover | Part 3 of 4 : arms, sampling, drill, tests and the mission
===============================================================================
Functionality in this file
    1. Robotic arm control - IK, collision check, fold / unfold (ArmController)
    2. Sample collection - grasp an object, place it in the sample bay (SampleCollector)
    3. Drill - slide out, drill, retract (Drill)
    4. Basic navigation with obstacle avoidance (Navigator)
    5. Subsystem tests - env, drive, suspension, steering, arms, mast, lidar,
       perception, drill, gps (Tests)
    6. Mission sequence - powered landing, forward / turn / backward, roaming,
       shutdown and summary (Mission)
    7. Test selector (run_tests)

Needs part 1 and part 2.
"""

from __future__ import annotations
import math
import random
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as p

from simulation.aper_part1_rover_base import (
    ARM_FOLDED, ARM_FORCE, ARM_PARTS, ARM_PREFIXES, ARM_SPEED, CORE_HALF,
    CORRIDOR_HALF_WIDTH, CRUISE_SPEED, DRILL_DEPLOY, DRILL_FEED, DRILL_FORCE,
    DRILL_SPIN, DRILL_STROKE, DRILL_TIME, DRILL_TIP_OFFSET, FINAL_WAYPOINT, FOREARM,
    GRIPPER_CLOSED, GRIPPER_OPEN, LANDING_SPEED, LIDAR_RANGE, LOOKAHEAD, MAST_SPEED,
    MissionAbort, REQUIRED_CLEAR, ROAM_RADIUS, ROAM_TIMEOUT, RoverModel,
    SAMPLE_LEDGE_HEIGHT, SHOULDER_HEIGHT, SLOW_SPEED, TIME_STEP, TOOL_LENGTH, UPPER_ARM,
    WAYPOINTS, WAYPOINT_TOLERANCE, WHEELBASE_M, WHEELS, clamp, wrap_angle,
)
from simulation.aper_part2_sensing_sim import Perception, Sim


# ===========================================================================
# Robotic arms: planning (separate ghost client), motion and grasping
# ===========================================================================

class ArmController:
    def __init__(self, sim: Sim):
        self.sim, self.m = sim, sim.model
        self._mounts, self._urdf_root, self._others = {}, None, {}
        # A second, physics-free copy of the rover is used only to test poses,
        # so the real rover is never teleported.
        self.ghost_cid = p.connect(p.DIRECT)
        body = p.loadURDF(str(sim.urdf_path), useFixedBase=True,
                          flags=p.URDF_USE_INERTIA_FROM_FILE,
                          physicsClientId=self.ghost_cid)
        self.ghost = RoverModel(body, self.ghost_cid)

    def close(self):
        if p.isConnected(self.ghost_cid):
            p.disconnect(self.ghost_cid)

    def joint_names(self, arm):
        return [f"{arm}_{part}_joint" for part in ARM_PARTS]

    def angles(self, arm):
        return [self.m.q(n) for n in self.joint_names(arm)]

    def mount_frame(self, arm):
        """Pose of the arm base joint frame in the rover frame (no yaw applied)."""
        if arm not in self._mounts:
            info = self.m.info[self.m.j(f"{arm}_arm_base_rotation_joint")]
            # Read from the URDF: p.getJointInfo reports offsets relative to the parent COM.
            if self._urdf_root is None:
                self._urdf_root = ET.parse(self.sim.urdf_path).getroot()
            origin = self._urdf_root.find(f"joint[@name='{info[1].decode()}']/origin")
            xyz = [float(v) for v in origin.get("xyz").split()]
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
            self._mounts[arm] = (xyz, rpy[2])
        return self._mounts[arm]

    def solve_ik(self, arm, target_base, pitch):
        """Analytic IK. target_base is in the rover frame; pitch is positive down."""
        (mx, my, mz), mount_yaw = self.mount_frame(arm)
        dx, dy = target_base[0] - mx, target_base[1] - my
        c, s = math.cos(mount_yaw), math.sin(mount_yaw)
        x, y = c * dx + s * dy, -s * dx + c * dy
        z = target_base[2] - mz - SHOULDER_HEIGHT
        yaw, reach = math.atan2(y, x), math.hypot(x, y)
        u = reach - TOOL_LENGTH * math.cos(pitch)
        v = -(z + TOOL_LENGTH * math.sin(pitch))        # down positive
        cos_e = (u * u + v * v - UPPER_ARM ** 2 - FOREARM ** 2) / (2 * UPPER_ARM * FOREARM)
        if abs(cos_e) > 1.0:
            return []
        solutions = []
        for elbow in (math.acos(cos_e), -math.acos(cos_e)):
            shoulder = math.atan2(v, u) - math.atan2(FOREARM * math.sin(elbow),
                                                     UPPER_ARM + FOREARM * math.cos(elbow))
            q = [yaw, wrap_angle(shoulder), elbow, wrap_angle(pitch - shoulder - elbow)]
            # The base joint is continuous: take the turn nearest the current angle.
            q[0] += 2 * math.pi * round((self.angles(arm)[0] - q[0]) / (2 * math.pi))
            if all(self.m.limits(n)[0] <= a <= self.m.limits(n)[1]
                   for n, a in zip(self.joint_names(arm), q)):
                solutions.append(q)
        return solutions

    def _sync_ghost(self):
        for name, j in self.m.joints.items():
            if self.m.info[j][2] != p.JOINT_FIXED:
                p.resetJointState(self.ghost.body, self.ghost.joints[name], self.m.q(name),
                                  physicsClientId=self.ghost_cid)

    def path_problem(self, arm, start, goal):
        """Return a description of the first collision on a joint path, or None."""
        self._sync_ghost()
        g, cid = self.ghost, self.ghost_cid
        names = [f"{arm}_{n}" for n in ("upper_arm_link", "forearm_link", "arm_wrist_link",
                                         "gripper_palm_link", "gripper_left_finger",
                                         "gripper_right_finger")]
        idx = [g.links[n] for n in names]
        if arm not in self._others:
            self._others[arm] = {i for n, i in g.links.items() if not n.startswith(f"{arm}_")
                                 and p.getCollisionShapeData(g.body, i, physicsClientId=cid)}
        base_idx = g.links[f"{arm}_arm_base_link"]
        forbidden = []
        for k in range(len(idx)):
            f = set(self._others[arm])
            if k >= 1:
                f.add(base_idx)
            if k >= 2:
                f.add(idx[0])
            forbidden.append(sorted(f))
        base_pos, base_orn = self.m.base_pose()
        steps = max(2, int(max(abs(a - b) for a, b in zip(start, goal)) / 0.12) + 1)
        joint_ids = [g.joints[n] for n in self.joint_names(arm)]
        for k in range(1, steps + 1):
            f = k / steps
            for jid, s0, g0 in zip(joint_ids, start, goal):
                p.resetJointState(g.body, jid, s0 + f * (g0 - s0), physicsClientId=cid)
            p.performCollisionDetection(physicsClientId=cid)
            for name, i, bad in zip(names, idx, forbidden):
                for j in bad:
                    if p.getClosestPoints(g.body, g.body, 0.005, linkIndexA=i, linkIndexB=j,
                                          physicsClientId=cid):
                        other = next(n for n, v in g.links.items() if v == j)
                        return f"{name} would hit {other}"
            for name in names[:3]:       # ground clearance of the non-tool links
                local, _ = g.link_pose(name)
                world, _ = p.multiplyTransforms(base_pos, base_orn, local, (0, 0, 0, 1))
                if world[2] - float(self.sim.height_at(world[0], world[1])) < 0.05:
                    return f"{name} would hit the ground"
        return None

    def move(self, arm, goal, check=True, tolerance=0.07):
        """Smooth joint-space motion; verifies the joints actually arrived."""
        start = self.angles(arm)
        if check:
            problem = self.path_problem(arm, start, goal)
            if problem:
                print(f"[ARM {arm}] Motion refused: {problem}")
                return False
        duration = max(0.3, max(abs(g - s) for s, g in zip(start, goal)) / ARM_SPEED * 1.4)
        steps = int(duration / TIME_STEP)
        names = self.joint_names(arm)
        for k in range(1, steps + 1):
            f = k / steps
            f = f * f * (3 - 2 * f)
            self.m.position_control_many(
                names, [s0 + f * (g0 - s0) for s0, g0 in zip(start, goal)], ARM_FORCE)
            self.sim.step()
        arrived = self.sim.run_until(lambda: max(
            abs(g - q) for g, q in zip(goal, self.angles(arm))) < tolerance, 2.0)
        if not arrived:
            errors = [round(g - q, 3) for g, q in zip(goal, self.angles(arm))]
            print(f"[ARM {arm}] Joints did not reach the target, error={errors}")
        return arrived

    def fold_together(self, on_step=None):
        """Fold all four arms at the same time (used during the descent)."""
        starts = {a: self.angles(a) for a in ARM_PREFIXES}
        for a, start in starts.items():
            problem = self.path_problem(a, start, ARM_FOLDED)
            if problem:
                print(f"[ARM {a}] Fold refused: {problem}")
                return False
        duration = max(abs(g - s) for q in starts.values()
                       for s, g in zip(q, ARM_FOLDED)) / ARM_SPEED * 1.4
        steps = max(1, int(duration / TIME_STEP))
        for k in range(1, steps + 1):
            f = k / steps
            f = f * f * (3 - 2 * f)
            for a, start in starts.items():
                self.m.position_control_many(
                    self.joint_names(a),
                    [s0 + f * (g0 - s0) for s0, g0 in zip(start, ARM_FOLDED)], ARM_FORCE)
            if on_step:
                on_step()
            self.sim.step()
        return True

    # Individual joint commands ------------------------------------------------
    def _move_one(self, arm, index, angle):
        goal = self.angles(arm)
        goal[index] = angle
        self.sim.arm_state[arm] = "deployed"
        return self.move(arm, goal)

    def rotate_base(self, arm, angle):
        return self._move_one(arm, 0, angle)

    def move_shoulder(self, arm, angle):
        return self._move_one(arm, 1, angle)

    def move_elbow(self, arm, angle):
        return self._move_one(arm, 2, angle)

    def move_wrist(self, arm, angle):
        return self._move_one(arm, 3, angle)

    def hold(self, arm):
        for i, name in enumerate(self.joint_names(arm)):
            self.m.position_control(name, self.m.q(name), ARM_FORCE[i], ARM_SPEED)

    def open_gripper(self, arm):
        self.sim.set_gripper(arm, GRIPPER_OPEN)
        self.sim.run(0.5)

    def close_gripper(self, arm):
        self.sim.set_gripper(arm, GRIPPER_CLOSED)
        self.sim.run(0.7)

    def fold(self, arm):
        target = list(ARM_FOLDED)
        target[0] = 2 * math.pi * round(self.angles(arm)[0] / (2 * math.pi))
        self.sim.set_gripper(arm, GRIPPER_CLOSED)
        # Lift first, then turn the base, then tuck: keeps the tool high.
        now = self.angles(arm)
        ok = True
        if abs(wrap_angle(now[0])) > 0.1:
            raised = [now[0], -1.2, 1.4, now[3]]
            ok = self.move(arm, raised) and self.move(arm, [target[0], -1.2, 1.4, now[3]])
        ok = ok and self.move(arm, target)
        self.sim.arm_state[arm] = "folded" if ok else "fault"
        return ok

    def fold_all(self):
        results = [self.fold(a) for a in ARM_PREFIXES]
        return all(results)

    def all_folded(self, tolerance=0.1):
        for a in ARM_PREFIXES:
            q = self.angles(a)
            errors = [abs(wrap_angle(q[0]))] + [abs(x - y) for x, y in zip(q[1:], ARM_FOLDED[1:])]
            if max(errors) > tolerance:
                return False
        return True


class SampleCollector:
    """Pick a small rock with the rear-left arm and put it in the sample bay."""

    SIZE = 0.08
    DRAWER_OPEN = 0.45

    def __init__(self, sim: Sim, arms: ArmController, arm="rl", from_tray=False):
        self.sim, self.arms, self.m = sim, arms, sim.model
        self.ARM, self.from_tray = arm, from_tray
        self.rock = self.ledge = None
        self.ground_reachable = False
        self.bay_y = 0.09 if arm in ("fl", "rl") else -0.09   # each arm drops on its own side

    def to_base(self, world):
        pos, orn = self.m.base_pose()
        inv_p, inv_q = p.invertTransform(pos, orn)
        return p.multiplyTransforms(inv_p, inv_q, world, (0, 0, 0, 1))[0]

    def _solution(self, target_base, pitches=(1.57, 1.35, 1.15)):
        for pitch in pitches:
            for q in self.arms.solve_ik(self.ARM, target_base, pitch):
                if q[2] > 0:       # elbow-up posture
                    return q, pitch
        return None, None

    def _choose_site(self, ledge_height):
        """Find a reachable, collision-free sample position beside the arm.

        ledge_height = 0 asks whether a rock lying on the ground is reachable.
        """
        pos, orn = self.m.base_pose()
        (mx, my, _), _ = self.arms.mount_frame(self.ARM)
        for radius in (0.34, 0.30, 0.40, 0.26):
            for heading in (180, 165, 150, 195):
                local = (mx + radius * math.cos(math.radians(heading)),
                         my + radius * math.sin(math.radians(heading)), 0.0)
                world, _ = p.multiplyTransforms(pos, orn, local, (0, 0, 0, 1))
                hit = p.rayTest((world[0], world[1], pos[2] + 0.2),
                                (world[0], world[1], pos[2] - 2.0))[0]
                if hit[0] < 0 or hit[0] == self.m.body or hit[4][2] < 0.9:
                    continue
                centre = (world[0], world[1], hit[3][2] + ledge_height + self.SIZE / 2)
                grasp = self.to_base((centre[0], centre[1], centre[2] + 0.012))
                q, _ = self._solution(grasp)
                if q and not self.arms.path_problem(self.ARM, ARM_FOLDED, q):
                    return centre, math.radians(heading)
        return None, None

    def _spawn_sample(self, centre, heading):
        yaw = p.getEulerFromQuaternion(self.m.base_pose()[1])[2]
        orn = p.getQuaternionFromEuler((0, 0, yaw + heading))

        def box(mass, half, position, rgba):
            return p.createMultiBody(
                mass, p.createCollisionShape(p.GEOM_BOX, halfExtents=half),
                p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba),
                position, orn)

        top = centre[2] - self.SIZE / 2
        self.ledge = box(0.0, [0.05, 0.05, SAMPLE_LEDGE_HEIGHT / 2],
                         (centre[0], centre[1], top - SAMPLE_LEDGE_HEIGHT / 2),
                         [0.45, 0.25, 0.15, 1])
        self.rock = box(0.1, [self.SIZE / 2] * 3,
                        (centre[0], centre[1], centre[2] + 0.005), [0.85, 0.45, 0.2, 1])
        p.changeDynamics(self.rock, -1, lateralFriction=1.2, rollingFriction=0.01,
                         spinningFriction=0.01)

    def _load_tray(self):
        """Put a simulated drill core on the tray (PyBullet cannot cut real soil)."""
        pos, orn = self.m.link_pose("drill_tray")
        centre, _ = p.multiplyTransforms(pos, orn, (0, 0, CORE_HALF[2] + 0.004), (0, 0, 0, 1))
        (mx, my, _), _ = self.arms.mount_frame(self.ARM)
        local = self.to_base(centre)
        yaw = p.getEulerFromQuaternion(self.m.base_pose()[1])[2]
        heading = math.atan2(local[1] - my, local[0] - mx)
        self.rock = p.createMultiBody(
            0.1, p.createCollisionShape(p.GEOM_BOX, halfExtents=CORE_HALF),
            p.createVisualShape(p.GEOM_BOX, halfExtents=CORE_HALF,
                                rgbaColor=[0.6, 0.3, 0.15, 1]),
            centre, p.getQuaternionFromEuler((0, 0, yaw + heading)))
        p.changeDynamics(self.rock, -1, lateralFriction=1.2, rollingFriction=0.01,
                         spinningFriction=0.01)

    def _cartesian(self, start, goal, pitch, segments=3):
        for k in range(1, segments + 1):
            point = [s + (g - s) * k / segments for s, g in zip(start, goal)]
            q, _ = self._solution(point, (pitch,))
            if not q or not self.arms.move(self.ARM, q, tolerance=0.05):
                return False
        return True

    def _finger_contacts(self):
        return [bool(p.getContactPoints(bodyA=self.m.body, bodyB=self.rock,
                                        linkIndexA=self.m.links[f"{self.ARM}_gripper_{s}_finger"]))
                for s in ("left", "right")]

    def _drawer(self, position):
        self.m.position_control("sample_bay_slide_joint", position, 80.0, 0.35)
        return self.sim.run_until(
            lambda: abs(self.m.q("sample_bay_slide_joint") - position) < 0.02, 6.0)

    def collect(self):
        arm, sim = self.ARM, self.sim
        constraint = None
        if not sim.brake_and_settle():
            return False, "rover did not settle"
        sim.cameras.active_arm = arm
        if self.from_tray:
            self._load_tray()
        else:
            self.ground_reachable = self._choose_site(0.0)[0] is not None
            print(f"[ARM {arm}] Rock lying on the ground reachable: {self.ground_reachable}")
            centre, heading = self._choose_site(SAMPLE_LEDGE_HEIGHT)
            if centre is None:
                return False, "no reachable collection site beside the rover"
            # Sample and ledge are test objects placed by this script, not terrain rocks.
            self._spawn_sample(centre, heading)
        sim.run(0.6)
        sim.arm_state[arm] = "collecting"
        try:
            if not self._drawer(self.DRAWER_OPEN):
                return False, "sample drawer did not open"
            rock_pos = p.getBasePositionAndOrientation(self.rock)[0]
            grasp = list(self.to_base((rock_pos[0], rock_pos[1], rock_pos[2] + 0.012)))
            above = [grasp[0], grasp[1], grasp[2] + 0.18]
            q_above, pitch = self._solution(above)
            if not q_above or not self._solution(grasp, (pitch,))[0]:
                return False, "rock is outside the arm's reachable workspace"
            self.arms.open_gripper(arm)
            if not self.arms.move(arm, q_above):
                return False, "could not move above the rock"
            if not self._cartesian(above, grasp, pitch):
                return False, "could not lower the gripper onto the rock"
            self.arms.close_gripper(arm)
            contacts = self._finger_contacts()
            if not all(contacts):
                return False, f"grasp failed, finger contacts left/right={contacts}"

            # Both fingers touch: lock the *current* relative pose (nothing is moved).
            palm_pos, palm_orn = self.m.link_pose(f"{arm}_gripper_palm_link")
            rock_pos, rock_orn = p.getBasePositionAndOrientation(self.rock)
            state = p.getLinkState(self.m.body, self.m.links[f"{arm}_gripper_palm_link"],
                                   computeForwardKinematics=True)
            inv_p, inv_q = p.invertTransform(state[0], state[1])   # palm COM frame
            rel_p, rel_q = p.multiplyTransforms(inv_p, inv_q, rock_pos, rock_orn)
            constraint = p.createConstraint(
                self.m.body, self.m.links[f"{arm}_gripper_palm_link"], self.rock, -1,
                p.JOINT_FIXED, (0, 0, 0), rel_p, (0, 0, 0),
                parentFrameOrientation=rel_q)
            p.changeConstraint(constraint, maxForce=20)
            start_z = rock_pos[2]
            if not self._cartesian(grasp, above, pitch):
                return False, "could not lift the rock"
            sim.run(0.3)
            lifted = p.getBasePositionAndOrientation(self.rock)[0][2] - start_z
            if lifted < 0.10:
                return False, f"rock was not held (rose only {lifted:.2f} m)"
            print(f"[ARM {arm}] Grasp verified: two-finger contact, lifted {lifted:.2f} m "
                  "(constraint-assisted).")

            # Carry high, then lower over the exposed rear part of the open drawer.
            q_now = self.arms.angles(arm)
            carry = [q_now[0], -0.9, 1.5, wrap_angle(1.57 - 0.6)]
            if not self.arms.move(arm, carry):
                return False, "could not raise to carry height"
            high, release = (-0.96, self.bay_y, -0.08), (-0.96, self.bay_y, -0.28)
            q_high, pitch = self._solution(high)
            if not q_high:
                return False, "sample bay is unreachable"
            if not self.arms.move(arm, [q_high[0]] + carry[1:]) or \
                    not self.arms.move(arm, q_high):
                return False, "could not move over the sample bay"
            if not self._cartesian(high, release, pitch, 4):
                return False, "could not lower into the sample bay"
            p.removeConstraint(constraint)
            constraint = None
            self.arms.open_gripper(arm)
            if not self._cartesian(release, high, pitch, 3):
                return False, "could not leave the sample bay"
            sim.run(0.5)
            if not self._in_drawer():
                return False, "released rock is not inside the sample bay"
            if self.from_tray:
                note = " (simulated drill core taken from the drill tray)"
            else:
                note = "" if self.ground_reachable else \
                    " (from a test ledge; a rock on the ground is out of reach)"
            return True, "sample grasped, carried and released into the sample bay" + note
        finally:
            if sim.monitor.unsafe_reason is None and p.isConnected():
                if constraint is not None:
                    p.removeConstraint(constraint)
                    self.arms.open_gripper(arm)
                folded = self.arms.fold(arm)
                if not folded:
                    print(f"[ARM {arm}] Could not return to the folded pose.")
                self._drawer(0.0)
                if self.ledge is not None:
                    p.removeBody(self.ledge)  # remove the fixture before driving

    def _in_drawer(self):
        drawer_pos, drawer_orn = self.m.link_pose("sample_bay_drawer")
        inv_p, inv_q = p.invertTransform(drawer_pos, drawer_orn)
        rock = p.getBasePositionAndOrientation(self.rock)[0]
        local = p.multiplyTransforms(inv_p, inv_q, rock, (0, 0, 0, 1))[0]
        return abs(local[0]) < 0.28 and abs(local[1]) < 0.18 and -0.02 < local[2] < 0.20


# ===========================================================================
# Drilling
# ===========================================================================

class Drill:
    def __init__(self, sim: Sim):
        self.sim, self.m = sim, sim.model

    def extension(self):
        return self.m.q("drill_extension_joint")

    def contact_force(self):
        hits = p.getContactPoints(bodyA=self.m.body, linkIndexA=self.m.links["drill_bit"])
        return sum(c[9] for c in hits if c[2] != self.m.body)

    def retract(self):
        self.m.velocity_control("drill_spin_joint", 0.0, 5.0)
        self.m.position_control("drill_extension_joint", 0.0, 50.0, 0.25)
        ok = self.sim.run_until(lambda: self.extension() < 0.005, 10.0)
        self.sim.drill_state = "retracted" if ok else "RETRACT FAULT"
        return ok

    def deploy(self, distance):
        """Slide the drill assembly out of (or back into) the rover side."""
        self.m.position_control("drill_deploy_joint", distance, 80.0, 0.45)
        ok = self.sim.run_until(
            lambda: abs(self.m.q("drill_deploy_joint") - distance) < 0.01, 12.0)
        if not ok:
            self.sim.drill_state = "DEPLOY FAULT"
        return ok

    def operate(self, arms: ArmController):
        sim = self.sim
        if not sim.brake_and_settle():
            return False, "rover did not settle before drilling"
        if not arms.all_folded():
            return False, "arms are not folded"
        sim.drill_state = "sliding out"
        if not self.deploy(DRILL_DEPLOY):
            return False, "drill did not slide out"
        sim.run(0.4)
        mount, _ = self.m.link_pose("drill_housing")
        hit = p.rayTest((mount[0], mount[1], mount[2] - DRILL_TIP_OFFSET - 0.01),
                        (mount[0], mount[1], mount[2] - 1.0))[0]
        if hit[0] < 0:
            return False, "no surface detected below the drill"
        gap = mount[2] - DRILL_TIP_OFFSET - hit[3][2]
        if gap > DRILL_STROKE:
            return False, f"surface is {gap:.2f} m below the bit; stroke is {DRILL_STROKE} m"
        print(f"[DRILL] Surface gap {gap:.3f} m. Extending...")

        self.m.velocity_control("drill_spin_joint", DRILL_SPIN, 4.0)
        command, touched, contact_steps = 0.0, None, 0
        sim.drill_state = "extending"
        while command < DRILL_STROKE:
            command = min(DRILL_STROKE, command + DRILL_FEED * TIME_STEP)
            self.m.position_control("drill_extension_joint", command, DRILL_FORCE, 0.1)
            sim.step()
            contact_steps = contact_steps + 1 if self.contact_force() > 1.0 else 0
            if contact_steps >= 12:
                touched = self.extension()
                break
        if touched is None:
            sim.run(0.5)
            if self.contact_force() <= 1.0:
                self.retract()
                return False, "full stroke reached without physical contact"
            touched = self.extension()

        sim.drill_state = "drilling"
        self.m.position_control("drill_extension_joint", min(DRILL_STROKE, touched + 0.02),
                                DRILL_FORCE, DRILL_FEED)
        steps, in_contact, peak = int(DRILL_TIME / TIME_STEP), 0, 0.0
        for _ in range(steps):
            sim.step()
            force = self.contact_force()
            peak = max(peak, force)
            in_contact += force > 0.5
        ratio = in_contact / steps
        spin = abs(self.m.qd("drill_spin_joint"))
        feed = self.extension() - touched
        if not self.retract():
            return False, "drill did not retract"
        detail = (f"contact at {touched:.3f} m extension, in contact {ratio:.0%} of the time, "
                  f"peak {peak:.1f} N, spin {spin:.1f} rad/s, extra feed {feed * 1000:.1f} mm "
                  "(rigid ground: no material is removed)")
        if ratio < 0.7 or spin < 0.5 * DRILL_SPIN:
            return False, "contact or rotation not sustained: " + detail
        return True, detail


# ===========================================================================
# Navigation
# ===========================================================================

class Navigator:
    def __init__(self, sim: Sim, arms: ArmController):
        self.sim, self.arms, self.drive = sim, arms, sim.drive
        self.avoidances = 0

    def clear_distance(self, curvature, direction=1):
        """Distance the swept rover footprint can travel before a measured hazard."""
        hazards = self.sim.perception.hazard_points()
        if not len(hazards):
            return LOOKAHEAD
        d = self.sim.monitor.data
        x, y, yaw = d["pos"][0], d["pos"][1], d["yaw"]
        half = WHEELBASE_M / 2
        rx, ry = x - half * math.cos(yaw), y - half * math.sin(yaw)
        near = hazards[np.hypot(*(hazards - (x, y)).T) < LOOKAHEAD + 2.0]
        travelled, ds = 0.0, 0.15
        while travelled < LOOKAHEAD:
            yaw += direction * curvature * ds
            rx += direction * math.cos(yaw) * ds
            ry += direction * math.sin(yaw) * ds
            travelled += ds
            c, s = math.cos(yaw), math.sin(yaw)
            rel = (near - (rx, ry)) @ np.array([[c, -s], [s, c]])
            lead = (rel[:, 0] > WHEELBASE_M / 2) & (rel[:, 0] < WHEELBASE_M + 0.35) \
                if direction > 0 else (rel[:, 0] < WHEELBASE_M / 2) & (rel[:, 0] > -0.35)
            if np.any(lead & (np.abs(rel[:, 1]) < CORRIDOR_HALF_WIDTH)):
                return travelled
        return LOOKAHEAD

    def initial_scan(self):
        self.sim.status = "scanning"
        self.sim.mast_spin()
        self.sim.auto_lidar = True
        self.sim.run(2 * math.pi / MAST_SPEED + 0.3)

    def reverse(self, distance=1.0):
        """Back away, only while the measured area behind stays clear."""
        sim = self.sim
        sim.brake_and_settle()
        self.drive.set_curvature(0.0)
        if self.clear_distance(0.0, -1) < distance + 0.3:
            return False
        start = np.array(sim.monitor.data["pos"][:2])
        self.drive.drive_backward()
        done = sim.run_until(lambda: np.linalg.norm(
            np.array(sim.monitor.data["pos"][:2]) - start) >= distance
            or self.clear_distance(0.0, -1) < 0.5, 12.0)
        sim.brake_and_settle()
        return done

    def go_to(self, goal, timeout=90.0):
        sim = self.sim
        if not self.arms.all_folded() or sim.model.q("drill_extension_joint") > 0.01 \
                or sim.model.q("drill_deploy_joint") > 0.02:
            return False, "arms or drill not stowed; refusing to drive"
        sim.mast_spin()
        sim.auto_lidar = True
        start_time = sim.now
        best, best_time, retries = math.inf, sim.now, 0
        avoiding = False
        while sim.now - start_time < timeout:
            d = sim.monitor.data
            dx, dy = goal[0] - d["pos"][0], goal[1] - d["pos"][1]
            dist = math.hypot(dx, dy)
            if dist < WAYPOINT_TOLERANCE:
                sim.brake_and_settle()
                self.drive.set_curvature(0.0)
                return True, f"reached within {dist:.2f} m"
            if dist < best - 0.3:
                best, best_time = dist, sim.now
            error = wrap_angle(math.atan2(dy, dx) - d["yaw"])
            desired = clamp(2 * math.sin(error) / max(dist, 1.5),
                            -self.drive.max_curv, self.drive.max_curv)
            if abs(error) > math.pi / 2:
                desired = math.copysign(self.drive.max_curv, error)

            candidates = np.linspace(-self.drive.max_curv, self.drive.max_curv, 11).tolist()
            candidates.append(desired)
            scored = [(self.clear_distance(k), k) for k in candidates]
            need = min(REQUIRED_CLEAR, max(0.8, dist))
            safe = [(abs(k - desired) - 0.03 * free, k, free) for free, k in scored if free >= need]
            too_steep = sim.ground.get("traversable") is False and abs(error) < 0.3
            if not safe or too_steep or sim.now - best_time > 30.0:
                sim.status = "path blocked - reassessing"
                sim.brake_and_settle()
                if retries >= 2:
                    return False, "no safe route found; rover stopped"
                retries += 1
                sim.run(math.pi / MAST_SPEED)
                if not self.reverse():
                    return False, "blocked ahead and reversing is not safe"
                best_time = sim.now
                continue
            _, curvature, free = min(safe)
            if abs(curvature - desired) > 0.06:
                if not avoiding:
                    self.avoidances += 1
                avoiding = True
                sim.status = "avoiding obstacle"
            else:
                avoiding = False
                sim.status = "navigating"
            near = sim.obstacle_list[0] if sim.obstacle_list else None
            slow = (free < LOOKAHEAD or (near and near["distance"] < 2.5)
                    or sim.ground.get("surface") in ("uneven", "sloped", "steep")
                    or max(abs(d["roll"]), abs(d["pitch"])) > 10 or dist < 1.8)
            self.drive.set_curvature(curvature)
            self.drive.drive_forward(SLOW_SPEED if slow else CRUISE_SPEED)
            sim.run(0.25)
        sim.brake_and_settle()
        return False, "waypoint timeout"


# ===========================================================================
# Subsystem tests
# ===========================================================================

class Tests:
    def __init__(self, sim, arms):
        self.sim, self.arms, self.m, self.drive = sim, arms, sim.model, sim.drive

    def environment(self):
        sim = self.sim
        with_collision = sum(
            1 for i in range(p.getNumBodies())
            if p.getCollisionShapeData(p.getBodyUniqueId(i), -1))
        errors, hits = [], 0
        for x, y in [(-8, -8), (-4, 6), (5, -5), (9, 9), (12, -3), (-12, 2)]:
            hit = p.rayTest((x, y, 30), (x, y, -30))[0]
            if hit[0] >= 0 and hit[0] != self.m.body:
                hits += 1
                errors.append(abs(hit[3][2] - float(sim.height_at(x, y))))
        median = float(np.median(errors)) if errors else math.inf
        ok = hits == 6 and median < 0.15
        return ok, (f"{p.getNumBodies()} bodies ({with_collision} with base collision), "
                    f"{hits}/6 ground rays hit, median height error {median:.3f} m")

    def calibrate_direction(self):
        sim = self.sim
        d0 = sim.monitor.data
        start, yaw = np.array(d0["pos"][:2]), d0["yaw"]
        self.drive.forward_sign = 1.0
        self.drive.set_wheel_speed(2.0)
        sim.run(1.0)
        sim.brake_and_settle()
        moved = float(np.dot(np.array(sim.monitor.data["pos"][:2]) - start,
                             (math.cos(yaw), math.sin(yaw))))
        if abs(moved) < 0.05:
            return False, f"rover barely moved ({moved:.3f} m)"
        self.drive.forward_sign = math.copysign(1.0, moved)
        self.drive.set_wheel_speed(-2.0)
        sim.run(1.0)
        sim.brake_and_settle()
        return True, (f"forward = {'positive' if moved > 0 else 'negative'} wheel velocity "
                      f"(moved {moved:+.2f} m)")

    def _leg(self, speed, seconds):
        """Drive, brake, and measure the worst attitude during the whole leg."""
        sim = self.sim
        d = sim.monitor.data
        start, yaw, pitch0 = np.array(d["pos"][:2]), d["yaw"], d["pitch"]
        worst, wheels_down, samples = 0.0, 0, 0
        self.drive.set_wheel_speed(speed)
        for k in range(int((seconds + 3.0) / TIME_STEP)):
            if k == int(seconds / TIME_STEP):
                self.drive.stop_rover()
            sim.step()
            worst = max(worst, abs(sim.monitor.data["pitch"] - pitch0))
            wheels_down += sum(sim.monitor.data["contacts"].values())
            samples += 4
        moved = float(np.dot(np.array(sim.monitor.data["pos"][:2]) - start,
                             (math.cos(yaw), math.sin(yaw))))
        return moved, worst, wheels_down / samples

    def driving(self):
        ok_all, notes = True, []
        for label, speed in (("forward", CRUISE_SPEED), ("backward", -CRUISE_SPEED),
                             ("forward-to-stop", SLOW_SPEED)):
            moved, pitch, contact = self._leg(speed, 3.0)
            limit = 6.0 if self.sim.args.flat else 15.0
            ok = moved * speed > 0 and abs(moved) > 0.3 and pitch < limit and contact > 0.75
            ok_all &= ok
            notes.append(f"{label} {moved:+.2f} m, pitch change {pitch:.1f} deg, "
                         f"contact {contact:.0%}")
        return ok_all, "; ".join(notes)

    def suspension(self):
        """Drive each side over a low static bump and measure joint travel."""
        sim = self.sim
        self.drive.set_curvature(0.0)
        sim.brake_and_settle()
        rest = sim.suspension.positions()
        notes, ok_all = [f"rest cm {[round(v * 100, 1) for v in rest.values()]}"], True
        ok_all &= all(abs(v) < 0.07 for v in rest.values())
        for side in ("left", "right"):
            d = sim.monitor.data
            yaw = d["yaw"]
            local = (1.15, 0.9 if side == "left" else -0.9)
            x = d["pos"][0] + local[0] * math.cos(yaw) - local[1] * math.sin(yaw)
            y = d["pos"][1] + local[0] * math.sin(yaw) + local[1] * math.cos(yaw)
            half = [0.10, 0.18, 0.03]
            bump = p.createMultiBody(
                0.0, p.createCollisionShape(p.GEOM_BOX, halfExtents=half),
                p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[1, 0.8, 0.1, 1]),
                (x, y, float(sim.height_at(x, y)) + 0.02),
                p.getQuaternionFromEuler((0, 0, yaw)))
            travel = {w: [math.inf, -math.inf] for w in WHEELS}
            self.drive.set_wheel_speed(SLOW_SPEED)
            for k in range(int(10.0 / TIME_STEP)):
                if k == int(7.0 / TIME_STEP):
                    self.drive.stop_rover()
                sim.step()
                for w, q in sim.suspension.positions().items():
                    travel[w] = [min(travel[w][0], q), max(travel[w][1], q)]
            p.removeBody(bump)
            span = {w: t[1] - t[0] for w, t in travel.items()}
            front, rear = span[f"front_{side}"], span[f"rear_{side}"]
            ok = front > 0.008 and rear > 0.008
            ok_all &= ok
            notes.append(f"{side} bump travel front {front * 100:.1f} cm, rear {rear * 100:.1f} cm")
            sim.brake_and_settle()
        return ok_all, "; ".join(notes)

    def steering(self):
        sim = self.sim
        notes, ok_all = [], True
        for label, sign in (("left", 1), ("right", -1)):
            sim.brake_and_settle()
            self.drive.set_curvature(sign * self.drive.max_curv)
            sim.run(1.5)                                   # stationary steering
            left = self.m.q("front_left_steering_joint")
            right = self.m.q("front_right_steering_joint")
            inner, outer = (left, right) if sign > 0 else (right, left)
            start_yaw, turned = sim.monitor.data["yaw"], [0.0, sim.monitor.data["yaw"]]
            self.drive.drive_forward(SLOW_SPEED)

            def quarter_turn():
                yaw = sim.monitor.data["yaw"]
                turned[0] += wrap_angle(yaw - turned[1])
                turned[1] = yaw
                return abs(turned[0]) >= math.pi / 2

            done = sim.run_until(quarter_turn, 45.0)
            sim.brake_and_settle()
            ok = done and abs(inner) > abs(outer) > 0.1 and turned[0] * sign > 0
            ok_all &= ok
            notes.append(f"{label}: inner {math.degrees(abs(inner)):.1f} / outer "
                         f"{math.degrees(abs(outer)):.1f} deg, turned "
                         f"{math.degrees(turned[0]):+.0f} deg from "
                         f"{math.degrees(start_yaw):.0f}")
        self.drive.set_curvature(0.0)
        sim.run(1.5)
        centred = max(abs(self.m.q("front_left_steering_joint")),
                      abs(self.m.q("front_right_steering_joint"))) < 0.04
        return ok_all and centred, "; ".join(notes) + f"; returned to centre={centred}"

    def arm_motion(self):
        arms = self.arms
        self.sim.brake_and_settle()
        if not arms.fold_all():
            return False, "not all arms could fold"
        others = {a: arms.angles(a) for a in ARM_PREFIXES if a != "fr"}
        ok = arms.move_shoulder("fr", -0.9) and arms.rotate_base("fr", -0.4) \
            and arms.move_elbow("fr", 1.6) and arms.move_wrist("fr", -0.5)
        arms.open_gripper("fr")
        opened = self.m.q("fr_gripper_left_joint")
        arms.close_gripper("fr")
        closed = self.m.q("fr_gripper_left_joint")
        drift = max(abs(a - b) for name, q in others.items()
                    for a, b in zip(q, arms.angles(name)))
        folded = arms.fold("fr")
        ok = ok and folded and opened > 0.03 and closed < 0.01 and drift < 0.08
        return ok, (f"gripper {opened:.3f}->{closed:.3f} m, other arms drift "
                    f"{drift:.3f} rad, refolded={folded}")

    def mast(self):
        sim = self.sim
        sim.mast_spin()
        start = self.m.q("sensor_mast_rotation_joint")
        _, orn0 = self.m.link_pose("lidar_sensor")
        sim.run(1.0)
        _, orn1 = self.m.link_pose("lidar_sensor")
        sim.run(2 * math.pi / MAST_SPEED)
        turned = self.m.q("sensor_mast_rotation_joint") - start
        changed = math.dist(orn0, orn1) > 0.1
        return turned >= 2 * math.pi and changed, \
            f"rotated {math.degrees(turned):.0f} deg, sensor orientation updates={changed}"

    def lidar_scan(self):
        sim = self.sim
        sim.mast_spin()
        valid = self_hits = 0
        for _ in range(36):
            sim.run(0.1)
            scan = sim.lidar.scan()
            sim.perception.add(scan["hits_world"], sim.now)
            valid += scan["valid"]
            self_hits += scan["self_hits"]
        ok = valid > 200 and np.all(sim.lidar.last["distances"] <= LIDAR_RANGE + 0.01)
        return bool(ok), (f"{valid} terrain/obstacle returns, {self_hits} self-hits excluded, "
                          f"last scan {sim.lidar.last['valid']}/{sim.lidar.last['rays']}")

    def perception(self):
        """Place a known block ahead and require the LiDAR pipeline to find it."""
        sim = self.sim
        sim.brake_and_settle()
        d = sim.monitor.data
        x = d["pos"][0] + 3.0 * math.cos(d["yaw"])
        y = d["pos"][1] + 3.0 * math.sin(d["yaw"])
        half = [0.25, 0.25, 0.22]
        block = p.createMultiBody(
            0.0, p.createCollisionShape(p.GEOM_BOX, halfExtents=half),
            p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.5, 0.2, 0.2, 1]),
            (x, y, float(sim.height_at(x, y)) + 0.2))
        sim.perception = Perception()
        sim.mast_spin()
        sim.auto_lidar = True
        sim.run(2 * math.pi / MAST_SPEED + 1.0)
        found = [o for o in sim.perception.obstacles(d["pos"][0], d["pos"][1], d["yaw"])
                 if abs(o["distance"] - 2.75) < 0.7 and abs(o["bearing_deg"]) < 25]
        ground = sim.ground
        blocked = Navigator(sim, self.arms).clear_distance(0.0) < LOOKAHEAD
        p.removeBody(block)
        sim.perception = Perception()
        ok = bool(found) and ground.get("detected", False) and blocked
        what = f"{found[0]['kind']} at {found[0]['distance']:.2f} m" if found else "NOT found"
        return ok, (f"test block {what}; straight path flagged={blocked}; ground "
                    f"{ground.get('surface', 'unknown')}")

    def drilling(self):
        return Drill(self.sim).operate(self.arms)

    def gps(self):
        sim = self.sim
        sim.brake_and_settle()
        sim.run(1.0)
        first = len(sim.gps.fixes)
        a0 = np.array(sim.model.link_pose("gps_antenna")[0][:2])
        self.drive.set_curvature(0.0)
        self.drive.set_wheel_speed(CRUISE_SPEED)
        sim.run(4.0)
        sim.brake_and_settle()
        sim.run(1.0)
        a1 = np.array(sim.model.link_pose("gps_antenna")[0][:2])
        fixes = sim.gps.fixes[first:]
        if len(fixes) < 8:
            return False, f"only {len(fixes)} fixes"
        est = np.array([fixes[-1]["e"] - fixes[0]["e"], fixes[-1]["n"] - fixes[0]["n"]])
        true = a1 - a0
        err = float(np.linalg.norm(est - true))
        mean = float(np.mean(sim.gps.errors[first:]))
        return err < 1.2 and mean < 1.0 and np.linalg.norm(true) > 0.5, \
            (f"{len(fixes)} fixes, GPS displacement {np.linalg.norm(est):.2f} m vs true "
             f"{np.linalg.norm(true):.2f} m, mean fix error {mean:.2f} m, "
             f"lat/lon {sim.gps.last['lat']:.6f}, {sim.gps.last['lon']:.6f}")


# ===========================================================================
# Mission
# ===========================================================================

class Mission:
    def __init__(self, sim: Sim, arms: ArmController):
        self.sim, self.arms = sim, arms
        self.tests = Tests(sim, arms)
        self.results = []

    def record(self, name, func):
        self.sim.status = name
        print(f"\n[{name}]")
        ok, detail = func()
        self.results.append((name, ok, detail))
        print(f"  {'PASS' if ok else 'FAIL'}: {detail}")
        return ok

    def require(self, name, func):
        if not self.record(name, func):
            raise MissionAbort(f"essential step failed: {name}")

    def land(self):
        """Powered descent with simulated thrusters while all arms fold."""
        sim, body = self.sim, self.sim.model.body
        sim.status = "landing"
        mass = sum(p.getDynamicsInfo(body, i)[0] for i in sim.model.links.values())
        landed = [False]

        def thrust():
            if landed[0] or sum(sim.monitor.data.get("contacts", {}).values()) >= 2:
                landed[0] = True
                return
            pos, orn = p.getBasePositionAndOrientation(body)
            lin, ang = p.getBaseVelocity(body)
            roll, pitch, _ = p.getEulerFromQuaternion(orn)
            lift = mass * (abs(sim.gravity) + 4.0 * (-LANDING_SPEED - lin[2]))
            p.applyExternalForce(body, -1, (0, 0, max(0.0, lift)), pos, p.WORLD_FRAME)
            p.applyExternalTorque(body, -1, (-150 * roll - 60 * ang[0],
                                             -150 * pitch - 60 * ang[1], -30 * ang[2]),
                                  p.WORLD_FRAME)

        folded = self.arms.fold_together(on_step=thrust)
        for _ in range(int(20.0 / TIME_STEP)):
            if landed[0]:
                break
            thrust()
            sim.step()
        for a in ARM_PREFIXES:
            sim.arm_state[a] = "folded" if folded else "fault"
        return folded and landed[0], f"touchdown={landed[0]}, arms folded in flight={folded}"

    def initialise(self):
        sim = self.sim
        self.require("landing", self.land)

        def settle():
            sim.run(0.8)
            ok = sim.brake_and_settle()
            n = sum(sim.monitor.data["contacts"].values())
            return ok and n >= 3, sim.monitor.report()

        def stow():
            folded = self.arms.all_folded() or self.arms.fold_all()
            retracted = Drill(sim).retract()
            return folded and retracted and self.arms.all_folded(), \
                f"arms folded={folded}, drill retracted={retracted}"

        self.require("settle on ground", settle)
        self.require("stow arms and drill", stow)
        sim.monitor.unsafe_reason = None
        sim.safety_enabled = True

    def navigate_to(self, navigator, offset, label):
        goal = (self.sim.spawn[0] + offset[0], self.sim.spawn[1] + offset[1])
        self.sim.waypoint_text = f"{label} ({goal[0]:.1f}, {goal[1]:.1f})"
        return self.record(f"navigate to {label}", lambda: navigator.go_to(goal))

    def drive_leg(self, speed, curvature, distance):
        """Drive a measured path length, stopping early for a measured hazard."""
        sim = self.sim
        sim.drive.set_curvature(curvature)
        sim.run(0.8)
        start_yaw = sim.monitor.data["yaw"]
        state = {"last": np.array(sim.monitor.data["pos"][:2]), "path": 0.0, "blocked": False}
        navigator = Navigator(sim, self.arms)
        direction = 1 if speed > 0 else -1
        sim.drive.set_wheel_speed(speed)

        def done():
            here = np.array(sim.monitor.data["pos"][:2])
            state["path"] += float(np.linalg.norm(here - state["last"]))
            state["last"] = here
            if sim.step_count % 60 == 0:
                state["blocked"] = navigator.clear_distance(curvature, direction) < 0.6
            return state["path"] >= distance or state["blocked"]

        finished = sim.run_until(done, 40.0)
        sim.brake_and_settle()
        sim.drive.set_curvature(0.0)
        sim.run(0.6)
        turned = math.degrees(wrap_angle(sim.monitor.data["yaw"] - start_yaw))
        return finished and not state["blocked"], \
            (f"travelled {state['path']:.2f} m, heading change {turned:+.0f} deg"
             + (", STOPPED for an obstacle" if state["blocked"] else ""))

    def drill_and_collect(self):
        sim = self.sim
        drill = Drill(sim)
        if not self.record("6 drill out and drill", lambda: drill.operate(self.arms)):
            return          # no verified drilling means no core sample
        self.record("6 RR arm: core sample to sample bay",
                    SampleCollector(sim, self.arms, "rr", from_tray=True).collect)

        def stow_drill():
            ok = sim.monitor.unsafe_reason is None and drill.deploy(0.0)
            return ok, f"drill slide at {sim.model.q('drill_deploy_joint'):.2f} m"

        self.record("6 drill back inside", stow_drill)

    def run(self):
        sim, t = self.sim, self.tests
        self.initialise()                                         # task 0: landing
        self.require("wheel direction", t.calibrate_direction)
        turn = sim.drive.max_curv
        for name, speed, curvature, distance in (
                ("1 move forward", CRUISE_SPEED, 0.0, 2.5),
                ("2 turn right", SLOW_SPEED, -turn, 2.5),
                ("3 move backward", -CRUISE_SPEED, 0.0, 2.5),
                ("4 turn left", SLOW_SPEED, turn, 2.5)):
            self.require(name, lambda s_=speed, c_=curvature, d_=distance: self.drive_leg(s_, c_, d_))
        self.record("5 grasp an object and place it in the sample bay",
                    SampleCollector(sim, self.arms, "rl").collect)
        self.drill_and_collect()                                  # task 6
        self.roam()                                               # task 7

    def roam_targets(self, count):
        """Random points around the landing site (offsets, metres), reproducible per seed."""
        rng = random.Random(self.sim.args.seed * 31 + 7)
        base = rng.uniform(0, 2 * math.pi)
        out = []
        for i in range(count):
            ang = base + i * 2 * math.pi / count + rng.uniform(-0.4, 0.4)
            rad = rng.uniform(*ROAM_RADIUS)
            out.append((rad * math.cos(ang), rad * math.sin(ang)))
        return out

    def roam(self):
        """Task 7: drive to random places on Mars while the GPS tracks the rover."""
        sim = self.sim
        navigator = Navigator(sim, self.arms)
        sim.status = "7 roaming (GPS tracking)"
        print("\n[7 roam anywhere + GPS tracking]")
        sim.gps.roaming = True
        sim.cameras.active_arm = "fl"
        targets = self.roam_targets(sim.args.roam_points)
        for i, off in enumerate(targets, 1):
            sim.gps.add_target(sim.spawn[0] + off[0], sim.spawn[1] + off[1], f"GOAL {i}")
        reached = 0
        for i, off in enumerate(targets, 1):
            goal = (sim.spawn[0] + off[0], sim.spawn[1] + off[1])
            sim.waypoint_text = f"GOAL {i} ({goal[0]:.1f}, {goal[1]:.1f})"
            ok, detail = navigator.go_to(goal, timeout=ROAM_TIMEOUT)
            print(f"  GOAL {i}: {'reached' if ok else 'not reached'} - {detail}")
            if ok:
                reached += 1
                sim.gps.targets[i - 1]["reached"] = True
        sim.brake_and_settle()
        sim.run(1.0)
        st = sim.gps.stats()
        ok = st["fixes"] >= 20 and st["true"] > 5.0 and st["mean_err"] < 1.5 \
            and abs(st["track"] - st["true"]) < 0.25 * st["true"] + 2.0
        need = (len(targets) + 1) // 2
        self.results.append(("7 roam anywhere on Mars", reached >= need,
                             f"{reached}/{len(targets)} goals reached"))
        self.results.append(("7 GPS tracking", ok, ""))
        print(f"  {'PASS' if ok else 'FAIL'}: {st['fixes']} fixes, GPS track {st['track']:.1f} m vs "
              f"true path {st['true']:.1f} m, mean error {st['mean_err']:.2f} m, "
              f"goals reached {reached}/{len(targets)}")
        return ok

    def explore(self):
        sim, t = self.sim, self.tests
        self.initialise()
        self.require("environment check", t.environment)
        self.require("wheel direction", t.calibrate_direction)
        self.require("suspension check", self.suspension_check)
        self.require("steering check", self.steering_check)
        self.require("mast check", t.mast)
        navigator = Navigator(sim, self.arms)

        def first_scan():
            navigator.initial_scan()
            scan = sim.lidar.last
            return scan is not None and sim.lidar.total_hits > 200, \
                (f"{sim.lidar.total_hits} returns, ground {sim.ground.get('surface')}, "
                 f"{len(sim.obstacle_list)} hazard group(s) in range")

        self.require("initial LiDAR scan", first_scan)
        reached = [self.navigate_to(navigator, wp, f"waypoint {i}")
                   for i, wp in enumerate(WAYPOINTS, 1)]
        self.record("sample collection", SampleCollector(sim, self.arms).collect)
        self.record("drilling", lambda: Drill(sim).operate(self.arms))
        reached.append(self.navigate_to(navigator, FINAL_WAYPOINT, "final waypoint"))
        print(f"\n[NAV] Waypoints reached: {sum(reached)}/{len(reached)}; "
              f"avoidance manoeuvres: {navigator.avoidances}")

    def suspension_check(self):
        sim = self.sim
        q = sim.suspension.positions()
        free = all(abs(v) < 0.085 for v in q.values())
        grounded = sum(sim.monitor.data["contacts"].values())
        return free and grounded >= 3, \
            (f"travel cm {[round(v * 100, 1) for v in q.values()]} (limit +/-10), "
             f"{grounded}/4 wheels in contact")

    def steering_check(self):
        sim = self.sim
        errors = []
        for sign in (1, -1, 0):
            sim.drive.set_curvature(sign * sim.drive.max_curv)
            sim.run(1.6)
            for name, target in zip(("front_left", "front_right"),
                                    sim.drive.wheel_angles(sim.drive.curv_target)):
                errors.append(abs(sim.model.q(f"{name}_steering_joint") - target))
        return max(errors) < 0.06, f"max steering error {math.degrees(max(errors)):.1f} deg"

    def shutdown(self):
        sim = self.sim
        if not p.isConnected():
            return
        sim.safety_enabled = False
        sim.status = "shutdown"
        sim.drive.stop_rover()
        sim.drive.set_curvature(0.0)

        def stow():
            sim.brake_and_settle()
            drill = Drill(sim).retract()
            if sim.monitor.unsafe_reason is None:
                drill = Drill(sim).deploy(0.0) and drill
            # Do not move arms on a rover that was found unstable.
            folded = self.arms.all_folded() if sim.monitor.unsafe_reason \
                else self.arms.fold_all()
            sim.model.position_control("sample_bay_slide_joint", 0.0, 80.0, 0.12)
            sim.mast_hold()
            sim.auto_lidar = False
            sim.run(2.0)
            d = sim.monitor.data
            return drill and folded, \
                f"final position x={d['pos'][0]:.2f} y={d['pos'][1]:.2f}; {sim.monitor.report()}"

        self.record("shutdown", stow)

    def summary(self, aborted):
        sim = self.sim
        print("\n" + "=" * 72)
        print(" APER-X1 SUMMARY")
        print("=" * 72)
        for name, ok, _ in self.results:
            print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        print(f"  Max roll {sim.monitor.max_roll:.1f} deg, max pitch "
              f"{sim.monitor.max_pitch:.1f} deg, LiDAR scans {sim.lidar.scans}")
        st = sim.gps.stats()
        if st["fixes"]:
            last = sim.gps.last
            print(f"  GPS: {st['fixes']} fixes, track {st['track']:.1f} m (true {st['true']:.1f} m), "
                  f"mean error {st['mean_err']:.2f} m, last fix {last['lat']:.6f} N {last['lon']:.6f} E")
        for warning in sim.monitor.warnings:
            print(f"  Safety warning: {warning}")
        success = not aborted and self.results and all(r[1] for r in self.results)
        if aborted:
            print(f"  Aborted: {aborted}")
        print(f"\n  RESULT: {'SUCCESS' if success else 'NOT SUCCESSFUL'}")
        print("=" * 72)
        return bool(success)


# ===========================================================================
# Entry point
# ===========================================================================

def run_tests(mission: Mission, name: str):
    t = mission.tests
    table = {
        "env": ("environment", t.environment),
        "drive": ("rover movement", t.driving),
        "suspension": ("suspension", t.suspension),
        "steering": ("Ackermann steering", t.steering),
        "arms": ("robotic arms", t.arm_motion),
        "mast": ("sensor mast", t.mast),
        "lidar": ("LiDAR", t.lidar_scan),
        "perception": ("ground and obstacle detection", t.perception),
        "drill": ("drill", t.drilling),
        "gps": ("GPS tracking", t.gps),
    }
    mission.initialise()
    mission.require("wheel direction", t.calibrate_direction)
    names = list(table) if name == "all" else [name]
    for key in names:
        mission.record(*table[key])
    if name in ("all", "arms"):
        mission.record("rock collection", SampleCollector(mission.sim, mission.arms).collect)
