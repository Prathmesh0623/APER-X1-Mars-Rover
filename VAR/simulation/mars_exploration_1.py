"""
APER-X1 Phase 3 | Mars science exploration, file 1 of 2 : data, adapters and target finding
=========================================================================================
Functionality in this file
    1. Mission configuration (ScienceConfig - limits, timing, detection, arm, drill, return)
    2. Data model (target / sample / mission-state classes, TargetDatabase, SampleManager)
    3. Adapters around the rover code from the four aper_part files
       (ScienceSim, TrackedAutonomy, sample collectors)
    4. Target detection - simulator-assisted, cross-checked with the LiDAR (TargetDetector)
    5. Drill site analysis (DrillSiteFinder)
    6. Target selection and scoring (TargetSelector)

The rover itself (drive, arms, drill, LiDAR, autonomy) comes from aper_part1 ... aper_part4,
which have to sit in the same folder as this file.
"""

from __future__ import annotations

import json
import math
import types
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path

import numpy as np
import pybullet as p

import aper_part1_rover_base
import aper_part2_sensing_sim
import aper_part3_arms_mission
import aper_part4_autonomy


# The old single integration file is now split into four parts (aper_part1 ... aper_part4).
# "aper" gathers their names in one place, so this file can keep using aper.Sim,
# aper.Mission, aper.CELL ... exactly as before.
aper = types.SimpleNamespace()
for _part in (aper_part1_rover_base, aper_part2_sensing_sim,
              aper_part3_arms_mission, aper_part4_autonomy):
    vars(aper).update({k: v for k, v in vars(_part).items() if not k.startswith("__")})



OUTPUT_DIR = Path(__file__).resolve().parent / "output"


# =====================================================================================================
# MISSION CONFIGURATION (metric units). Values derived from the real URDF / Phase 2 constants are
# computed from those constants, not typed in.
# =====================================================================================================

@dataclass
class ScienceConfig:
    mission_name: str = "APER-X1 Phase 3 - Autonomous Mars Science Exploration"

    # --- mission limits ---------------------------------------------------------------------------
    max_targets: int = 2                    # science targets worked on (arm + drill)
    max_arm_collections: int = 1            # bay holds one stone per arm side (see bay_slots)
    max_drill_operations: int = 1
    required_arm_samples: int = 1           # needed for status COMPLETED
    required_drill_samples: int = 1
    arm_attempts_per_target: int = 2        # grasp retries
    max_failed_targets: int = 3
    bay_slots: dict = field(default_factory=lambda: {"rl": 1, "rr": 1})
    arm_order: tuple = ("rl", "rr")         # rear arms: the sample bay is at the rear of the rover
    drill_core_arm: str = "rr"              # same arm the Phase 2 mission uses for the drill core

    # --- timing (simulated seconds) -----------------------------------------------------------------
    mission_timeout_s: float = 3000.0
    return_time_threshold_s: float = 2400.0     # start the return when this much time has passed
    max_explore_moves: int = 2
    exploration_radius_m: float = 8.0
    outbound_test_m: float = 0.0                # >0: drive this far out first (return-to-base test)

    # --- target detection ----------------------------------------------------------------------------
    detection_range_m: float = aper.LIDAR_RANGE
    max_object_extent_m: float = 3.0            # larger bodies are terrain / backdrop, not targets
    min_object_extent_m: float = 0.03
    small_stone_max_m: float = 0.14             # <= : small stone,  <= stone_max_m : stone, else large rock
    stone_max_m: float = 0.60
    lidar_confirm_radius_m: float = 0.45
    merge_distance_m: float = 0.60
    map_limit_m: float = 21.0                   # keep targets this far inside the 50 m map

    # --- arm collection geometry (from the gripper numbers in the Phase 2 file) --------------------
    arm_object_min_m: float = 2 * aper.GRIPPER_CLOSED + 0.065   # closed finger gap is 0.06 m
    arm_object_max_m: float = 0.125                             # open finger gap is 0.14 m
    arm_min_grasp_height_m: float = 0.15        # Phase 2: lowest collision-free grasp above the ground
    place_sample_site: str = "auto"             # auto | always | never
    sample_site_distances_m: tuple = (7.0, 9.0, 6.0, 10.0)
    sample_site_clear_m: float = 4.0
    arm_predock_m: float = 4.5                  # straight reversing run before the dock pose
    dock_speed: float = 1.5                     # wheel rad/s while reversing onto the sample
    dock_clearance_m: float = 0.015
    dock_feasible_window_m: float = 0.15
    dock_timeout_s: float = 90.0

    # --- drilling safety -----------------------------------------------------------------------------
    drill_standoff_m: float = abs(aper.DRILL_MOUNT[1]) + aper.DRILL_DEPLOY   # drill axis, right of rover
    drill_patch_radius_m: float = 1.3           # > nav arrival tolerance 0.9 m, so the patch still holds
    drill_max_slope_deg: float = 8.0
    drill_max_relief_m: float = 0.08
    drill_rock_clearance_m: float = 1.6
    drill_max_rover_tilt_deg: float = 10.0
    drill_approach_m: float = 3.5
    drill_site_radii_m: tuple = (4.0, 6.0, 8.0, 10.0)

    # --- target selection ------------------------------------------------------------------------------
    max_target_distance_m: float = 16.0
    target_max_slope_deg: float = 12.0
    density_radius_m: float = 3.0
    top_k_route_checks: int = 4
    weights: dict = field(default_factory=lambda: dict(
        distance=0.30, slope=0.20, density=0.15, size=0.10, priority=0.15, route=0.10))
    priority: dict = field(default_factory=lambda: dict(
        SMALL_STONE=1.0, STONE=0.7, LARGE_ROCK=0.3, DRILL_SITE=0.9))

    # --- return to base ---------------------------------------------------------------------------------
    return_tolerance_m: float = 1.5             # true distance to the base for "arrived"
    return_retries: int = 2

    # --- output ----------------------------------------------------------------------------------------
    sample_output_dir: Path = OUTPUT_DIR
    report_output_dir: Path = OUTPUT_DIR


# =====================================================================================================
# DATA MODEL
# =====================================================================================================

class TargetType(str, Enum):
    SMALL_STONE = "SMALL_STONE"
    STONE = "STONE"
    LARGE_ROCK = "LARGE_ROCK"
    DRILL_SITE = "DRILL_SITE"


class TargetStatus(str, Enum):
    DETECTED = "DETECTED"
    SELECTED = "SELECTED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    REJECTED = "REJECTED"


class SampleStatus(str, Enum):
    TARGET_IDENTIFIED = "TARGET_IDENTIFIED"
    COLLECTION_PENDING = "COLLECTION_PENDING"
    COLLECTING = "COLLECTING"
    COLLECTED = "COLLECTED"
    STORED = "STORED"
    COLLECTION_FAILED = "COLLECTION_FAILED"


class MissionState(str, Enum):
    MISSION_INITIALIZATION = "MISSION_INITIALIZATION"
    MISSION_EXPLORATION = "MISSION_EXPLORATION"
    TARGET_DETECTION = "TARGET_DETECTION"
    TARGET_SELECTION = "TARGET_SELECTION"
    NAVIGATION_TO_TARGET = "NAVIGATION_TO_TARGET"
    SAMPLE_COLLECTION = "SAMPLE_COLLECTION"
    DRILL_LOCATION_SELECTION = "DRILL_LOCATION_SELECTION"
    NAVIGATION_TO_DRILL_SITE = "NAVIGATION_TO_DRILL_SITE"
    DRILLING = "DRILLING"
    SAMPLE_STORAGE = "SAMPLE_STORAGE"
    NEXT_TARGET_SELECTION = "NEXT_TARGET_SELECTION"
    RETURN_TO_BASE = "RETURN_TO_BASE"
    MISSION_REPORT = "MISSION_REPORT"
    MISSION_COMPLETED = "MISSION_COMPLETED"
    MISSION_SAFE_STOP = "MISSION_SAFE_STOP"
    MISSION_FAILED = "MISSION_FAILED"


TERMINAL_STATES = (MissionState.MISSION_COMPLETED, MissionState.MISSION_SAFE_STOP,
                   MissionState.MISSION_FAILED)


class MissionResult(str, Enum):
    COMPLETED = "COMPLETED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    FAILED = "FAILED"
    STOPPED_FOR_SAFETY = "STOPPED_FOR_SAFETY"


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def log(tag, text):
    print(f"[{tag}] {text}")


@dataclass
class ScienceTarget:
    target_id: str
    target_type: str
    x: float
    y: float
    z: float
    distance: float = 0.0                   # from the estimated rover position
    size: tuple = (0.0, 0.0, 0.0)           # bounding-box extents x, y, z (m); zeros if unknown
    accessibility: str = "UNEVALUATED"      # ACCESSIBLE | NO_ROUTE | PARTIAL_ROUTE | ARM_INCOMPATIBLE | UNEVALUATED
    terrain_safety: str = "UNKNOWN"         # SAFE | MARGINAL | UNSAFE | UNKNOWN
    slope_deg: float = 0.0
    relief_m: float = 0.0
    obstacle_density: float = 0.0
    detection_status: str = "SIMULATOR_KNOWN"   # SIMULATOR_KNOWN | LIDAR_CONFIRMED | LIDAR_ONLY
    source: str = "simulator"               # simulator | mission_placed | lidar | terrain_analysis
    status: str = TargetStatus.DETECTED.value
    reject_reason: str = ""
    body_id: int = -1
    height_above_ground_m: float = 0.0      # object centre above the local ground
    arm_ok: bool = False
    first_seen_s: float = 0.0
    last_seen_s: float = 0.0
    times_detected: int = 1
    extra: dict = field(default_factory=dict)   # drill-site stand poses etc.

    def to_dict(self):
        d = asdict(self)
        d["size"] = [round(v, 3) for v in self.size]
        return d


class TargetDatabase:
    """All detected targets. A physical body is one entry; positions within merge_distance also merge."""

    def __init__(self, cfg: ScienceConfig):
        self.cfg = cfg
        self.targets: dict[str, ScienceTarget] = {}
        self._counter = 0
        self.duplicates_merged = 0
        self.invalid_rejected = 0

    def __len__(self):
        return len(self.targets)

    def all(self):
        return list(self.targets.values())

    def valid_coordinates(self, x, y, z):
        lim = self.cfg.map_limit_m
        return all(math.isfinite(v) for v in (x, y, z)) and abs(x) <= lim and abs(y) <= lim

    def find_body(self, body_id):
        return next((t for t in self.targets.values() if t.body_id == body_id and body_id >= 0), None)

    def find_near(self, x, y, kind=None, radius=None):
        radius = self.cfg.merge_distance_m if radius is None else radius
        best = None
        for t in self.targets.values():
            if kind and (t.target_type == TargetType.DRILL_SITE.value) != (kind == "drill"):
                continue
            d = math.hypot(t.x - x, t.y - y)
            if d <= radius and (best is None or d < best[0]):
                best = (d, t)
        return best[1] if best else None

    def add(self, target_type, x, y, z, **kw):
        """Return (target, is_new). Invalid coordinates are rejected (None, False)."""
        if not self.valid_coordinates(x, y, z):
            self.invalid_rejected += 1
            return None, False
        body = kw.get("body_id", -1)
        found = self.find_body(body) if body >= 0 else self.find_near(
            x, y, "drill" if target_type == TargetType.DRILL_SITE.value else "rock")
        if found is not None:
            self.duplicates_merged += 1
            return found, False
        self._counter += 1
        t = ScienceTarget(f"TGT-{self._counter:03d}", target_type, x, y, z, **kw)
        self.targets[t.target_id] = t
        return t, True


@dataclass
class SampleRecord:
    sample_id: str
    target_id: str
    collection_method: str                  # ROBOTIC_ARM | DRILL
    coordinates: tuple                      # where the sample was taken (x, y, z)
    sample_type: str
    mission_id: str
    status: str = SampleStatus.TARGET_IDENTIFIED.value
    storage_status: str = "NOT_STORED"
    collection_time: str = ""
    collection_sim_time_s: float = 0.0
    arm: str = ""
    evidence: str = ""
    history: list = field(default_factory=list)

    def to_dict(self):
        d = asdict(self)
        d["coordinates"] = [round(v, 3) for v in self.coordinates]
        return d


class SampleManager:
    """Unique IDs, verified status changes, JSON output."""

    ORDER = [SampleStatus.TARGET_IDENTIFIED, SampleStatus.COLLECTION_PENDING, SampleStatus.COLLECTING,
             SampleStatus.COLLECTED, SampleStatus.STORED]

    def __init__(self, mission_id):
        self.mission_id = mission_id
        self.records: dict[str, SampleRecord] = {}
        self._n = 0

    def create(self, target: ScienceTarget, method, sample_type, arm=""):
        self._n += 1
        rec = SampleRecord(f"APER-SAMPLE-{self._n:03d}", target.target_id, method,
                           (target.x, target.y, target.z), sample_type, self.mission_id, arm=arm)
        rec.history.append((rec.status, now_iso()))
        self.records[rec.sample_id] = rec
        return rec

    def set_status(self, rec: SampleRecord, status: SampleStatus, evidence: str, sim_time=0.0):
        """The caller passes the verification evidence; an empty string is refused."""
        if not evidence:
            raise ValueError("a sample status must be backed by verification evidence")
        order = {s: i for i, s in enumerate(self.ORDER)}
        new = SampleStatus(status)
        old = SampleStatus(rec.status)
        if new != SampleStatus.COLLECTION_FAILED and old in order and new in order \
                and order[new] < order[old]:
            raise ValueError(f"illegal sample transition {old.value} -> {new.value}")
        rec.status = new.value
        rec.evidence = evidence
        if new == SampleStatus.COLLECTED:
            rec.collection_time = now_iso()
            rec.collection_sim_time_s = sim_time
        if new == SampleStatus.STORED:
            rec.storage_status = "STORED_IN_SAMPLE_BAY"
        rec.history.append((new.value, now_iso()))

    def by_method(self, method, status=SampleStatus.STORED):
        return [r for r in self.records.values()
                if r.collection_method == method and r.status == status.value]

    def save(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "science_samples.json"
        data = dict(mission_id=self.mission_id, generated=now_iso(),
                    sample_count=len(self.records),
                    samples=[r.to_dict() for r in self.records.values()])
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path


# =====================================================================================================
# SMALL ADAPTERS AROUND THE EXISTING CODE
# =====================================================================================================

class ScienceSim(aper.Sim):
    """Sim that keeps the environment dict (Sim._load_world only returns height_at)."""

    def __init__(self, args):
        self.captured_env = None
        super().__init__(args)

    def _load_world(self):
        api = getattr(self, "env_api", None)
        if api is None:
            return super()._load_world()
        original = api.create_mars_environment

        def capture(*a, **k):
            env = original(*a, **k)
            self.captured_env = env
            return env

        api.create_mars_environment = capture
        try:
            return super()._load_world()
        finally:
            api.create_mars_environment = original


class TrackedAutonomy(aper.AutonomousMission):
    """The existing autonomous navigation, plus the true (ground-truth) distance driven for the report."""

    def __init__(self, sim, arms):
        super().__init__(sim, arms)
        self.true_travelled = 0.0
        self._last_true = None

    def tick(self, steps=aper.NAV_CONTROL_STEPS):
        super().tick(steps)
        pos = tuple(self.sim.monitor.data["pos"][:2])
        if self._last_true is not None:
            step = math.dist(pos, self._last_true)
            if step > 1e-3:
                self.true_travelled += step
        self._last_true = pos


class BayExitMixin:
    """After the release, narrow the open gripper (still wider than the stone) so the fingers clear the
    drawer wall. The original collision check (5 mm margin) then runs unchanged; nothing is disabled."""

    EXIT_OPENING = 0.016           # per finger; the finger gap becomes 0.06 + 2 * 0.016 = 0.092 m > 0.08 m stone

    def _cartesian(self, start, goal, pitch, segments=3):
        if self.rock is not None and goal[2] > start[2] + 0.1 and self._in_drawer():
            self.sim.set_gripper(self.ARM, self.EXIT_OPENING)
            self.sim.run(0.5)
        return super()._cartesian(start, goal, pitch, segments)


class CoreSampleCollector(BayExitMixin, aper.SampleCollector):
    """Phase 2 drill-core transfer (tray -> bay) with the bay-exit clearance fix."""


class TargetSampleCollector(BayExitMixin, aper.SampleCollector):
    """Phase 2 SampleCollector, pointed at an EXISTING stone instead of a stone it spawns itself.

    collect() is the unchanged original: open the bay, IK above the stone, lower, close the gripper,
    require BOTH finger contacts, lift >= 0.10 m, carry, release in the bay, require the stone inside it.
    """

    def __init__(self, sim, arms, arm, target_body):
        super().__init__(sim, arms, arm=arm, from_tray=False)
        self.target_body = target_body

    def reachable(self):
        pos = p.getBasePositionAndOrientation(self.target_body)[0]
        grasp = list(self.to_base((pos[0], pos[1], pos[2] + 0.012)))
        above = [grasp[0], grasp[1], grasp[2] + 0.18]
        q_above, pitch = self._solution(above)
        if not q_above or not self._solution(grasp, (pitch,))[0]:
            return False, "stone is outside the arm workspace"
        problem = self.arms.path_problem(self.ARM, aper.ARM_FOLDED, q_above)
        return (problem is None), (problem or "")

    def _choose_site(self, ledge_height):
        if ledge_height == 0.0:                     # information only: could a ground stone be reached?
            return super()._choose_site(0.0)
        if not self.reachable()[0]:
            return None, None
        return p.getBasePositionAndOrientation(self.target_body)[0], 0.0

    def _spawn_sample(self, centre, heading):       # adopt the existing stone, create nothing
        self.rock, self.ledge = self.target_body, None


def patch_stats(height_at, x, y, radius, n=5):
    """Plane fit over a square grid of terrain heights: (slope_deg, relief_m)."""
    offs = np.linspace(-radius, radius, n)
    pts = [(dx, dy, float(height_at(x + dx, y + dy))) for dx in offs for dy in offs
           if math.hypot(dx, dy) <= radius + 1e-9]
    a = np.array(pts)
    design = np.c_[a[:, 0], a[:, 1], np.ones(len(a))]
    coef = np.linalg.lstsq(design, a[:, 2], rcond=None)[0]
    slope = math.degrees(math.atan(math.hypot(coef[0], coef[1])))
    return slope, float(a[:, 2].max() - a[:, 2].min())


def body_box(body):
    """Axis-aligned box of a whole body: (centre xyz, extents xyz)."""
    lo, hi = list(p.getAABB(body)[0]), list(p.getAABB(body)[1])
    for link in range(p.getNumJoints(body)):
        l2, h2 = p.getAABB(body, link)
        lo = [min(a, b) for a, b in zip(lo, l2)]
        hi = [max(a, b) for a, b in zip(hi, h2)]
    centre = [(a + b) / 2 for a, b in zip(lo, hi)]
    return centre, [b - a for a, b in zip(lo, hi)]


def rot2(yaw, v):
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


# =====================================================================================================
# FUNCTIONALITY 1 - TARGET DETECTION (simulator-assisted, cross-checked with the LiDAR)
# =====================================================================================================

class TargetDetector:
    def __init__(self, sim, cfg, db: TargetDatabase, env):
        self.sim, self.cfg, self.db = sim, cfg, db
        self.bodies = {}                  # body id -> dict(source=..., ledge=..., placed=bool)
        self.obstacle_boxes = []          # (x, y, radius) of every known body, for LiDAR-only filtering
        self.env_keys = sorted(env.keys()) if isinstance(env, dict) else []
        self.grid = None                  # occupancy grid, set by the mission
        self.pose_fn = lambda: tuple(sim.monitor.data["pos"][:2])
        self._scan_bodies(env)

    # -- body discovery ---------------------------------------------------------------------------------
    @staticmethod
    def _ids_from_env(env):
        ids = set()
        if not isinstance(env, dict):
            return ids
        for key, value in env.items():
            if not any(w in str(key).lower() for w in ("rock", "stone", "boulder")):
                continue
            try:
                for item in (value.values() if isinstance(value, dict) else value):
                    if isinstance(item, dict):
                        item = item.get("body", item.get("id", item.get("uid")))
                    if isinstance(item, (int, np.integer)):
                        ids.add(int(item))
            except TypeError:
                continue
        return ids

    def _scan_bodies(self, env):
        env_ids = self._ids_from_env(env)
        skip_words = ("plane", "terrain", "heightfield", "ground", "backdrop", "sky", "horizon")
        for i in range(p.getNumBodies()):
            uid = p.getBodyUniqueId(i)
            if uid == self.sim.model.body:
                continue
            name = (p.getBodyInfo(uid)[1] or b"").decode(errors="ignore").lower()
            if any(w in name for w in skip_words):
                continue
            centre, ext = body_box(uid)
            horiz = max(ext[0], ext[1])
            if horiz > self.cfg.max_object_extent_m or max(ext) < self.cfg.min_object_extent_m:
                continue
            self.bodies[uid] = dict(source="simulator", placed=False, env_listed=uid in env_ids)
            self.obstacle_boxes.append((centre[0], centre[1], horiz / 2 + 0.3))
        log("DETECT", f"environment keys: {self.env_keys}; {len(self.bodies)} rock-sized simulator bodies "
                      f"({sum(b['env_listed'] for b in self.bodies.values())} listed by the environment)")

    def register_fixture(self, stone_id, ledge_id):
        """A sample stone created by this mission (its ledge is not a target, only an obstacle)."""
        self.bodies[stone_id] = dict(source="mission_placed", placed=True, env_listed=False, ledge=ledge_id)
        centre, ext = body_box(ledge_id)
        self.obstacle_boxes.append((centre[0], centre[1], max(ext[0], ext[1]) / 2 + 0.3))

    def known_rock_xy(self):
        return [(x, y, r) for x, y, r in self.obstacle_boxes]

    # -- classification ---------------------------------------------------------------------------------
    def classify(self, ext):
        m = max(ext[0], ext[1], ext[2])
        if m <= self.cfg.small_stone_max_m:
            return TargetType.SMALL_STONE.value
        if m <= self.cfg.stone_max_m:
            return TargetType.STONE.value
        return TargetType.LARGE_ROCK.value

    def arm_geometry_ok(self, ext, height_above_ground):
        """Can the existing gripper close on it, and is it high enough for the existing arm?"""
        width = min(ext[0], ext[1])
        longest = max(ext[0], ext[1], ext[2])
        if not (self.cfg.arm_object_min_m <= width and longest <= self.cfg.arm_object_max_m):
            return False, f"size {ext[0]:.2f}x{ext[1]:.2f}x{ext[2]:.2f} m is outside the gripper range " \
                          f"{self.cfg.arm_object_min_m:.3f}-{self.cfg.arm_object_max_m:.3f} m"
        if height_above_ground < self.cfg.arm_min_grasp_height_m:
            return False, f"centre {height_above_ground:.2f} m above ground is below the arm's lowest " \
                          f"grasp height {self.cfg.arm_min_grasp_height_m:.2f} m"
        return True, ""

    # -- LiDAR cross-check -------------------------------------------------------------------------------
    def _lidar_confirms(self, x, y, half):
        r = half + self.cfg.lidar_confirm_radius_m
        for key in self.sim.perception.hazards:
            cx, cy = (key[0] + 0.5) * aper.CELL, (key[1] + 0.5) * aper.CELL
            if math.hypot(cx - x, cy - y) <= r:
                return True
        cloud = self.sim.lidar.cloud
        if len(cloud):
            d = np.hypot(cloud[:, 0] - x, cloud[:, 1] - y)
            return bool(np.any(d <= r))
        return False

    def _density(self, x, y):
        rocks = sum(1 for bx, by, _ in self.obstacle_boxes
                    if 0.05 < math.hypot(bx - x, by - y) <= self.cfg.density_radius_m)
        frac = 0.0
        if self.grid is not None:
            g = self.grid
            cx, cy = g.to_cell(x, y)
            r = int(self.cfg.density_radius_m / g.res)
            win = g.cells[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
            frac = float(np.mean(win == g.OCCUPIED)) if win.size else 0.0
        return min(1.0, max(rocks / 6.0, frac / 0.2))

    # -- one detection pass -------------------------------------------------------------------------------
    def update(self):
        sim, cfg = self.sim, self.cfg
        rover = tuple(sim.monitor.data["pos"][:2])           # the sensor is physically here
        est = self.pose_fn()
        new = updated = 0
        for uid, info in list(self.bodies.items()):
            existing = self.db.find_body(uid)
            if existing and existing.status in (TargetStatus.COMPLETED.value, TargetStatus.FAILED.value):
                continue                                      # a carried stone is no longer a map target
            centre, ext = body_box(uid)
            if math.hypot(centre[0] - rover[0], centre[1] - rover[1]) > cfg.detection_range_m:
                continue
            gz = float(sim.height_at(centre[0], centre[1]))
            height = centre[2] - gz
            slope, relief = patch_stats(sim.height_at, centre[0], centre[1], 0.6, 3)
            confirmed = self._lidar_confirms(centre[0], centre[1], max(ext[0], ext[1]) / 2)
            arm_ok, why = self.arm_geometry_ok(ext, height)
            t, is_new = self.db.add(self.classify(ext), centre[0], centre[1], gz, body_id=uid,
                                    size=tuple(ext), source=info["source"],
                                    first_seen_s=sim.now, last_seen_s=sim.now)
            if t is None:
                continue
            t.x, t.y, t.z = centre[0], centre[1], gz
            t.size, t.height_above_ground_m = tuple(ext), height
            t.slope_deg, t.relief_m = slope, relief
            t.terrain_safety = ("SAFE" if slope <= cfg.target_max_slope_deg * 0.6 else
                                "MARGINAL" if slope <= cfg.target_max_slope_deg else "UNSAFE")
            t.distance = math.hypot(t.x - est[0], t.y - est[1])
            t.obstacle_density = self._density(t.x, t.y)
            t.arm_ok = arm_ok
            t.extra["arm_note"] = why
            if confirmed:
                t.detection_status = "LIDAR_CONFIRMED"
            t.last_seen_s = sim.now
            if is_new:
                new += 1
            else:
                t.times_detected += 1
                updated += 1
        new += self._lidar_only(rover, est)
        return new, updated

    def _hazard_groups(self):
        todo, groups = set(self.sim.perception.hazards), []
        while todo:
            stack, group = [todo.pop()], []
            while stack:
                k = stack.pop()
                group.append(k)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        n = (k[0] + dx, k[1] + dy)
                        if n in todo:
                            todo.remove(n)
                            stack.append(n)
            groups.append(group)
        return groups

    def _lidar_only(self, rover, est):
        """Obstacles that only the LiDAR knows about become LIDAR_ONLY targets (onboard detection)."""
        hazards, added = self.sim.perception.hazards, 0
        for group in self._hazard_groups():
            kinds = {hazards[k][0] for k in group}
            if not kinds & {"medium", "large"}:               # slopes / depressions are not rocks
                continue
            pts = np.array([((k[0] + .5) * aper.CELL, (k[1] + .5) * aper.CELL) for k in group])
            cx, cy = pts.mean(axis=0)
            width = float(np.ptp(pts, axis=0).max() + aper.CELL)
            height = max(hazards[k][1] for k in group)
            if width > self.cfg.max_object_extent_m or math.hypot(cx - rover[0], cy - rover[1]) < 1.8:
                continue                                       # terrain feature / the rover's own bay
            if any(math.hypot(cx - bx, cy - by) <= r + 0.4 for bx, by, r in self.obstacle_boxes):
                continue                                       # already explained by a known body
            gz = float(self.sim.height_at(cx, cy))
            ext = (width, width, height)
            t, is_new = self.db.add(self.classify(ext), cx, cy, gz, size=ext, source="lidar",
                                    detection_status="LIDAR_ONLY", first_seen_s=self.sim.now,
                                    last_seen_s=self.sim.now)
            if t is not None and is_new:
                t.distance = math.hypot(cx - est[0], cy - est[1])
                t.slope_deg, t.relief_m = patch_stats(self.sim.height_at, cx, cy, 0.6, 3)
                t.terrain_safety = "SAFE" if t.slope_deg <= self.cfg.target_max_slope_deg else "UNSAFE"
                t.obstacle_density = self._density(cx, cy)
                t.height_above_ground_m = height / 2
                t.arm_ok = False
                t.extra["arm_note"] = "LiDAR-only object: size too coarse for the gripper"
                added += 1
            elif t is not None:
                t.last_seen_s, t.times_detected = self.sim.now, t.times_detected + 1
        return added


# =====================================================================================================
# DRILL SITE ANALYSIS
# =====================================================================================================

class DrillSiteFinder:
    """Terrain patches where the drill axis (1.05 m to the rover's right) can safely be placed."""

    def __init__(self, sim, cfg, db, detector):
        self.sim, self.cfg, self.db, self.detector = sim, cfg, db, detector
        self.grid = None

    def stand_poses(self, drill_xy, psi):
        """Rover pose (centre) that puts the drill axis on drill_xy when the rover heads psi."""
        s = self.cfg.drill_standoff_m
        stand = (drill_xy[0] - s * math.sin(psi), drill_xy[1] + s * math.cos(psi))
        pre = (stand[0] - self.cfg.drill_approach_m * math.cos(psi),
               stand[1] - self.cfg.drill_approach_m * math.sin(psi))
        return stand, pre

    def evaluate_patch(self, x, y):
        """(ok, reasons, slope, relief) for a drill point from terrain heights and known rocks."""
        cfg, reasons = self.cfg, []
        slope, relief = patch_stats(self.sim.height_at, x, y, cfg.drill_patch_radius_m, 7)
        if slope > cfg.drill_max_slope_deg:
            reasons.append(f"slope {slope:.1f} deg > {cfg.drill_max_slope_deg:.1f}")
        if relief > cfg.drill_max_relief_m:
            reasons.append(f"relief {relief:.2f} m > {cfg.drill_max_relief_m:.2f}")
        for bx, by, r in self.detector.known_rock_xy():
            if math.hypot(bx - x, by - y) < cfg.drill_rock_clearance_m + r - 0.3:
                reasons.append("rock inside the drill clearance radius")
                break
        return not reasons, reasons, slope, relief

    def find(self, rover_xy):
        cfg, grid, found = self.cfg, self.grid, []
        for radius in cfg.drill_site_radii_m:
            for deg in range(0, 360, 20):
                x = rover_xy[0] + radius * math.cos(math.radians(deg))
                y = rover_xy[1] + radius * math.sin(math.radians(deg))
                if abs(x) > cfg.map_limit_m or abs(y) > cfg.map_limit_m:
                    continue
                if grid is not None:                       # the patch must have been mapped by the LiDAR
                    cx, cy = grid.to_cell(x, y)
                    r = int(cfg.drill_patch_radius_m / grid.res)
                    win = grid.cells[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1]
                    if win.size == 0 or np.mean(win == grid.FREE) < 0.7 or np.any(win == grid.OCCUPIED):
                        continue
                ok, reasons, slope, relief = self.evaluate_patch(x, y)
                if not ok:
                    continue
                psi = math.atan2(y - rover_xy[1], x - rover_xy[0])
                stand, pre = self.stand_poses((x, y), psi)
                if any(abs(v) > cfg.map_limit_m for v in (*stand, *pre)):
                    continue
                if self.evaluate_patch_flat(stand) > cfg.drill_max_rover_tilt_deg:
                    continue
                t, is_new = self.db.add(TargetType.DRILL_SITE.value, x, y,
                                        float(self.sim.height_at(x, y)), source="terrain_analysis",
                                        detection_status="MAPPED_TERRAIN" if grid is not None else
                                        "SIMULATOR_KNOWN", first_seen_s=self.sim.now,
                                        last_seen_s=self.sim.now)
                if t is None:
                    continue
                t.slope_deg, t.relief_m = slope, relief
                t.terrain_safety = "SAFE" if slope <= cfg.drill_max_slope_deg * 0.6 else "MARGINAL"
                t.distance = math.hypot(x - rover_xy[0], y - rover_xy[1])
                t.obstacle_density = self.detector._density(x, y)
                t.extra.update(psi=psi, stand=stand, pre=pre)
                t.size = (2 * cfg.drill_patch_radius_m, 2 * cfg.drill_patch_radius_m, 0.0)
                found.append(t)
        return found

    def evaluate_patch_flat(self, xy):
        return patch_stats(self.sim.height_at, xy[0], xy[1], 1.0, 5)[0]


# =====================================================================================================
# FUNCTIONALITY 2 - TARGET SELECTION
# =====================================================================================================

@dataclass
class Evaluation:
    target: ScienceTarget
    valid: bool
    score: float = 0.0
    reasons: list = field(default_factory=list)
    parts: dict = field(default_factory=dict)


class TargetSelector:
    """Scores targets. route_fn(target, kind) -> (status, length_m, message) is supplied by the mission,
    status in {"OK", "PARTIAL", "NONE"}."""

    def __init__(self, cfg: ScienceConfig, route_fn):
        self.cfg, self.route_fn = cfg, route_fn

    def static_checks(self, t: ScienceTarget, kind, bay_free=True):
        cfg, reasons = self.cfg, []
        if t.status in (TargetStatus.COMPLETED.value, TargetStatus.FAILED.value,
                        TargetStatus.REJECTED.value):
            reasons.append(f"already {t.status.lower()}")
        if not all(math.isfinite(v) for v in (t.x, t.y, t.z)):
            reasons.append("invalid coordinates")
        if t.distance > cfg.max_target_distance_m:
            reasons.append(f"{t.distance:.1f} m is beyond {cfg.max_target_distance_m:.0f} m")
        if t.terrain_safety == "UNSAFE":
            reasons.append("unsafe terrain")
        if kind == "arm":
            if t.target_type == TargetType.DRILL_SITE.value:
                reasons.append("not a sample object")
            if not t.arm_ok:
                reasons.append("arm-incompatible: " + t.extra.get("arm_note", "size/height"))
            if not bay_free:
                reasons.append("no free sample-bay slot")
            if t.body_id < 0:
                reasons.append("no physical body to grasp")
        else:
            if t.target_type != TargetType.DRILL_SITE.value:
                reasons.append("not a drilling location")
            if t.slope_deg > cfg.drill_max_slope_deg or t.relief_m > cfg.drill_max_relief_m:
                reasons.append("unsafe drilling surface")
        return reasons

    def score(self, t: ScienceTarget, kind, route_len=None):
        cfg, w = self.cfg, self.cfg.weights
        straight = max(t.distance, 0.1)
        parts = dict(
            distance=max(0.0, 1.0 - t.distance / cfg.max_target_distance_m),
            slope=max(0.0, 1.0 - t.slope_deg / (cfg.drill_max_slope_deg if kind == "drill"
                                                else cfg.target_max_slope_deg)),
            density=1.0 - t.obstacle_density,
            size=1.0 if kind == "drill" else max(0.0, 1.0 - abs(max(t.size) - 0.08) / 0.08),
            priority=cfg.priority.get(t.target_type, 0.5),
            route=1.0 if route_len is None else max(0.0, min(1.0, straight / max(route_len, straight))))
        return sum(w[k] * v for k, v in parts.items()) / sum(w.values()), parts

    def select(self, targets, kind, bay_free=True):
        """Return (best Evaluation or None, all evaluations). Route checks only for the top candidates."""
        evals, shortlist = [], []
        for t in targets:
            if (kind == "drill") != (t.target_type == TargetType.DRILL_SITE.value):
                continue
            reasons = self.static_checks(t, kind, bay_free)
            if reasons:
                evals.append(Evaluation(t, False, 0.0, reasons))
                continue
            score, parts = self.score(t, kind)
            shortlist.append(Evaluation(t, True, score, [], parts))
        shortlist.sort(key=lambda e: e.score, reverse=True)
        best, checked = None, 0
        for e in shortlist:
            if best is not None and checked >= self.cfg.top_k_route_checks:
                evals.append(e)                       # ranked lower: no route search needed
                continue
            checked += 1
            status, length, msg = self.route_fn(e.target, kind)
            if status != "OK":
                e.valid = False
                e.reasons.append(f"route: {msg}")
                e.target.accessibility = "NO_ROUTE" if status == "NONE" else "PARTIAL_ROUTE"
                evals.append(e)
                continue
            e.target.accessibility = "ACCESSIBLE"
            e.score, e.parts = self.score(e.target, kind, length)
            evals.append(e)
            if best is None or e.score > best.score:
                best = e
        return best, evals
