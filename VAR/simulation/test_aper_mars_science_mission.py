

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path

import numpy as np
import pybullet as p

try:
    from simulation import test_aper_mars_full_integration_updated as aper
except ImportError:                                                                          
    import test_aper_mars_full_integration_updated as aper

OUTPUT_DIR = Path(__file__).resolve().parent / "output"


                                                                                                       
                                                                                                 
                                              
                                                                                                       

@dataclass
class ScienceConfig:
    mission_name: str = "APER-X1 Phase 3 - Autonomous Mars Science Exploration"

                                                                                                    
    max_targets: int = 2                                                             
    max_arm_collections: int = 1                                                              
    max_drill_operations: int = 1
    required_arm_samples: int = 1                                        
    required_drill_samples: int = 1
    arm_attempts_per_target: int = 2                       
    max_failed_targets: int = 3
    bay_slots: dict = field(default_factory=lambda: {"rl": 1, "rr": 1})
    arm_order: tuple = ("rl", "rr")                                                                
    drill_core_arm: str = "rr"                                                                    

                                                                                                      
    mission_timeout_s: float = 3000.0
    return_time_threshold_s: float = 2400.0                                                      
    max_explore_moves: int = 2
    exploration_radius_m: float = 8.0
    outbound_test_m: float = 0.0                                                                    

                                                                                                       
    detection_range_m: float = aper.LIDAR_RANGE
    max_object_extent_m: float = 3.0                                                               
    min_object_extent_m: float = 0.03
    small_stone_max_m: float = 0.14                                                                         
    stone_max_m: float = 0.60
    lidar_confirm_radius_m: float = 0.45
    merge_distance_m: float = 0.60
    map_limit_m: float = 21.0                                                              

                                                                                                     
    arm_object_min_m: float = 2 * aper.GRIPPER_CLOSED + 0.065                                
    arm_object_max_m: float = 0.125                                                        
    arm_min_grasp_height_m: float = 0.15                                                               
    place_sample_site: str = "auto"                                    
    sample_site_distances_m: tuple = (7.0, 9.0, 6.0, 10.0)
    sample_site_clear_m: float = 4.0
    arm_predock_m: float = 4.5                                                               
    dock_speed: float = 1.5                                                                  
    dock_clearance_m: float = 0.015
    dock_feasible_window_m: float = 0.15
    dock_timeout_s: float = 90.0

                                                                                                       
    drill_standoff_m: float = abs(aper.DRILL_MOUNT[1]) + aper.DRILL_DEPLOY                               
    drill_patch_radius_m: float = 1.3                                                                    
    drill_max_slope_deg: float = 8.0
    drill_max_relief_m: float = 0.08
    drill_rock_clearance_m: float = 1.6
    drill_max_rover_tilt_deg: float = 10.0
    drill_approach_m: float = 3.5
    drill_site_radii_m: tuple = (4.0, 6.0, 8.0, 10.0)

                                                                                                         
    max_target_distance_m: float = 16.0
    target_max_slope_deg: float = 12.0
    density_radius_m: float = 3.0
    top_k_route_checks: int = 4
    weights: dict = field(default_factory=lambda: dict(
        distance=0.30, slope=0.20, density=0.15, size=0.10, priority=0.15, route=0.10))
    priority: dict = field(default_factory=lambda: dict(
        SMALL_STONE=1.0, STONE=0.7, LARGE_ROCK=0.3, DRILL_SITE=0.9))

                                                                                                          
    return_tolerance_m: float = 1.5                                                      
    return_retries: int = 2

                                                                                                         
    sample_output_dir: Path = OUTPUT_DIR
    report_output_dir: Path = OUTPUT_DIR


                                                                                                       
            
                                                                                                       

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
    distance: float = 0.0                                                      
    size: tuple = (0.0, 0.0, 0.0)                                                               
    accessibility: str = "UNEVALUATED"                                                                              
    terrain_safety: str = "UNKNOWN"                                             
    slope_deg: float = 0.0
    relief_m: float = 0.0
    obstacle_density: float = 0.0
    detection_status: str = "SIMULATOR_KNOWN"                                                   
    source: str = "simulator"                                                                      
    status: str = TargetStatus.DETECTED.value
    reject_reason: str = ""
    body_id: int = -1
    height_above_ground_m: float = 0.0                                            
    arm_ok: bool = False
    first_seen_s: float = 0.0
    last_seen_s: float = 0.0
    times_detected: int = 1
    extra: dict = field(default_factory=dict)                                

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
    collection_method: str                                       
    coordinates: tuple                                                            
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
        if new != SampleStatus.COLLECTION_FAILED and old in order and new in order\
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

    EXIT_OPENING = 0.016                                                                                         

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
        if ledge_height == 0.0:                                                                         
            return super()._choose_site(0.0)
        if not self.reachable()[0]:
            return None, None
        return p.getBasePositionAndOrientation(self.target_body)[0], 0.0

    def _spawn_sample(self, centre, heading):                                                 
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


                                                                                                       
                                                                                       
                                                                                                       

class TargetDetector:
    def __init__(self, sim, cfg, db: TargetDatabase, env):
        self.sim, self.cfg, self.db = sim, cfg, db
        self.bodies = {}                                                                       
        self.obstacle_boxes = []                                                                        
        self.env_keys = sorted(env.keys()) if isinstance(env, dict) else []
        self.grid = None                                                      
        self.pose_fn = lambda: tuple(sim.monitor.data["pos"][:2])
        self._scan_bodies(env)

                                                                                                         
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
            return False, f"size {ext[0]:.2f}x{ext[1]:.2f}x{ext[2]:.2f} m is outside the gripper range "\
                          f"{self.cfg.arm_object_min_m:.3f}-{self.cfg.arm_object_max_m:.3f} m"
        if height_above_ground < self.cfg.arm_min_grasp_height_m:
            return False, f"centre {height_above_ground:.2f} m above ground is below the arm's lowest "\
                          f"grasp height {self.cfg.arm_min_grasp_height_m:.2f} m"
        return True, ""

                                                                                                          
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

                                                                                                           
    def update(self):
        sim, cfg = self.sim, self.cfg
        rover = tuple(sim.monitor.data["pos"][:2])                                          
        est = self.pose_fn()
        new = updated = 0
        for uid, info in list(self.bodies.items()):
            existing = self.db.find_body(uid)
            if existing and existing.status in (TargetStatus.COMPLETED.value, TargetStatus.FAILED.value):
                continue                                                                                 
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
            if not kinds & {"medium", "large"}:                                                   
                continue
            pts = np.array([((k[0] + .5) * aper.CELL, (k[1] + .5) * aper.CELL) for k in group])
            cx, cy = pts.mean(axis=0)
            width = float(np.ptp(pts, axis=0).max() + aper.CELL)
            height = max(hazards[k][1] for k in group)
            if width > self.cfg.max_object_extent_m or math.hypot(cx - rover[0], cy - rover[1]) < 1.8:
                continue                                                                              
            if any(math.hypot(cx - bx, cy - by) <= r + 0.4 for bx, by, r in self.obstacle_boxes):
                continue                                                                          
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
                if grid is not None:                                                                     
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
                evals.append(e)                                                             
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


                                                                                                       
                                                                             
                                                                                                       

def decide_result(cfg, safety_stop, fatal, return_verified, arm_stored, drill_stored):
    """Mission status. Success is never reported when a required operation failed."""
    if safety_stop:
        return MissionResult.STOPPED_FOR_SAFETY
    if fatal and arm_stored + drill_stored == 0:
        return MissionResult.FAILED
    required_ok = arm_stored >= cfg.required_arm_samples and drill_stored >= cfg.required_drill_samples
    if required_ok and return_verified and not fatal:
        return MissionResult.COMPLETED
    if arm_stored + drill_stored > 0 or return_verified:
        return MissionResult.PARTIALLY_COMPLETED if (arm_stored + drill_stored > 0)\
            else MissionResult.FAILED
    return MissionResult.FAILED


REQUIRED_REPORT_KEYS = (
    "mission_id", "mission_name", "mission_start_time", "mission_end_time", "mission_duration_s",
    "mission_status", "exploration", "samples", "navigation", "state_transitions", "limitations")


def build_report(data: dict):
    """data is gathered by ScienceMission.collect_report_data(); the layout follows the specification."""
    cfg = data["cfg"]
    result = decide_result(cfg, data["safety_stop"], data["fatal"], data["return_verified"],
                           data["arm_stored"], data["drill_stored"])
    recs = data["sample_records"]
    return dict(
        mission_id=data["mission_id"], mission_name=cfg.mission_name,
        mission_start_time=data["start_iso"], mission_end_time=data["end_iso"],
        mission_duration_s=round(data["wall_s"], 1), simulated_duration_s=round(data["sim_s"], 1),
        mission_status=result.value, status_notes=data["notes"],
        exploration=dict(
            starting_coordinates=dict(zip("xy", map(lambda v: round(v, 3), data["start_xy"]))),
            final_coordinates=dict(zip("xy", map(lambda v: round(v, 3), data["final_xy"]))),
            base_coordinates=dict(zip("xy", map(lambda v: round(v, 3), data["base_xy"]))),
            targets_detected=data["targets_detected"], drill_sites_identified=data.get("drill_sites_identified", 0), targets_selected=data["targets_selected"],
            targets_visited=data["targets_visited"], duplicates_merged=data["duplicates"],
            invalid_targets_rejected=data["invalid"]),
        samples=dict(
            total_collected=data["arm_stored"] + data["drill_stored"],
            successful_arm_collections=data["arm_stored"],
            successful_drill_collections=data["drill_stored"],
            failed_collection_attempts=data["failed_attempts"],
            sample_ids=[r["sample_id"] for r in recs],
            collection_coordinates={r["sample_id"]: r["coordinates"] for r in recs},
            output_file=str(data["samples_path"])),
        navigation=dict(
            total_distance_travelled_m=round(data["true_distance"], 2),
            estimated_distance_travelled_m=round(data["est_distance"], 2),
            waypoints_completed=data["waypoints"], obstacles_mapped=data["obstacles"],
            avoidance_manoeuvres=data["avoidances"], replanning_events=data["replans"],
            return_to_base_status=data["return_status"],
            return_distance_from_base_m=data["return_error"]),
        state_transitions=data["transitions"],
        limitations=data["limitations"])


def print_summary(report):
    e, s, n = report["exploration"], report["samples"], report["navigation"]
    line = "=" * 72
    print("\n" + line + "\n APER-X1 | SCIENCE MISSION SUMMARY\n" + line)
    print(f"  Mission              {report['mission_id']}   {report['mission_status']}")
    print(f"  Duration             {report['mission_duration_s']} s wall, "
          f"{report['simulated_duration_s']} s simulated")
    print(f"  Start / final / base ({e['starting_coordinates']['x']}, {e['starting_coordinates']['y']}) / "
          f"({e['final_coordinates']['x']}, {e['final_coordinates']['y']}) / "
          f"({e['base_coordinates']['x']}, {e['base_coordinates']['y']})")
    print(f"  Targets              detected {e['targets_detected']}, selected {e['targets_selected']}, "
          f"visited {e['targets_visited']}")
    print(f"  Samples              {s['total_collected']} stored (arm {s['successful_arm_collections']}, "
          f"drill {s['successful_drill_collections']}), failed attempts {s['failed_collection_attempts']}")
    for sid in s["sample_ids"]:
        c = s["collection_coordinates"][sid]
        print(f"     {sid} at ({c[0]}, {c[1]}, {c[2]})")
    print(f"  Navigation           {n['total_distance_travelled_m']} m driven, {n['waypoints_completed']} "
          f"waypoints, {n['obstacles_mapped']} obstacles mapped, {n['replanning_events']} replans")
    print(f"  Return to base       {n['return_to_base_status']} (true distance to base "
          f"{n['return_distance_from_base_m']} m)")
    for note in report.get("status_notes", []):
        print(f"  Note                 {note}")
    print(line)


                                                                                                       
                                                     
                                                                                                       

LIMITATIONS = [
    "Target detection is simulator-assisted: positions and sizes come from PyBullet, gated by the LiDAR "
    "range and cross-checked against LiDAR returns (lidar_confirmed / detection_status).",
    "The existing arm cannot grasp below ~0.15 m above the ground, so loose ground stones are not "
    "arm-collectable; sources marked mission_placed are a ledge + sample stone created by this mission.",
    "PyBullet cannot cut soil: the drill core is the Phase 2 simulated core placed on the drill tray. "
    "Drill contact and rotation are measured; no material is removed from the terrain.",
    "The Phase 2 grasp is constraint-assisted after both fingers touch the stone.",
    "The project has no battery simulation, so the battery return trigger is not implemented.",
]


class ScienceMission:
    def __init__(self, cfg: ScienceConfig, sim: ScienceSim, arms: aper.ArmController,
                 base_mission: aper.Mission):
        self.cfg, self.sim, self.arms, self.base = cfg, sim, arms, base_mission
        self.mission_id = "APER-SCI-" + datetime.now().strftime("%Y%m%d-%H%M%S")
        self.db = TargetDatabase(cfg)
        self.samples = SampleManager(self.mission_id)
        self.detector = TargetDetector(sim, cfg, self.db, sim.captured_env)
        self.finder = DrillSiteFinder(sim, cfg, self.db, self.detector)
        self.selector = TargetSelector(cfg, self._route_check)
        self.drill = aper.Drill(sim)
        self.auto = None
        self.state = None
        self.transitions = []
        self.stop_after = ""
        self.plan_queue = []
        self.target = self.sample = self.dock = None
        self.arm_in_use = ""
        self.bay_used = {a: 0 for a in cfg.bay_slots}
        self.selected_ids, self.visited_ids = set(), set()
        self.stats = dict(arm_attempts=0, arm_failed=0, drill_attempts=0, drill_failed=0, legs=0)
        self.failed_targets = 0
        self.explore_moves = 0
        self.mapped_once = False
        self.return_requested = False
        self.return_status, self.return_error = "NOT_ATTEMPTED", None
        self.return_verified = False
        self.safety_stop, self.fatal, self.notes = False, "", []
        self.report = None
        self.t0_wall, self.t0_sim, self.start_iso = time.time(), 0.0, now_iso()
        self.base_true = self.base_est = self.start_true = (0.0, 0.0)
        self.handlers = {
            MissionState.MISSION_INITIALIZATION: self.st_initialization,
            MissionState.MISSION_EXPLORATION: self.st_exploration,
            MissionState.TARGET_DETECTION: self.st_detection,
            MissionState.TARGET_SELECTION: self.st_target_selection,
            MissionState.NAVIGATION_TO_TARGET: self.st_navigate_to_target,
            MissionState.SAMPLE_COLLECTION: self.st_sample_collection,
            MissionState.DRILL_LOCATION_SELECTION: self.st_drill_selection,
            MissionState.NAVIGATION_TO_DRILL_SITE: self.st_navigate_to_drill,
            MissionState.DRILLING: self.st_drilling,
            MissionState.SAMPLE_STORAGE: self.st_sample_storage,
            MissionState.NEXT_TARGET_SELECTION: self.st_next_target,
            MissionState.RETURN_TO_BASE: self.st_return_to_base,
            MissionState.MISSION_REPORT: self.st_report,
        }

                                                                                                         
    def transition(self, new, note=""):
        self.transitions.append(dict(from_state=self.state.value if self.state else None,
                                     to_state=new.value, sim_time_s=round(self.sim.now, 1), note=note))
        log("STATE", f"{self.state.value if self.state else '-'} -> {new.value}" +
            (f"  ({note})" if note else ""))
        self.state = new
        self.sim.status = new.value.lower()

    def request_return(self):
        """Operator return command (the 'return command is issued' trigger)."""
        self.return_requested = True

    def run(self):
        self.transition(MissionState.MISSION_INITIALIZATION)
        while self.state not in TERMINAL_STATES:
            if self.state not in (MissionState.RETURN_TO_BASE, MissionState.MISSION_REPORT,
                                  MissionState.MISSION_INITIALIZATION)\
                    and self.sim.now - self.t0_sim > self.cfg.mission_timeout_s:
                self.notes.append("mission timeout reached")
                self.transition(MissionState.RETURN_TO_BASE, "mission timeout")
                continue
            current = self.state
            try:
                nxt, note = self.handlers[current]()
            except aper.MissionAbort as exc:
                nxt, note = self._on_abort(current, exc)
            except Exception as exc:                                                              
                import traceback
                traceback.print_exc()
                self.fatal = f"{type(exc).__name__}: {exc}"
                nxt, note = (MissionState.MISSION_REPORT, f"unexpected error: {self.fatal}")
                if current == MissionState.MISSION_REPORT:
                    nxt = MissionState.MISSION_FAILED
            if self.stop_after and current.value == self.stop_after and nxt not in TERMINAL_STATES:
                nxt, note = MissionState.MISSION_REPORT, f"stopped after {self.stop_after} (test)"
            self.transition(nxt, note)
        return self.report

    def _on_abort(self, state, exc):
        log("SAFETY", f"{exc}")
        try:
            self.sim.drive.stop_rover()
        except Exception:
            pass
        if state == MissionState.MISSION_INITIALIZATION:
            self.fatal = f"initialisation failed: {exc}"
            return MissionState.MISSION_REPORT, self.fatal
        self.safety_stop = True
        self.notes.append(f"safety stop: {exc}")
        return MissionState.MISSION_REPORT, f"safe stop: {exc}"

                                                                                                         
    def stop_and_settle(self):
        a = self.auto
        a.drive.stop_rover()
        a.tick(1)
        self.sim.brake_and_settle()
        a.drive.set_curvature(0.0)
        a.hold(1.0)

    def prepare_to_drive(self):
        sim = self.sim
        if sim.monitor.unsafe_reason:
            raise aper.MissionAbort(f"rover unsafe: {sim.monitor.unsafe_reason}")
        if not self.arms.all_folded() and not self.arms.fold_all():
            return False, "arms could not be folded"
        if sim.model.q("drill_extension_joint") > 0.005 and not self.drill.retract():
            return False, "drill could not be retracted"
        if sim.model.q("drill_deploy_joint") > 0.02 and not self.drill.deploy(0.0):
            return False, "drill boom could not be stowed"
        return True, ""

    def free_goal(self, goal):
        grid = self.auto.grid
        blocked = grid.inflated(aper.PLAN_LAST_MARGIN)
        for radius in (0.0, 0.6, 1.2, 1.8, 2.4):
            for deg in ((0,) if radius == 0.0 else range(0, 360, 45)):
                q = (goal[0] + radius * math.cos(math.radians(deg)),
                     goal[1] + radius * math.sin(math.radians(deg)))
                ix, iy = grid.to_cell(*q)
                if grid.inside(ix, iy) and 2 <= ix < grid.nx - 2 and 2 <= iy < grid.ny - 2\
                        and not blocked[iy, ix]:
                    return q
        return None

    def navigate_to(self, goal, label, exact=False):
        """One navigation leg with the existing planner (A*), tracker, avoidance and replanning."""
        auto, sim = self.auto, self.sim
        ok, why = self.prepare_to_drive()
        if not ok:
            return False, why
        target = tuple(goal) if exact else self.free_goal(goal)
        if target is None:
            return False, "destination is blocked by mapped obstacles"
        auto.goal, auto.recoveries = target, 0
        sim.gps.add_target(target[0], target[1], label)
        sim.waypoint_text = f"{label} ({target[0]:.1f}, {target[1]:.1f})"
        self.stats["legs"] += 1
        if not auto.plan_with_retries():
            self.stop_and_settle()
            return False, f"no route: {auto.planner.message}"
        ok, detail = auto.navigate()
        self.stop_and_settle()
        return ok, detail

    def route_to(self, goal):
        """Planner query only. ('OK'|'PARTIAL'|'NONE', length, message)"""
        planner, auto = self.auto.planner, self.auto
        result = planner.plan(auto.pose(), goal)
        if result is None:
            return "NONE", 0.0, planner.message
        pts = result[0]
        length = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
        return ("PARTIAL" if planner.partial else "OK"), length, planner.message

                                                                                                           
    def arm_site_local(self, arm):
        (mx, my, _), _ = self.arms.mount_frame(arm)
        return (mx - 0.34, my)                                                                               

    def arm_dock_plan(self, target, arm):
        rover = self.auto.pose()
        psi = math.atan2(target.y - rover[1], target.x - rover[0])                              
        off = rot2(psi, self.arm_site_local(arm))
        centre = (target.x - off[0], target.y - off[1])
        predock = (centre[0] + self.cfg.arm_predock_m * math.cos(psi),
                   centre[1] + self.cfg.arm_predock_m * math.sin(psi))
        return dict(arm=arm, psi=psi, center=centre, predock=predock)

    def free_arm(self):
        reserved = self.cfg.drill_core_arm if self.drill_ops_pending() else None
        for arm in self.cfg.arm_order:
            if arm == reserved:
                continue
            if self.bay_used.get(arm, 0) < self.cfg.bay_slots.get(arm, 0):
                return arm
        return None

    def drill_ops_pending(self):
        done = len(self.samples.by_method("DRILL", SampleStatus.STORED))
        return done < self.cfg.max_drill_operations and "drill" in self.plan_queue

    def _route_check(self, target, kind):
        if kind == "arm":
            arm = self.free_arm()
            if arm is None:
                return "NONE", 0.0, "no free bay slot"
            plan = self.arm_dock_plan(target, arm)
            if any(abs(v) > aper.MAP_WIDTH_M / 2 - 3 for v in plan["predock"]):
                return "NONE", 0.0, "approach point is outside the map"
            return self.route_to(plan["predock"])
        pre, stand = target.extra["pre"], target.extra["stand"]
        grid = self.auto.grid
        ix, iy = grid.to_cell(*stand)
        if not grid.inside(ix, iy) or grid.inflated(aper.PLAN_LAST_MARGIN)[iy, ix]:
            return "NONE", 0.0, "working position is blocked"
        return self.route_to(pre)

                                                                                                           
    def st_initialization(self):
        cfg, sim = self.cfg, self.sim
        self.base.initialise()                                                                   
        self.base.require("wheel direction", self.base.tests.calibrate_direction)
        self.auto = TrackedAutonomy(sim, self.arms)
        ok, detail = self.auto.initialise()
        if not ok:
            self.fatal = detail
            return MissionState.MISSION_REPORT, detail
        self.t0_sim = sim.now
        self.detector.grid = self.finder.grid = self.auto.grid
        self.detector.pose_fn = self.auto.pose
        d = sim.monitor.data
        self.base_est = tuple(self.auto.start)
        self.base_true = self.start_true = tuple(d["pos"][:2])
        self.base_yaw = d["yaw"]
        log("BASE", f"recorded: estimated ({self.base_est[0]:.2f}, {self.base_est[1]:.2f}), "
                    f"true ({self.base_true[0]:.2f}, {self.base_true[1]:.2f}), "
                    f"yaw {math.degrees(self.base_yaw):.0f} deg")
        self._maybe_place_sample_site()
        queue, a, dr = [], cfg.max_arm_collections, cfg.max_drill_operations
        while len(queue) < cfg.max_targets and (a or dr):
            if a:
                queue.append("arm")
                a -= 1
            if len(queue) < cfg.max_targets and dr:
                queue.append("drill")
                dr -= 1
        self.plan_queue = queue
        log("PLAN", f"science plan: {queue}")
        return MissionState.MISSION_EXPLORATION, "rover, sensors and navigation ready"

    def _maybe_place_sample_site(self):
        cfg, sim = self.cfg, self.sim
        if cfg.place_sample_site == "never" or cfg.max_arm_collections == 0:
            return
        if cfg.place_sample_site == "auto":
            for uid in self.detector.bodies:
                centre, ext = body_box(uid)
                if self.detector.arm_geometry_ok(ext, centre[2] - float(sim.height_at(
                        centre[0], centre[1])))[0]:
                    log("SITE", "the environment already has an arm-collectable stone; none placed")
                    return
        base = self.base_true
        for dist in cfg.sample_site_distances_m:
            for deg in range(0, 360, 30):
                x = base[0] + dist * math.cos(math.radians(deg))
                y = base[1] + dist * math.sin(math.radians(deg))
                psi = math.atan2(y - base[1], x - base[0])
                if self._site_ok(x, y, psi):
                    self._create_sample_fixture(x, y, psi)
                    return
        self.notes.append("no clear flat spot found for the mission-placed sample site")
        log("SITE", "no clear flat spot found for a sample site")

    def _site_ok(self, x, y, psi):
        cfg, sim = self.cfg, self.sim
                                                                                                           
        for s in (0.0, 1.5, 3.0, 4.5, 6.0):
            px, py = x + s * math.cos(psi), y + s * math.sin(psi)
            if abs(px) > cfg.map_limit_m - 2 or abs(py) > cfg.map_limit_m - 2:
                return False
            slope, relief = patch_stats(sim.height_at, px, py, 1.3, 5)
            if slope > 5.0 or relief > 0.10:
                return False
            clear = cfg.sample_site_clear_m if s == 0.0 else 2.2
            if any(math.hypot(bx - px, by - py) < clear + r - 0.3
                   for bx, by, r in self.detector.known_rock_xy()):
                return False
        return True

    def _create_sample_fixture(self, x, y, psi):
        """Ledge + stone: the same fixture Phase 2's SampleCollector builds, placed where the rover can dock."""
        size, ledge_h = aper.SampleCollector.SIZE, aper.SAMPLE_LEDGE_HEIGHT
        gz = float(self.sim.height_at(x, y))
        orn = p.getQuaternionFromEuler((0, 0, psi))

        def box(mass, half, pos, rgba):
            return p.createMultiBody(
                mass, p.createCollisionShape(p.GEOM_BOX, halfExtents=half),
                p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=rgba), pos, orn)

        ledge = box(0.0, [0.05, 0.05, ledge_h / 2], (x, y, gz + ledge_h / 2), [0.45, 0.25, 0.15, 1])
        stone = box(0.1, [size / 2] * 3, (x, y, gz + ledge_h + size / 2 + 0.005), [0.85, 0.45, 0.2, 1])
        p.changeDynamics(stone, -1, lateralFriction=1.2, rollingFriction=0.01, spinningFriction=0.01)
        self.detector.register_fixture(stone, ledge)
        self.sim.run(0.6)
        log("SITE", f"mission-placed sample stone on a ledge at ({x:.2f}, {y:.2f}) "
                    f"(no arm-collectable stone existed in the environment)")

                                                                                                             
    def st_exploration(self):
        auto = self.auto
        if not self.mapped_once:
            self.mapped_once = True
            ok, detail = auto.initial_mapping()                                                        
            log("MAP", detail)
            if not ok:
                self.notes.append(f"initial mapping weak: {detail}")
            if self.cfg.outbound_test_m > 0:
                goal = (self.base_est[0] + self.cfg.outbound_test_m, self.base_est[1])
                ok, detail = self.navigate_to(goal, "OUTBOUND")
                log("EXPLORE", f"outbound leg: {detail}")
        else:
            self.explore_moves += 1
            if not self._explore_move():
                self.notes.append("exploration move failed")
            auto.hold(2 * math.pi / aper.MAST_SPEED)
        return MissionState.TARGET_DETECTION, "LiDAR map updated"

    def _explore_move(self):
        auto = self.auto
        here = auto.pose()
        for k in range(8):
            ang = math.radians(45 * k + 30 * self.explore_moves)
            goal = (here[0] + self.cfg.exploration_radius_m * math.cos(ang),
                    here[1] + self.cfg.exploration_radius_m * math.sin(ang))
            if abs(goal[0]) > self.cfg.map_limit_m or abs(goal[1]) > self.cfg.map_limit_m:
                continue
            if self.route_to(goal)[0] != "OK":
                continue
            ok, detail = self.navigate_to(goal, "EXPLORE")
            log("EXPLORE", f"move to ({goal[0]:.1f}, {goal[1]:.1f}): {detail}")
            return ok
        return False

                                                                                                               
    def st_detection(self):
        new, updated = self.detector.update()
        by_type = {}
        for t in self.db.all():
            by_type[t.target_type] = by_type.get(t.target_type, 0) + 1
        log("DETECT", f"{new} new, {updated} updated, {len(self.db)} in database {by_type}")
        return MissionState.TARGET_SELECTION, f"{len(self.db)} targets known"

                                                                                                                 
    def _log_ranking(self, evals, kind):
        valid = sorted((e for e in evals if e.valid), key=lambda e: -e.score)
        for e in valid[:3]:
            log("SELECT", f"{kind}: {e.target.target_id} {e.target.target_type} score {e.score:.2f} "
                          f"at ({e.target.x:.1f}, {e.target.y:.1f}) d={e.target.distance:.1f} m")
        reasons = {}
        for e in evals:
            if not e.valid and e.reasons:
                key = e.reasons[0].split(":")[0] if e.reasons[0].startswith("route") else e.reasons[0][:60]
                reasons[key] = reasons.get(key, 0) + 1
        if reasons:
            log("SELECT", f"{kind}: rejected {sum(reasons.values())}: {reasons}")

    def _stop_conditions(self):
        if self.return_requested:
            return "return command"
        if self.sim.now - self.t0_sim >= self.cfg.return_time_threshold_s:
            return "time threshold"
        if self.failed_targets >= self.cfg.max_failed_targets:
            return "too many failed targets"
        return ""

    def st_target_selection(self):
        why = self._stop_conditions()
        if why:
            return MissionState.RETURN_TO_BASE, why
        if not self.plan_queue:
            return MissionState.RETURN_TO_BASE, "science plan complete"
        kind = self.plan_queue[0]
        self.detector.update()
        if kind == "drill":
            return MissionState.DRILL_LOCATION_SELECTION, "next operation is drilling"
        arm = self.free_arm()
        best, evals = self.selector.select(self.db.all(), "arm", bay_free=arm is not None)
        self._log_ranking(evals, "arm")
        if best is None:
            if self.explore_moves < self.cfg.max_explore_moves:
                return MissionState.MISSION_EXPLORATION, "no valid sample target; exploring further"
            self.plan_queue.pop(0)
            self.notes.append("no valid arm-collectable target")
            return MissionState.NEXT_TARGET_SELECTION, "no valid sample target"
        t = best.target
        t.status = TargetStatus.SELECTED.value
        self.selected_ids.add(t.target_id)
        self.target, self.arm_in_use = t, arm
        self.dock = self.arm_dock_plan(t, arm)
        self.sample = self.samples.create(t, "ROBOTIC_ARM", "STONE", arm)
        self.samples.set_status(self.sample, SampleStatus.COLLECTION_PENDING,
                                f"selected score {best.score:.2f}, route verified to {self.dock['predock']}")
        return MissionState.NAVIGATION_TO_TARGET, f"{t.target_id} with arm {arm}"

                                                                                                             
    def _fail_target(self, reason, drill=False):
        t, rec = self.target, self.sample
        if t is not None:
            t.status = TargetStatus.FAILED.value
            t.reject_reason = reason
        if rec is not None:
            self.samples.set_status(rec, SampleStatus.COLLECTION_FAILED, reason, self.sim.now)
        self.failed_targets += 1
        if self.plan_queue:
            self.plan_queue.pop(0)
        self.notes.append(f"{t.target_id if t else '?'}: {reason}")
        log("FAIL", reason)

    def st_navigate_to_target(self):
        ok, detail = self.navigate_to(self.dock["predock"], "SAMPLE APPROACH")
        if not ok:
            self._fail_target(f"navigation to the sample approach point failed: {detail}")
            return MissionState.NEXT_TARGET_SELECTION, "navigation failed"
        return MissionState.SAMPLE_COLLECTION, detail

    def min_clearance(self, bodies):
        best = math.inf
        for b in bodies:
            for c in p.getClosestPoints(self.sim.model.body, b, 0.3):
                best = min(best, c[8])
        return best

    def creep(self, direction, seconds):
        auto = self.auto
        auto.drive.set_curvature(0.0)
        auto.drive.set_wheel_speed(direction * 0.8)
        for _ in range(max(1, int(seconds / (16 * aper.TIME_STEP)))):
            auto.tick(16)
        self.stop_and_settle()

    def dock_to_sample(self, collector, ledge):
        """Reverse onto the sample until the existing IK says the rear arm can reach it."""
        cfg, sim, auto = self.cfg, self.sim, self.auto
        drive, plan = auto.drive, self.dock
        psi, c = plan["psi"], plan["center"]
        ax, nx = (math.cos(psi), math.sin(psi)), (-math.sin(psi), math.cos(psi))
        near = [b for b in self.detector.bodies if b != collector.target_body and math.hypot(
            body_box(b)[0][0] - c[0], body_box(b)[0][1] - c[1]) < 9.0]
        watch = [collector.target_body] + near + ([ledge] if ledge else [])
        ok_reach, deadline = False, sim.now + cfg.dock_timeout_s
        drive.set_curvature(0.0)
        while sim.now < deadline:
            pos, orn = sim.model.base_pose()
            yaw = p.getEulerFromQuaternion(orn)[2]
            rel = (pos[0] - c[0], pos[1] - c[1])
            a = rel[0] * ax[0] + rel[1] * ax[1]                                                    
            e = rel[0] * nx[0] + rel[1] * nx[1]                                                 
            h = aper.wrap_angle(yaw - psi)
            if self.min_clearance(watch) < cfg.dock_clearance_m:
                self.stop_and_settle()
                return False, "stopped: rover body too close to the sample or a rock"
            if a <= cfg.dock_feasible_window_m:
                if collector.reachable()[0]:
                    ok_reach = True
                    break
                if a < -0.12:
                    self.stop_and_settle()
                    return False, "dock pose passed and the stone is still not reachable"
            curv = aper.clamp(0.5 * (h - aper.clamp(0.5 * e, -0.45, 0.45)), -drive.max_curv,
                              drive.max_curv)
            drive.set_curvature(curv)
            drive.drive_backward(cfg.dock_speed)
            auto.tick(16)
        self.stop_and_settle()
        for _ in range(4):                                                                      
            ok, why = collector.reachable()
            if ok:
                return True, "docked: stone reachable by the arm, collision-free arm path"
            pos, _ = sim.model.base_pose()
            a = (pos[0] - c[0]) * ax[0] + (pos[1] - c[1]) * ax[1]
            self.creep(-1 if a > 0.0 else 1, 0.6)
        return False, f"could not reach the stone: {collector.reachable()[1]}"

    def st_sample_collection(self):
        sim, t, rec, arm = self.sim, self.target, self.sample, self.arm_in_use
        self.visited_ids.add(t.target_id)
        if not sim.monitor.calm() and not sim.brake_and_settle():
            self._fail_target("rover not stable before arm operation")
            return MissionState.NEXT_TARGET_SELECTION, "unstable"
        if not self.arms.all_folded():
            self._fail_target("other arms are not folded")
            return MissionState.NEXT_TARGET_SELECTION, "arms not folded"
        ledge = self.detector.bodies[t.body_id].get("ledge")
        collector = TargetSampleCollector(sim, self.arms, arm, t.body_id)
        ok, msg = self.dock_to_sample(collector, ledge)
        log("DOCK", msg)
        if not ok:
            self._fail_target(msg)
            return MissionState.NEXT_TARGET_SELECTION, msg
        self.samples.set_status(rec, SampleStatus.COLLECTING, msg, sim.now)
        stored, msg = False, ""
        for attempt in range(1, self.cfg.arm_attempts_per_target + 1):
            self.stats["arm_attempts"] += 1
            log("ARM", f"collection attempt {attempt} with arm {arm}")
            stored, msg = collector.collect()
            if stored and collector._in_drawer():
                break
            stored = False
            self.stats["arm_failed"] += 1
            log("ARM", f"attempt {attempt} failed: {msg}")
            if sim.monitor.unsafe_reason or not self.arms.all_folded():
                break
            if not collector.reachable()[0]:
                break
        if not stored:
            self._fail_target(f"arm collection failed: {msg}")
            return MissionState.NEXT_TARGET_SELECTION, "collection failed"
        self.samples.set_status(rec, SampleStatus.COLLECTED,
                                f"two-finger contact and lift verified: {msg}", sim.now)
        self.samples.set_status(rec, SampleStatus.STORED,
                                "stone verified inside the sample_bay_drawer volume", sim.now)
        self.bay_used[arm] += 1
        t.status = TargetStatus.COMPLETED.value
        self.plan_queue.pop(0)
        self.auto.tick(1)
        return MissionState.NEXT_TARGET_SELECTION, f"{rec.sample_id} stored"

                                                                                                              
    def st_drill_selection(self):
        rover = self.auto.pose()
        self.finder.find(rover)
        best, evals = self.selector.select(self.db.all(), "drill")
        self._log_ranking(evals, "drill")
        if best is None:
            if self.explore_moves < self.cfg.max_explore_moves:
                return MissionState.MISSION_EXPLORATION, "no valid drill site; exploring further"
            self.plan_queue.pop(0)
            self.notes.append("no safe drilling location found")
            return MissionState.NEXT_TARGET_SELECTION, "no safe drill site"
        t = best.target
        t.status = TargetStatus.SELECTED.value
        self.selected_ids.add(t.target_id)
        self.target = t
        self.sample = self.samples.create(t, "DRILL", "DRILL_CORE", self.cfg.drill_core_arm)
        self.samples.set_status(self.sample, SampleStatus.COLLECTION_PENDING,
                                f"drill site score {best.score:.2f}, slope {t.slope_deg:.1f} deg, "
                                f"relief {t.relief_m:.2f} m")
        return MissionState.NAVIGATION_TO_DRILL_SITE, f"{t.target_id} at ({t.x:.1f}, {t.y:.1f})"

    def drill_point(self):
        pos, orn = self.sim.model.base_pose()
        yaw = p.getEulerFromQuaternion(orn)[2]
        off = rot2(yaw, (0.0, -self.cfg.drill_standoff_m))
        return (pos[0] + off[0], pos[1] + off[1])

    def st_navigate_to_drill(self):
        t = self.target
        for label, goal in (("DRILL APPROACH", t.extra["pre"]), ("DRILL SITE", t.extra["stand"])):
            ok, detail = self.navigate_to(goal, label)
            if not ok:
                self._fail_target(f"navigation to the drill site failed ({label}): {detail}")
                return MissionState.NEXT_TARGET_SELECTION, "navigation failed"
        d = self.drill_point()
        good, reasons, slope, relief = self.finder.evaluate_patch(*d)
        if not good:
            self._fail_target("actual drill point is not safe: " + "; ".join(reasons))
            return MissionState.NEXT_TARGET_SELECTION, "drill point unsafe"
        log("DRILL", f"working position reached; drill axis at ({d[0]:.2f}, {d[1]:.2f}), "
                     f"slope {slope:.1f} deg, relief {relief:.2f} m")
        return MissionState.DRILLING, "at the working position"

    def _drill_preconditions(self):
        sim, cfg = self.sim, self.cfg
        if sim.monitor.unsafe_reason:
            return False, f"rover unsafe: {sim.monitor.unsafe_reason}"
        if not sim.brake_and_settle():
            return False, "rover did not settle"
        d = sim.monitor.data
        tilt = max(abs(d["roll"]), abs(d["pitch"]))
        if tilt > cfg.drill_max_rover_tilt_deg:
            return False, f"chassis tilt {tilt:.1f} deg exceeds {cfg.drill_max_rover_tilt_deg:.1f} deg"
        if sum(d["contacts"].values()) < 4:
            return False, f"only {sum(d['contacts'].values())}/4 wheels on the ground"
        if sim.model.q("drill_extension_joint") > 0.01 or sim.model.q("drill_deploy_joint") > 0.02:
            return False, "drill is not retracted"
        if not self.arms.all_folded():
            return False, "arms are not folded"
        if sim.ground.get("traversable") is False:
            return False, "ground report says the surface is steep"
        return True, "stable, drill retracted, arms folded, surface accepted"

    def st_drilling(self):
        sim, t, rec = self.sim, self.target, self.sample
        self.visited_ids.add(t.target_id)
        ok, msg = self._drill_preconditions()
        log("DRILL", f"pre-checks: {msg}")
        if not ok:
            self._fail_target("drilling refused: " + msg)
            return MissionState.NEXT_TARGET_SELECTION, msg
        self.samples.set_status(rec, SampleStatus.COLLECTING, "drill pre-checks passed: " + msg, sim.now)
        self.stats["drill_attempts"] += 1
        ok, detail = self.drill.operate(self.arms)                                                         
        log("DRILL", f"{'OK' if ok else 'FAILED'}: {detail}")
        if not ok:
            self.stats["drill_failed"] += 1
            self._stow_drill()
            self._fail_target(f"drilling failed: {detail}")
            return MissionState.NEXT_TARGET_SELECTION, "drilling failed"
        rec.evidence = "drill contact and rotation verified: " + detail
        return MissionState.SAMPLE_STORAGE, "drill contact verified"

    def _stow_drill(self):
        if self.sim.monitor.unsafe_reason is None:
            self.drill.retract()
            return self.drill.deploy(0.0)
        return False

    def st_sample_storage(self):
        sim, t, rec = self.sim, self.target, self.sample
        collector = CoreSampleCollector(sim, self.arms, self.cfg.drill_core_arm, from_tray=True)
        stored, msg = collector.collect()                                                                   
        stored = stored and collector._in_drawer()
        stowed = self._stow_drill()
        if not stored:
            self.stats["drill_failed"] += 1
            self._fail_target(f"drill core was not stored: {msg}")
            return MissionState.NEXT_TARGET_SELECTION, "storage failed"
        self.samples.set_status(rec, SampleStatus.COLLECTED,
                                "drill contact verified; simulated core lifted from the tray: " + msg,
                                sim.now)
        self.samples.set_status(rec, SampleStatus.STORED,
                                f"core verified inside the sample bay; drill stowed={stowed}", sim.now)
        self.bay_used[self.cfg.drill_core_arm] += 1
        t.status = TargetStatus.COMPLETED.value
        self.plan_queue.pop(0)
        self.auto.tick(1)
        return MissionState.NEXT_TARGET_SELECTION, f"{rec.sample_id} stored"

                                                                                                               
    def st_next_target(self):
        why = self._stop_conditions()
        if why:
            return MissionState.RETURN_TO_BASE, why
        if not self.plan_queue:
            return MissionState.RETURN_TO_BASE, "configured science plan finished"
        if len(self.selected_ids) >= self.cfg.max_targets:
            return MissionState.RETURN_TO_BASE, "target limit reached"
        return MissionState.TARGET_DETECTION, f"continuing: {self.plan_queue}"

                                                                                                                
    def st_return_to_base(self):
        sim, cfg = self.sim, self.cfg
        self.return_status = "IN_PROGRESS"
        for attempt in range(cfg.return_retries + 1):
            ok, detail = self.navigate_to(self.base_est, "BASE")
            true_d = math.dist(sim.monitor.data["pos"][:2], self.base_true)
            self.return_error = round(true_d, 2)
            log("RETURN", f"attempt {attempt + 1}: navigation {'ok' if ok else 'failed'} ({detail}); "
                          f"true distance to base {true_d:.2f} m")
            if true_d <= cfg.return_tolerance_m:
                self.return_verified = True
                break
        self.return_status = "ARRIVED_VERIFIED" if self.return_verified else "NOT_ARRIVED"
        if not self.return_verified:
            self.notes.append(f"did not reach the base (true distance {self.return_error} m)")
        return MissionState.MISSION_REPORT, self.return_status

                                                                                                                 
    def collect_report_data(self, end_wall_iso):
        a, sim = self.auto, self.sim
        if a is not None:
            a._count_waypoints()
        samples = self.samples
        arm_ok = len(samples.by_method("ROBOTIC_ARM"))
        drill_ok = len(samples.by_method("DRILL"))
        attempts_failed = self.stats["arm_failed"] + self.stats["drill_failed"]
        pos = sim.monitor.data.get("pos", (0.0, 0.0, 0.0)) if p.isConnected() else (0.0, 0.0, 0.0)
        return dict(
            cfg=self.cfg, mission_id=self.mission_id, start_iso=self.start_iso, end_iso=end_wall_iso,
            wall_s=time.time() - self.t0_wall, sim_s=sim.now - self.t0_sim,
            safety_stop=self.safety_stop, fatal=self.fatal, return_verified=self.return_verified,
            arm_stored=arm_ok, drill_stored=drill_ok, notes=list(self.notes),
            start_xy=self.start_true, final_xy=tuple(pos[:2]), base_xy=self.base_true,
            targets_detected=sum(1 for t in self.db.all() if t.target_type != 'DRILL_SITE'),
            drill_sites_identified=sum(1 for t in self.db.all() if t.target_type == 'DRILL_SITE'), targets_selected=len(self.selected_ids),
            targets_visited=len(self.visited_ids), duplicates=self.db.duplicates_merged,
            invalid=self.db.invalid_rejected, failed_attempts=attempts_failed,
            sample_records=[r.to_dict() for r in samples.records.values()],
            samples_path=self.cfg.sample_output_dir / "science_samples.json",
            true_distance=a.true_travelled if a else 0.0, est_distance=a.travelled if a else 0.0,
            waypoints=a.waypoints_passed if a else 0,
            obstacles=a.mapper.obstacle_count() if a else 0, avoidances=a.avoidances if a else 0,
            replans=a.replans if a else 0, return_status=self.return_status,
            return_error=self.return_error, transitions=self.transitions, limitations=LIMITATIONS)

    def st_report(self):
        if p.isConnected():
            try:
                self.base.shutdown()                                                                     
            except aper.MissionAbort as exc:
                self.notes.append(f"shutdown: {exc}")
        data = self.collect_report_data(now_iso())
        self.report = build_report(data)
        self.samples.save(self.cfg.sample_output_dir)
        self.cfg.report_output_dir.mkdir(parents=True, exist_ok=True)
        path = self.cfg.report_output_dir / "science_mission_report.json"
        path.write_text(json.dumps(self.report, indent=2), encoding="utf-8")
        print_summary(self.report)
        print(f"  Files                {path}\n                       {data['samples_path']}")
        status = self.report["mission_status"]
        if status == MissionResult.STOPPED_FOR_SAFETY.value:
            return MissionState.MISSION_SAFE_STOP, status
        if status == MissionResult.FAILED.value:
            return MissionState.MISSION_FAILED, status
        return MissionState.MISSION_COMPLETED, status


                                                                                                       
       
                                                                                                       

class Checks:
    def __init__(self, title):
        self.title, self.rows = title, []

    def check(self, name, condition, evidence=""):
        self.rows.append((name, bool(condition), evidence))
        print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f"   [{evidence}]" if evidence else ""))
        return bool(condition)

    def ok(self):
        return all(r[1] for r in self.rows) and bool(self.rows)


def logic_tests():
    """Tests 1(db), 2, 5, 7 on synthetic data: no physics, no claims about the simulator."""
    cfg = ScienceConfig(sample_output_dir=OUTPUT_DIR / "_selftest", report_output_dir=OUTPUT_DIR / "_selftest")
    c = Checks("logic")
    print("\nTEST 1 - target database")
    db = TargetDatabase(cfg)
    a, new_a = db.add("STONE", 3.0, 2.0, 0.0, body_id=7)
    b, new_b = db.add("STONE", 3.0, 2.0, 0.0, body_id=7)
    d, new_d = db.add("STONE", 3.2, 2.1, 0.0)
    bad, _ = db.add("STONE", float("nan"), 0.0, 0.0)
    far, _ = db.add("STONE", 90.0, 0.0, 0.0)
    c.check("same body is not duplicated", a is b and new_a and not new_b and len(db) == 1)
    c.check("nearby position merges with the existing entry", d is a and not new_d and len(db) == 1)
    c.check("NaN and out-of-map targets are rejected", bad is None and far is None
            and db.invalid_rejected == 2)

    print("\nTEST 2 - target selection")

    def mk(i, typ, x, y, **kw):
        t, _ = db.add(typ, x, y, 0.0, body_id=100 + i, size=kw.pop("size", (0.08, 0.08, 0.08)))
        t.arm_ok, t.distance, t.terrain_safety = kw.pop("arm_ok", True), kw.pop("dist", 5.0), "SAFE"
        for k, v in kw.items():
            setattr(t, k, v)
        return t

    near = mk(1, "SMALL_STONE", 5, 0, dist=4.0)
    farther = mk(2, "SMALL_STONE", 9, 0, dist=9.0)
    done = mk(3, "SMALL_STONE", 1, 1, dist=1.0, status=TargetStatus.COMPLETED.value)
    unsafe = mk(4, "SMALL_STONE", 2, 2, dist=2.0, terrain_safety="UNSAFE")
    big = mk(5, "LARGE_ROCK", 3, 3, dist=3.0, arm_ok=False, size=(1.2, 1.2, 0.9))
    blocked = mk(6, "SMALL_STONE", 4, 4, dist=3.0)

    def route(t, kind):
        return ("NONE", 0.0, "no safe route") if t is blocked else ("OK", t.distance * 1.2, "ok")

    sel = TargetSelector(cfg, route)
    best, evals = sel.select(db.all(), "arm")
    c.check("selects the nearest reachable valid target", best is not None and best.target is near)
    reasons = {e.target.target_id: e.reasons for e in evals if not e.valid}
    c.check("rejects an already collected target", bool(reasons.get(done.target_id)))
    c.check("rejects an unsafe-terrain target", bool(reasons.get(unsafe.target_id)))
    c.check("rejects an arm-incompatible rock", bool(reasons.get(big.target_id)))
    c.check("rejects a target with no safe route", bool(reasons.get(blocked.target_id))
            and blocked.accessibility == "NO_ROUTE")
    for t in (near, farther):
        t.status = TargetStatus.COMPLETED.value
    best, _ = sel.select(db.all(), "arm")
    c.check("no valid target -> nothing selected", best is None)
    site = db.add("DRILL_SITE", -4.0, 1.0, 0.0)[0]
    site.slope_deg, site.relief_m, site.terrain_safety, site.distance = 20.0, 0.01, "SAFE", 4.0
    best, evals = sel.select(db.all(), "drill")
    c.check("an unsafe drilling slope is rejected for drilling", best is None)
    site.slope_deg = 3.0
    best, _ = sel.select(db.all(), "drill")
    c.check("a flat drilling site is accepted", best is not None and best.target is site)

    print("\nTEST 5 - sample tracking")
    sm = SampleManager("APER-SCI-TEST")
    r1 = sm.create(near, "ROBOTIC_ARM", "STONE", "rl")
    r2 = sm.create(site, "DRILL", "DRILL_CORE", "rr")
    c.check("sample IDs are unique and sequential", (r1.sample_id, r2.sample_id) ==
            ("APER-SAMPLE-001", "APER-SAMPLE-002"))
    try:
        sm.set_status(r1, SampleStatus.COLLECTED, "")
        refused = False
    except ValueError:
        refused = True
    c.check("a status change without verification evidence is refused", refused)
    sm.set_status(r1, SampleStatus.COLLECTION_PENDING, "route verified")
    sm.set_status(r1, SampleStatus.COLLECTING, "docked")
    sm.set_status(r1, SampleStatus.COLLECTED, "contacts verified")
    sm.set_status(r1, SampleStatus.STORED, "in bay")
    sm.set_status(r2, SampleStatus.COLLECTION_FAILED, "no contact")
    path = sm.save(cfg.sample_output_dir)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    need = ("sample_id", "target_id", "collection_method", "coordinates", "collection_time", "sample_type",
            "status", "storage_status", "mission_id")
    c.check("JSON holds every required field", all(k in s for s in loaded["samples"] for k in need))
    c.check("JSON keeps coordinates, method and status", loaded["samples"][0]["collection_method"] ==
            "ROBOTIC_ARM" and loaded["samples"][0]["status"] == "STORED"
            and loaded["samples"][1]["status"] == "COLLECTION_FAILED"
            and len(loaded["samples"][0]["coordinates"]) == 3)

    print("\nTEST 7 - mission report")
    base = dict(cfg=cfg, mission_id="APER-SCI-TEST", start_iso=now_iso(), end_iso=now_iso(), wall_s=10.0,
                sim_s=500.0, safety_stop=False, fatal="", return_verified=True, arm_stored=1,
                drill_stored=1, notes=[], start_xy=(0, 0), final_xy=(0.4, 0.1), base_xy=(0, 0),
                targets_detected=5, targets_selected=2, targets_visited=2, duplicates=1, invalid=0,
                failed_attempts=0, sample_records=[r.to_dict() for r in sm.records.values()],
                samples_path=path, true_distance=60.0, est_distance=59.0, waypoints=8, obstacles=4,
                avoidances=1, replans=2, return_status="ARRIVED_VERIFIED", return_error=0.4,
                transitions=[], limitations=LIMITATIONS)
    rep = build_report(base)
    c.check("report has every required section", all(k in rep for k in REQUIRED_REPORT_KEYS))
    c.check("all operations succeeded and base reached -> COMPLETED", rep["mission_status"] == "COMPLETED")
    c.check("sample counts are carried into the report", rep["samples"]["total_collected"] == 2)
    for label, patch, expected in (
            ("a failed required drill -> PARTIALLY_COMPLETED", dict(drill_stored=0), "PARTIALLY_COMPLETED"),
            ("return not verified -> PARTIALLY_COMPLETED", dict(return_verified=False),
             "PARTIALLY_COMPLETED"),
            ("nothing collected -> FAILED", dict(arm_stored=0, drill_stored=0, return_verified=False),
             "FAILED"),
            ("safety stop -> STOPPED_FOR_SAFETY", dict(safety_stop=True), "STOPPED_FOR_SAFETY")):
        c.check(label, build_report({**base, **patch})["mission_status"] == expected)
    path2 = cfg.report_output_dir / "science_mission_report.json"
    path2.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    c.check("report JSON is written and readable",
            json.loads(path2.read_text(encoding="utf-8"))["mission_id"] == "APER-SCI-TEST")
    print(f"\n  {sum(r[1] for r in c.rows)}/{len(c.rows)} logic checks passed")
    return c.ok()


def physical_checks(mission: ScienceMission, preset):
    """Judge a physical test from measured results, never from 'the function ran'."""
    sim, c, rep = mission.sim, Checks(preset), mission.report
    print(f"\nTEST RESULTS ({preset})")
    if preset == "detection":
        bodies = [t for t in mission.db.all() if t.body_id >= 0]
        c.check("targets were detected", len(mission.db) > 0, f"{len(mission.db)} targets")
        errs = [math.dist(body_box(t.body_id)[0][:2], (t.x, t.y)) for t in bodies]
        c.check("target coordinates match the simulator bodies", bool(errs) and max(errs) < 0.05,
                f"max error {max(errs) if errs else float('nan'):.3f} m")
        before = len(mission.db)
        mission.detector.update()
        mission.detector.update()
        c.check("repeated detection creates no duplicates", len(mission.db) == before)
        c.check("some target is confirmed by the LiDAR",
                any(t.detection_status in ("LIDAR_CONFIRMED", "LIDAR_ONLY") for t in mission.db.all()))
    if preset in ("collection", "mission"):
        arm = mission.samples.by_method("ROBOTIC_ARM")
        c.check("arm sample stored", len(arm) == 1, ", ".join(r.sample_id for r in arm))
        if arm:
            body = mission.db.targets[arm[0].target_id].body_id
            collector = TargetSampleCollector(sim, mission.arms, arm[0].arm, body)
            c.check("stone physically inside the sample bay now", collector._in_drawer())
            c.check("the other arms and this arm are folded", mission.arms.all_folded())
    if preset in ("drilling", "mission"):
        drill = mission.samples.by_method("DRILL")
        c.check("drill sample stored", len(drill) == 1, ", ".join(r.sample_id for r in drill))
        c.check("drill is retracted and stowed", sim.model.q("drill_extension_joint") < 0.01
                and sim.model.q("drill_deploy_joint") < 0.03)
    if preset in ("return", "mission"):
        c.check("rover is within tolerance of the base (true distance)",
                mission.return_verified, f"{mission.return_error} m")
        c.check("rover is stationary at the end", sim.monitor.data["speed"] < 0.1)
    if preset in ("mission",):
        c.check("report status is COMPLETED", rep["mission_status"] == "COMPLETED", rep["mission_status"])
    c.check("no safety warning during the mission", not sim.monitor.warnings,
            "; ".join(sim.monitor.warnings))
    print(f"  {sum(r[1] for r in c.rows)}/{len(c.rows)} checks passed")
    return c.ok()


PRESETS = {
    "detection": dict(max_targets=0, max_arm_collections=0, max_drill_operations=0, stop="TARGET_DETECTION"),
    "collection": dict(max_targets=1, max_arm_collections=1, max_drill_operations=0,
                       required_arm_samples=1, required_drill_samples=0),
    "drilling": dict(max_targets=1, max_arm_collections=0, max_drill_operations=1,
                     required_arm_samples=0, required_drill_samples=1),
    "return": dict(max_targets=0, max_arm_collections=0, max_drill_operations=0, outbound_test_m=8.0,
                   required_arm_samples=0, required_drill_samples=0),
    "mission": dict(),
}


                                                                                                       
             
                                                                                                       

def parse_args():
    ap = argparse.ArgumentParser(description="APER-X1 Phase 3 autonomous science mission")
    ap.add_argument("--test", choices=["logic", "detection", "collection", "drilling", "return", "mission"])
    ap.add_argument("--headless", action="store_true", help="no GUI window (PyBullet DIRECT)")
    ap.add_argument("--flat", action="store_true", help="flat plane instead of the Mars terrain")
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-targets", type=int)
    ap.add_argument("--place-sample-site", choices=["auto", "always", "never"])
    ap.add_argument("--no-hold", action="store_true", help="close the window when the report is written")
    return ap.parse_args()


def make_config(args, preset):
    cfg = ScienceConfig()
    for key, value in PRESETS.get(preset, {}).items():
        if key != "stop":
            setattr(cfg, key, value)
    if args.max_targets is not None:
        cfg.max_targets = args.max_targets
    if args.place_sample_site:
        cfg.place_sample_site = args.place_sample_site
    return cfg


def main():
    args = parse_args()
    if args.test == "logic":
        return 0 if logic_tests() else 1
    if not aper.ROVER_URDF.exists():
        raise FileNotFoundError(f"Rover URDF not found: {aper.ROVER_URDF}")
    preset = args.test or "mission"
    print("=" * 72 + "\n APER-X1 | PHASE 3 AUTONOMOUS MARS SCIENCE MISSION\n" + "=" * 72)
    sim = arms = None
    success, mission = False, None
    try:
        sim = ScienceSim(argparse.Namespace(flat=args.flat, headless=args.headless,
                                            realtime=args.realtime, seed=args.seed))
        arms = aper.ArmController(sim)
        base = aper.Mission(sim, arms)
        mission = ScienceMission(make_config(args, preset), sim, arms, base)
        mission.stop_after = PRESETS.get(preset, {}).get("stop", "")
        try:
            mission.run()
        except KeyboardInterrupt:
            mission.safety_stop = True
            mission.notes.append("interrupted by the operator")
        status = mission.report["mission_status"] if mission.report else "NO_REPORT"
        success = status == "COMPLETED"
        if args.test:
            success = physical_checks(mission, preset) if mission.report else False
        if sim.gui and p.isConnected() and not args.no_hold:
            print("Close the PyBullet window (or press Ctrl+C) to exit.")
            sim.status = "finished"
            sim.mast_spin()
            sim.auto_lidar = True
            try:
                while p.isConnected():
                    sim.step()
                    time.sleep(0.002)
            except (aper.MissionAbort, KeyboardInterrupt):
                pass
    finally:
        if arms is not None:
            arms.close()
        if sim is not None:
            sim.close()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
