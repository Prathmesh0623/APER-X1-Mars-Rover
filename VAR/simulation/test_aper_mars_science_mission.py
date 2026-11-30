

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


    def known_rock_xy(self):
        return [(x, y, r) for x, y, r in self.obstacle_boxes]

                                                                                                         
    def classify(self, ext):
        m = max(ext[0], ext[1], ext[2])
        if m <= self.cfg.small_stone_max_m:
            return TargetType.SMALL_STONE.value
        if m <= self.cfg.stone_max_m:
            return TargetType.STONE.value
        return TargetType.LARGE_ROCK.value


                                                                                                          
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



                                                                                                       
                     
                                                                                                       



                                                                                                       
                                    
                                                                                                       

@dataclass
class Evaluation:
    target: ScienceTarget
    valid: bool
    score: float = 0.0
    reasons: list = field(default_factory=list)
    parts: dict = field(default_factory=dict)




                                                                                                       
                                                                             
                                                                                                       



REQUIRED_REPORT_KEYS = (
    "mission_id", "mission_name", "mission_start_time", "mission_end_time", "mission_duration_s",
    "mission_status", "exploration", "samples", "navigation", "state_transitions", "limitations")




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
