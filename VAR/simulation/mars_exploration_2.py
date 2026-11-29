"""
APER-X1 Phase 3 | Mars science exploration, file 2 of 2 : mission, report and tests
===================================================================================
Functionality in this file
    1. Mission result and report (decide_result, build_report, print_summary, LIMITATIONS)
    2. Science mission state machine (ScienceMission):
       initialisation -> exploration -> detection -> selection -> arm collection
       -> drilling -> continue -> return to base -> report
    3. Logic tests that need no physics (Checks, logic_tests)
    4. Physical checks for each --test preset (physical_checks)

Needs mars_exploration_1.py (data model, detection, selection) in the same folder.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime

import pybullet as p

from mars_exploration_1 import (
    CoreSampleCollector, DrillSiteFinder, MissionResult, MissionState, OUTPUT_DIR,
    SampleManager, SampleStatus, ScienceConfig, ScienceSim, TERMINAL_STATES,
    TargetDatabase, TargetDetector, TargetSampleCollector, TargetSelector, TargetStatus,
    TrackedAutonomy, aper, body_box, log, now_iso, patch_stats, rot2,
)


# =====================================================================================================
# FUNCTIONALITY 7 - MISSION REPORT (pure functions, testable without physics)
# =====================================================================================================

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
        return MissionResult.PARTIALLY_COMPLETED if (arm_stored + drill_stored > 0) \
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


# =====================================================================================================
# THE SCIENCE MISSION: state machine + all subsystems
# =====================================================================================================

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

    # -- state machine ----------------------------------------------------------------------------------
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
                                  MissionState.MISSION_INITIALIZATION) \
                    and self.sim.now - self.t0_sim > self.cfg.mission_timeout_s:
                self.notes.append("mission timeout reached")
                self.transition(MissionState.RETURN_TO_BASE, "mission timeout")
                continue
            current = self.state
            try:
                nxt, note = self.handlers[current]()
            except aper.MissionAbort as exc:
                nxt, note = self._on_abort(current, exc)
            except Exception as exc:                       # never leave the mission half-reported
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

    # -- driving helpers --------------------------------------------------------------------------------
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
                if grid.inside(ix, iy) and 2 <= ix < grid.nx - 2 and 2 <= iy < grid.ny - 2 \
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

    # -- arm geometry -------------------------------------------------------------------------------------
    def arm_site_local(self, arm):
        (mx, my, _), _ = self.arms.mount_frame(arm)
        return (mx - 0.34, my)            # the first site the Phase 2 collector tries (radius 0.34, 180 deg)

    def arm_dock_plan(self, target, arm):
        rover = self.auto.pose()
        psi = math.atan2(target.y - rover[1], target.x - rover[0])      # rover ends facing away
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

    # -- STAGE 1: initialisation --------------------------------------------------------------------------
    def st_initialization(self):
        cfg, sim = self.cfg, self.sim
        self.base.initialise()                                  # landing, settle, stow (Phase 2)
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
        # the stone itself, and the reversing run beyond it (predock side), must be flat and clear of rocks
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

    # -- STAGE 2: exploration -------------------------------------------------------------------------------
    def st_exploration(self):
        auto = self.auto
        if not self.mapped_once:
            self.mapped_once = True
            ok, detail = auto.initial_mapping()                  # one full mast turn: LiDAR scan + map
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

    # -- detection --------------------------------------------------------------------------------------------
    def st_detection(self):
        new, updated = self.detector.update()
        by_type = {}
        for t in self.db.all():
            by_type[t.target_type] = by_type.get(t.target_type, 0) + 1
        log("DETECT", f"{new} new, {updated} updated, {len(self.db)} in database {by_type}")
        return MissionState.TARGET_SELECTION, f"{len(self.db)} targets known"

    # -- selection ----------------------------------------------------------------------------------------------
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

    # -- STAGE 4 / 5: arm collection ------------------------------------------------------------------------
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
            a = rel[0] * ax[0] + rel[1] * ax[1]                  # >0: still short of the dock pose
            e = rel[0] * nx[0] + rel[1] * nx[1]                  # lateral offset, left positive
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
        for _ in range(4):                                       # fine adjustment after braking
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

    # -- STAGE 6 / 7: drilling -------------------------------------------------------------------------------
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
        ok, detail = self.drill.operate(self.arms)       # deploys, finds contact, drills, retracts the bit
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
        stored, msg = collector.collect()                # core from the tray -> sample bay (rear-right arm)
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

    # -- STAGE 8: continue ------------------------------------------------------------------------------------
    def st_next_target(self):
        why = self._stop_conditions()
        if why:
            return MissionState.RETURN_TO_BASE, why
        if not self.plan_queue:
            return MissionState.RETURN_TO_BASE, "configured science plan finished"
        if len(self.selected_ids) >= self.cfg.max_targets:
            return MissionState.RETURN_TO_BASE, "target limit reached"
        return MissionState.TARGET_DETECTION, f"continuing: {self.plan_queue}"

    # -- STAGE 9: return to base -------------------------------------------------------------------------------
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

    # -- STAGE 10: report ---------------------------------------------------------------------------------------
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
                self.base.shutdown()                         # existing stow: drill, arms, bay, mast hold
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


# =====================================================================================================
# TESTS
# =====================================================================================================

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
