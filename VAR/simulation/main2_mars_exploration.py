"""
APER-X1 Phase 3 | MAIN 2 - run the Mars science exploration
==========================================================
    python main2_mars_exploration.py                   # full science mission
    python main2_mars_exploration.py --test logic      # logic tests, no simulation
    python main2_mars_exploration.py --test detection  # also: collection, drilling, return, mission

Order of execution
    mars_exploration_1   configuration, data model, target detection, drill sites, selection
    mars_exploration_2   science mission state machine, report, tests
    (the rover parts aper_part1 ... aper_part4 are loaded by mars_exploration_1)

Options
    --headless  --flat  --realtime  --seed N  --max-targets N
    --place-sample-site auto|always|never   --no-hold
"""

from __future__ import annotations

import argparse
import sys
import time

import pybullet as p

from mars_exploration_1 import ScienceConfig, ScienceSim, aper
from mars_exploration_2 import ScienceMission, logic_tests, physical_checks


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


# =====================================================================================================
# ENTRY POINT
# =====================================================================================================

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
