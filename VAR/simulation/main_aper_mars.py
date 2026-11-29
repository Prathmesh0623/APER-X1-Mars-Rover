"""
APER-X1 Mars rover | MAIN FILE
==============================
Run this one file and the whole integration runs in order:

    python simulation/main_aper_mars.py
    (or)  python -m simulation.main_aper_mars

Order of execution
    Part 1  aper_part1_rover_base       rover model, drive, steering, suspension, safety
    Part 2  aper_part2_sensing_sim      LiDAR, perception, GPS, camera, simulation core
    Part 3  aper_part3_arms_mission     arms, sample collection, drill, mission tasks 0-7
    Part 4  aper_part4_autonomy         autonomous mission to a destination

The Mars terrain comes from simulation/mars_environment.py (already created).

Options
    --test NAME        env, drive, suspension, steering, arms, mast, lidar,
                       perception, drill, gps, all
    --explore          waypoint mission instead of the full mission
    --flat             flat plane instead of the Mars terrain
    --headless         no GUI window
    --realtime         pace the simulation to real time
    --roam-points N    number of random roaming targets in task 7
    --seed N           terrain / roaming seed (default 42)
    --target X Y       destination of the autonomous mission (world metres)
    --autonomy-only    land, then go straight to the autonomous mission
    --no-autonomy      stop after task 7 (original behaviour)
    --drop-obstacle    place a small block on the planned route
    --block-route      place a wall across the planned route
    --obstacle X Y     place the small block at your own world coordinates
    --autonomy-selftest  logic checks of the autonomy code (no simulation window)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pybullet as p

# The parts import each other as "simulation.<file>", so the project root
# (the folder that contains "simulation") has to be on sys.path first.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.aper_part1_rover_base import (
    CRUISE_SPEED, ROAM_POINTS, ROVER_URDF, SLOW_SPEED, MissionAbort,
)
from simulation.aper_part2_sensing_sim import Sim
from simulation.aper_part3_arms_mission import (
    ArmController, Mission, SampleCollector, run_tests,
)
from simulation.aper_part4_autonomy import AutonomousMission, autonomy_selftest


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="APER-X1 Mars integration")
    parser.add_argument("--test", choices=["env", "drive", "suspension", "steering", "arms",
                                           "mast", "lidar", "perception", "drill", "gps", "all"])
    parser.add_argument("--flat", action="store_true")
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--realtime", action="store_true",
                        help="pace the simulation to real time (default: as fast as possible)")
    parser.add_argument("--fast", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--roam-points", type=int, default=ROAM_POINTS)
    parser.add_argument("--seed", type=int, default=42)
    # autonomy options (part 4)
    parser.add_argument("--target", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--autonomy-only", action="store_true")
    parser.add_argument("--no-autonomy", action="store_true")
    parser.add_argument("--drop-obstacle", action="store_true")
    parser.add_argument("--block-route", action="store_true")
    parser.add_argument("--obstacle", nargs=2, type=float, metavar=("X", "Y"))
    parser.add_argument("--autonomy-selftest", action="store_true")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# The full mission, step by step (same order as the original integration)
# ---------------------------------------------------------------------------

def run_basic_tasks(mission):
    """Tasks 0-7 from parts 1-3: landing, driving, arms, drill, roaming."""
    sim, t = mission.sim, mission.tests

    print("\n>>> STAGE 1: landing and start-up")
    mission.initialise()                                     # task 0: powered landing
    mission.require("wheel direction", t.calibrate_direction)

    print("\n>>> STAGE 2: driving and steering")
    turn = sim.drive.max_curv
    for name, speed, curvature, distance in (
            ("1 move forward", CRUISE_SPEED, 0.0, 2.5),
            ("2 turn right", SLOW_SPEED, -turn, 2.5),
            ("3 move backward", -CRUISE_SPEED, 0.0, 2.5),
            ("4 turn left", SLOW_SPEED, turn, 2.5)):
        mission.require(name, lambda s_=speed, c_=curvature, d_=distance:
                        mission.drive_leg(s_, c_, d_))

    print("\n>>> STAGE 3: robotic arm sample collection")
    mission.record("5 grasp an object and place it in the sample bay",
                   SampleCollector(sim, mission.arms, "rl").collect)

    print("\n>>> STAGE 4: drilling")
    mission.drill_and_collect()                              # task 6

    print("\n>>> STAGE 5: roaming with GPS tracking")
    mission.roam()                                           # task 7


def run_autonomy(mission, args):
    """Part 4: autonomous mission to a destination coordinate."""
    print("\n>>> STAGE 6: autonomous mission")
    auto = AutonomousMission(mission.sim, mission.arms, args.target, args.drop_obstacle,
                             args.block_route, args.obstacle)
    try:
        auto.execute(mission)
    except MissionAbort as exc:            # e.g. the safety monitor stopped the rover
        auto.set_state("MISSION_FAILED", str(exc))
        mission.results.append(("8 autonomous mission to destination", False, str(exc)))
        raise


def run_full_sequence(mission, args):
    if args.autonomy_only:
        mission.initialise()
        mission.require("wheel direction", mission.tests.calibrate_direction)
    else:
        run_basic_tasks(mission)
        if args.no_autonomy:
            return
    run_autonomy(mission, args)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    if args.autonomy_selftest:
        return autonomy_selftest()
    if not ROVER_URDF.exists():
        raise FileNotFoundError(f"Rover URDF not found: {ROVER_URDF}")
    print("=" * 72)
    print(" APER-X1 | MARS FULL INTEGRATION")
    print("=" * 72)

    sim = arms = None
    success = False
    try:
        sim = Sim(args)                        # part 2 (loads Mars terrain + rover)
        arms = ArmController(sim)              # part 3
        mission = Mission(sim, arms)           # part 3
        aborted = None
        try:
            if args.test:
                run_tests(mission, args.test)
            elif args.explore:
                mission.explore()
            else:
                run_full_sequence(mission, args)
        except MissionAbort as exc:
            aborted = str(exc)
            print(f"\n[ABORT] {aborted}")
        except KeyboardInterrupt:
            aborted = "interrupted by user"
        try:
            mission.shutdown()
        except MissionAbort as exc:
            aborted = aborted or str(exc)
        success = mission.summary(aborted)
        if sim.gps.fixes:
            csv_path = Path.cwd() / "aper_gps_track.csv"
            sim.gps.save_csv(csv_path)
            print(f"GPS track saved to {csv_path}")
        if sim.gui and p.isConnected():
            print("Close the PyBullet window (or press Ctrl+C) to exit. "
                  "Mouse is free; press F to re-centre.")
            sim.status = "finished"
            sim.mast_spin()                    # keep the live views running
            sim.auto_lidar = True
            try:
                while p.isConnected():
                    sim.step()
                    time.sleep(0.002)
            except (MissionAbort, KeyboardInterrupt):
                pass
    finally:
        if arms is not None:
            arms.close()
        if sim is not None:
            sim.close()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
