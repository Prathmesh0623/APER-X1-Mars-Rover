"""
APER-X1 Mars rover | Part 4 of 4 : autonomous exploration
==========================================================
Functionality in this file
    1. Autonomy configuration (map size, planner margins, navigation limits)
    2. Rover localization - wheel odometry corrected by GPS (Localizer)
    3. Occupancy grid and coordinate conversions (OccupancyGrid)
    4. Terrain mapping and the live map window (TerrainMapper, MapView)
    5. Path planning - A*, path smoothing, re-planning (astar, PathPlanner)
    6. Waypoint tracking, arc selection and adaptive speed
       (WaypointTracker, choose_curvature, ReplanMonitor, select_speed)
    7. Autonomous mission to a destination coordinate plus the logic self-test
       (AutonomousMission, autonomy_selftest)

Needs part 1, part 2 and part 3 (Navigator).
"""

from __future__ import annotations
import heapq
import math
from pathlib import Path

import numpy as np
import pybullet as p

try:
    import cv2
except ImportError:
    cv2 = None

from simulation.aper_part1_rover_base import (
    CELL, GPS_MOUNT, GPS_SMOOTH, LIDAR_RANGE, LOOKAHEAD, MAST_SPEED, REQUIRED_CLEAR,
    SLOW_SPEED, TIME_STEP, WARN_TILT_DEG, WAYPOINT_TOLERANCE, WHEELBASE_M, WHEEL_RADIUS,
    clamp, wrap_angle,
)
from simulation.aper_part3_arms_mission import Navigator


# =====================================================
# AUTONOMOUS EXPLORATION CONFIGURATION
# =====================================================

AUTO_TARGET = (8.0, 6.0)             # world metres, used when --target is not given
AUTO_ALTERNATE_TARGET = (-8.0, -6.0)  # used if the rover already stands near AUTO_TARGET

MAP_WIDTH_M = 50.4                   # terrain is 50 x 50 m
MAP_HEIGHT_M = 50.4
MAP_RESOLUTION = CELL                # metres per cell (same as the LiDAR elevation grid)
MAP_ORIGIN = (-25.2, -25.2)          # world position of the lower-left corner
MAP_MAX_RANGE = LIDAR_RANGE
MAP_UPDATE_PERIOD_S = 0.2
MAP_WINDOW_PERIOD_S = 0.6            # wall-clock seconds

PLAN_MARGINS = (1.35, 1.15)          # obstacle safety radius, preferred then minimum, m
PLAN_LAST_MARGIN = 1.0               # tight fallback, just outside the wheels (0.97 m)
PLAN_ESCAPE_M = 2.0                  # area in which a boxed-in rover may drive out
PLAN_MIN_GAIN_M = 1.5                # a partial route must get this much closer
PLAN_RETRIES = 3
PLAN_UNKNOWN_COST = 1.3              # cost factor for unexplored cells

NAV_CONTROL_STEPS = 48               # one control decision per LiDAR scan (0.2 s)
NAV_LOOKAHEAD_M = 2.5
NAV_ARRIVAL_TOL = WAYPOINT_TOLERANCE
NAV_STOP_CLEARANCE = 0.8             # an arc with less free distance is not driven
NAV_STALL_S = 25.0                   # no progress for this long forces a replan
NAV_TIMEOUT_S = 300.0                # simulated seconds
NAV_MAX_RECOVERIES = 6

REPLAN_CHECK_S = 1.0
REPLAN_MIN_INTERVAL_S = 3.0

NORMAL_SPEED = 5.0                   # rad/s at the wheels (limit is WHEEL_SPEED = 9)
# The spinning mast looks away from the front for up to about 3 s, so a test
# obstacle must appear far enough ahead to be seen in time.
TEST_OBSTACLE_AHEAD_M = 6.5
TEST_OBSTACLE_MIN_M = 6.0
CAUTIOUS_SPEED = SLOW_SPEED          # 4.0
SLOW_TERRAIN_SPEED = 2.5
STOP_SPEED = 0.0

GPS_FUSION_GAIN = 0.15               # complementary filter weight of each GPS fix

MISSION_STATES = (
    "MISSION_INITIALIZATION", "MISSION_READY", "MISSION_MAPPING", "MISSION_PLANNING",
    "MISSION_NAVIGATING", "MISSION_OBSTACLE_AVOIDANCE", "MISSION_REPLANNING",
    "MISSION_DESTINATION_REACHED", "MISSION_SAFE_STOP", "MISSION_FAILED")


# =====================================================
# ROVER LOCALIZATION
# =====================================================

class Localizer:
    """Wheel odometry from the rear wheel joints, corrected by the simulated GPS.

    Heading comes from the rover orientation (an ideal IMU). Simulator ground
    truth is used only to report the error, never as a measurement.
    """

    REAR_AXLE_X = -WHEELBASE_M / 2

    def __init__(self, wheel_radius, start_xy, yaw, left_angle, right_angle,
                 forward_sign, now):
        self.radius, self.forward_sign = wheel_radius, forward_sign
        self.x, self.y = float(start_xy[0]), float(start_xy[1])
        self.odom_x, self.odom_y = self.x, self.y      # pure odometry, for comparison
        self.yaw, self.velocity = yaw, 0.0
        self._wheels = (left_angle, right_angle)
        self._time = now
        self._fix_time = None
        self.error = (0.0, 0.0, 0.0)
        self.max_error = 0.0

    def update(self, left_angle, right_angle, yaw, now):
        dl = left_angle - self._wheels[0]
        dr = right_angle - self._wheels[1]
        dist = self.forward_sign * self.radius * (dl + dr) / 2.0
        # Move the rear axle along the mean heading, then re-apply the lever arm
        # so that turning also moves the base_link origin correctly.
        mid = self.yaw + wrap_angle(yaw - self.yaw) / 2.0
        a = -self.REAR_AXLE_X
        dx = dist * math.cos(mid) + a * (math.cos(yaw) - math.cos(self.yaw))
        dy = dist * math.sin(mid) + a * (math.sin(yaw) - math.sin(self.yaw))
        self.x += dx
        self.y += dy
        self.odom_x += dx
        self.odom_y += dy
        dt = now - self._time
        if dt > 0:
            self.velocity = dist / dt
        self.yaw, self._wheels, self._time = yaw, (left_angle, right_angle), now

    def fuse_gps(self, fix, origin_xy, gain=GPS_FUSION_GAIN):
        """Blend in a new fix of the antenna (GPSReceiver 'e', 'n' offsets)."""
        if fix is None or fix["t"] == self._fix_time:
            return False
        self._fix_time = fix["t"]
        gx = origin_xy[0] + fix["e"] - GPS_MOUNT[0] * math.cos(self.yaw)
        gy = origin_xy[1] + fix["n"] - GPS_MOUNT[0] * math.sin(self.yaw)
        self.x += gain * (gx - self.x)
        self.y += gain * (gy - self.y)
        return True

    def compare(self, true_x, true_y):
        ex, ey = self.x - true_x, self.y - true_y
        self.error = (ex, ey, math.hypot(ex, ey))
        self.max_error = max(self.max_error, self.error[2])
        return self.error


def model_wheel_radius(model):
    """Wheel radius from the loaded model's collision cylinder."""
    shapes = p.getCollisionShapeData(model.body, model.links["rear_left_wheel"])
    if shapes and shapes[0][2] == p.GEOM_CYLINDER:
        radius = float(shapes[0][3][1])          # dimensions = (length, radius, -)
        if abs(radius - WHEEL_RADIUS) < 0.2 * WHEEL_RADIUS:     # sanity check
            return radius
    return WHEEL_RADIUS


# =====================================================
# 2D OCCUPANCY GRID
# =====================================================

class OccupancyGrid:
    UNKNOWN, FREE, OCCUPIED = -1, 0, 1

    def __init__(self, width=MAP_WIDTH_M, height=MAP_HEIGHT_M,
                 resolution=MAP_RESOLUTION, origin=MAP_ORIGIN):
        self.res = float(resolution)
        self.origin = (float(origin[0]), float(origin[1]))
        self.nx = int(round(width / self.res))
        self.ny = int(round(height / self.res))
        self.cells = np.full((self.ny, self.nx), self.UNKNOWN, np.int8)   # [iy, ix]
        self.terrain_block = np.zeros((self.ny, self.nx), bool)           # unsafe slopes

    def to_cell(self, x, y):
        return (int(math.floor((x - self.origin[0]) / self.res + 1e-9)),
                int(math.floor((y - self.origin[1]) / self.res + 1e-9)))

    def to_world(self, ix, iy):
        return (self.origin[0] + (ix + 0.5) * self.res,
                self.origin[1] + (iy + 0.5) * self.res)

    def inside(self, ix, iy):
        return 0 <= ix < self.nx and 0 <= iy < self.ny

    def _span(self, key, source_cell):
        """Grid slices covering one square cell of the perception grid."""
        out = []
        for k, o, n in ((key[0], self.origin[0], self.nx), (key[1], self.origin[1], self.ny)):
            lo = int(math.floor((k * source_cell - o) / self.res + 1e-6))
            hi = int(math.ceil(((k + 1) * source_cell - o) / self.res - 1e-6))
            out.append(slice(clamp(lo, 0, n), clamp(hi, 0, n)))
        return out[1], out[0]

    def mark_hazard(self, key, source_cell=CELL):
        self.cells[self._span(key, source_cell)] = self.OCCUPIED

    def clear_hazard(self, key, source_cell=CELL):
        self.cells[self._span(key, source_cell)] = self.FREE

    def add_free_rays(self, origin_xy, hits_xy, max_range=MAP_MAX_RANGE):
        """Mark cells between the sensor and each return. Never erases obstacles."""
        if not len(hits_xy):
            return
        origin = np.array(origin_xy[:2], float)
        delta = np.asarray(hits_xy, float)[:, :2] - origin
        length = np.linalg.norm(delta, axis=1)
        delta = delta[length <= max_range]
        length = length[length <= max_range]
        if not len(delta):
            return
        samples = int(length.max() / (self.res * 0.5)) + 2
        t = np.linspace(0.0, 1.0, samples)
        pts = origin + delta[:, None, :] * t[None, :, None]
        ij = np.floor((pts - self.origin) / self.res).astype(int).reshape(-1, 2)
        ok = (ij[:, 0] >= 0) & (ij[:, 0] < self.nx) & (ij[:, 1] >= 0) & (ij[:, 1] < self.ny)
        ij = ij[ok]
        unknown = self.cells[ij[:, 1], ij[:, 0]] == self.UNKNOWN
        self.cells[ij[unknown, 1], ij[unknown, 0]] = self.FREE

    def clear_disc(self, x, y, radius):
        """The ground the rover is standing on is traversable."""
        cx, cy = self.to_cell(x, y)
        r = int(radius / self.res) + 1
        for ix in range(cx - r, cx + r + 1):
            for iy in range(cy - r, cy + r + 1):
                if self.inside(ix, iy):
                    wx, wy = self.to_world(ix, iy)
                    if math.hypot(wx - x, wy - y) <= radius:
                        self.cells[iy, ix] = self.FREE
                        self.terrain_block[iy, ix] = False

    def block_terrain(self, x, y, radius=0.6):
        cx, cy = self.to_cell(x, y)
        r = int(radius / self.res)
        self.terrain_block[max(0, cy - r):max(0, cy + r + 1),
                           max(0, cx - r):max(0, cx + r + 1)] = True

    def inflated(self, margin):
        """Boolean grid of cells closer than margin to an obstacle or the map edge."""
        solid = (self.cells == self.OCCUPIED) | self.terrain_block
        out = solid.copy()
        r = int(math.ceil(margin / self.res))
        padded = np.pad(solid, r)
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if math.hypot(dx, dy) * self.res <= margin + 1e-9:
                    out |= padded[r + dy:r + dy + self.ny, r + dx:r + dx + self.nx]
        out[0, :] = out[-1, :] = out[:, 0] = out[:, -1] = True
        return out

    def counts(self):
        return {name: int(np.sum(self.cells == value)) for name, value in
                (("unknown", self.UNKNOWN), ("free", self.FREE), ("occupied", self.OCCUPIED))}


# =====================================================
# TERRAIN MAPPING
# =====================================================

def sensor_to_world(sensor_pos, sensor_orn, point):
    rot = np.array(p.getMatrixFromQuaternion(sensor_orn)).reshape(3, 3)
    return np.asarray(sensor_pos) + rot @ np.asarray(point)


def world_to_sensor(sensor_pos, sensor_orn, point):
    rot = np.array(p.getMatrixFromQuaternion(sensor_orn)).reshape(3, 3)
    return rot.T @ (np.asarray(point) - np.asarray(sensor_pos))


def rover_to_world(rover_xy, yaw, local_xy):
    c, s = math.cos(yaw), math.sin(yaw)
    return (rover_xy[0] + c * local_xy[0] - s * local_xy[1],
            rover_xy[1] + s * local_xy[0] + c * local_xy[1])


class TerrainMapper:
    """Feeds the occupancy grid from the existing LiDAR and obstacle detection.

    No rays are cast here: it consumes the scans Sim.step() already takes and
    the hazard cells Perception already classifies.
    """

    def __init__(self, sim, grid):
        self.sim, self.grid = sim, grid
        self._scan = -1
        self._time = -1e9
        self.known = {}                 # perception key -> hazard kind (remembered)
        self.updates = 0

    def update(self, force=False):
        sim = self.sim
        if not force and sim.now - self._time < MAP_UPDATE_PERIOD_S - 1e-6:
            return
        self._time = sim.now
        scan = sim.lidar.last
        if scan is not None and sim.lidar.scans != self._scan:
            self._scan = sim.lidar.scans
            self.grid.add_free_rays(scan["sensor_pos"], scan["hits_world"])
            self.updates += 1
        perception = sim.perception
        # A remembered obstacle is removed only if it was observed again and is
        # no longer classified as a hazard. Merely forgetting it keeps it.
        for key in [k for k in self.known
                    if k in perception.cells and k not in perception.hazards]:
            del self.known[key]
            self.grid.clear_hazard(key)
        for key, (kind, _) in perception.hazards.items():
            self.known[key] = kind
        for key in self.known:
            self.grid.mark_hazard(key)
        pos = sim.monitor.data["pos"]
        self.grid.clear_disc(pos[0], pos[1], 0.75)

    def obstacle_count(self):
        """Connected groups of remembered hazard cells."""
        todo, groups = set(self.known), 0
        while todo:
            groups += 1
            stack = [todo.pop()]
            while stack:
                k = stack.pop()
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        n = (k[0] + dx, k[1] + dy)
                        if n in todo:
                            todo.remove(n)
                            stack.append(n)
        return groups


class MapView:
    """2D map window (OpenCV). Without OpenCV only an image file is saved."""

    NAME = "APER-X1 | AUTONOMOUS MAP"

    def __init__(self, gui, grid):
        self.grid = grid
        self.scale = max(1, int(round(672 / max(grid.nx, grid.ny))))
        self.use_cv = gui and cv2 is not None
        if self.use_cv:
            try:
                cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.NAME, 672, 720)
                cv2.moveWindow(self.NAME, 1180, 0)
            except cv2.error as exc:
                print(f"[MAP] OpenCV window unavailable: {exc}")
                self.use_cv = False

    def render(self, pose, yaw, start, goal, path, lines):
        g, s = self.grid, self.scale
        colour = np.zeros((g.ny, g.nx, 3), np.uint8)
        colour[:] = (90, 90, 90)                              # unknown
        colour[g.cells == g.FREE] = (215, 215, 215)
        colour[g.terrain_block] = (60, 140, 230)
        colour[g.cells == g.OCCUPIED] = (40, 40, 200)
        img = np.repeat(np.repeat(colour[::-1], s, axis=0), s, axis=1).copy()
        if cv2 is None:
            return img

        def px(point):
            return (int((point[0] - g.origin[0]) / g.res * s),
                    int(g.ny * s - (point[1] - g.origin[1]) / g.res * s))

        if path:
            pts = np.array([px(q) for q in path], np.int32)
            cv2.polylines(img, [pts], False, (255, 140, 0), 2)
            for q in path:
                cv2.circle(img, px(q), 3, (255, 140, 0), -1)
        cv2.drawMarker(img, px(start), (0, 140, 255), cv2.MARKER_SQUARE, 10, 2)
        cv2.drawMarker(img, px(goal), (0, 180, 0), cv2.MARKER_STAR, 16, 2)
        here = px(pose)
        cv2.circle(img, here, 6, (200, 0, 200), -1)
        cv2.arrowedLine(img, here, (int(here[0] + 20 * math.cos(yaw)),
                                    int(here[1] - 20 * math.sin(yaw))), (200, 0, 200), 2)
        panel = np.full((18 * len(lines) + 10, img.shape[1], 3), (24, 20, 16), np.uint8)
        for i, text in enumerate(lines):
            cv2.putText(panel, text, (8, 18 + 18 * i), 0, 0.45, (225, 225, 225), 1)
        return np.vstack([img, panel])

    def show(self, *args):
        if self.use_cv:
            cv2.imshow(self.NAME, self.render(*args))
            cv2.waitKey(1)

    def save(self, folder, *args):
        img = self.render(*args)
        if cv2 is not None:
            path = Path(folder) / "aper_autonomous_map.png"
            if cv2.imwrite(str(path), img):
                return path
        path = Path(folder) / "aper_autonomous_map.ppm"
        with open(path, "wb") as f:
            f.write(f"P6\n{img.shape[1]} {img.shape[0]}\n255\n".encode())
            f.write(img[:, :, ::-1].tobytes())
        return path


# =====================================================
# A* PATH PLANNING
# =====================================================

def line_is_free(blocked, a, b):
    """True if the straight segment between two cells crosses no blocked cell."""
    steps = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 3) + 1
    for i in range(steps + 1):
        f = i / steps
        ix = int(round(a[0] + (b[0] - a[0]) * f))
        iy = int(round(a[1] + (b[1] - a[1]) * f))
        if blocked[iy, ix]:
            return False
    return True


def astar(blocked, start, goal, unknown=None, unknown_cost=PLAN_UNKNOWN_COST):
    """8-connected A* with the octile heuristic. Cells are (ix, iy)."""
    ny, nx = blocked.shape
    for cx, cy in (start, goal):
        if not (0 <= cx < nx and 0 <= cy < ny) or blocked[cy, cx]:
            return None
    diag = math.sqrt(2.0)

    def heuristic(c):
        dx, dy = abs(c[0] - goal[0]), abs(c[1] - goal[1])
        return max(dx, dy) + (diag - 1.0) * min(dx, dy)

    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, diag), (1, -1, diag), (-1, 1, diag), (-1, -1, diag)]
    best = {start: 0.0}
    parent = {start: None}
    queue = [(heuristic(start), 0.0, start)]
    while queue:
        _, cost, cell = heapq.heappop(queue)
        if cell == goal:
            path = []
            while cell is not None:
                path.append(cell)
                cell = parent[cell]
            return path[::-1]
        if cost > best[cell]:
            continue
        for dx, dy, step in moves:
            x, y = cell[0] + dx, cell[1] + dy
            if not (0 <= x < nx and 0 <= y < ny) or blocked[y, x]:
                continue
            if dx and dy and (blocked[cell[1], x] or blocked[y, cell[0]]):
                continue                                   # no corner cutting
            if unknown is not None and unknown[y, x]:
                step *= unknown_cost
            new = cost + step
            if new < best.get((x, y), math.inf):
                best[(x, y)] = new
                parent[(x, y)] = cell
                heapq.heappush(queue, (new + heuristic((x, y)), new, (x, y)))
    return None


def smooth_path(cells, blocked, max_span):
    """Drop unnecessary cells; a shortcut is taken only if it stays free."""
    if len(cells) < 3:
        return list(cells)
    out, i = [cells[0]], 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and (math.dist(cells[i], cells[j]) > max_span
                             or not line_is_free(blocked, cells[i], cells[j])):
            j -= 1
        out.append(cells[j])
        i = j
    return out


class PathPlanner:
    def __init__(self, grid):
        self.grid = grid
        self.message = ""
        self.partial = False

    def blocked_for(self, margin, start_xy):
        """Inflated grid; a rover already inside the margin may still drive out."""
        grid = self.grid
        blocked = grid.inflated(margin)
        sx, sy = grid.to_cell(*start_xy)
        if grid.inside(sx, sy) and blocked[sy, sx]:
            solid = (grid.cells == grid.OCCUPIED) | grid.terrain_block
            r = int(math.ceil(max(margin, PLAN_ESCAPE_M) / grid.res))
            ys = slice(max(1, sy - r), min(grid.ny - 1, sy + r + 1))
            xs = slice(max(1, sx - r), min(grid.nx - 1, sx + r + 1))
            blocked[ys, xs] = solid[ys, xs]
        return blocked

    def _route(self, blocked, start_xy, end_xy, margin):
        grid = self.grid
        cells = astar(blocked, grid.to_cell(*start_xy), grid.to_cell(*end_xy),
                      grid.cells == grid.UNKNOWN)
        if cells is None:
            return None
        short = smooth_path(cells, blocked, 4.0 / grid.res)
        points = [grid.to_world(*c) for c in short[1:-1]]
        waypoints = [tuple(start_xy[:2])] + points + [tuple(end_xy[:2])]
        return waypoints, cells, margin

    def _closest_reachable(self, blocked, start, goal):
        """Reachable cell nearest to the goal (flood fill from the start)."""
        if blocked[start[1], start[0]]:
            return None
        seen, todo, best = {start}, [start], start
        while todo:
            x, y = todo.pop()
            if math.dist((x, y), goal) < math.dist(best, goal):
                best = (x, y)
            for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if n not in seen and self.grid.inside(*n) and not blocked[n[1], n[0]]:
                    seen.add(n)
                    todo.append(n)
        return best

    def plan(self, start_xy, goal_xy):
        """Return (waypoints in world metres, path cells, margin) or None.

        If no complete route is known yet, a partial route to the reachable
        point closest to the destination is returned and self.partial is set.
        """
        grid = self.grid
        self.partial = False
        start, goal = grid.to_cell(*start_xy), grid.to_cell(*goal_xy)
        if not grid.inside(*start) or not grid.inside(*goal):
            self.message = "start or destination is outside the map"
            return None
        margins = PLAN_MARGINS + (PLAN_LAST_MARGIN,)
        for margin in margins:
            blocked = self.blocked_for(margin, start_xy)
            if blocked[goal[1], goal[0]]:
                self.message = f"destination is blocked (within {margin:.2f} m of an obstacle)"
                continue
            result = self._route(blocked, start_xy, goal_xy, margin)
            if result:
                self.message = f"route found, margin {margin:.2f} m"
                return result
            self.message = f"no route exists with a {margin:.2f} m safety margin"
        # A destination that is itself blocked is reported, not approached.
        if grid.inflated(PLAN_LAST_MARGIN)[goal[1], goal[0]]:
            return None
        for margin in margins[1:]:
            blocked = self.blocked_for(margin, start_xy)
            end = self._closest_reachable(blocked, start, goal)
            if end is None:
                continue
            end_xy = grid.to_world(*end)
            if math.dist(start_xy, goal_xy) - math.dist(end_xy, goal_xy) < PLAN_MIN_GAIN_M:
                continue
            result = self._route(blocked, start_xy, end_xy, margin)
            if result:
                self.partial = True
                self.message = (f"partial route to ({end_xy[0]:.1f}, {end_xy[1]:.1f}), "
                                f"margin {margin:.2f} m; will map further and replan")
                return result
        return None


# =====================================================
# WAYPOINT NAVIGATION
# =====================================================

class WaypointTracker:
    """Holds the waypoint list and gives the steering target on the route."""

    def __init__(self, waypoints, tolerance=NAV_ARRIVAL_TOL):
        self.points = [np.array(w[:2], float) for w in waypoints]
        if len(self.points) == 1:
            self.points = self.points * 2
        self.tolerance = tolerance
        self.index = 1                          # waypoint currently driven towards

    @property
    def current(self):
        return self.points[self.index]

    def _projection(self, pos):
        a, b = self.points[self.index - 1], self.points[self.index]
        seg = b - a
        length2 = float(seg @ seg)
        f = 1.0 if length2 < 1e-9 else float((pos - a) @ seg) / length2
        return a + seg * clamp(f, 0.0, 1.0), f

    def advance(self, pos):
        pos = np.array(pos[:2], float)
        while self.index < len(self.points) - 1:
            _, f = self._projection(pos)
            if np.linalg.norm(pos - self.current) < self.tolerance or f >= 1.0:
                self.index += 1
            else:
                break

    def carrot(self, pos, lookahead=NAV_LOOKAHEAD_M):
        here, _ = self._projection(np.array(pos[:2], float))
        remaining = lookahead
        for nxt in self.points[self.index:]:
            d = float(np.linalg.norm(nxt - here))
            if d >= remaining:
                return here + (nxt - here) * (remaining / d)
            remaining -= d
            here = nxt
        return self.points[-1]

    def remaining_points(self, pos):
        here, _ = self._projection(np.array(pos[:2], float))
        return [here] + self.points[self.index:]

    def remaining_length(self, pos):
        chain = [np.array(pos[:2], float)] + self.points[self.index:]
        return float(sum(np.linalg.norm(b - a) for a, b in zip(chain, chain[1:])))

    def arrived(self, pos):
        return float(np.linalg.norm(np.array(pos[:2]) - self.points[-1])) < self.tolerance


# =====================================================
# DYNAMIC OBSTACLE RESPONSE
# =====================================================

def choose_curvature(desired, max_curv, free_distance, arc_penalty, need):
    """Safest steering arc closest to the desired one, or None if all are blocked.

    free_distance is the existing Navigator.clear_distance().
    """
    options = np.linspace(-max_curv, max_curv, 11).tolist() + [desired]
    scored = []
    for k in options:
        free = free_distance(k)
        if free >= need:
            scored.append((abs(k - desired) - 0.03 * free + arc_penalty(k), k, free))
    if not scored:
        return None
    _, curvature, free = min(scored)
    return curvature, free


def arc_map_penalty(grid, blocked, pos, yaw, curvature):
    """Extra cost for an arc that enters obstacle margins remembered in the map."""
    x, y, heading, penalty = pos[0], pos[1], yaw, 0.0
    for i in range(1, 11):
        heading += curvature * 0.25
        x += math.cos(heading) * 0.25
        y += math.sin(heading) * 0.25
        ix, iy = grid.to_cell(x, y)
        if grid.inside(ix, iy) and blocked[iy, ix]:
            penalty += 0.03 * (1.0 - i / 15.0)
    return penalty


def footprint_distance(obstacles, rear_xy, yaw, curvature, direction=1):
    """Distance along an arc before the whole rover body reaches an obstacle cell.

    Complements the existing clear_distance(), which looks only just beyond the
    leading wheels, by also covering the sides. obstacles is an (N, 2) array.
    """
    if not len(obstacles):
        return LOOKAHEAD
    x, y = rear_xy
    near = obstacles[np.hypot(*(obstacles - (x, y)).T) < LOOKAHEAD + 2.5]

    def inside(px, py, heading):
        c, s = math.cos(heading), math.sin(heading)
        rel = (near - (px, py)) @ np.array([[c, -s], [s, c]])
        return (rel[:, 0] > -0.3) & (rel[:, 0] < WHEELBASE_M + 0.3) & (np.abs(rel[:, 1]) < 1.2)

    already = inside(x, y, yaw)           # cells touching now must not freeze the rover
    travelled, ds = 0.0, 0.15
    while travelled < LOOKAHEAD:
        yaw += direction * curvature * ds
        x += direction * math.cos(yaw) * ds
        y += direction * math.sin(yaw) * ds
        travelled += ds
        if np.any(inside(x, y, yaw) & ~already):
            return travelled
    return LOOKAHEAD


# =====================================================
# DYNAMIC PATH REPLANNING
# =====================================================

class ReplanMonitor:
    """Event-based trigger: replan only when the remaining route becomes blocked."""

    def __init__(self, grid):
        self.grid = grid
        self._checked = self._replanned = -1e9

    def blocked_cells(self, points, margin, skip=1.2):
        """Cells of the remaining route that are now inside the safety margin."""
        blocked = self.grid.inflated(max(0.0, margin - self.grid.res / 2))
        found, travelled = [], 0.0
        for a, b in zip(points, points[1:]):
            length = float(np.linalg.norm(b - a))
            for i in range(int(length / (self.grid.res / 2)) + 1):
                d = min(length, i * self.grid.res / 2)
                if travelled + d < skip:
                    continue               # the immediate area is handled by braking
                q = a + (b - a) * (d / length if length else 0.0)
                ix, iy = self.grid.to_cell(q[0], q[1])
                if self.grid.inside(ix, iy) and blocked[iy, ix]:
                    found.append((ix, iy))
            travelled += length
        return found

    def needed(self, now, points, margin):
        if now - self._checked < REPLAN_CHECK_S:
            return False
        self._checked = now
        if now - self._replanned < REPLAN_MIN_INTERVAL_S:
            return False
        return bool(self.blocked_cells(points, margin))

    def replanned(self, now):
        self._replanned = now


# =====================================================
# TERRAIN-AWARE SPEED CONTROL
# =====================================================

def select_speed(ground, roll_deg, pitch_deg, hazard_distance, free_distance,
                 goal_distance, heading_error):
    """Return (wheel speed in rad/s, reason) from measured conditions.

    ground is Perception.ground_report(): flat, sloped, uneven, steep or unknown.
    Acceleration and braking limits are applied by the existing DriveSystem.
    """
    tilt = max(abs(roll_deg), abs(pitch_deg))
    surface = ground.get("surface", "unknown")
    if free_distance < NAV_STOP_CLEARANCE:
        return STOP_SPEED, "obstacle too close"
    if ground.get("traversable") is False and abs(heading_error) < 0.3:
        return STOP_SPEED, "unsafe slope ahead"
    if tilt >= WARN_TILT_DEG or surface == "steep":
        return SLOW_TERRAIN_SPEED, "steep ground or tilt"
    if free_distance < 1.6 or (hazard_distance is not None and hazard_distance < 1.6):
        return SLOW_TERRAIN_SPEED, "obstacle near"
    if goal_distance < 1.8:
        return SLOW_TERRAIN_SPEED, "approaching destination"
    if surface in ("uneven", "sloped") or tilt > 10:
        return CAUTIOUS_SPEED, f"{surface} ground"
    if free_distance < LOOKAHEAD or surface == "unknown" \
            or (hazard_distance is not None and hazard_distance < 2.5):
        return CAUTIOUS_SPEED, "limited clearance or unmeasured ground"
    return NORMAL_SPEED, "safe flat ground"


# =====================================================
# AUTONOMOUS MISSION MANAGER
# =====================================================

class AutonomousMission:
    """Coordinates mapping, localization, planning and driving.

    It is the only controller sending drive and steering commands while active,
    and it sends them through the existing DriveSystem.
    """

    def __init__(self, sim, arms, target=None, drop_obstacle=False, block_route=False,
                 obstacle_at=None):
        self.sim, self.arms, self.drive = sim, arms, sim.drive
        self.user_target = target
        self.drop_obstacle = drop_obstacle or block_route or obstacle_at is not None
        self.block_route, self.obstacle_at = block_route, obstacle_at
        self.block_pos = self.block_half = None
        self.block_detected = False
        self.replans_at_drop = 0
        self._block_refused = False
        self.state = None
        self.history = []
        self.grid = OccupancyGrid()
        self.mapper = TerrainMapper(sim, self.grid)
        self.planner = PathPlanner(self.grid)
        self.replan_monitor = ReplanMonitor(self.grid)
        self.avoider = Navigator(sim, arms)          # existing obstacle assessment
        self.view = MapView(sim.gui, self.grid)
        self.localizer = None
        self.tracker = None
        self.goal = self.start = None
        self.margin = PLAN_MARGINS[0]
        self.blocked_grid = None
        self.replans = self.avoidances = self.recoveries = 0
        self.speed_reason = "-"
        self.speed_levels = set()
        self.travelled = 0.0
        self.full_route = self.partial_route = False
        self.first_plan = ""
        self.waypoints_passed = 0
        self._path_lines = []
        self.block_body = None
        self.block_contact = False
        self.block_contact_seen = False
        self._report = 0.0
        self._view_time = -1e9

    # -- helpers --------------------------------------------------------------
    def set_state(self, state, note=""):
        if state not in MISSION_STATES:
            raise ValueError(f"unknown mission state {state}")
        if state != self.state:
            self.state = state
            self.history.append(state)
            self.sim.status = state.replace("MISSION_", "AUTO ").lower()
            print(f"[AUTO] {state}" + (f": {note}" if note else ""))

    def pose(self):
        return (self.localizer.x, self.localizer.y)

    def _wheel_angles_now(self):
        return (self.sim.model.q("rear_left_wheel_joint"),
                self.sim.model.q("rear_right_wheel_joint"))

    def tick(self, steps=NAV_CONTROL_STEPS):
        """Advance the simulation, then update localization and the map."""
        for _ in range(steps):
            self.sim.step()
        sim, loc = self.sim, self.localizer
        d = sim.monitor.data
        before = (loc.x, loc.y)
        left, right = self._wheel_angles_now()
        loc.update(left, right, d["yaw"], sim.now)
        self.travelled += math.hypot(loc.x - before[0], loc.y - before[1])
        loc.fuse_gps(sim.gps.last, sim.gps.origin)
        loc.compare(d["pos"][0], d["pos"][1])
        self.mapper.update()
        self._check_block_detected()
        if self.block_body is not None and any(
                p.getContactPoints(bodyA=sim.model.body, bodyB=stone)
                for stone in self.block_stones):
            self.block_contact = self.block_contact_seen = True
        if sim.gui and sim._due("automap", MAP_WINDOW_PERIOD_S):
            self.view.show(*self._view_args())
        if sim.now - self._report >= 5.0:
            self._report = sim.now
            self.monitor_line()

    def hold(self, seconds):
        """Stand still while the rotating mast refreshes the map."""
        self.sim.brake_and_settle()
        for _ in range(max(1, int(seconds / (NAV_CONTROL_STEPS * TIME_STEP)))):
            self.tick()

    def _status_lines(self):
        pos = self.pose()
        dist = math.dist(pos, self.goal) if self.goal else 0.0
        wp = "-"
        if self.tracker:
            c = self.tracker.current
            wp = f"{self.tracker.index}/{len(self.tracker.points) - 1} ({c[0]:.1f}, {c[1]:.1f})"
        goal = f"({self.goal[0]:.1f}, {self.goal[1]:.1f})" if self.goal else "-"
        return [f"State: {self.state}",
                f"Position est ({pos[0]:.2f}, {pos[1]:.2f})  destination {goal}  "
                f"distance {dist:.2f} m",
                f"Waypoint {wp}  speed {self.localizer.velocity:.2f} m/s ({self.speed_reason})",
                f"Obstacles mapped {self.mapper.obstacle_count()}  replans {self.replans}  "
                f"localization error {self.localizer.error[2]:.2f} m"]

    def monitor_line(self):
        print("[AUTO] " + " | ".join(self._status_lines()))

    def _view_args(self):
        path = self.tracker.points if self.tracker else []
        yaw = self.sim.monitor.data["yaw"]
        return (self.pose(), yaw, self.start, self.goal or self.start, path,
                self._status_lines())

    # -- mission steps ---------------------------------------------------------
    def initialise(self):
        sim = self.sim
        self.set_state("MISSION_INITIALIZATION")
        if sim.monitor.unsafe_reason:
            return False, f"rover is unsafe: {sim.monitor.unsafe_reason}"
        if not self.arms.all_folded() or sim.model.q("drill_extension_joint") > 0.01 \
                or sim.model.q("drill_deploy_joint") > 0.02:
            return False, "arms or drill not stowed; refusing to drive"
        sim.brake_and_settle()
        self.drive.set_curvature(0.0)
        sim.mast_spin()
        sim.auto_lidar = True
        d = sim.monitor.data
        # Initial estimate from the GPS fixes taken while standing still.
        fixes = sim.gps.fixes[-GPS_SMOOTH:]
        if fixes:
            e = sum(f["e"] for f in fixes[-3:]) / len(fixes[-3:])
            n = sum(f["n"] for f in fixes[-3:]) / len(fixes[-3:])
            start = (sim.gps.origin[0] + e - GPS_MOUNT[0] * math.cos(d["yaw"]),
                     sim.gps.origin[1] + n - GPS_MOUNT[0] * math.sin(d["yaw"]))
        else:
            start = (sim.spawn[0], sim.spawn[1])
        left, right = self._wheel_angles_now()
        self.localizer = Localizer(model_wheel_radius(sim.model), start, d["yaw"], left,
                                   right, self.drive.forward_sign, sim.now)
        self.localizer.compare(d["pos"][0], d["pos"][1])
        self.start = start
        self._report = sim.now
        self.set_state("MISSION_READY", f"start estimate ({start[0]:.2f}, {start[1]:.2f}), "
                       f"wheel radius {self.localizer.radius:.3f} m")
        return True, "ready"

    def initial_mapping(self):
        self.set_state("MISSION_MAPPING", "one full mast turn")
        self.hold(2 * math.pi / MAST_SPEED + 1.0)
        self.mapper.update(force=True)
        c = self.grid.counts()
        return c["free"] > 100, (f"free {c['free']}, occupied {c['occupied']}, "
                                 f"unknown {c['unknown']} cells")

    def select_destination(self):
        if self.user_target is not None:
            goal = (float(self.user_target[0]), float(self.user_target[1]))
        else:
            goal = AUTO_TARGET
            if math.dist(goal, self.pose()) < 4.0:
                goal = AUTO_ALTERNATE_TARGET
        ix, iy = self.grid.to_cell(*goal)
        if not (2 <= ix < self.grid.nx - 2 and 2 <= iy < self.grid.ny - 2):
            return False, f"destination {goal} is outside the map"
        blocked = self.grid.inflated(PLAN_MARGINS[-1])
        if blocked[iy, ix]:
            if self.user_target is not None:
                return False, f"destination {goal} is blocked by a mapped obstacle"
            for radius in (0.9, 1.5, 2.1, 2.7):            # default target only
                for a in range(0, 360, 30):
                    q = (goal[0] + radius * math.cos(math.radians(a)),
                         goal[1] + radius * math.sin(math.radians(a)))
                    qx, qy = self.grid.to_cell(*q)
                    if self.grid.inside(qx, qy) and not blocked[qy, qx]:
                        goal = q
                        break
                else:
                    continue
                break
            else:
                return False, "default destination area is blocked; use --target X Y"
            print(f"[AUTO] Default destination was blocked; moved to "
                  f"({goal[0]:.2f}, {goal[1]:.2f})")
        self.goal = goal
        self.sim.gps.add_target(goal[0], goal[1], "AUTO DEST")
        self.sim.waypoint_text = f"AUTO ({goal[0]:.1f}, {goal[1]:.1f})"
        return True, f"destination ({goal[0]:.2f}, {goal[1]:.2f})"

    def make_plan(self, state="MISSION_PLANNING"):
        self.set_state(state)
        result = self.planner.plan(self.pose(), self.goal)
        if result is None:
            print(f"[PLAN] {self.planner.message}")
            return False
        waypoints, cells, self.margin = result
        self._count_waypoints()
        self.tracker = WaypointTracker(waypoints)
        if self.planner.partial:
            self.partial_route = True
        else:
            self.full_route = True
        self.first_plan = self.first_plan or self.planner.message
        self._draw_path()
        self.blocked_grid = self.grid.inflated(self.margin)
        self.replan_monitor.replanned(self.sim.now)
        print(f"[PLAN] {self.planner.message}: {len(cells)} cells, "
              f"{len(waypoints) - 1} waypoints, "
              f"{self.tracker.remaining_length(self.pose()):.1f} m")
        return True

    def free_distance(self, curvature, direction=1):
        """Smaller of the existing corridor check and the whole-body check."""
        d = self.sim.monitor.data
        x, y, yaw = d["pos"][0], d["pos"][1], d["yaw"]
        rear = (x - WHEELBASE_M / 2 * math.cos(yaw), y - WHEELBASE_M / 2 * math.sin(yaw))
        cells = np.array([((k[0] + 0.5) * CELL, (k[1] + 0.5) * CELL)
                          for k in self.mapper.known]).reshape(-1, 2)
        return min(self.avoider.clear_distance(curvature, direction),
                   footprint_distance(cells, rear, yaw, curvature, direction))

    def _count_waypoints(self):
        if self.tracker:
            self.waypoints_passed += self.tracker.index - 1
            self.tracker.index = 1

    def _draw_path(self):
        """Show the planned route in the 3D view."""
        if not self.sim.gui:
            return
        for uid in self._path_lines:
            p.removeUserDebugItem(uid)
        h = self.sim.height_at
        pts = [(float(q[0]), float(q[1]), float(h(q[0], q[1])) + 0.25)
               for q in self.tracker.points]
        self._path_lines = [p.addUserDebugLine(a, b, [0.1, 0.4, 1.0], 4.0)
                            for a, b in zip(pts, pts[1:])]

    def plan_with_retries(self):
        """First plan: if it fails, scan again and back away before giving up."""
        for attempt in range(PLAN_RETRIES):
            if self.make_plan():
                return True
            if attempt == PLAN_RETRIES - 1:
                break
            print(f"[PLAN] Retry {attempt + 1}: scanning again and changing position")
            self.set_state("MISSION_MAPPING")
            self.hold(2 * math.pi / MAST_SPEED)
            before = self.sim.now
            self.avoider.reverse(1.0)
            if self.sim.now > before:
                self.tick(1)
        return False

    def _maybe_drop_block(self):
        """Test aid: a real static obstacle, to be found by the LiDAR."""
        if not self.drop_obstacle or self.block_body is not None or self._block_refused \
                or self.travelled < 1.0:
            return
        here = np.array(self.pose())
        yaw = 0.0
        if self.obstacle_at is not None:
            q = np.array(self.obstacle_at, float)
            if math.dist(q, here) < TEST_OBSTACLE_MIN_M or math.dist(q, self.goal) < 2.0:
                self._block_refused = True
                print("[TEST] Obstacle NOT placed: keep it at least "
                      f"{TEST_OBSTACLE_MIN_M:.0f} m from the rover and 2 m from the destination")
                return
        else:
            if self.tracker.remaining_length(self.pose()) < 8.5:
                return
            q = self.tracker.carrot(here, TEST_OBSTACLE_AHEAD_M)
            if math.dist(q, here) < 5.5 or math.dist(q, self.goal) < 2.0:
                return
            before = self.tracker.carrot(here, TEST_OBSTACLE_AHEAD_M - 1.0)
            yaw = math.atan2(q[1] - before[1], q[0] - before[0])
        env = self.sim.env_api
        if env is None:                                      # --flat mode
            from simulation import mars_environment as env
        # a row of stones across the route (--block-route), otherwise one stone
        offsets = (-1.2, -0.6, 0.0, 0.6, 1.2) if self.block_route else (0.0,)
        self.block_stones = []
        for i, off in enumerate(offsets):
            sx = float(q[0]) - off * math.sin(yaw)
            sy = float(q[1]) + off * math.cos(yaw)
            self.block_stones.append(env.create_stone(
                sx, sy, float(self.sim.height_at(sx, sy)), radius=0.4, height=0.6,
                yaw=yaw + math.pi / 2, seed=i))
        self.block_body = self.block_stones[0]
        half = [0.4, 1.6, 0.35] if self.block_route else [0.4, 0.4, 0.3]
        self.block_pos, self.block_half, self._block_yaw = (float(q[0]), float(q[1])), half, yaw
        self.replans_at_drop = self.replans
        name = "Wall" if self.block_route else "Block"
        print(f"[TEST] {name} placed at ({q[0]:.2f}, {q[1]:.2f}), "
              f"{math.dist(q, here):.1f} m from the rover")

    def _check_block_detected(self):
        if self.block_pos is None or self.block_detected:
            return
        c, s = math.cos(self._block_yaw), math.sin(self._block_yaw)
        for k in self.mapper.known:
            dx = (k[0] + 0.5) * CELL - self.block_pos[0]
            dy = (k[1] + 0.5) * CELL - self.block_pos[1]
            if abs(c * dx + s * dy) < self.block_half[0] + CELL \
                    and abs(-s * dx + c * dy) < self.block_half[1] + CELL:
                self.block_detected = True
                print("[TEST] LiDAR detected the test obstacle; it is now on the map")
                return


    def _recover(self, why):
        """Stop, look again, back away if the existing check allows it, replan."""
        self.recoveries += 1
        self.set_state("MISSION_OBSTACLE_AVOIDANCE", why)
        self.hold(2 * math.pi / MAST_SPEED)
        if self.recoveries > NAV_MAX_RECOVERIES:
            return False
        before = self.sim.now
        self.avoider.reverse(1.0)                      # existing, safe reversing
        if self.sim.now > before:
            self.tick(1)                               # account for the reversed distance
        for _ in range(3):
            if self.make_plan("MISSION_REPLANNING"):
                self.replans += 1
                return True
            self.hold(2.0)
        return False

    def navigate(self):
        sim, drive = self.sim, self.drive
        start_time = sim.now
        best, best_time = math.inf, sim.now
        reverse_until, reverse_curv = 0.0, 0.0
        avoiding = False
        partial_best = math.inf
        self.set_state("MISSION_NAVIGATING")
        while sim.now - start_time < NAV_TIMEOUT_S:
            self.tick()
            d, pos = sim.monitor.data, self.pose()
            yaw = d["yaw"]
            self.tracker.advance(pos)
            if math.dist(pos, self.goal) < NAV_ARRIVAL_TOL:
                self.tracker.index = len(self.tracker.points) - 1
                self.waypoints_passed += 1
                return True, "destination reached"
            if self.tracker.arrived(pos):          # end of a partial route
                left_over = math.dist(pos, self.goal)
                if left_over > partial_best - 1.0:
                    return False, "no route onwards from the closest reachable point"
                partial_best = left_over
                self.hold(2 * math.pi / MAST_SPEED)
                if not self.make_plan("MISSION_REPLANNING"):
                    return False, f"no route onwards: {self.planner.message}"
                self.replans += 1
                best, best_time = math.inf, sim.now
                self.set_state("MISSION_NAVIGATING")
                continue
            self._maybe_drop_block()

            if self.replan_monitor.needed(sim.now, self.tracker.remaining_points(pos),
                                          self.margin):
                self.drive.stop_rover()
                if self.make_plan("MISSION_REPLANNING"):
                    self.replans += 1
                    best, best_time = math.inf, sim.now
                    self.set_state("MISSION_NAVIGATING")
                else:
                    if not self._recover("route blocked, no alternative yet"):
                        return False, f"no safe route: {self.planner.message}"
                    best, best_time = math.inf, sim.now
                    continue

            carrot = self.tracker.carrot(pos)
            dx, dy = carrot[0] - pos[0], carrot[1] - pos[1]
            error = wrap_angle(math.atan2(dy, dx) - yaw)
            goal_dist = math.dist(pos, self.goal)
            desired = clamp(2 * math.sin(error) / max(math.hypot(dx, dy), 1.5),
                            -drive.max_curv, drive.max_curv)
            if abs(error) > math.pi / 2:
                desired = math.copysign(drive.max_curv, error)

            # Three-point turn: the turning radius is about 3.8 m, so a target
            # far behind (or inside the turning circle) needs a reversing leg.
            behind = abs(error) > math.radians(100) \
                or (goal_dist < 3.5 and abs(error) > math.radians(55))
            if behind and reverse_until <= sim.now:
                k = -math.copysign(drive.max_curv, error)
                if self.free_distance(k, -1) > 1.2:
                    reverse_until, reverse_curv = sim.now + 3.0, k
            if reverse_until > sim.now:
                if abs(error) < math.radians(35) \
                        or self.free_distance(reverse_curv, -1) < NAV_STOP_CLEARANCE:
                    reverse_until = 0.0
                    drive.stop_rover()
                else:
                    drive.set_curvature(reverse_curv)
                    drive.drive_backward(SLOW_TERRAIN_SPEED)
                    self.speed_reason = "turning around"
                continue

            need = min(REQUIRED_CLEAR, max(NAV_STOP_CLEARANCE, goal_dist))
            choice = choose_curvature(
                desired, drive.max_curv, self.free_distance,
                lambda k: arc_map_penalty(self.grid, self.blocked_grid, pos, yaw, k), need)
            if choice is None:
                drive.stop_rover()
                if not self._recover("no safe steering arc"):
                    return False, "blocked on all sides; rover stopped"
                best, best_time = math.inf, sim.now
                self.set_state("MISSION_NAVIGATING")
                continue
            curvature, free = choice

            if abs(curvature - desired) > 0.06:
                if not avoiding:
                    self.avoidances += 1
                avoiding = True
                self.set_state("MISSION_OBSTACLE_AVOIDANCE", "steering around a hazard")
            else:
                avoiding = False
                self.set_state("MISSION_NAVIGATING")

            near = sim.obstacle_list[0] if sim.obstacle_list else None
            hazard = near["distance"] if near and abs(near["bearing_deg"]) < 60 else None
            # Distances shorter than the remaining leg do not count as "limited".
            speed, self.speed_reason = select_speed(
                sim.ground, d["roll"], d["pitch"], hazard,
                LOOKAHEAD if free >= min(LOOKAHEAD, goal_dist) else free, goal_dist, error)
            self.speed_levels.add(speed)
            if speed == STOP_SPEED:
                drive.stop_rover()
                if self.speed_reason == "unsafe slope ahead":
                    self.grid.block_terrain(pos[0] + 1.8 * math.cos(yaw),
                                            pos[1] + 1.8 * math.sin(yaw))
                if not self._recover(self.speed_reason):
                    return False, f"stopped: {self.speed_reason}"
                best, best_time = math.inf, sim.now
                continue
            drive.set_curvature(curvature)
            drive.drive_forward(speed)

            remaining = self.tracker.remaining_length(pos)
            if remaining < best - 0.5:
                best, best_time = remaining, sim.now
            elif sim.now - best_time > NAV_STALL_S:
                if not self._recover("no progress"):
                    return False, "no progress towards the destination"
                best, best_time = math.inf, sim.now
        return False, "navigation timeout"

    def finish(self, ok, detail):
        sim = self.sim
        self.drive.stop_rover()                       # braking is rate limited
        self.tick(1)
        sim.brake_and_settle()
        self.drive.set_curvature(0.0)
        self.hold(1.0)
        d = sim.monitor.data
        if ok:
            self.set_state("MISSION_DESTINATION_REACHED", detail)
        elif sim.monitor.unsafe_reason or self.goal is None:
            self.set_state("MISSION_FAILED", detail)
        else:
            self.set_state("MISSION_SAFE_STOP", detail)
        true_error = math.dist(d["pos"][:2], self.goal) if self.goal else float("nan")
        odo = math.dist((self.localizer.odom_x, self.localizer.odom_y), d["pos"][:2])
        ex, ey, total = self.localizer.error
        print("\n[AUTONOMOUS MISSION REPORT]")
        print(f"  Result               {self.state}: {detail}")
        print(f"  Destination          {self.goal}")
        print(f"  Final position true  ({d['pos'][0]:.2f}, {d['pos'][1]:.2f}), "
              f"{true_error:.2f} m from destination")
        print(f"  Final position est   ({self.localizer.x:.2f}, {self.localizer.y:.2f})")
        print(f"  Localization error   x {ex:+.2f}  y {ey:+.2f}  total {total:.2f} m "
              f"(max {self.localizer.max_error:.2f}); odometry only {odo:.2f} m")
        print(f"  Distance driven      {self.travelled:.1f} m (estimated)")
        print(f"  Obstacles mapped     {self.mapper.obstacle_count()}")
        print(f"  Replans / avoidances {self.replans} / {self.avoidances}")
        print(f"  Speed levels used    {sorted(self.speed_levels)} rad/s")
        if self.block_body is not None:               # left in the scene to look at
            print(f"  Test obstacle        detected: {'yes' if self.block_detected else 'NO'}, "
                  f"contact with rover: {'YES' if self.block_contact_seen else 'no'}, "
                  f"replans after placing: {self.replans - self.replans_at_drop}")
        self._count_waypoints()
        try:
            path = self.view.save(Path.cwd(), *self._view_args())
            print(f"  Map saved to         {path}")
        except OSError as exc:
            print(f"  Map not saved: {exc}")

    def execute(self, mission):
        """Run the whole autonomous mission and record results in the summary."""
        print("\n" + "=" * 72)
        print(" APER-X1 | AUTONOMOUS EXPLORATION")
        print("=" * 72)
        ok, detail = self.initialise()
        if not ok:
            self.set_state("MISSION_FAILED", detail)
            mission.results.append(("8 autonomous mission", False, detail))
            return False
        mapped, map_detail = self.initial_mapping()
        print(f"[MAP] {map_detail}")
        ok, detail = (mapped, map_detail)
        if ok:
            ok, detail = self.select_destination()
        if ok and not self.plan_with_retries():
            ok, detail = False, self.planner.message
        elif ok:
            ok, detail = self.navigate()
        self.finish(ok, detail)
        self.scorecard(mission, mapped, ok, detail)
        return ok

    def scorecard(self, mission, mapped, ok, detail):
        """One line per capability: PASS, FAIL or NOT TESTED, with the evidence."""
        drove = self.travelled >= 2.0
        counts = self.grid.counts()
        error = self.localizer.error[2]

        def verdict(tested, passed):
            return "NOT TESTED" if not tested else "PASS" if passed else "FAIL"

        blocked_event = self.replans > 0 or self.avoidances > 0 or self.recoveries > 0
        rows = [
            ("1 terrain mapping", verdict(True, mapped),
             f"{counts['free']} free, {counts['occupied']} occupied cells"),
            ("2 waypoint navigation", verdict(drove or self.goal is not None, ok),
             f"drove {self.travelled:.1f} m, {self.waypoints_passed} waypoints passed"),
            ("3 A* path planning", verdict(self.goal is not None,
                                           self.full_route or self.partial_route),
             self.first_plan or self.planner.message),
            ("4 obstacle avoidance",
             verdict(drove and blocked_event, ok and not self.block_contact_seen),
             f"{self.avoidances} avoidances, {self.recoveries} stops to reassess"),
            ("5 dynamic replanning", verdict(self.replans > 0, True),
             f"{self.replans} replans"),
            ("6 terrain speed control", verdict(drove and len(self.speed_levels) > 1, True),
             f"wheel speeds used {sorted(self.speed_levels)} rad/s"),
            ("7 localization", verdict(drove, error < 1.0), f"final error {error:.2f} m"),
            ("8 mission manager", verdict(True, ok), f"{self.state}: {detail}"),
        ]
        if self.drop_obstacle:                    # judge 4 and 5 against the test obstacle
            placed = self.block_body is not None
            after = self.replans - self.replans_at_drop if placed else 0
            safe = self.block_detected and not self.block_contact_seen
            rows[3] = ("4 obstacle avoidance", verdict(placed, safe and ok),
                       f"test obstacle detected={self.block_detected}, "
                       f"contact={self.block_contact_seen}, destination reached={ok}")
            rows[4] = ("5 dynamic replanning",
                       verdict(placed, self.block_detected and after > 0),
                       f"{after} replans after the obstacle appeared")
        lines = ["AUTONOMOUS TASK STATUS (tasks 1-8)"]
        lines += [f"  {status:10s}  {name:24s} {evidence}" for name, status, evidence in rows]
        lines.append("  NOT TESTED = the situation did not occur in this run "
                     "(try --drop-obstacle).")
        print("\n" + "\n".join(lines))
        try:
            Path("aper_autonomy_report.txt").write_text(
                "\n".join(lines + ["", "States: " + " > ".join(self.history)]) + "\n",
                encoding="utf-8")
        except OSError as exc:
            print(f"  Report not saved: {exc}")
        for name, status, evidence in rows:
            if status != "NOT TESTED":
                mission.results.append((f"auto {name}", status == "PASS", evidence))


def autonomy_selftest():
    """Checks of the new logic on synthetic data (not a physics test)."""
    results = []

    def check(name, condition):
        results.append(bool(condition))
        print(f"  {'PASS' if condition else 'FAIL'}  {name}")

    grid = OccupancyGrid()
    check("map starts unknown", grid.counts()["unknown"] == grid.nx * grid.ny)
    ix, iy = grid.to_cell(3.1, -2.2)
    check("world/grid conversion", math.dist(grid.to_world(ix, iy), (3.1, -2.2)) < grid.res)
    check("rover/world conversion",
          math.dist(rover_to_world((1, 1), math.pi / 2, (2, 0)), (1, 3)) < 1e-9)
    orn = p.getQuaternionFromEuler((0.1, 0.2, 0.9))
    world = sensor_to_world((1, 2, 3), orn, (4, 0.5, -1))
    check("sensor/world conversion",
          np.allclose(world_to_sensor((1, 2, 3), orn, world), (4, 0.5, -1), atol=1e-6))
    key = (math.floor(4.0 / CELL), math.floor(0.0 / CELL))
    grid.mark_hazard(key)
    centre = ((key[0] + 0.5) * CELL, (key[1] + 0.5) * CELL)
    gx, gy = grid.to_cell(*centre)
    check("obstacle lands in the correct cell", grid.cells[gy, gx] == grid.OCCUPIED)
    grid.add_free_rays((0.0, 0.0), np.array([[6.0, 0.15, 0.0]]))
    check("ray marks free space", grid.cells[grid.to_cell(2.0, 0.05)[1],
                                             grid.to_cell(2.0, 0.05)[0]] == grid.FREE)
    check("ray does not erase obstacle", grid.cells[gy, gx] == grid.OCCUPIED)

    open_grid = OccupancyGrid()
    planner = PathPlanner(open_grid)
    check("A* on open terrain", planner.plan((0, 0), (8, 6)) is not None)
    for k in range(-6, 7):
        open_grid.mark_hazard((13, k))                    # wall near x = 4 m
    around = planner.plan((0, 0), (8, 0))
    check("A* goes around an obstacle",
          around is not None and max(abs(open_grid.to_world(*c)[1]) for c in around[1]) > 2.5)
    check("A* rejects a blocked destination", planner.plan((0, 0), (4.0, 0.0)) is None)
    for k in range(-90, 90):
        open_grid.mark_hazard((13, k))
    check("partial route towards an unreachable side",
          planner.plan((0, 0), (8, 0)) is not None and planner.partial)
    boxed = OccupancyGrid()
    for k in range(-7, 8):                                # closed ring round the start
        for key in ((k, 7), (k, -7), (7, k), (-7, k)):
            boxed.mark_hazard(key)
    check("A* reports no route", PathPlanner(boxed).plan((0, 0), (8, 0)) is None)

    tracker = WaypointTracker([(0, 0), (3, 0), (3, 3)])
    tracker.advance((2.8, 0.1))
    check("waypoint arrival and advance", tracker.index == 2 and not tracker.arrived((3, 1)))
    check("destination arrival", tracker.arrived((3.2, 2.7)))

    monitor_grid = OccupancyGrid()
    monitor = ReplanMonitor(monitor_grid)
    route = [np.array((0.0, 0.0)), np.array((8.0, 0.0))]
    check("clear route needs no replan", not monitor.needed(10.0, route, 1.25))
    monitor_grid.mark_hazard((13, 0))
    check("blocked route triggers a replan", monitor.needed(20.0, route, 1.25))

    loc = Localizer(WHEEL_RADIUS, (0, 0), 0.0, 0.0, 0.0, 1.0, 0.0)
    turn = 2.0 / WHEEL_RADIUS
    loc.update(turn, turn, 0.0, 1.0)
    check("wheel odometry", abs(loc.x - 2.0) < 1e-6 and abs(loc.velocity - 2.0) < 1e-6)
    loc.fuse_gps(dict(t=1.0, e=3.0 + GPS_MOUNT[0], n=0.0), (0.0, 0.0), gain=0.5)
    check("GPS correction", abs(loc.x - 2.5) < 1e-6)
    check("position error", abs(loc.compare(2.0, 0.0)[2] - 0.5) < 1e-6)

    flat = dict(surface="flat", traversable=True)
    check("normal speed on flat ground",
          select_speed(flat, 0, 0, None, LOOKAHEAD, 10, 0)[0] == NORMAL_SPEED)
    check("reduced speed on uneven ground", select_speed(
        dict(surface="uneven", traversable=True), 0, 0, None, LOOKAHEAD, 10, 0)[0]
        == CAUTIOUS_SPEED)
    check("stop on unsafe slope", select_speed(
        dict(surface="steep", traversable=False), 0, 0, None, LOOKAHEAD, 10, 0)[0]
        == STOP_SPEED)
    check("stop for a close obstacle",
          select_speed(flat, 0, 0, 0.5, 0.4, 10, 0)[0] == STOP_SPEED)
    side = np.array([(1.5, 1.5)])
    check("body check sees a side obstacle",
          footprint_distance(side, (0.0, 0.0), 0.0, 0.26) < LOOKAHEAD
          and footprint_distance(side, (0.0, 0.0), 0.0, -0.26) == LOOKAHEAD)
    check("blocked arcs are refused",
          choose_curvature(0.0, 0.26, lambda k: 0.3, lambda k: 0.0, 2.0) is None)
    print(f"\n  {sum(results)}/{len(results)} logic checks passed")
    return 0 if all(results) else 1
