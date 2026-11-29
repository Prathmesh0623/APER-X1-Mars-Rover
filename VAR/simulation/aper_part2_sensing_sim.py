"""
APER-X1 Mars rover | Part 2 of 4 : sensing, displays and the simulation core
===========================================================================
Functionality in this file
    1. LiDAR 3D scanning on the rotating sensor mast (Lidar)
    2. Environment perception - ground and obstacle detection (Perception)
    3. GPS receiver (GPSReceiver - simulated, Mars has no GPS satellites)
    4. GPS tracker map window (GPSPanel)
    5. LiDAR dashboard - point cloud and 360 deg sweep ring (Dashboard)
    6. Camera panel (CameraPanel)
    7. Simulation core (Sim - PyBullet setup, Mars world + rover loading, stepping,
       sensor mast spin, follow camera, emergency stop)

Needs part 1 (rover model, drive, suspension, monitor) and simulation/mars_environment.py.
"""

from __future__ import annotations
import math
import time

import numpy as np
import pybullet as p
import pybullet_data

try:
    import cv2
except ImportError:
    cv2 = None

from simulation.aper_part1_rover_base import (
    ARM_FORCE, ARM_PARTS, ARM_PREFIXES, ARM_SPEED, CAMERA_PERIOD_S, CAMERA_SIZE, CELL,
    CELL_MEMORY_S, DASH_PERIOD_S, DEPRESSION_DEPTH, DRILL_FORCE, DRIVE_DECIM,
    DriveSystem, GPS_MIN_STEP, GPS_PANEL_PERIOD_S, GPS_PERIOD_STEPS, GPS_REF_LAT,
    GPS_REF_LON, GPS_SIGMA_H, GPS_SIGMA_V, GPS_SMOOTH, GRIPPER_CLOSED, GRIPPER_FORCE,
    LANDING_HEIGHT, LARGE_OBSTACLE_H, LIDAR_AZIMUTHS, LIDAR_ELEVATIONS, LIDAR_MIN_RANGE,
    LIDAR_PERIOD_STEPS, LIDAR_RANGE, MARS_RADIUS_M, MAST_FORCE, MAST_SPEED,
    MAX_SLOPE_DEG, MAX_STEERING_DEG, MONITOR_DECIM, MissionAbort,
    PERCEPTION_PERIOD_STEPS, ROVER_URDF, RoverModel, SMALL_OBSTACLE_H,
    SPAWN_CLEAR_RADIUS, StabilityMonitor, Suspension, TIME_STEP, WHEELS,
    build_extended_urdf, clamp, wrap_angle,
)


# ===========================================================================
# LiDAR, ground detection, obstacle assessment
# ===========================================================================

class Lidar:
    def __init__(self, model: RoverModel):
        self.m = model
        az, el = np.meshgrid(LIDAR_AZIMUTHS, LIDAR_ELEVATIONS)
        az, el = az.ravel(), el.ravel()
        self.local_dirs = np.stack([np.cos(el) * np.cos(az),
                                    np.cos(el) * np.sin(az), np.sin(el)], axis=1)
        self.last = None
        self.scans = self.total_hits = 0
        self.cloud = np.empty((0, 3))      # rolling, world frame
        self.bin_scan = np.full(36, -10 ** 6)   # scan number when each 10-deg sector was last seen

    def scan(self):
        pos, orn = self.m.link_pose("lidar_sensor")
        rot = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        origin = np.array(pos)
        dirs = self.local_dirs @ rot.T
        starts = origin + dirs * LIDAR_MIN_RANGE
        ends = origin + dirs * LIDAR_RANGE
        results = p.rayTestBatch(starts.tolist(), ends.tolist())
        if len(results) != len(dirs):
            raise MissionAbort("LiDAR ray batch returned an unexpected size.")
        hits, distances, self_hits = [], [], 0
        for start, res in zip(starts, results):
            body, hit = res[0], res[3]
            if body < 0:
                continue
            if body == self.m.body:
                self_hits += 1
                continue
            hits.append(hit)
            distances.append(float(np.linalg.norm(np.array(hit) - origin)))
        hits = np.array(hits) if hits else np.empty((0, 3))
        base_pos, base_orn = p.getBasePositionAndOrientation(self.m.body)
        base_rot = np.array(p.getMatrixFromQuaternion(base_orn)).reshape(3, 3)
        self.last = dict(
            sensor_pos=origin, sensor_orn=orn, directions=dirs, hits_world=hits,
            hits_rover=(hits - np.array(base_pos)) @ base_rot,
            distances=np.array(distances), rays=len(dirs), valid=len(hits),
            self_hits=self_hits, missed=len(dirs) - len(hits) - self_hits,
            mast_angle=self.m.q("sensor_mast_rotation_joint"))
        self.scans += 1
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        centres = np.radians(np.arange(36) * 10.0 + 5.0 - 180.0)
        seen = np.abs((centres - yaw + math.pi) % (2 * math.pi) - math.pi) <= math.radians(45)
        self.bin_scan[seen] = self.scans
        self.total_hits += len(hits)
        self.cloud = np.vstack([self.cloud, hits])[-6000:]
        return self.last


class Perception:
    """Elevation grid built only from LiDAR hits."""

    def __init__(self):
        self.cells = {}          # (ix, iy) -> [zmin, zmax, last_seen]
        self.dirty = set()
        self.hazards = {}        # (ix, iy) -> (kind, height)

    def add(self, hits, now):
        for x, y, z in hits:
            key = (math.floor(x / CELL), math.floor(y / CELL))
            cell = self.cells.get(key)
            if cell is None:
                self.cells[key] = [z, z, now]
            else:
                cell[0], cell[1], cell[2] = min(cell[0], z), max(cell[1], z), now
            self.dirty.add(key)

    def _fit_plane(self, key, radius=3, include_self=False):
        pts = []
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if not include_self and dx == 0 and dy == 0:
                    continue
                cell = self.cells.get((key[0] + dx, key[1] + dy))
                if cell:
                    pts.append((dx * CELL, dy * CELL, cell[0]))
        if len(pts) < 5:
            return None
        pts = np.array(pts)
        design = np.c_[pts[:, 0], pts[:, 1], np.ones(len(pts))]
        coef = np.linalg.lstsq(design, pts[:, 2], rcond=None)[0]
        keep = pts[:, 2] - design @ coef < 0.07      # reject points on rocks
        if 5 <= keep.sum() < len(pts):
            coef = np.linalg.lstsq(design[keep], pts[keep, 2], rcond=None)[0]
        return coef

    def assess(self, now):
        for key in [k for k, c in self.cells.items() if now - c[2] > CELL_MEMORY_S]:
            del self.cells[key]
            self.hazards.pop(key, None)
        for key in self.dirty:
            cell = self.cells.get(key)
            if cell is None:
                continue
            zmin, zmax = cell[0], cell[1]
            coef = self._fit_plane(key)
            spread = zmax - zmin - CELL * math.tan(math.radians(MAX_STEERING_DEG))
            height, depth, slope = max(spread, 0.0), 0.0, 0.0
            if coef is not None:
                height = max(height, zmax - coef[2])
                depth = coef[2] - zmin
                slope = math.degrees(math.atan(math.hypot(coef[0], coef[1])))
            if height >= SMALL_OBSTACLE_H:
                kind = "large" if height >= LARGE_OBSTACLE_H else "medium"
                self.hazards[key] = (kind, height)
            elif depth > DEPRESSION_DEPTH:
                self.hazards[key] = ("depression", depth)
            elif slope > MAX_SLOPE_DEG:
                self.hazards[key] = ("steep", slope)
            else:
                self.hazards.pop(key, None)
        self.dirty.clear()

    def hazard_points(self):
        return np.array([((k[0] + 0.5) * CELL, (k[1] + 0.5) * CELL) for k in self.hazards]) \
            if self.hazards else np.empty((0, 2))

    def ground_report(self, x, y, yaw):
        """Terrain state 1.5 m ahead of the rover, from measured cells."""
        gx, gy = x + 1.8 * math.cos(yaw), y + 1.8 * math.sin(yaw)
        key = (math.floor(gx / CELL), math.floor(gy / CELL))
        coef = self._fit_plane(key, radius=4, include_self=True)
        if coef is None:
            return dict(detected=False, surface="unknown", traversable=None)
        zs, res = [], []
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                cell = self.cells.get((key[0] + dx, key[1] + dy))
                if cell:
                    zs.append(cell[0])
                    res.append(cell[0] - (coef[0] * dx * CELL + coef[1] * dy * CELL + coef[2]))
        slope = math.degrees(math.atan(math.hypot(coef[0], coef[1])))
        rough = float(np.std(res))
        if slope > MAX_SLOPE_DEG:
            surface = "steep"
        elif rough > 0.05:
            surface = "uneven"
        elif slope > 6:
            surface = "sloped"
        else:
            surface = "flat"
        return dict(detected=True, height=float(np.median(zs)), slope_deg=slope,
                    roughness=rough, surface=surface, traversable=slope <= MAX_SLOPE_DEG)

    def obstacles(self, x, y, yaw, max_range=7.0):
        """Group adjacent hazard cells and describe them relative to the rover."""
        todo, groups = set(self.hazards), []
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
            pts = np.array([((k[0] + .5) * CELL, (k[1] + .5) * CELL) for k in group])
            rel = pts - (x, y)
            dist = np.linalg.norm(rel, axis=1)
            if dist.min() > max_range:
                continue
            i = int(dist.argmin())
            bearing = wrap_angle(math.atan2(rel[i, 1], rel[i, 0]) - yaw)
            kinds = [self.hazards[k] for k in group]
            kind, value = max(kinds, key=lambda h: h[1] if h[0] != "steep" else 0)
            d = float(dist.min())
            groups.append(dict(
                kind=kind, value=value, distance=d, bearing_deg=math.degrees(bearing),
                width=float(np.ptp(pts, axis=0).max() + CELL),
                range_class="near" if d < 2.0 else "medium" if d < 4.0 else "far"))
        return sorted(groups, key=lambda g: g["distance"])


# ===========================================================================
# Sensor dashboard
# ===========================================================================

class GPSReceiver:
    """Simulated GPS: position of the antenna with noise, as lat/lon on Mars.

    World +x is treated as east and +y as north; the landing point is the
    reference site (GPS_REF_LAT, GPS_REF_LON).
    """

    def __init__(self, model, height_at, origin_xy, seed, gui):
        self.m, self.height_at, self.gui = model, height_at, gui
        self.origin = origin_xy
        self.rng = np.random.default_rng(seed + 99)
        self.fixes, self.targets, self.errors = [], [], []
        self.track_len = self.true_len = 0.0
        self.roaming = False
        self.last = None
        self._acc = self._true_acc = self._prev_draw = None
        self._lines = 0

    def to_latlon(self, e, n):
        lat = GPS_REF_LAT + math.degrees(n / MARS_RADIUS_M)
        lon = GPS_REF_LON + math.degrees(e / (MARS_RADIUS_M * math.cos(math.radians(GPS_REF_LAT))))
        return lat, lon

    def update(self, now, phase):
        pos, _ = self.m.link_pose("gps_antenna")
        te, tn = pos[0] - self.origin[0], pos[1] - self.origin[1]
        e = te + self.rng.normal(0, GPS_SIGMA_H)
        n = tn + self.rng.normal(0, GPS_SIGMA_H)
        alt = pos[2] + self.rng.normal(0, GPS_SIGMA_V)
        lat, lon = self.to_latlon(e, n)
        recent = self.fixes[-(GPS_SMOOTH - 1):] + [dict(e=e, n=n)]
        se = sum(r["e"] for r in recent) / len(recent)
        sn = sum(r["n"] for r in recent) / len(recent)
        fix = dict(t=now, phase=phase, lat=lat, lon=lon, alt=alt, e=e, n=n, se=se, sn=sn,
                   te=te, tn=tn, roam=self.roaming)
        self.fixes.append(fix)
        self.last = fix
        self.errors.append(math.hypot(e - te, n - tn))
        if self._true_acc is None:
            self._acc, self._true_acc = (se, sn), (te, tn)
        else:
            if math.hypot(te - self._true_acc[0], tn - self._true_acc[1]) >= GPS_MIN_STEP:
                self.true_len += math.hypot(te - self._true_acc[0], tn - self._true_acc[1])
                self._true_acc = (te, tn)
            d = math.hypot(se - self._acc[0], sn - self._acc[1])
            if d >= GPS_MIN_STEP:
                self.track_len += d
                self._acc = (se, sn)
                self._draw(se, sn)
        return fix

    def _draw(self, e, n):
        """Trail is shown only in the GPS TRACKER window, not in the 3D view."""
        return
        if not self.gui or self._lines > 4000:
            return
        wx, wy = self.origin[0] + e, self.origin[1] + n
        cur = (wx, wy, float(self.height_at(wx, wy)) + 0.15)
        if self._prev_draw is not None:
            p.addUserDebugLine(self._prev_draw, cur,
                               [0.2, 1.0, 0.2] if self.roaming else [1.0, 0.55, 0.0], 4.0)
            self._lines += 1
        self._prev_draw = cur

    def add_target(self, x, y, label):
        self.targets.append(dict(x=x - self.origin[0], y=y - self.origin[1],
                                 label=label, reached=False))
        if self.gui:
            z = float(self.height_at(x, y))
            p.addUserDebugLine((x, y, z), (x, y, z + 1.6), [0.1, 0.9, 1.0], 3.0)
            p.addUserDebugText(label, (x, y, z + 1.7), [0.1, 0.9, 1.0], 1.1)

    def stats(self):
        err = float(np.mean(self.errors)) if self.errors else math.inf
        return dict(fixes=len(self.fixes), track=self.track_len, true=self.true_len,
                    mean_err=err)

    def save_csv(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("time_s,phase,lat_deg,lon_deg,alt_m,east_m,north_m,true_east_m,"
                    "true_north_m,error_m\n")
            for x in self.fixes:
                f.write(f"{x['t']:.2f},{x['phase']},{x['lat']:.7f},{x['lon']:.7f},"
                        f"{x['alt']:.2f},{x['e']:.2f},{x['n']:.2f},{x['te']:.2f},"
                        f"{x['tn']:.2f},{math.hypot(x['e'] - x['te'], x['n'] - x['tn']):.2f}\n")


class GPSPanel:
    """North-up map window of the GPS track."""

    NAME = "APER-X1 | GPS TRACKER"
    W, H, MAP, TOP = 560, 660, 500, 30

    def __init__(self, gui):
        self.use_cv = gui and cv2 is not None
        if self.use_cv:
            try:
                cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.NAME, self.W, self.H)
                cv2.moveWindow(self.NAME, 610, 0)
            except cv2.error as exc:
                print(f"[GPS] OpenCV window unavailable: {exc}")
                self.use_cv = False

    @staticmethod
    def _nice(x):
        for step in (0.5, 1, 2, 5, 10, 20, 50, 100):
            if step >= x:
                return step
        return 200

    def update(self, gps, yaw, speed, status):
        if not self.use_cv or not gps.fixes:
            return
        img = np.full((self.H, self.W, 3), (24, 20, 16), np.uint8)
        pts = [(f["se"], f["sn"]) for f in gps.fixes] + [(t["x"], t["y"]) for t in gps.targets]
        pts = np.array(pts)
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        centre = (lo + hi) / 2
        span = max(float(np.max(hi - lo)), 20.0) * 1.25
        scale = self.MAP / span
        x0, y0 = (self.W - self.MAP) // 2, self.TOP

        def px(e, n):
            return (int(x0 + self.MAP / 2 + (e - centre[0]) * scale),
                    int(y0 + self.MAP / 2 - (n - centre[1]) * scale))

        cv2.rectangle(img, (x0, y0), (x0 + self.MAP, y0 + self.MAP), (70, 70, 70), 1)
        cv2.putText(img, "GPS TRACK (north up, metres from landing)", (12, 20), 0, 0.55,
                    (160, 220, 255), 1)
        step = self._nice(60 / scale)
        for k in range(int((centre[0] - span / 2) // step), int((centre[0] + span / 2) // step) + 2):
            u = px(k * step, 0)[0]
            if x0 < u < x0 + self.MAP:
                cv2.line(img, (u, y0), (u, y0 + self.MAP), (45, 45, 45), 1)
                cv2.putText(img, f"{k * step:g}", (u - 10, y0 + self.MAP + 14), 0, 0.35, (130, 130, 130), 1)
        for k in range(int((centre[1] - span / 2) // step), int((centre[1] + span / 2) // step) + 2):
            v = px(0, k * step)[1]
            if y0 < v < y0 + self.MAP:
                cv2.line(img, (x0, v), (x0 + self.MAP, v), (45, 45, 45), 1)
                cv2.putText(img, f"{k * step:g}", (2, v + 4), 0, 0.35, (130, 130, 130), 1)
        roam = [i for i, f in enumerate(gps.fixes) if f["roam"]]
        split = roam[0] if roam else len(gps.fixes)
        line = np.array([px(f["se"], f["sn"]) for f in gps.fixes], np.int32)
        if split > 1:
            cv2.polylines(img, [line[:split + 1]], False, (0, 140, 255), 2)
        if roam:
            cv2.polylines(img, [line[split:]], False, (80, 255, 80), 2)
        cv2.circle(img, px(gps.fixes[0]["se"], gps.fixes[0]["sn"]), 6, (255, 255, 255), 1)
        cv2.putText(img, "LANDING", (px(gps.fixes[0]["se"], gps.fixes[0]["sn"])[0] + 8,
                                     px(gps.fixes[0]["se"], gps.fixes[0]["sn"])[1] - 8),
                    0, 0.4, (255, 255, 255), 1)
        for t in gps.targets:
            c = px(t["x"], t["y"])
            col = (80, 255, 80) if t["reached"] else (255, 220, 40)
            cv2.drawMarker(img, c, col, cv2.MARKER_DIAMOND, 14, 2)
            cv2.putText(img, t["label"], (c[0] + 9, c[1] - 6), 0, 0.4, col, 1)
        last = gps.last
        cur = px(last["se"], last["sn"])
        cv2.circle(img, cur, 6, (60, 60, 255), -1)
        cv2.arrowedLine(img, cur, (int(cur[0] + 22 * math.cos(yaw)), int(cur[1] - 22 * math.sin(yaw))),
                        (60, 60, 255), 2)
        bar = int(step * scale)
        cv2.line(img, (x0 + 10, y0 + self.MAP - 12), (x0 + 10 + bar, y0 + self.MAP - 12), (255, 255, 255), 2)
        cv2.putText(img, f"{step:g} m", (x0 + 14, y0 + self.MAP - 18), 0, 0.4, (255, 255, 255), 1)
        cv2.arrowedLine(img, (x0 + self.MAP - 20, y0 + 40), (x0 + self.MAP - 20, y0 + 12), (255, 255, 255), 2)
        cv2.putText(img, "N", (x0 + self.MAP - 26, y0 + 56), 0, 0.5, (255, 255, 255), 1)
        st = gps.stats()
        lines = [f"Phase: {status}",
                 f"Lat {last['lat']:.6f} N   Lon {last['lon']:.6f} E   Alt {last['alt']:.1f} m",
                 f"East {last['e']:.1f} m  North {last['n']:.1f} m   speed {speed:.2f} m/s",
                 f"Track {st['track']:.1f} m   fixes {st['fixes']}   mean error {st['mean_err']:.2f} m",
                 "orange = before roaming   green = roaming (task 7)"]
        for i, text in enumerate(lines):
            cv2.putText(img, text, (12, self.TOP + self.MAP + 36 + 21 * i), 0, 0.46, (225, 225, 225), 1)
        cv2.imshow(self.NAME, img)
        cv2.waitKey(1)


class Dashboard:
    NAME = "APER-X1 | SENSOR DASHBOARD"

    def __init__(self, gui):
        self.use_cv = gui and cv2 is not None
        self.debug_points = None
        self.gui = gui
        if self.use_cv:
            try:
                cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.NAME, 600, 900)
                cv2.moveWindow(self.NAME, 0, 40)
            except cv2.error as exc:
                print(f"[DASHBOARD] OpenCV window unavailable: {exc}")
                self.use_cv = False
        if gui and not self.use_cv:
            print("[DASHBOARD] Fallback: LiDAR points drawn inside PyBullet.")

    def update(self, lidar, perception, lines, pos, yaw):
        if not self.gui or lidar.last is None:
            return
        if not self.use_cv:
            pts = lidar.last["hits_world"]
            if len(pts):
                kwargs = {}
                if self.debug_points is not None:
                    kwargs["replaceItemUniqueId"] = self.debug_points
                self.debug_points = p.addUserDebugPoints(
                    pts.tolist(), [[0.1, 1.0, 0.3]] * len(pts), pointSize=3, **kwargs)
            return
        img = np.full((900, 600, 3), (24, 20, 16), np.uint8)
        c, s = math.cos(yaw), math.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        cloud = lidar.cloud
        local = np.c_[(cloud[:, :2] - pos[:2]) @ rot, cloud[:, 2] - pos[2]]
        haz = perception.hazard_points()
        haz = (haz - pos[:2]) @ rot if len(haz) else haz

        # Oblique 3D view (top panel): x forward, y left, z up.
        cv2.putText(img, "3D POINT CLOUD (12 m range)", (12, 22), 0, 0.55, (160, 220, 255), 1)
        for x, y, z in local[::2]:
            u = int(300 + (-y) * 24 + x * 6)
            v = int(215 - x * 11 - z * 45)
            if 0 <= u < 600 and 30 <= v < 340:
                shade = int(clamp((z + 0.64) * 300, 0, 255))
                img[v - 1:v + 1, u - 1:u + 1] = (80, 255 - shade // 2, 60 + shade * 3 // 4)

        # Top view (bottom panel).
        cx, cy, scale = 300, 500, 24.0
        cv2.putText(img, "TOP VIEW  green=returns  red=hazard", (12, 360),
                    0, 0.55, (160, 220, 255), 1)
        cv2.putText(img, "outer ring: 360 deg sweep coverage", (12, 380), 0, 0.42, (120, 200, 120), 1)
        for r in (2, 4, 6):
            cv2.circle(img, (cx, cy), int(r * scale), (70, 70, 70), 1)
        for x, y, _ in local[::3]:
            u, v = int(cx - y * scale), int(cy - x * scale)
            if 0 <= u < 600 and 370 <= v < 640:
                img[v, u] = (90, 220, 100)
        for x, y in haz:
            u, v = int(cx - y * scale), int(cy - x * scale)
            if 0 <= u < 600 and 370 <= v < 640:
                cv2.circle(img, (u, v), 3, (60, 60, 235), -1)
        for b in range(36):                       # 360 deg sweep-coverage ring
            age = lidar.scans - lidar.bin_scan[b]
            if age > 120:
                colour = (60, 60, 60)
            else:
                colour = (80, int(255 - age * 1.5), 80)
            a0 = math.radians(b * 10.0 - 180.0) - yaw
            a1 = math.radians(b * 10.0 - 170.0) - yaw
            p0 = (int(cx - math.sin(a0) * 128), int(cy - math.cos(a0) * 128))
            p1 = (int(cx - math.sin(a1) * 128), int(cy - math.cos(a1) * 128))
            cv2.line(img, p0, p1, colour, 3)
        cv2.rectangle(img, (cx - 22, cy - 16), (cx + 22, cy + 16), (230, 230, 230), 1)
        cv2.arrowedLine(img, (cx, cy), (cx, cy - 32), (0, 200, 255), 2)
        mast = lidar.last["mast_angle"]
        cv2.line(img, (cx, cy), (int(cx - 60 * math.sin(mast)), int(cy - 60 * math.cos(mast))),
                 (255, 180, 60), 1)
        for i, text in enumerate(lines):
            cv2.putText(img, text, (12, 660 + 20 * i), 0, 0.46, (225, 225, 225), 1)
        cv2.imshow(self.NAME, img)
        cv2.waitKey(1)

    def close(self):
        if self.use_cv:
            cv2.destroyAllWindows()


class CameraPanel:
    """Shows what the active arm's stereo pair and the mast camera capture."""

    NAME = "APER-X1 | CAMERAS"

    def __init__(self, model, gui):
        self.m, self.gui = model, gui
        self.active_arm = "fl"
        self.frames = 0
        self.use_cv = gui and cv2 is not None
        if self.use_cv:
            cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.NAME, 960, 270)
            cv2.moveWindow(self.NAME, 610, 560)

    def capture(self, link):
        pos, orn = self.m.link_pose(link)
        rot = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        eye = np.array(pos) + rot[:, 0] * 0.04          # just in front of the lens
        view = p.computeViewMatrix(eye.tolist(), (eye + rot[:, 0]).tolist(),
                                   rot[:, 2].tolist())
        width, height = CAMERA_SIZE
        proj = p.computeProjectionMatrixFOV(70, width / height, 0.02, 20.0)
        renderer = p.ER_BULLET_HARDWARE_OPENGL if self.gui else p.ER_TINY_RENDERER
        image = p.getCameraImage(width, height, view, proj, renderer=renderer)
        rgba = np.array(image[2], dtype=np.uint8).reshape(height, width, 4)
        return np.ascontiguousarray(rgba[:, :, 2::-1])          # BGR for OpenCV

    def update(self):
        a = self.active_arm
        views = [(f"{a.upper()} arm LEFT", f"{a}_arm_camera_left"),
                 (f"{a.upper()} arm RIGHT", f"{a}_arm_camera_right"),
                 ("Mast camera", "left_stereo_camera")]
        images = []
        for title, link in views:
            img = self.capture(link)
            if self.use_cv:
                img = cv2.resize(img, (320, 240))
                cv2.putText(img, title, (8, 20), 0, 0.55, (0, 255, 255), 1)
            images.append(img)
        self.frames += 1
        if self.use_cv:
            cv2.imshow(self.NAME, np.hstack(images))
            cv2.waitKey(1)


# ===========================================================================
# Simulation core: one place that advances physics and runs all controllers
# ===========================================================================

class Sim:
    def __init__(self, args):
        self.args = args
        self.gui = not args.headless
        self.step_count = 0
        self.status = "initialising"
        self.waypoint_text = "-"
        self.safety_enabled = False
        self.auto_lidar = False
        self.drill_state = "retracted"
        self.arm_state = {a: "folded" for a in ARM_PREFIXES}
        self.ground = {}
        self.obstacle_list = []
        self._text_id = None
        self._wall = None
        self._last_draw = {}
        self._t0 = time.perf_counter()
        self._beam_ids = []
        self.follow_cam = True

        self._connect()
        self.height_at = self._load_world()
        self._load_rover()

    # -- setup --------------------------------------------------------------
    def _connect(self):
        if self.args.flat:
            self.env_api = None
            self.gravity = -3.71
            options = ""
        else:
            try:
                from simulation import mars_environment as env_api
            except ImportError as exc:
                raise RuntimeError(
                    "Cannot import simulation.mars_environment. Run from the project root: "
                    "python -m simulation.test_aper_mars_full_integration") from exc
            self.env_api = env_api
            self.gravity = env_api.MARS_GRAVITY
            options = env_api.mars_gui_options() if self.gui else ""
        cid = p.connect(p.GUI, options=options) if self.gui else p.connect(p.DIRECT)
        if cid < 0:
            raise RuntimeError("Could not connect to PyBullet.")
        if self.gui:
            p.configureDebugVisualizer(p.COV_ENABLE_MOUSE_PICKING, 0)   # no more grabbing the rover
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

    def _configure_physics(self):
        p.setGravity(0, 0, self.gravity)
        p.setPhysicsEngineParameter(fixedTimeStep=TIME_STEP, numSolverIterations=40,
                                    enableConeFriction=1)
        p.setRealTimeSimulation(0)

    def _load_world(self):
        self._configure_physics()
        if self.args.flat:
            p.loadURDF("plane.urdf")
            return lambda x, y: 0.0
        if self.gui:
            self.env_api.setup_mars_rendering()
        print("[ENV] Creating Mars terrain...")
        env = self.env_api.create_mars_environment(
            seed=self.args.seed, rock_count=150, terrain_size=50.0, grid_points=256,
            crater_count=7, relief=1.0, spawn_clear_radius=SPAWN_CLEAR_RADIUS,
            with_backdrop=True)
        if "height_at" not in env:
            raise RuntimeError("create_mars_environment() did not return 'height_at'.")
        self._configure_physics()
        return env["height_at"]

    def _load_rover(self):
        urdf = build_extended_urdf(ROVER_URDF)
        self.urdf_path = urdf
        footprint = [(x, y) for x in (-0.62, 0.0, 0.62) for y in (-0.9, 0.0, 0.9)]
        ground = max(float(self.height_at(x, y)) for x, y in footprint)
        self.spawn = (0.0, 0.0, ground + 0.64 + LANDING_HEIGHT)
        body = p.loadURDF(str(urdf), basePosition=self.spawn, useFixedBase=False,
                          flags=p.URDF_USE_INERTIA_FROM_FILE)
        if body < 0:
            raise RuntimeError("Failed to load the rover URDF.")
        self.model = RoverModel(body)
        for w in WHEELS:
            p.changeDynamics(body, self.model.links[f"{w}_wheel"], lateralFriction=1.2,
                             rollingFriction=0.01, spinningFriction=0.01, restitution=0.0)
        for a in ARM_PREFIXES:
            for side in ("left", "right"):
                p.changeDynamics(body, self.model.links[f"{a}_gripper_{side}_finger"],
                                 lateralFriction=1.5)
        # Release every default motor, then give each joint its own controller.
        for name, j in self.model.joints.items():
            if self.model.info[j][2] != p.JOINT_FIXED:
                self.model.velocity_control(name, 0.0, 0.0)

        self.suspension = Suspension(self.model, self.gravity)
        self.drive = DriveSystem(self.model)
        self.monitor = StabilityMonitor(self.model, self.height_at)
        self.lidar = Lidar(self.model)
        self.perception = Perception()
        self.dashboard = Dashboard(self.gui)
        self.cameras = CameraPanel(self.model, self.gui)
        self.gps = GPSReceiver(self.model, self.height_at, self.spawn[:2], self.args.seed, self.gui)
        self.gps_panel = GPSPanel(self.gui)
        # Arms start by holding their load pose; initialise() folds them smoothly.
        for a in ARM_PREFIXES:
            for i, part in enumerate(ARM_PARTS):
                self.model.position_control(f"{a}_{part}_joint", 0.0, ARM_FORCE[i], ARM_SPEED)
            self.set_gripper(a, GRIPPER_CLOSED)
        self.model.position_control("sample_bay_slide_joint", 0.0, 80.0, 0.15)
        self.model.position_control("drill_deploy_joint", 0.0, 80.0, 0.2)
        self.model.position_control("drill_extension_joint", 0.0, DRILL_FORCE, 0.1)
        self.model.velocity_control("drill_spin_joint", 0.0, 5.0)
        self.mast_spin()            # rotates continuously from landing to shutdown
        self.auto_lidar = True
        self.monitor.update()
        if self.gui:        # set once; never touched again so the mouse stays free
            p.resetDebugVisualizerCamera(7.0, 50, -25, (self.spawn[0], self.spawn[1],
                                                         self.spawn[2] - 1.0))
        print(f"[ROVER] Loaded {p.getNumJoints(body)} joints; sprung mass "
              f"{self.suspension.sprung_mass:.1f} kg")

    # -- simple actuators ----------------------------------------------------
    def set_gripper(self, arm, opening):
        for side in ("left", "right"):
            self.model.position_control(f"{arm}_gripper_{side}_joint", opening,
                                        GRIPPER_FORCE, 0.1)

    def mast_spin(self):
        self.model.velocity_control("sensor_mast_rotation_joint", MAST_SPEED, MAST_FORCE)

    def mast_hold(self):
        """Hold the mast facing forward (nearest full turn, so no unwinding)."""
        q = self.model.q("sensor_mast_rotation_joint")
        target = round(q / (2 * math.pi)) * 2 * math.pi
        self.model.position_control("sensor_mast_rotation_joint", target, MAST_FORCE, 1.5)

    # -- stepping ------------------------------------------------------------
    @property
    def now(self):
        return self.step_count * TIME_STEP

    def step(self):
        if not p.isConnected():
            raise MissionAbort("PyBullet window was closed.")
        self.suspension.update()
        if self.step_count % DRIVE_DECIM == 0:
            self.drive.update(TIME_STEP * DRIVE_DECIM)
        p.stepSimulation()
        self.step_count += 1
        n = self.step_count
        if n % 2400 == 0:
            t = time.perf_counter()
            rate = 2400 / (t - self._t0)
            print(f"[SPEED] {rate:.0f} steps/s = {rate * TIME_STEP:.2f}x real time")
            self._t0 = t
        if n % MONITOR_DECIM == 0:
            self.monitor.update()

        if self.auto_lidar and n % LIDAR_PERIOD_STEPS == 0:
            scan = self.lidar.scan()
            self.perception.add(scan["hits_world"], self.now)
        if self.auto_lidar and n % PERCEPTION_PERIOD_STEPS == 0:
            d = self.monitor.data
            self.perception.assess(self.now)
            self.ground = self.perception.ground_report(d["pos"][0], d["pos"][1], d["yaw"])
            self.obstacle_list = self.perception.obstacles(d["pos"][0], d["pos"][1], d["yaw"])
        if n % GPS_PERIOD_STEPS == 0:
            self.gps.update(self.now, self.status)
        if self.gui and n % 8 == 0:
            self._refresh_displays()
        if self.gui and self.args.realtime:
            self._pace()

        if self.safety_enabled and self.monitor.unsafe_reason:
            self._emergency_stop()

    def _due(self, key, interval):
        t = time.perf_counter()
        if t - self._last_draw.get(key, -1e9) >= interval:
            self._last_draw[key] = t
            return True
        return False

    def _refresh_displays(self):
        """Windows are refreshed on wall-clock time, so they never slow the physics."""
        if self._due("cam", CAMERA_PERIOD_S):
            self.cameras.update()
        if self._due("dash", DASH_PERIOD_S) and self.monitor.data:
            self._visualise()
        if self._due("gps", GPS_PANEL_PERIOD_S) and self.monitor.data:
            d = self.monitor.data
            self.gps_panel.update(self.gps, d["yaw"], d["speed"], self.status)
        if self._due("keys", 0.1):
            keys = p.getKeyboardEvents()
            if ord("f") in keys and keys[ord("f")] & p.KEY_WAS_TRIGGERED:
                self.follow_cam = not self.follow_cam      # F = follow on / off
                print(f"[CAMERA] follow rover: {'ON' if self.follow_cam else 'OFF'}")
        if self.follow_cam and self._due("follow", 0.05):
            self.focus_camera()

    def focus_camera(self):
        """Move the camera target to the rover, keeping the user's own angle and zoom."""
        cam = p.getDebugVisualizerCamera()
        p.resetDebugVisualizerCamera(cam[10], cam[8], cam[9], self.monitor.data["pos"])

    def _pace(self):
        # Optional (--realtime). Sleep in batches: sleeping every 1/240 s is too coarse.
        if self._wall is None:
            self._wall = time.perf_counter() - self.now
        ahead = self.now - (time.perf_counter() - self._wall)
        if ahead > 0.012:
            time.sleep(ahead)
        elif ahead < -0.5:
            self._wall = time.perf_counter() - self.now

    def _emergency_stop(self):
        reason = self.monitor.unsafe_reason
        self.safety_enabled = False
        self.status = "UNSAFE - stopping"
        self.drive.stop_rover()
        self.model.velocity_control("drill_spin_joint", 0.0, 5.0)
        for name in [f"{a}_{part}_joint" for a in ARM_PREFIXES for part in ARM_PARTS] \
                + ["drill_extension_joint"]:
            self.model.position_control(name, self.model.q(name), 80.0, 0.2)
        for _ in range(int(4.0 / TIME_STEP)):
            self.step()
        print(f"[SAFETY] {self.monitor.report()}")
        raise MissionAbort(f"Unstable rover: {reason}")

    def run(self, seconds):
        for _ in range(int(seconds / TIME_STEP)):
            self.step()

    def run_until(self, condition, timeout):
        for _ in range(int(timeout / TIME_STEP)):
            self.step()
            if condition():
                return True
        return False

    def brake_and_settle(self, timeout=12.0):
        """Controlled braking, then wait for the chassis to become calm."""
        self.drive.stop_rover()
        calm_steps = [0]

        def settled():
            ok = abs(self.drive.speed) < 1e-3 and self.monitor.calm()
            calm_steps[0] = calm_steps[0] + 1 if ok else 0
            return calm_steps[0] > 120

        return self.run_until(settled, timeout)

    def _visualise(self):
        d, m = self.monitor.data, self.model
        sus = self.suspension.positions()
        wheel_v = [m.qd(f"{w}_wheel_joint") for w in WHEELS]
        scan = self.lidar.last
        near = self.obstacle_list[0] if self.obstacle_list else None
        g = self.ground
        folded = sum(1 for s in self.arm_state.values() if s == "folded")
        steer = math.degrees(m.q("front_left_steering_joint")), \
            math.degrees(m.q("front_right_steering_joint"))
        lines = [
            f"Phase: {self.status}",
            f"Pos x={d['pos'][0]:.2f} y={d['pos'][1]:.2f}  v={d['speed']:.2f} m/s  wp {self.waypoint_text}",
            f"Roll {d['roll']:.1f}  Pitch {d['pitch']:.1f}  "
            f"{'UNSAFE' if self.monitor.unsafe_reason else 'stable'}",
            f"Steer L/R {steer[0]:.1f}/{steer[1]:.1f} deg",
            "Wheel rad/s " + " ".join(f"{v:.1f}" for v in wheel_v),
            "Susp cm " + " ".join(f"{sus[w] * 100:.1f}" for w in WHEELS),
            f"Arms folded {folded}/4  Drill: {self.drill_state}",
            f"Mast {math.degrees(m.q('sensor_mast_rotation_joint')) % 360:.0f} deg  "
            f"scans {self.lidar.scans}  hits {scan['valid'] if scan else 0}"
            f"/{scan['rays'] if scan else 0}",
            f"Ground: {g.get('surface', '-')} slope {g.get('slope_deg', 0):.1f} deg",
            (f"GPS {self.gps.last['lat']:.5f} N {self.gps.last['lon']:.5f} E  "
             f"track {self.gps.track_len:.1f} m" if self.gps.last else "GPS: waiting for fix"),
            (f"Nearest hazard: {near['kind']} {near['distance']:.1f} m "
             f"{near['bearing_deg']:.0f} deg" if near else "Nearest hazard: none seen"),
        ]
        self.dashboard.update(self.lidar, self.perception, lines, np.array(d["pos"]), d["yaw"])
        kwargs = {"replaceItemUniqueId": self._text_id} if self._text_id is not None else {}
        self._text_id = p.addUserDebugText(
            f"{self.status} | wp {self.waypoint_text}",
            [d["pos"][0], d["pos"][1], d["pos"][2] + 1.6], [1, 1, 1], 1.2, **kwargs)
        if scan is not None:        # three beams show the LiDAR fan turning with the mast
            origin = scan["sensor_pos"]
            rot = np.array(p.getMatrixFromQuaternion(scan["sensor_orn"])).reshape(3, 3)
            ends = []
            for az in (-45, 0, 45):
                a, e = math.radians(az), math.radians(-14)
                v = rot @ np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
                ends.append((np.array(origin) + 3.0 * v).tolist())
            for i, end in enumerate(ends):
                kw = {"replaceItemUniqueId": self._beam_ids[i]} if len(self._beam_ids) > i else {}
                uid = p.addUserDebugLine(origin, end, [0.2, 0.9, 1.0], 1.5, **kw)
                if len(self._beam_ids) <= i:
                    self._beam_ids.append(uid)

    def close(self):
        self.dashboard.close()
        if p.isConnected():
            p.disconnect()
