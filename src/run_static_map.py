"""
run_static_map.py - Try the vision module on a photo, a video, a live camera or a synthetic demo.

Usage examples
--------------
    python run_static_map.py --demo                      # synthetic scene (robot + goal markers), no camera
    python run_static_map.py --camera 1 --env environment/environment.json   # printed environment: the 4 corner
                                                         # markers give the boundary automatically
    python run_static_map.py --camera 1                  # live external camera, click the 4 corners
    python run_static_map.py --camera 1 --corners output/corners.npy    # reuse the last calibration
    python run_static_map.py --image table.jpg           # one photo
    python run_static_map.py --video thymio_mov.mov      # a recording

Add  --size 100 70  to give the real size (cm, width height) of the area between the 4 corners
(with --env the size comes from the file; measure the assembled paper and use --size to override).

What you see: the LIVE camera image warped to a top view, with the overlay on top
(grey safety zone, obstacle contours, goal, start, path...). The static map (obstacles + occupancy
grid) is computed ONCE after the calibration and then frozen: a hidden camera cannot erase it.

Keys in the preview window
    g  show/hide the occupancy grid          k  show/hide the detected ArUco markers
    l  show/hide the legend                  m  rescan the static map from the current frame
    r  recalibrate (corner markers, else click) s  save results (keeps running)
    o  (demo only) hide / show the camera    q or Esc  quit (results are saved)
"""
import argparse
import heapq
import json
import os
import threading
import time

import cv2
import numpy as np

import static_map as sm


# --------------------------------------------------------------------------- #
# Calibration: click the 4 corners of the table once
# --------------------------------------------------------------------------- #
def click_corners(frame: np.ndarray) -> np.ndarray:
    """Let the user click the 4 table corners (any order). Returns 4x2 array."""
    pts = []
    scale = min(1.0, 1400 / frame.shape[1])        # fit big (1800p) frames on screen
    view = cv2.resize(frame, None, fx=scale, fy=scale)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / scale, y / scale))

    cv2.namedWindow("calibration")
    cv2.setMouseCallback("calibration", on_mouse)
    while len(pts) < 4:
        disp = view.copy()
        for p in pts:
            cv2.circle(disp, (int(p[0] * scale), int(p[1] * scale)), 6, (0, 0, 255), -1)
        cv2.putText(disp, f"Click the 4 table corners ({len(pts)}/4)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("calibration", disp)
        if cv2.waitKey(30) & 0xFF == 27:
            raise SystemExit("Calibration cancelled")
    cv2.destroyWindow("calibration")
    return sm.order_corners(pts)


def calibrate(frame, cfg, out, auto):
    """Homography camera -> top view. auto: from the 4 corner markers, else click the 4 corners."""
    if auto:
        H = sm.homography_from_corner_markers(sm.detect_aruco(frame, cfg), cfg)
        if H is not None:
            print("Calibration from the corner markers.")
            return H
        print("Corner markers not (all) visible -> click the 4 corners instead.")
    corners = click_corners(frame)
    np.save(os.path.join(out, "corners.npy"), corners)
    return sm.compute_homography(corners, cfg)


def load_env(path, cfg):
    """Environment description written by make_environment.py."""
    with open(path) as f:
        d = json.load(f)
    cfg.map_size_cm = tuple(d["map_size_cm"])
    cfg.corner_marker_ids = tuple(d["corner_marker_ids"])
    cfg.corner_marker_size_cm = d["corner_marker_size_cm"]
    cfg.corner_marker_inset_cm = d["corner_marker_inset_cm"]


# --------------------------------------------------------------------------- #
# Frame sources
# --------------------------------------------------------------------------- #
class FrameGrabber:
    """Reads the camera in a background thread so the display never lags behind
    (an 1800p MJPEG stream is heavy). `read_new()` returns the latest frame once."""

    def __init__(self, cap):
        self.cap, self._frame, self._new, self._stop = cap, None, False, False
        self._lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while not self._stop:
            ok, f = self.cap.read()
            if ok:
                with self._lock:
                    self._frame, self._new = f, True
            else:
                time.sleep(0.005)

    def read_new(self):
        with self._lock:
            if not self._new:
                return None
            self._new = False
            return self._frame

    def release(self):
        self._stop = True
        time.sleep(0.05)
        self.cap.release()


def open_camera(index: int, res):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {index}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if res and res[0] > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, res[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, res[1])
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print(f"Camera {index}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
    return FrameGrabber(cap)


# --------------------------------------------------------------------------- #
# Synthetic scene (so you can test before having the real table)
# --------------------------------------------------------------------------- #
DEMO_CORNERS = np.float32([[300, 180], [1330, 130], [1450, 820], [200, 880]])
DEMO_START_CM = (20.0, 56.0)
DEMO_GOAL_CM = (46.0, 20.0)


def _paste_marker(table, cfg, marker_id, center_cm, theta, side_cm):
    """Draw an ArUco marker (with a white margin) on the top-view table image.
    The marker's 'up' edge points along `theta`."""
    p = cfg.px_per_cm
    side = int(round(side_cm * p))
    m = sm.make_marker_image(cfg.aruco_dict, marker_id, side)
    b = max(2, side // 6)
    patch = cv2.cvtColor(cv2.copyMakeBorder(m, b, b, b, b, cv2.BORDER_CONSTANT, value=255), cv2.COLOR_GRAY2BGR)
    S = patch.shape[0]
    M = cv2.getRotationMatrix2D((S / 2, S / 2), -(np.degrees(theta) + 90), 1.0)
    M[0, 2] += center_cm[0] * p - S / 2
    M[1, 2] += center_cm[1] * p - S / 2
    h, w = table.shape[:2]
    warped = cv2.warpAffine(patch, M, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(np.full((S, S), 255, np.uint8), M, (w, h), flags=cv2.INTER_NEAREST)
    table[mask > 0] = warped[mask > 0]


def _draw_thymio(table, cfg, center_cm, theta):
    """A white 11 cm 'Thymio' with black wheels and its ArUco marker on top."""
    p = cfg.px_per_cm
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    centre = np.array(center_cm) * p

    def poly(local_cm, colour):
        pts = (np.array(local_cm, float) * p) @ R.T + centre
        cv2.fillConvexPoly(table, np.round(pts).astype(np.int32), colour)

    poly([[-5.5, -5.5], [5.5, -5.5], [5.5, 5.5], [-5.5, 5.5]], (215, 215, 215))
    for sy in (-1, 1):                                          # black wheels on both sides
        poly([[-2.5, 5.0 * sy], [2.5, 5.0 * sy], [2.5, 6.4 * sy], [-2.5, 6.4 * sy]], (20, 20, 20))
    _paste_marker(table, cfg, cfg.robot_marker_id, center_cm, theta, 5.0)


def make_demo_frame(cfg: sm.MapConfig, robot_pose_cm, goal_cm=DEMO_GOAL_CM, occluded=False):
    """Fake camera frame: a tilted view of a white table with 3 black obstacles, a flat goal
    marker and a Thymio carrying its marker. robot_pose_cm = (x, y, theta)."""
    w, h = cfg.out_size_px
    W, H = 1600, 1000
    if occluded:                                                 # an object hides the lens
        rng = np.random.default_rng(0)
        return np.clip(10 + rng.normal(0, 2, (H, W, 3)), 0, 255).astype(np.uint8)
    table = np.full((h, w, 3), 235, np.uint8)
    p = cfg.px_per_cm
    cv2.rectangle(table, (int(20 * p), int(15 * p)), (int(35 * p), int(45 * p)), (20, 20, 20), -1)
    cv2.fillPoly(table, [np.array([[55 * p, 10 * p], [75 * p, 25 * p], [60 * p, 35 * p]], np.int32)],
                 (25, 25, 25))
    cv2.circle(table, (int(70 * p), int(55 * p)), int(7 * p), (15, 15, 15), -1)
    for mid, cm in sm.corner_marker_layout(cfg).items():          # upright corner markers (as printed)
        _paste_marker(table, cfg, mid, cm.mean(axis=0), -np.pi / 2, cfg.corner_marker_size_cm)
    _paste_marker(table, cfg, cfg.goal_marker_id, goal_cm, 0.0, 7.0)
    _draw_thymio(table, cfg, robot_pose_cm[:2], robot_pose_cm[2])
    table = cv2.GaussianBlur(table, (3, 3), 0)

    # Put the table in a bigger image with a perspective distortion + a grey background.
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    M = cv2.getPerspectiveTransform(src, DEMO_CORNERS)
    frame = np.full((H, W, 3), 120, np.uint8)
    warped = cv2.warpPerspective(table, M, (W, H))
    inside = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H)) > 0
    frame[inside] = warped[inside]
    return frame


def demo_path(static: sm.StaticMap):
    """Tiny 8-neighbour A* on the occupancy grid, only to have a path to display in the demo
    (the real global navigation is another module). Returns waypoints in cm, or None."""
    grid, s, g = static.grid, static.start_cell(), static.goal_cell()
    if s is None or g is None:
        return None
    moves = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
             (-1, -1, 2 ** .5), (-1, 1, 2 ** .5), (1, -1, 2 ** .5), (1, 1, 2 ** .5)]
    h = lambda c: ((c[0] - g[0]) ** 2 + (c[1] - g[1]) ** 2) ** .5
    openq, came, cost = [(h(s), s)], {s: None}, {s: 0.0}
    while openq:
        _, cur = heapq.heappop(openq)
        if cur == g:
            break
        for dr, dc, w in moves:
            n = (cur[0] + dr, cur[1] + dc)
            if not (0 <= n[0] < grid.shape[0] and 0 <= n[1] < grid.shape[1]) or grid[n]:
                continue
            if dr and dc and (grid[cur[0] + dr, cur[1]] or grid[cur[0], cur[1] + dc]):
                continue                                         # no corner cutting
            nc = cost[cur] + w
            if n not in cost or nc < cost[n]:
                cost[n], came[n] = nc, cur
                heapq.heappush(openq, (nc + h(n), n))
    if g not in came:
        return None
    cells, c = [], g
    while c is not None:
        cells.append(c)
        c = came[c]
    pts = np.array([sm.cell_to_cm(c, static.cfg) for c in cells[::-1]], np.float32).reshape(-1, 1, 2)
    return [tuple(map(float, q)) for q in cv2.approxPolyDP(pts, 1.0, False).reshape(-1, 2)]


class DemoSource:
    """Synthetic camera: a Thymio driving along `path_cm`; `occluded` hides the lens."""
    SPEED_CM_S = 14.0

    def __init__(self, cfg):
        self.cfg, self.path, self.occluded, self.t0 = cfg, None, False, time.time()
        self.pose = (*DEMO_START_CM, 0.0)

    def set_path(self, path_cm):
        self.path, self.t0 = np.array(path_cm, float), time.time()

    def _pose_at(self, t):
        if self.path is None or len(self.path) < 2:
            return self.pose
        seg = np.diff(self.path, axis=0)
        length = np.hypot(seg[:, 0], seg[:, 1])
        d = (t * self.SPEED_CM_S) % length.sum()
        k = min(int(np.searchsorted(np.cumsum(length), d, side="right")), len(seg) - 1)
        a = d - (np.cumsum(length)[k] - length[k])
        p = self.path[k] + seg[k] * (a / length[k])
        return (float(p[0]), float(p[1]), float(np.arctan2(seg[k][1], seg[k][0])))

    def read_new(self):
        self.pose = self._pose_at(time.time() - self.t0)
        return make_demo_frame(self.cfg, self.pose, occluded=self.occluded)

    def release(self):
        pass


class StillSource:
    """One image (or the first frame of a video) used over and over."""

    def __init__(self, frame):
        self.frame = frame

    def read_new(self):
        return self.frame.copy()

    def release(self):
        pass


class VideoSource:
    def __init__(self, cap):
        self.cap = cap

    def read_new(self):
        ok, f = self.cap.read()
        return f if ok else False                                # False = end of video

    def release(self):
        self.cap.release()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def first_good_frame(src, cfg, timeout=8.0):
    """Wait for a camera frame that is not hidden/dark (auto-exposure needs a few frames)."""
    t0, n = time.time(), 0
    while time.time() - t0 < timeout:
        f = src.read_new()
        if f is False:
            break
        if f is not None:
            n += 1
            if n >= 5 and not sm.frame_is_blind(f, cfg):
                return f
        time.sleep(0.01)
    raise SystemExit("No usable frame (camera hidden, dark, or not delivering images)")


def save_outputs(live: sm.LiveMap, out: str):
    """Save everything the teammates need."""
    s = live.static
    cv2.imwrite(os.path.join(out, "top_view.png"), s.top_view)
    cv2.imwrite(os.path.join(out, "overlay.png"), live.render(show_grid=False))
    cv2.imwrite(os.path.join(out, "overlay_grid.png"), live.render(show_grid=True))
    cv2.imwrite(os.path.join(out, "occupancy_grid.png"),
                cv2.resize(sm.grid_to_image(s.grid), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST))
    s.save(os.path.join(out, "static_map.npz"))


def print_summary(live: sm.LiveMap, out: str):
    s, cfg = live.static, live.cfg
    print(f"Grid size: {s.grid.shape[0]} rows x {s.grid.shape[1]} cols "
          f"({cfg.grid_cell_cm} cm per cell), {int(s.grid.sum())} occupied cells")
    for name, p, free, cell, src in (("start", s.start_px, s.start_free(), s.start_cell(), s.start_source),
                                     ("goal", s.goal_px, s.goal_free(), s.goal_cell(), s.goal_source)):
        if p is None:
            print(f"{name}: NOT DETECTED (is the ArUco marker visible?)")
        else:
            c = cfg.px_to_cm(p)
            print(f"{name}: ({c[0]:.1f}, {c[1]:.1f}) cm, cell {cell}, "
                  f"{'free' if free else 'INSIDE FORBIDDEN ZONE (snapped)'}  [{src}]")
    print(f"Saved results in ./{out}/")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--image")
    ap.add_argument("--video")
    ap.add_argument("--camera", type=int)
    ap.add_argument("--cam-res", type=int, nargs=2, default=(3200, 1800), metavar=("W", "H"),
                    help="requested camera resolution (default 3200 1800 = 1800p; 0 0 = leave default)")
    ap.add_argument("--size", type=float, nargs=2, default=None, metavar=("W_CM", "H_CM"),
                    help="real size of the area (default: from --env, else 100 70)")
    ap.add_argument("--env", help="environment.json written by make_environment.py (enables the corner markers)")
    ap.add_argument("--auto-corners", action="store_true", help="calibrate from the corner markers (default layout)")
    ap.add_argument("--corners", help=".npy file with the 4 corners, saved by a previous run (manual calibration)")
    ap.add_argument("--out", default="output")
    ap.add_argument("--no-window", action="store_true", help="save results from one frame without opening windows")
    args = ap.parse_args()

    cfg = sm.MapConfig()
    if args.env:
        load_env(args.env, cfg)
    if args.size:
        cfg.map_size_cm = tuple(args.size)
    auto = bool(args.demo or args.env or args.auto_corners)
    os.makedirs(args.out, exist_ok=True)

    # ---- source ----
    demo = None
    if args.demo:
        cfg.map_size_cm = (100.0, 70.0)
        src = demo = DemoSource(cfg)
    elif args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Cannot read image {args.image}")
        src = StillSource(img)
    elif args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit("Cannot open video")
        src = VideoSource(cap)
    elif args.camera is not None:
        src = open_camera(args.camera, args.cam_res)
    else:
        raise SystemExit("Choose one of --demo, --image, --video, --camera")

    frame = first_good_frame(src, cfg)

    # ---- calibration: table boundary -> homography ----
    if args.corners and os.path.exists(args.corners):
        H = sm.compute_homography(np.load(args.corners), cfg)       # manual file wins
    elif args.no_window and not auto:
        raise SystemExit("--no-window needs --demo, --env/--auto-corners or --corners")
    else:
        H = calibrate(frame, cfg, args.out, auto)

    # ---- freeze the static map (obstacles + occupancy grid) ----
    live = sm.LiveMap(cfg, H)
    live.freeze(frame)
    if demo is not None:
        live.path_cm = demo_path(live.static)
        if live.path_cm:
            demo.set_path(live.path_cm)
        live.info_lines = [("DEMO - o: hide the camera", (200, 200, 200))]

    if args.no_window:
        live.update(frame)
        save_outputs(live, args.out)
        print_summary(live, args.out)
        src.release()
        return

    show_grid = show_markers = False
    fps, t_prev = 0.0, time.time()
    frame_now = frame
    while True:
        f = src.read_new()
        if f is False:                                           # end of video
            break
        if f is not None:
            frame_now = f
            live.update(f)
            if demo is not None:
                x, y, th = demo.pose
                live.filtered_pose = (x, y, th)                  # pretend Kalman output (not drawn)
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
            t_prev = now
            if demo is None:
                live.info_lines = [(f"{fps:.0f} fps", (200, 200, 200))]
            cv2.imshow("static map (top view)", live.render(show_grid, show_markers))
            cv2.imshow("occupancy grid (black = forbidden, blue = start, green = goal)",
                       sm.grid_preview(live.static))
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break
        elif key == ord("g"):
            show_grid = not show_grid
        elif key == ord("k"):
            show_markers = not show_markers
        elif key == ord("l"):
            live.show_legend = not live.show_legend
        elif key == ord("o") and demo is not None:
            demo.occluded = not demo.occluded
        elif key == ord("m"):
            try:
                live.freeze(frame_now)
                print("Static map rescanned from the current frame.")
            except ValueError as e:
                print(e)
        elif key == ord("r"):
            live.H = calibrate(frame_now, cfg, args.out, auto)
            live.freeze(frame_now)
        elif key == ord("s"):
            save_outputs(live, args.out)
            print_summary(live, args.out)

    save_outputs(live, args.out)
    print_summary(live, args.out)
    src.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
