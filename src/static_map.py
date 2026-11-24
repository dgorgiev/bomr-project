"""
static_map.py - Vision module: static map + live overlay.

What it gives the rest of the team
----------------------------------
1. A visual representation (`LiveMap.render`): the LIVE camera image warped to a top view,
   with the obstacles, the (grey) safety zone, the goal, the start recorded in the plan and the
   planned path drawn on top of it. The video stays visible underneath. Drawing the tracking
   itself (robot box, heading arrow, filtered pose) is NOT done here: it belongs to the tracking
   module, which can draw on the returned image or register a function in `LiveMap.draw_hooks`.
2. A binary occupancy grid (`StaticMap.grid`, 1 = occupied) for the global navigation (A*),
   plus the start and goal cells (`StaticMap.navigation_inputs()`).

Two layers (important)
----------------------
* STATIC layer  (`StaticMap`): homography, obstacle mask, inflated mask, occupancy grid.
  Computed ONCE (`LiveMap.freeze`) and never overwritten by the live images, so it survives
  a hidden camera. Recomputed only on demand (`LiveMap.freeze` again = "rescan").
* LIVE layer    (`LiveMap.update`): the top view of the current frame, the ArUco markers
  (robot, goal), the camera-occlusion flag. The start/goal stored in the static plan are
  refreshed from it.

Conventions (agree on them with navigation / motion control / Kalman)
---------------------------------------------------------------------
* Top-view frame: origin = top-left corner of the table, x to the right, y DOWNWARDS.
  Pixels: 1 cm = `px_per_cm` pixels. Poses are given in cm.
* Heading theta (radians) = direction of the robot's front, measured with atan2(dy, dx) in
  that frame. Because y points down, theta increases CLOCKWISE on screen
  (theta = 0 -> pointing right, +90 deg -> pointing down). Use `-theta` for the usual
  counter-clockwise convention.
* Occupancy grid: `grid[row, col]`, row = y index, col = x index, 1 = occupied, cell size
  `grid_cell_cm`. `cell_to_cm((row, col))` gives the centre of a cell in cm.
* ArUco markers: the robot carries marker `robot_marker_id` with its "up" edge pointing to
  the FRONT of the robot; the goal is marked by `goal_marker_id` lying flat on the table.

Design choices (to justify in the report)
  * Black obstacles are found on the HSV "V" channel (brightness): less sensitive to colour
    casts than RGB thresholds.
  * Start/goal are ArUco fiducials: unique ID, orientation, robust to light, and they do not
    clash with the coloured LEDs of the Thymio. They are black, so they are MASKED before
    the obstacle detection (otherwise they would become obstacles).
  * The safety margin is a dilation by a disk (robot radius + margin) = Minkowski sum, which
    reduces the robot to a point for path planning.
  * The occupancy grid is a block-wise max of the inflated mask: a cell is occupied as soon
    as ANY pixel inside it is, so a path through free cells is always safe.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, fields

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class MapConfig:
    # Physical size of the area between the 4 calibration corners (width, height).
    map_size_cm: tuple = (100.0, 70.0)
    # Resolution of the top-down view. 10 px/cm keeps 1 mm precision.
    px_per_cm: float = 10.0

    # Thymio is ~11 cm wide -> radius ~5.5 cm. Margin absorbs control/pose errors.
    # (its half-diagonal is ~7.8 cm: increase the margin if it turns close to obstacles)
    robot_radius_cm: float = 5.5
    safety_margin_cm: float = 1.0

    # Size of one occupancy-grid cell. KEEP IT CONSISTENT with motion control.
    grid_cell_cm: float = 2.0

    # Keep the robot away from the table edge too (it would fall off / leave the map).
    table_edges_forbidden: bool = True

    # Obstacle detection: pixels darker than this (HSV value, 0-255) are obstacles.
    obstacle_v_max: int = 80
    min_obstacle_area_cm2: float = 4.0

    # ArUco fiducials (see make_markers.py). 4x4 dictionary, 50 ids.
    aruco_dict: str = "DICT_4X4_50"
    robot_marker_id: int = 0
    goal_marker_id: int = 1
    aruco_max_width: int = 1600          # detect on a downscaled copy if the frame is wider
    marker_mask_margin_cm: float = 1.5   # black markers are hidden from the obstacle mask
    robot_mask_radius_cm: float = 8.0    # ... and so is the robot body (wheels are black)

    # Corner markers of the printed environment (make_environment.py): ids in the order
    # top-left, top-right, bottom-right, bottom-left. They give the table boundary automatically.
    corner_marker_ids: tuple = (10, 11, 12, 13)
    corner_marker_size_cm: float = 6.0
    corner_marker_inset_cm: float = 6.0   # distance from a marker CENTRE to the two nearest paper edges
    calib_warn_cm: float = 1.0            # warn if the corner markers are this far from where they should be

    # Camera occlusion (an object in front of the lens): too dark or too uniform image.
    blind_brightness_max: float = 25.0   # mean grey level (0-255) below this -> blind
    blind_std_max: float = 12.0          # grey-level std below this -> blind
    blind_frames_on: int = 3             # consecutive bad frames before declaring "blind"
    blind_frames_off: int = 3            # consecutive good frames before "not blind"

    # ---- derived values ---------------------------------------------------- #
    @property
    def out_size_px(self) -> tuple:
        """(width, height) of the top-down image in pixels."""
        return (int(round(self.map_size_cm[0] * self.px_per_cm)),
                int(round(self.map_size_cm[1] * self.px_per_cm)))

    @property
    def inflation_px(self) -> int:
        return int(round((self.robot_radius_cm + self.safety_margin_cm) * self.px_per_cm))

    @property
    def grid_cell_px(self) -> int:
        return max(1, int(round(self.grid_cell_cm * self.px_per_cm)))

    @property
    def marker_margin_px(self) -> int:
        return int(round(self.marker_mask_margin_cm * self.px_per_cm))

    @property
    def robot_mask_radius_px(self) -> int:
        return int(round(self.robot_mask_radius_cm * self.px_per_cm))

    def px_to_cm(self, p):
        return (p[0] / self.px_per_cm, p[1] / self.px_per_cm)

    def cm_to_px(self, p):
        return (p[0] * self.px_per_cm, p[1] * self.px_per_cm)

    # ---- (de)serialisation, so the npz file carries the full configuration ---- #
    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> "MapConfig":
        d = json.loads(s)
        known = {f.name for f in fields(MapConfig)}
        d = {k: v for k, v in d.items() if k in known}
        for k in ("map_size_cm", "corner_marker_ids"):
            if k in d:
                d[k] = tuple(d[k])
        return MapConfig(**d)


# --------------------------------------------------------------------------- #
# 1. Geometry: camera frame <-> top-down view
# --------------------------------------------------------------------------- #
def order_corners(pts) -> np.ndarray:
    """Sort 4 points as top-left, top-right, bottom-right, bottom-left."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)               # x + y
    d = np.diff(pts, axis=1).ravel()  # y - x
    return np.array([pts[np.argmin(s)],   # top-left: smallest x+y
                     pts[np.argmin(d)],   # top-right: smallest y-x
                     pts[np.argmax(s)],   # bottom-right: largest x+y
                     pts[np.argmax(d)]],  # bottom-left: largest y-x
                    dtype=np.float32)


def compute_homography(corners_px, cfg: MapConfig) -> np.ndarray:
    """Homography mapping the 4 table corners (in the camera image) to the top view."""
    w, h = cfg.out_size_px
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    return cv2.getPerspectiveTransform(order_corners(corners_px), dst)


def corner_marker_layout(cfg: MapConfig) -> dict:
    """Where the corner markers are on the printed environment: {id: 4x2 corners in cm}, in the
    marker's own corner order (top-left, top-right, bottom-right, bottom-left), markers upright."""
    W, H = cfg.map_size_cm
    d, h = cfg.corner_marker_inset_cm, cfg.corner_marker_size_cm / 2
    centres = [(d, d), (W - d, d), (W - d, H - d), (d, H - d)]
    return {mid: np.array([[cx - h, cy - h], [cx + h, cy - h], [cx + h, cy + h], [cx - h, cy + h]], np.float32)
            for mid, (cx, cy) in zip(cfg.corner_marker_ids, centres)}


def homography_from_corner_markers(markers: dict, cfg: MapConfig, min_markers: int = 3):
    """Automatic calibration: homography camera -> top view from the ArUco markers printed at the
    corners of the environment (16 point pairs when the 4 are visible). None if too few markers."""
    src, dst = [], []
    for mid, cm in corner_marker_layout(cfg).items():
        if mid in markers:
            src.append(markers[mid])
            dst.append(cm * cfg.px_per_cm)
    if len(src) < min_markers:
        return None
    H, _ = cv2.findHomography(np.vstack(src).astype(np.float32), np.vstack(dst).astype(np.float32), 0)
    return H


def calibration_error_cm(markers: dict, H: np.ndarray, cfg: MapConfig):
    """Mean distance (cm) between the corner markers seen now and where the calibration says they
    should be. A large value means the camera (or the table) moved. None if none is visible."""
    errs = []
    for mid, cm in corner_marker_layout(cfg).items():
        if mid in markers:
            seen = camera_to_top(markers[mid], H) / cfg.px_per_cm
            errs.append(np.linalg.norm(seen - cm, axis=1).mean())
    return float(np.mean(errs)) if errs else None


def warp_to_top_view(frame: np.ndarray, H: np.ndarray, cfg: MapConfig) -> np.ndarray:
    return cv2.warpPerspective(frame, H, cfg.out_size_px, flags=cv2.INTER_LINEAR)


def camera_to_top(pts, H: np.ndarray) -> np.ndarray:
    """Camera-image pixels (N,2) -> top-view pixels (N,2). Use px_to_cm for centimetres."""
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def top_to_camera(pts, H: np.ndarray) -> np.ndarray:
    """Top-view pixels (N,2) -> camera-image pixels (N,2)."""
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, np.linalg.inv(H)).reshape(-1, 2)


# --------------------------------------------------------------------------- #
# 2. ArUco fiducials (robot, goal)
# --------------------------------------------------------------------------- #
_DETECTORS: dict = {}


def _aruco_dictionary(name: str):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def make_marker_image(dict_name: str, marker_id: int, side_px: int) -> np.ndarray:
    """Grey image (side_px x side_px) of an ArUco marker, black border included."""
    dic = _aruco_dictionary(dict_name)
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dic, marker_id, side_px)
    return cv2.aruco.drawMarker(dic, marker_id, side_px)          # OpenCV < 4.7


def _get_detector(name: str):
    """Returns f(gray) -> (corners, ids); works with the old and the new OpenCV API."""
    if name not in _DETECTORS:
        dic = _aruco_dictionary(name)
        if hasattr(cv2.aruco, "ArucoDetector"):
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            det = cv2.aruco.ArucoDetector(dic, params)
            _DETECTORS[name] = lambda g: det.detectMarkers(g)[:2]
        else:
            params = cv2.aruco.DetectorParameters_create()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            _DETECTORS[name] = lambda g: cv2.aruco.detectMarkers(g, dic, parameters=params)[:2]
    return _DETECTORS[name]


def detect_aruco(frame: np.ndarray, cfg: MapConfig) -> dict:
    """All ArUco markers of the camera frame: {id: 4x2 corners in camera pixels}.

    Corner order is the marker's own: top-left, top-right, bottom-right, bottom-left
    (as printed, so the 'up' edge is corners 0-1)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    scale = min(1.0, cfg.aruco_max_width / gray.shape[1])        # 1800p -> faster at 1600 px
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    corners, ids = _get_detector(cfg.aruco_dict)(gray)
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            out[int(i)] = (c.reshape(4, 2) / scale).astype(np.float32)
    return out


@dataclass
class MarkerPose:
    """A marker expressed in the top-view frame."""
    id: int
    center_px: tuple          # (x, y) top-view pixels
    theta: float              # heading of the marker's 'up' direction, radians (see header)
    quad: np.ndarray          # 4x2 corners in top-view pixels


def locate_markers(markers: dict, H: np.ndarray, cfg: MapConfig) -> dict:
    """Camera-pixel marker corners -> {id: MarkerPose} in the top view."""
    out = {}
    for mid, c in markers.items():
        q = camera_to_top(c, H)
        centre = q.mean(axis=0)
        up = (q[0] + q[1]) / 2 - (q[3] + q[2]) / 2               # bottom edge -> top edge
        out[mid] = MarkerPose(mid, (float(centre[0]), float(centre[1])),
                              float(np.arctan2(up[1], up[0])), q)
    return out


def build_ignore_mask(shape, poses: dict, cfg: MapConfig) -> np.ndarray:
    """Top-view mask (255) of what must NOT become an obstacle: every ArUco marker (they are
    black) with a small margin, and a disk around the robot (its wheels are black too)."""
    mask = np.zeros(shape, np.uint8)
    for p in poses.values():
        cv2.fillConvexPoly(mask, np.round(p.quad).astype(np.int32), 255)
    m = cfg.marker_margin_px
    if m > 0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1)))
    robot = poses.get(cfg.robot_marker_id)
    if robot is not None:
        c = (int(round(robot.center_px[0])), int(round(robot.center_px[1])))
        cv2.circle(mask, c, cfg.robot_mask_radius_px, 255, -1)
    return mask


# --------------------------------------------------------------------------- #
# 3. Obstacles, safety margin and occupancy grid
# --------------------------------------------------------------------------- #
def detect_obstacles(top_view: np.ndarray, cfg: MapConfig, ignore_mask: np.ndarray | None = None) -> np.ndarray:
    """Binary mask (255 = obstacle) of the dark shapes on the table.
    `ignore_mask` (255 = ignore) hides markers / robot."""
    hsv = cv2.cvtColor(top_view, cv2.COLOR_BGR2HSV)
    v = cv2.GaussianBlur(hsv[:, :, 2], (5, 5), 0)          # denoise before thresholding
    mask = np.where(v < cfg.obstacle_v_max, 255, 0).astype(np.uint8)
    if ignore_mask is not None:
        mask[ignore_mask > 0] = 0

    # Opening removes speckle, closing fills small holes inside the shapes.
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    # Drop blobs that are too small to be real obstacles (shadows, dust).
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = cfg.min_obstacle_area_cm2 * cfg.px_per_cm ** 2
    keep = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 255
    return keep


def inflate_obstacles(mask: np.ndarray, cfg: MapConfig) -> np.ndarray:
    """Dilate by (robot radius + margin) so the robot can be treated as a point."""
    r = cfg.inflation_px
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    inflated = cv2.dilate(mask, k)
    if cfg.table_edges_forbidden:
        # The robot centre must also stay (radius + margin) away from the table edge.
        inflated[:r, :] = 255
        inflated[-r:, :] = 255
        inflated[:, :r] = 255
        inflated[:, -r:] = 255
    return inflated


def make_occupancy_grid(inflated: np.ndarray, cfg: MapConfig) -> np.ndarray:
    """Binary grid, 1 = occupied. A cell is occupied if ANY of its pixels is."""
    c = cfg.grid_cell_px
    h, w = inflated.shape
    pad_h, pad_w = (-h) % c, (-w) % c
    padded = np.pad(inflated > 0, ((0, pad_h), (0, pad_w)), constant_values=False)
    blocks = padded.reshape(padded.shape[0] // c, c, padded.shape[1] // c, c)
    return blocks.max(axis=(1, 3)).astype(np.uint8)


def px_to_cell(p, cfg: MapConfig, grid_shape=None):
    """Top-view pixel (x, y) -> grid cell (row, col). Clamped to the grid if its shape is given."""
    c = cfg.grid_cell_px
    row, col = int(p[1] // c), int(p[0] // c)
    if grid_shape is not None:
        row = min(max(row, 0), grid_shape[0] - 1)
        col = min(max(col, 0), grid_shape[1] - 1)
    return (row, col)


def cell_to_px(cell, cfg: MapConfig):
    """Grid cell (row, col) -> top-view pixel (x, y) of its centre."""
    c = cfg.grid_cell_px
    return ((cell[1] + 0.5) * c, (cell[0] + 0.5) * c)


def cell_to_cm(cell, cfg: MapConfig):
    """Grid cell (row, col) -> (x, y) in cm of its centre."""
    return cfg.px_to_cm(cell_to_px(cell, cfg))


def nearest_free_cell(grid: np.ndarray, cell):
    """Closest free cell (Euclidean) to `cell`; `cell` itself if it is free; None if no free cell."""
    free = np.argwhere(grid == 0)
    if len(free) == 0:
        return None
    d = ((free - np.asarray(cell)) ** 2).sum(axis=1)
    r, c = free[int(np.argmin(d))]
    return (int(r), int(c))


# --------------------------------------------------------------------------- #
# 4. Static plan (what the navigation needs)
# --------------------------------------------------------------------------- #
@dataclass
class StaticMap:
    """The STATIC layer + the start/goal recorded in the plan.

    start = current robot position (the start of the path, refreshed while the robot moves),
    goal  = the goal marker. `*_source` says where the value comes from:
        'vision' (ArUco seen by the camera), 'tracker' (external tracking code),
        'filter' (Kalman / odometry while the camera does not see the robot),
        'last_known' (nothing new: last value kept), 'none'."""
    cfg: MapConfig
    top_view: np.ndarray
    obstacles: np.ndarray      # 255 = obstacle
    inflated: np.ndarray       # 255 = obstacle + safety zone
    grid: np.ndarray           # 1 = occupied cell
    H: np.ndarray | None = None
    start_px: tuple | None = None
    start_theta: float | None = None
    start_source: str = "none"
    goal_px: tuple | None = None
    goal_source: str = "none"

    # ---- recording start / goal in the plan ----
    def set_start(self, p, theta=None, source="vision"):
        self.start_px = (float(p[0]), float(p[1]))
        self.start_theta = None if theta is None else float(theta)
        self.start_source = source

    def set_goal(self, p, source="vision"):
        self.goal_px = (float(p[0]), float(p[1]))
        self.goal_source = source

    # ---- queries ----
    def _cell(self, p):
        return px_to_cell(p, self.cfg, self.grid.shape)

    def start_free(self) -> bool:
        return self.start_px is not None and self.grid[self._cell(self.start_px)] == 0

    def goal_free(self) -> bool:
        return self.goal_px is not None and self.grid[self._cell(self.goal_px)] == 0

    def start_cell(self, snap: bool = True):
        """(row, col) of the start. If it falls in the forbidden zone (robot close to an
        obstacle / the edge) and snap=True, the nearest free cell is returned instead."""
        if self.start_px is None:
            return None
        c = self._cell(self.start_px)
        return nearest_free_cell(self.grid, c) if snap and self.grid[c] else c

    def goal_cell(self, snap: bool = True):
        if self.goal_px is None:
            return None
        c = self._cell(self.goal_px)
        return nearest_free_cell(self.grid, c) if snap and self.grid[c] else c

    def start_cm(self):
        return None if self.start_px is None else self.cfg.px_to_cm(self.start_px)

    def goal_cm(self):
        return None if self.goal_px is None else self.cfg.px_to_cm(self.goal_px)

    def navigation_inputs(self) -> dict:
        """Everything the global navigation needs, in one dict."""
        return dict(grid=self.grid, cell_cm=self.cfg.grid_cell_cm,
                    start_cell=self.start_cell(), goal_cell=self.goal_cell(),
                    start_cm=self.start_cm(), goal_cm=self.goal_cm(),
                    start_theta=self.start_theta,
                    start_source=self.start_source, goal_source=self.goal_source)

    # ---- file ----
    def save(self, path: str):
        sc, gc = self.start_cell(), self.goal_cell()
        nan2 = np.array([np.nan, np.nan])
        np.savez_compressed(
            path, obstacles=self.obstacles, inflated=self.inflated, grid=self.grid,
            top_view=self.top_view,
            start_px=np.array(self.start_px) if self.start_px else nan2,
            goal_px=np.array(self.goal_px) if self.goal_px else nan2,
            start_theta=np.float64(np.nan if self.start_theta is None else self.start_theta),
            start_source=np.array(self.start_source), goal_source=np.array(self.goal_source),
            start_cell=np.array(sc if sc else (-1, -1)), goal_cell=np.array(gc if gc else (-1, -1)),
            H=self.H if self.H is not None else np.full((3, 3), np.nan),
            cell_cm=np.float64(self.cfg.grid_cell_cm), px_per_cm=np.float64(self.cfg.px_per_cm),
            map_size_cm=np.array(self.cfg.map_size_cm), cfg_json=np.array(self.cfg.to_json()))

    @staticmethod
    def load(path: str) -> "StaticMap":
        d = np.load(path, allow_pickle=False)
        cfg = MapConfig.from_json(str(d["cfg_json"]))
        pt = lambda a: None if np.isnan(a).any() else (float(a[0]), float(a[1]))
        th = float(d["start_theta"])
        H = d["H"]
        return StaticMap(cfg, d["top_view"], d["obstacles"], d["inflated"], d["grid"],
                         H=None if np.isnan(H).any() else H,
                         start_px=pt(d["start_px"]), start_theta=None if np.isnan(th) else th,
                         start_source=str(d["start_source"]),
                         goal_px=pt(d["goal_px"]), goal_source=str(d["goal_source"]))


def build_static_map(frame: np.ndarray, H: np.ndarray, cfg: MapConfig, markers: dict | None = None) -> StaticMap:
    """Run the whole static pipeline on one camera frame. Markers found in the frame are
    hidden from the obstacle detection and recorded as start (robot) / goal."""
    if markers is None:
        markers = detect_aruco(frame, cfg)
    poses = locate_markers(markers, H, cfg)
    top = warp_to_top_view(frame, H, cfg)
    ignore = build_ignore_mask(top.shape[:2], poses, cfg)
    obstacles = detect_obstacles(top, cfg, ignore)
    inflated = inflate_obstacles(obstacles, cfg)
    grid = make_occupancy_grid(inflated, cfg)
    sm = StaticMap(cfg, top, obstacles, inflated, grid, H=H)
    robot, goal = poses.get(cfg.robot_marker_id), poses.get(cfg.goal_marker_id)
    if robot is not None:
        sm.set_start(robot.center_px, robot.theta, "vision")
    if goal is not None:
        sm.set_goal(goal.center_px, "vision")
    return sm


def grid_to_image(grid: np.ndarray) -> np.ndarray:
    """Occupancy grid as an image (black = occupied) for display / saving."""
    return np.where(grid > 0, 0, 255).astype(np.uint8)


def grid_preview(sm: StaticMap, scale: int = 4) -> np.ndarray:
    """Occupancy grid in colour: black = occupied, white = free, blue = start, green = goal."""
    img = cv2.cvtColor(grid_to_image(sm.grid), cv2.COLOR_GRAY2BGR)
    for cell, col in ((sm.start_cell(), (255, 90, 0)), (sm.goal_cell(), (0, 180, 0))):
        if cell is not None:
            img[cell] = col
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


# --------------------------------------------------------------------------- #
# 5. Camera occlusion
# --------------------------------------------------------------------------- #
def frame_is_blind(frame: np.ndarray, cfg: MapConfig) -> bool:
    """True if the image looks like an object hides the lens (very dark or very uniform)."""
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    return bool(gray.mean() < cfg.blind_brightness_max or gray.std() < cfg.blind_std_max)


# --------------------------------------------------------------------------- #
# 6. Live layer + overlay rendering
# --------------------------------------------------------------------------- #
# Colours (BGR)
C_ZONE = (120, 120, 120)      # safety zone: grey
C_OBST = (0, 0, 0)            # obstacle contour: black (with a white halo)
C_PATH = (230, 110, 0)        # planned path: blue
C_GOAL = (0, 0, 230)          # goal: red
C_START = (255, 140, 0)       # start recorded in the plan: light blue
C_INFO = (60, 190, 60)        # start line of the HUD
C_WARN = (0, 0, 255)


def _i(p):
    return (int(round(p[0])), int(round(p[1])))


def _put_text(img, text, org, color=(255, 255, 255), scale=0.55, thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def _panel(img, lines, x0, y0, scale=0.55, lh=20):
    """Translucent dark panel with coloured text lines [(text, colour), ...]."""
    pad = 7
    w = max(cv2.getTextSize(t, FONT, scale, 1)[0][0] for t, _ in lines) + 2 * pad
    h = lh * len(lines) + 2 * pad - 6
    h_img, w_img = img.shape[:2]
    x1, y1 = min(x0 + w, w_img), min(y0 + h, h_img)
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = cv2.addWeighted(roi, 0.35, np.full_like(roi, 20), 0.65, 0)
    for k, (t, col) in enumerate(lines):
        cv2.putText(img, t, (x0 + pad, y0 + pad + 12 + k * lh), FONT, scale, col, 1, cv2.LINE_AA)


def _rot_square(center, theta, half):
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    local = np.array([[-half, -half], [half, -half], [half, half], [-half, half]], float)
    return local @ R.T + np.asarray(center)


@dataclass
class LiveState:
    """What the live layer knows after the last `update`."""
    blind: bool = False
    robot_visible: bool = False
    goal_visible: bool = False
    markers: dict = None            # {id: MarkerPose} seen in the last good frame
    calib_error_cm: float = None    # corner markers vs calibration (None if none visible)

    def __post_init__(self):
        if self.markers is None:
            self.markers = {}


class LiveMap:
    """Static layer (frozen) + live layer (updated every frame) + overlay renderer.

    Typical use:
        live = LiveMap(cfg, H)
        live.freeze(first_frame)                # once; call again to rescan the static map
        while True:
            live.update(frame)                  # markers, occlusion, start/goal in the plan
            live.path_cm = [(x, y), ...]        # set by navigation
            live.filtered_pose = (x_cm, y_cm, theta)   # set by the Kalman filter (only used as the
                                                       # start while the camera does not see the robot)
            live.nav_state = "global" / "local"
            cv2.imshow("map", live.render())
            inputs = live.static.navigation_inputs()   # grid + start/goal cells for A*
    """

    def __init__(self, cfg: MapConfig, H: np.ndarray):
        self.cfg, self.H = cfg, H
        self.static: StaticMap | None = None
        self.state = LiveState()
        # Shared with the other modules (all optional; only used for display / start update)
        self.path_cm = None             # list of (x_cm, y_cm) waypoints
        self.filtered_pose = None       # (x_cm, y_cm, theta_rad) from the Kalman filter (NOT drawn here)
        self.draw_hooks = []            # functions f(img, live) called at the end of render()
        self.nav_state = ""             # e.g. "global" / "local"
        self.info_lines = []            # extra HUD lines [(text, (b, g, r)), ...]
        self.show_legend = False       # toggled with 'l' in run_static_map.py
        self._bad, self._good = 0, 0
        self._base = None               # last good top view (live background)

    # ---- static layer ----
    def freeze(self, frame: np.ndarray):
        """(Re)compute the STATIC layer from this frame. Raises if the camera looks hidden."""
        if frame_is_blind(frame, self.cfg):
            raise ValueError("The camera looks hidden (dark / uniform image): cannot build the map.")
        self.attach(build_static_map(frame, self.H, self.cfg))
        raw = detect_aruco(frame, self.cfg)
        self.state = LiveState(markers=locate_markers(raw, self.H, self.cfg),
                               calib_error_cm=calibration_error_cm(raw, self.H, self.cfg))
        self.state.robot_visible = self.cfg.robot_marker_id in self.state.markers
        self.state.goal_visible = self.cfg.goal_marker_id in self.state.markers
        self._bad = self._good = 0

    def attach(self, static: StaticMap):
        """Use an existing StaticMap (e.g. loaded from a file) and prepare the drawing layers."""
        self.static = static
        self._base = static.top_view
        cfg = self.cfg
        zone = ((static.inflated > 0) & (static.obstacles == 0)).astype(np.uint8) * 255
        self._zone = zone
        self._cnt_zone = cv2.findContours(static.inflated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        self._cnt_obst = cv2.findContours(static.obstacles, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        grid_lines = np.zeros_like(zone)
        c = cfg.grid_cell_px
        grid_lines[:, ::c] = 255
        grid_lines[::c, :] = 255
        self._grid_lines = grid_lines

    # ---- live layer ----
    def _update_blind(self, frame) -> bool:
        if frame_is_blind(frame, self.cfg):
            self._bad, self._good = self._bad + 1, 0
        else:
            self._good, self._bad = self._good + 1, 0
        if not self.state.blind and self._bad >= self.cfg.blind_frames_on:
            self.state.blind = True
        elif self.state.blind and self._good >= self.cfg.blind_frames_off:
            self.state.blind = False
        return self.state.blind

    def update(self, frame: np.ndarray, external_robot_pose_cm=None) -> LiveState:
        """Process one camera frame.

        external_robot_pose_cm: optional (x_cm, y_cm, theta) from the tracking code of a
        teammate; if given it replaces the internal ArUco robot detection."""
        if self.static is None:
            raise RuntimeError("Call freeze() first.")
        cfg, st, sm = self.cfg, self.state, self.static
        frame_bad = frame_is_blind(frame, cfg)
        st.blind = self._update_blind(frame)
        seen = False
        if not st.blind and not frame_bad:             # a dark frame never replaces the live view
            self._base = warp_to_top_view(frame, self.H, cfg)
            raw = detect_aruco(frame, cfg)
            st.markers = locate_markers(raw, self.H, cfg)
            st.calib_error_cm = calibration_error_cm(raw, self.H, cfg)
            goal = st.markers.get(cfg.goal_marker_id)
            st.goal_visible = goal is not None
            if goal is not None:
                sm.set_goal(goal.center_px, "vision")
            if external_robot_pose_cm is not None:
                x, y, th = external_robot_pose_cm
                sm.set_start(cfg.cm_to_px((x, y)), th, "tracker")
                seen = True
            else:
                robot = st.markers.get(cfg.robot_marker_id)
                if robot is not None:
                    sm.set_start(robot.center_px, robot.theta, "vision")
                    seen = True
        else:
            st.markers, st.goal_visible = {}, False
        st.robot_visible = seen

        if not seen:
            if self.filtered_pose is not None:          # odometry + Kalman keep the start up to date
                x, y, th = self.filtered_pose
                sm.set_start(cfg.cm_to_px((x, y)), th, "filter")
            elif sm.start_px is not None:
                sm.start_source = "last_known"
        if sm.goal_px is not None and not st.goal_visible:
            sm.goal_source = "last_known"
        return st

    # ---- drawing ----
    def render(self, show_grid: bool = False, show_markers: bool = False) -> np.ndarray:
        """Live top view (or the last good one when the camera is hidden) with the overlay."""
        if self.static is None:
            raise RuntimeError("Call freeze() first.")
        cfg, st, sm = self.cfg, self.state, self.static
        img = self._base.copy()
        if st.blind:                                    # stale picture: grey and dimmed
            g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = (cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) * 0.6).astype(np.uint8)

        # Safety zone (translucent), optional grid, obstacle contours (black with white halo)
        tinted = cv2.addWeighted(img, 0.55, np.full_like(img, C_ZONE), 0.45, 0)
        cv2.copyTo(tinted, self._zone, img)
        if show_grid:
            lines = cv2.addWeighted(img, 0.7, np.full_like(img, 200), 0.3, 0)
            cv2.copyTo(lines, self._grid_lines, img)
        cv2.drawContours(img, self._cnt_zone, -1, (90, 90, 90), 2, cv2.LINE_AA)
        cv2.drawContours(img, self._cnt_obst, -1, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.drawContours(img, self._cnt_obst, -1, C_OBST, 2, cv2.LINE_AA)

        # Planned path
        if self.path_cm is not None and len(self.path_cm) > 1:
            pts = np.array([cfg.cm_to_px(p) for p in self.path_cm], np.float32)
            cv2.polylines(img, [np.round(pts).astype(np.int32)], False, (255, 255, 255), 5, cv2.LINE_AA)
            cv2.polylines(img, [np.round(pts).astype(np.int32)], False, C_PATH, 3, cv2.LINE_AA)
            for p in pts:
                cv2.circle(img, _i(p), 5, C_PATH, -1, cv2.LINE_AA)

        # Detected markers (debug)
        if show_markers:
            for mid, mp in st.markers.items():
                cv2.polylines(img, [np.round(mp.quad).astype(np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA)
                _put_text(img, f"id {mid}", _i(mp.quad[0] + (4, -6)), (255, 255, 0), 0.45)

        # Goal
        if sm.goal_px is not None:
            self._draw_goal(img, sm.goal_px, sm.goal_source)

        # Start recorded in the plan (small ring under the robot)
        if sm.start_px is not None:
            cv2.circle(img, _i(sm.start_px), int(cfg.px_per_cm * 1.3), C_START, 2, cv2.LINE_AA)

        for hook in self.draw_hooks:                    # e.g. the tracking module draws its own overlay
            hook(img, self)

        self._draw_hud(img)
        return img

    def _draw_goal(self, img, px, source):
        r = int(self.cfg.px_per_cm * 2)
        c = _i(px)
        hollow = source == "last_known"
        cv2.circle(img, c, r, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.circle(img, c, r, C_GOAL, 2 if hollow else 3, cv2.LINE_AA)
        cv2.drawMarker(img, c, C_GOAL, cv2.MARKER_CROSS, r, 2, cv2.LINE_AA)
        x, y = self.cfg.px_to_cm(px)
        text = f"goal ({x:.1f}, {y:.1f}) cm" + (" - last known" if hollow else "")
        (tw, th), _b = cv2.getTextSize(text, FONT, 0.55, 1)
        tx = c[0] + r + 8 if c[0] + r + 8 + tw + 10 < img.shape[1] else c[0] - r - 8 - tw - 10
        ty = int(min(max(c[1] - th // 2 - 6, 4), img.shape[0] - th - 14))
        roi = img[ty:ty + th + 10, tx:tx + tw + 10]
        img[ty:ty + th + 10, tx:tx + tw + 10] = cv2.addWeighted(roi, 0.3, np.full_like(roi, 20), 0.7, 0)
        cv2.putText(img, text, (tx + 5, ty + th + 4), FONT, 0.55, (140, 140, 255), 1, cv2.LINE_AA)

    def _draw_hud(self, img):
        cfg, st, sm = self.cfg, self.state, self.static
        y0 = 10
        if st.blind:                                    # red banner across the top
            band = img[0:34]
            img[0:34] = cv2.addWeighted(band, 0.3, np.full_like(band, (0, 0, 200)), 0.7, 0)
            _put_text(img, "CAMERA OCCLUDED - map frozen, odometry only", (12, 23), (255, 255, 255), 0.7, 2)
            y0 = 44
        lines = []
        if sm.start_px is not None:
            x, y = cfg.px_to_cm(sm.start_px)
            th = "" if sm.start_theta is None else f"  th={int(round(np.degrees(sm.start_theta)))} deg"
            lines.append((f"start  ({x:.1f}, {y:.1f}) cm{th}  [{sm.start_source}]", C_INFO))
        else:
            lines.append(("start  not detected", C_WARN))
        if sm.goal_px is not None:
            x, y = cfg.px_to_cm(sm.goal_px)
            lines.append((f"goal   ({x:.1f}, {y:.1f}) cm  [{sm.goal_source}]", (120, 120, 255)))
        else:
            lines.append(("goal   not detected", C_WARN))
        if sm.start_px is not None and not sm.start_free():
            lines.append((f"start in safety zone -> snapped to cell {sm.start_cell()}", C_WARN))
        if sm.goal_px is not None and not sm.goal_free():
            lines.append((f"goal in safety zone -> snapped to cell {sm.goal_cell()}", C_WARN))
        if st.calib_error_cm is not None and not st.blind:
            if st.calib_error_cm > cfg.calib_warn_cm:
                lines.append((f"calibration error {st.calib_error_cm:.1f} cm: camera or table moved? press r", C_WARN))
            else:
                lines.append((f"calibration error {st.calib_error_cm:.1f} cm", (200, 200, 200)))
        if self.nav_state:
            lines.append((f"navigation: {self.nav_state}", (255, 255, 255)))
        lines += list(self.info_lines)
        _panel(img, lines, 10, y0)

        if self.show_legend:
            items = [("safety zone", C_ZONE), ("obstacle", (0, 0, 0)), ("path", C_PATH),
                     ("start (plan)", C_START), ("goal", C_GOAL)]
            lh, scale, pad = 18, 0.45, 7
            h_img, w_img = img.shape[:2]
            tw = max(cv2.getTextSize(t, FONT, scale, 1)[0][0] for t, _ in items)
            x0 = w_img - (tw + 2 * pad + 20) - 10
            y0 = h_img - (lh * len(items) + 2 * pad - 6) - 10
            _panel(img, [("      " + t, (235, 235, 235)) for t, _ in items], x0, y0, scale, lh)
            for k, (_, col) in enumerate(items):
                cy = y0 + pad + 12 + k * lh - 4
                cv2.rectangle(img, (x0 + pad, cy - 5), (x0 + pad + 10, cy + 5), col, -1)
                cv2.rectangle(img, (x0 + pad, cy - 5), (x0 + pad + 10, cy + 5), (255, 255, 255), 1)


def draw_overlay(sm: StaticMap, show_grid: bool = False) -> np.ndarray:
    """Backward-compatible helper: overlay of a StaticMap on its own top view."""
    live = LiveMap(sm.cfg, sm.H)
    live.attach(sm)
    return live.render(show_grid=show_grid)

