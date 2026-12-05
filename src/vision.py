"""Rectify the arena, track ArUco markers, and build the static obstacle grid."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, isfinite
from typing import TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

Image: TypeAlias = NDArray[np.uint8]
MarkerCorners: TypeAlias = dict[int, NDArray[np.float32]]
Homography: TypeAlias = NDArray[np.float64]
Cell: TypeAlias = tuple[int, int]


@dataclass(frozen=True, slots=True)
class VisionConfig:
    """Physical arena dimensions and the marker and obstacle detection settings."""

    map_size_cm: tuple[float, float] = (60.0, 60.0)
    px_per_cm: float = 5.0
    aruco_dict: str = "DICT_4X4_50"
    robot_marker_id: int = 0
    goal_marker_id: int = 1
    corner_marker_ids: tuple[int, int, int, int] = (10, 11, 12, 13)
    corner_marker_size_cm: float = 6.0
    corner_marker_inset_cm: float = 6.0
    calib_warn_cm: float = 1.0
    aruco_max_width: int = 1600
    marker_mask_margin_cm: float = 1.5
    robot_mask_radius_cm: float = 11.0     # plus utilisé (remplacé par la forme du robot ci-dessous)
    # forme du thymio mesurée depuis le centre du marqueur : on l'ignore pr la carte (+ son ombre)
    robot_front_cm: float = 7.5
    robot_back_cm: float = 3.5
    robot_half_width_cm: float = 5.0
    robot_shadow_cm: float = 5.0           # marge autour du robot, l'ombre était vue comme un obstacle
    # obstacle = pixel + sombre que ratio * luminosité de la feuille autour (pas de seuil fixe)
    # mesuré sur la piste : obstacles 0.08-0.32 x la feuille, ombre du robot 0.5-0.6, feuille à l'ombre 0.93
    # -> 0.45 garde les obstacles et ignore l'ombre (0.6 transformait l'ombre du robot en obstacle)
    obstacle_ratio_max: float = 0.45
    background_kernel_cm: float = 25.0     # zone pr estimer la feuille, + grand que le + petit côté d'un obstacle (10 cm)
    min_obstacle_area_cm2: float = 4.0
    blind_brightness_max: float = 25.0
    blind_std_max: float = 12.0

    @property
    def size_px(self) -> tuple[int, int]:
        width_cm, height_cm = self.map_size_cm
        return round(width_cm * self.px_per_cm), round(height_cm * self.px_per_cm)


@dataclass(frozen=True, slots=True)
class RobotPose:
    """Rectified pixels with y down. Heading is zero to the right and positive left."""

    x: float
    y: float
    heading_rad: float


@dataclass(frozen=True, slots=True)
class VisionResult:
    """Fresh observations and the frozen grid, when available.

    The goal and robot observations are absent when their marker is missing.
    The grid uses the same coordinates as the top view and stores 0 for free
    and 1 for occupied at grid[y, x].
    """

    top_view: Image | None = None
    robot_pose: RobotPose | None = None
    goal_xy: Cell | None = None
    raw_grid: Image | None = None
    calibrated: bool = False
    blind: bool = False
    calibration_error_cm: float | None = None
    corner_ids: tuple[int, ...] = ()


class Vision:
    """Process overhead camera frames while keeping the static map fixed."""

    def __init__(self, config: VisionConfig | None = None) -> None:
        self.config = config if config is not None else VisionConfig()
        cfg = self.config
        if not all(isfinite(value) and value > 0 for value in (*cfg.map_size_cm, cfg.px_per_cm)):
            raise ValueError("Arena dimensions and pixels per centimetre must be positive and finite.")
        if min(cfg.size_px) < 2:
            raise ValueError("The rectified arena must be at least two pixels wide and high.")
        if not 0 < cfg.corner_marker_size_cm / 2 <= cfg.corner_marker_inset_cm < min(cfg.map_size_cm) / 2:
            raise ValueError("Corner marker size and inset must fit inside the arena.")
        if len(cfg.corner_marker_ids) != 4:
            raise ValueError("Supply four corner marker IDs in top-left, top-right, bottom-right, bottom-left order.")

        dictionary_id = getattr(cv2.aruco, cfg.aruco_dict, None)
        if not isinstance(dictionary_id, int) or not cfg.aruco_dict.startswith("DICT_"):
            raise ValueError(f"Unknown ArUco dictionary: {cfg.aruco_dict!r}.")
        dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        marker_ids = (*cfg.corner_marker_ids, cfg.robot_marker_id, cfg.goal_marker_id)
        if len(set(marker_ids)) != len(marker_ids) or any(
            not 0 <= marker_id < dictionary.bytesList.shape[0] for marker_id in marker_ids
        ):
            raise ValueError("Use distinct corner, robot, and goal IDs in the selected ArUco dictionary.")

        parameters = cv2.aruco.DetectorParameters()
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(dictionary, parameters)
        self._corner_layout = _corner_layout(cfg)
        self._homography: Homography | None = None
        self._raw_grid: Image | None = None

    @property
    def resolution_m(self) -> float:
        """Number of metres per rectified pixel."""
        return 0.01 / self.config.px_per_cm

    def reset(self) -> None:
        """Discard the calibration and grid so the next clear frames can rebuild them."""
        self._homography = None
        self._raw_grid = None

    def process(self, frame: Image) -> VisionResult:
        """Analyze one BGR frame and freeze the map once the required markers are visible."""
        cfg = self.config
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if _is_blind(gray, cfg):
            return VisionResult(
                raw_grid=self._raw_grid, calibrated=self._homography is not None, blind=True,
            )

        markers = self._detect_markers(gray)
        corner_ids = tuple(marker_id for marker_id in self._corner_layout if marker_id in markers)
        if self._raw_grid is None and len(corner_ids) >= 3:
            self._calibrate(markers, corner_ids)
        if self._homography is None:
            return VisionResult(corner_ids=corner_ids)

        top_view = cv2.warpPerspective(frame, self._homography, cfg.size_px)
        projected = _project_markers(markers, self._homography)
        error_cm = self._calibration_error_cm(projected, corner_ids)
        robot_pose = None
        goal_xy = None
        if error_cm is None or error_cm <= cfg.calib_warn_cm:
            robot = projected.get(cfg.robot_marker_id)
            robot_pose = _robot_pose(robot, cfg.size_px) if robot is not None else None
            goal = projected.get(cfg.goal_marker_id)
            goal_xy = _cell_at(goal.mean(axis=0), cfg.size_px) if goal is not None else None
            if self._raw_grid is None and robot_pose is not None and goal_xy is not None:
                ignore = _ignore_mask(projected, robot_pose, cfg)
                self._raw_grid = _obstacle_grid(top_view, ignore, cfg)
                self._raw_grid.setflags(write=False)
        return VisionResult(
            top_view=top_view,
            robot_pose=robot_pose,
            goal_xy=goal_xy,
            raw_grid=self._raw_grid,
            calibrated=True,
            calibration_error_cm=error_cm,
            corner_ids=corner_ids,
        )

    def _detect_markers(self, gray: Image) -> MarkerCorners:
        width = gray.shape[1]
        height = gray.shape[0]
        scale = min(1.0, self.config.aruco_max_width / width)
        if scale < 1.0:
            gray = cv2.resize(
                gray, (round(width * scale), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        scale_xy = np.array((width / gray.shape[1], height / gray.shape[0]), dtype=np.float32)
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None:
            return {}
        return {
            int(marker_id): quad.reshape(4, 2) * scale_xy
            for marker_id, quad in zip(ids.ravel(), corners, strict=True)
        }

    def _calibrate(self, markers: MarkerCorners, corner_ids: tuple[int, ...]) -> None:
        camera_points = np.vstack([markers[marker_id] for marker_id in corner_ids])
        arena_points = np.vstack([self._corner_layout[marker_id] for marker_id in corner_ids])
        homography, _ = cv2.findHomography(camera_points, arena_points)
        if homography is None or not np.isfinite(homography).all() or np.linalg.matrix_rank(homography) < 3:
            return
        projected = _project_markers(markers, homography)
        error_cm = self._calibration_error_cm(projected, corner_ids)
        if error_cm is not None and error_cm <= self.config.calib_warn_cm:
            self._homography = homography

    def _calibration_error_cm(
        self, projected: MarkerCorners, corner_ids: tuple[int, ...],
    ) -> float | None:
        if not corner_ids:
            return None
        residuals = [
            projected[marker_id] - self._corner_layout[marker_id] for marker_id in corner_ids
        ]
        distances_px = np.linalg.norm(np.vstack(residuals), axis=1)
        return float(distances_px.mean() / self.config.px_per_cm)


def _corner_layout(config: VisionConfig) -> MarkerCorners:
    """Return the expected rectified pixel corners of the upright arena markers."""
    width, height = config.map_size_cm
    inset = config.corner_marker_inset_cm
    right, bottom = width - inset, height - inset
    centers = ((inset, inset), (right, inset), (right, bottom), (inset, bottom))
    offsets = np.array(((-1, -1), (1, -1), (1, 1), (-1, 1)), dtype=np.float32)
    offsets *= config.corner_marker_size_cm / 2
    return {
        marker_id: (offsets + np.asarray(center_cm, dtype=np.float32)) * config.px_per_cm
        for marker_id, center_cm in zip(config.corner_marker_ids, centers, strict=True)
    }


def _is_blind(gray: Image, config: VisionConfig) -> bool:
    small = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
    return bool(small.mean() < config.blind_brightness_max or small.std() < config.blind_std_max)


def _project_markers(markers: MarkerCorners, homography: Homography) -> MarkerCorners:
    return {
        marker_id: cv2.perspectiveTransform(corners.reshape(4, 1, 2), homography).reshape(4, 2)
        for marker_id, corners in markers.items()
    }


def _cell_at(point: NDArray[np.float32], size_px: tuple[int, int]) -> Cell | None:
    width, height = size_px
    x, y = map(float, point)
    if not (0 <= x < width and 0 <= y < height):
        return None
    return min(round(x), width - 1), min(round(y), height - 1)


def _robot_pose(corners: NDArray[np.float32], size_px: tuple[int, int]) -> RobotPose | None:
    center = corners.mean(axis=0)
    if _cell_at(center, size_px) is None:
        return None
    # The printed top edge points toward the Thymio's nose.
    dx, dy = corners[:2].mean(axis=0) - corners[2:].mean(axis=0)
    return RobotPose(float(center[0]), float(center[1]), atan2(-dy, dx))


def _ignore_mask(markers: MarkerCorners, robot: RobotPose, config: VisionConfig) -> Image:
    width, height = config.size_px
    mask = np.zeros((height, width), dtype=np.uint8)
    for corners in markers.values():
        cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 255)
    margin = round(config.marker_mask_margin_cm * config.px_per_cm)
    if margin > 0:
        diameter = 2 * margin + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        mask = cv2.dilate(mask, kernel)
    # rectangle du robot orienté selon son cap, agrandi de robot_shadow_cm (y image vers le bas)
    s = config.px_per_cm
    m = config.robot_shadow_cm
    front, back = (config.robot_front_cm + m) * s, (config.robot_back_cm + m) * s
    side = (config.robot_half_width_cm + m) * s
    fx, fy = np.cos(robot.heading_rad), -np.sin(robot.heading_rad)   # vers l'avant
    lx, ly = -fy, fx                                                 # vers le côté
    corners = [
        (robot.x + a * fx + b * lx, robot.y + a * fy + b * ly)
        for a, b in ((front, side), (front, -side), (-back, -side), (-back, side))
    ]
    cv2.fillConvexPoly(mask, np.rint(corners).astype(np.int32), 255)
    return mask


def _obstacle_grid(top_view: Image, ignore: Image, config: VisionConfig) -> Image:
    """Keep dark obstacle footprints. Navigation adds robot clearance."""
    brightness = cv2.cvtColor(top_view, cv2.COLOR_BGR2HSV)[:, :, 2]
    blurred = cv2.GaussianBlur(brightness, (5, 5), 0)
    # luminosité de la feuille autour de chaque pixel : max local (efface les obstacles) puis lissage
    k = round(config.background_kernel_cm * config.px_per_cm) | 1
    background = cv2.dilate(blurred, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    background = cv2.GaussianBlur(background, (0, 0), k / 4)
    # relatif à la feuille -> marche aussi à l'ombre ou si la lumière change
    dark = blurred.astype(np.float32) < config.obstacle_ratio_max * background.astype(np.float32)
    mask = dark.astype(np.uint8) * 255
    mask[ignore != 0] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask[ignore != 0] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area_px = config.min_obstacle_area_cm2 * config.px_per_cm ** 2
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area_px
    keep[0] = False
    return keep[labels].astype(np.uint8)
