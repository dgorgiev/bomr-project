"""A* planning, route following, and obstacle detection for the Thymio.

Vision supplies a nonempty rectangular grid: 0 is free, 1 is occupied.
The start and goal must be integer pixels inside that grid. A point (x, y)
is read as grid[y][x], with the origin at the top left of the image.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from heapq import heappop, heappush
from math import ceil, floor, hypot, inf, sqrt
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from .navigation_local import LocalNavConfig, LocalNavState

Cell = tuple[int, int]
Grid = Sequence[Sequence[int]]

DEFAULT_RESOLUTION_M = 0.002  # Metres per pixel in the rectified image.
DEFAULT_ROBOT_RADIUS_M = 0.05  # Inflation for fixed obstacles and the arena border.
LEG_TOLERANCE_M = 0.04  # Tracking tolerance around an approved route segment.
CENTER_PREF_M = 0.05  # A* penalizes cells closer than this to the blue zone.
CENTER_WEIGHT = 8.0  # Strength of the penalty near the blue zone.
SIMPLIFY_TOLERANCE_M = 0.01  # Maximum deviation when replacing A* steps with a straight leg.


def prepare_map(
    raw_grid: Grid, *,
    resolution_m: float = DEFAULT_RESOLUTION_M,
    robot_radius_m: float = DEFAULT_ROBOT_RADIUS_M,
) -> list[list[int]]:
    """Inflate obstacles and arena borders to build the blue collision grid."""
    height, width = len(raw_grid), len(raw_grid[0])

    # Convert the clearance from metres to pixels and round up.
    pad = ceil(robot_radius_m / resolution_m)

    # Only the interior is filled below, so the border keeps its clearance.
    grid = [[1] * width for _ in range(height)]
    if 2 * pad >= min(height, width):
        return grid  # The opposing borders leave no free interior.

    # sums[y][x] counts obstacles above row y and to the left of column x.
    # This lets us count obstacles in a square with four lookups.
    # The extra zero row and column represent empty prefixes at the edges.
    sums = [[0] * (width + 1) for _ in range(height + 1)]
    for y, row in enumerate(raw_grid):
        row_sum = 0
        for x, value in enumerate(row, start=1):
            row_sum += int(value)
            sums[y + 1][x] = sums[y][x] + row_sum

    for y in range(pad, height - pad):
        top, bottom = sums[y - pad], sums[y + pad + 1]
        for x in range(pad, width - pad):
            left, right = x - pad, x + pad + 1

            # Mark this cell as blocked if the robot's clearance square contains any obstacle.
            # Add back the top-left overlap because it was subtracted twice.
            count = bottom[right] - top[right] - bottom[left] + top[left]
            grid[y][x] = int(count > 0)

    return grid


def prepare_route(
    raw_grid: Grid, start_xy: Cell, goal_xy: Cell, *,
    resolution_m: float = DEFAULT_RESOLUTION_M,
    robot_radius_m: float = DEFAULT_ROBOT_RADIUS_M,
) -> tuple[list[list[int]], list[Cell] | None]:
    """Return the collision grid and the waypoints to follow, if a route exists."""
    collision_grid = prepare_map(raw_grid, resolution_m=resolution_m, robot_radius_m=robot_radius_m)

    # Recover a start or goal that falls just inside the collision buffer.
    free_start = _nearest_free(collision_grid, start_xy, ceil(0.08 / resolution_m))
    free_goal = _nearest_free(collision_grid, goal_xy, ceil(0.04 / resolution_m))
    if free_start is None or free_goal is None:
        return collision_grid, None

    # Measure each free cell's distance to the blocked area so A* can prefer wider passages.
    blocked = np.asarray(collision_grid, dtype=bool)
    clearance = cv2.distanceTransform((~blocked).astype(np.uint8), cv2.DIST_L2, 5)
    path = _center_astar(blocked, clearance, free_start, free_goal, CENTER_PREF_M / resolution_m)
    if path is None:
        return collision_grid, None

    # If the robot starts in the buffer, send it to the recovered start first.
    prefix = [free_start] if free_start != start_xy else []
    waypoints = _simplify_near_path(path, collision_grid, SIMPLIFY_TOLERANCE_M / resolution_m)
    return collision_grid, prefix + waypoints


def _nearest_free(grid: Grid, cell: Cell, max_px: int) -> Cell | None:
    # Search outward in square rings, then choose the nearest free cell in the first ring with one.
    x0, y0 = cell
    height, width = len(grid), len(grid[0])
    for r in range(max_px + 1):
        ring = [(x0 + dx, y0 + dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if max(abs(dx), abs(dy)) == r]
        free = [(x, y) for x, y in ring if 0 <= x < width and 0 <= y < height and not grid[y][x]]
        if free:
            return min(free, key=lambda c: hypot(c[0] - x0, c[1] - y0))
    return None


def _center_astar(
    blocked: np.ndarray, clearance: np.ndarray, start: Cell, goal: Cell, pref_px: float,
) -> list[Cell] | None:
    """Run eight-neighbour A* with a quadratic penalty near the blue zone."""
    height, width = blocked.shape
    # The penalty reaches zero at the preferred clearance.
    extra = (CENTER_WEIGHT * np.clip(1.0 - clearance / pref_px, 0.0, 1.0) ** 2).tolist()
    free = (~blocked).tolist()
    gx, gy = goal
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, sqrt(2)), (1, -1, sqrt(2)), (-1, 1, sqrt(2)), (-1, -1, sqrt(2))]
    best = {start: 0.0}
    parents: dict[Cell, Cell] = {}
    # A* checks cells in order of cost so far plus straight-line distance to the goal.
    frontier = [(hypot(gx - start[0], gy - start[1]), 0.0, start)]
    while frontier:
        _, cost, cell = heappop(frontier)
        if cost > best[cell]:
            continue
        if cell == goal:
            path = [cell]
            while cell in parents:
                cell = parents[cell]
                path.append(cell)
            return path[::-1]
        x, y = cell
        for dx, dy, step in moves:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height) or not free[ny][nx]:
                continue
            if dx and dy and not (free[y][nx] and free[ny][x]):
                continue  # A diagonal must also clear both adjacent cells.
            new_cost = cost + step * (1.0 + extra[ny][nx])
            if new_cost < best.get((nx, ny), inf):
                best[(nx, ny)] = new_cost
                parents[(nx, ny)] = cell
                heappush(frontier, (new_cost + hypot(gx - nx, gy - ny), new_cost, (nx, ny)))
    return None


def _simplify_near_path(path: list[Cell], grid: Grid, tolerance_px: float) -> list[Cell]:
    """Replace A* steps with clear straight legs close to the original path."""
    keep = {0, len(path) - 1}
    stack = [(0, len(path) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        far, far_d = i, -1.0
        for k in range(i + 1, j):
            d = _distance_to_segment(path[k], path[i], path[j])
            if d > far_d:
                far, far_d = k, d
        # If the shortcut strays too far or crosses a blocked cell, split at the farthest path point.
        if far_d > tolerance_px or not _segment_is_clear(path[i], path[j], grid):
            keep.add(far)
            stack += [(i, far), (far, j)]
    return [path[k] for k in sorted(keep) if k != 0]


class Mode(Enum):
    """Describe the current behavior for motion control and the demo display."""
    SUIVRE = "suivre"
    EVITER = "éviter"
    REJOINDRE = "rejoindre"
    ARRET = "arrêt"
    ARRIVE = "arrivé"

    @property
    def label(self) -> str:
        """Return the English mode text for logs and the demo display."""
        return {
            Mode.SUIVRE: "following route",
            Mode.EVITER: "avoiding obstacle",
            Mode.REJOINDRE: "rejoining route",
            Mode.ARRET: "stopped",
            Mode.ARRIVE: "arrived",
        }[self]


@dataclass(frozen=True)
class PosePixels:
    """Estimated position in pixels and heading in radians."""
    x: float
    y: float
    heading_rad: float  # Zero faces +x. A left turn from +x points toward -y.


@dataclass(frozen=True)
class Velocity:
    """Forward speed and turn rate for motion control to convert to wheel speeds."""
    forward_m_s: float
    turn_rad_s: float  # Positive means turn left.


@dataclass(frozen=True)
class MotionRequest:
    """Send motion control a waypoint, a velocity, or a stop mode.

    If velocity is present, apply it. ARRET and ARRIVE both stop the wheels.
    """
    mode: Mode
    waypoint_xy: Cell | None = None
    velocity: Velocity | None = None
    reason: str | None = None  # Explain the navigation decision.
    waypoint_index: int | None = None  # Index in the complete route.


@dataclass
class NavigationState:
    """Keep between sensor updates and create a fresh state for each route."""
    waypoint_index: int = 0  # Next point to follow on the global route.
    detour: LocalNavState | None = None  # Exists only while local avoidance is active.
    terminal_request: MotionRequest | None = None  # Saved arrival or stop request.


def _front_level(prox_horizontal: Sequence[int]) -> int:
    # The first five readings are the front horizontal proximity sensors.
    return max(prox_horizontal[:5])


def _waypoint_reached(pose: PosePixels, target: Cell, tolerance_px: float) -> bool:
    """Treat the waypoint as reached within the given distance in pixels."""
    # Compare straight-line distance so the tolerance works the same from any direction.
    return hypot(target[0] - pose.x, target[1] - pose.y) <= tolerance_px


def _segment_is_clear(
    start_xy: tuple[float, float], goal_xy: tuple[float, float], planning_grid: Grid
) -> bool:
    """Check whether a straight segment touches only free cells."""
    # Both occupied cells and positions outside the arena count as blockers.
    return _segment_blocker(start_xy, goal_xy, planning_grid) is None


def _segment_blocker(
    start_xy: tuple[float, float], goal_xy: tuple[float, float], planning_grid: Grid
) -> Cell | None:
    """Return a touched cell that is occupied or outside the planning grid."""
    x0, y0 = start_xy
    x1, y1 = goal_xy
    dx, dy = x1 - x0, y1 - y0

    # Pixel centers are integers. Half a pixel reaches the cell boundary.
    # The small margin also includes cells touched exactly at an edge or corner.
    edge = 0.5 + 1e-9
    rows = range(ceil(min(y0, y1) - edge), floor(max(y0, y1) + edge) + 1)
    for row in rows:
        xa, xb = x0, x1
        if dy:
            # Clip the line to this row before checking the columns it crosses.
            # t runs from 0 at the start to 1 at the end of the segment.
            ta, tb = sorted(((row - edge - y0) / dy, (row + edge - y0) / dy))
            xa, xb = x0 + max(0, ta) * dx, x0 + min(1, tb) * dx
        left = ceil(min(xa, xb) - edge)
        right = floor(max(xa, xb) + edge)
        if not 0 <= row < len(planning_grid) or left < 0:
            return left, row
        row_cells = planning_grid[row]
        if right >= len(row_cells):
            return max(left, len(row_cells)), row
        cells = row_cells[left:right + 1]
        if any(cells):
            return next(col for col, occupied in enumerate(cells, start=left) if occupied), row
    return None


def _distance_to_segment(point: tuple[float, float], a: Cell, b: Cell) -> float:
    # distance du point au segment [a, b], en px
    (px, py), (ax, ay), (bx, by) = point, a, b
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    # Use the nearest endpoint if the projection falls beyond the segment.
    t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length2))
    return hypot(px - (ax + t * dx), py - (ay + t * dy))


def route_blocker(
    position: tuple[float, float], leg_start: Cell | None, target: Cell, planning_grid: Grid, band_px: float,
) -> Cell | None:
    """Check a live leg against the collision grid, allowing small tracking deviations."""
    blocker = _segment_blocker(position, target, planning_grid)
    if blocker is None:
        return None
    height, width = len(planning_grid), len(planning_grid[0])

    def blocked(px: float, py: float) -> bool:
        # Round the estimated position to the grid cell it falls in.
        cx, cy = round(px), round(py)
        return not (0 <= cy < height and 0 <= cx < width) or bool(planning_grid[cy][cx])

    if blocked(*position):
        # Check whether a robot starting in the buffer can exit toward the waypoint.
        dx, dy = target[0] - position[0], target[1] - position[1]
        steps = max(1, ceil(2 * hypot(dx, dy)))  # Sample every half pixel.
        exit_point = next(
            ((position[0] + dx * k / steps, position[1] + dy * k / steps) for k in range(1, steps + 1)
             if not blocked(position[0] + dx * k / steps, position[1] + dy * k / steps)),
            None,
        )
        if exit_point is None:
            return round(position[0]), round(position[1])
        blocker = _segment_blocker(exit_point, target, planning_grid)
        if blocker is None:
            return None
    # Allow a small deviation from the planned leg when localisation or steering is imperfect.
    if leg_start is not None and _distance_to_segment(position, leg_start, target) <= band_px:
        return None
    return blocker


def _finish(state: NavigationState, request: MotionRequest) -> MotionRequest:
    # Keep returning the terminal request until the caller starts a new route.
    state.detour = None
    state.terminal_request = request
    return request


def _follow_route(
    state: NavigationState, pose: PosePixels, waypoints: Sequence[Cell],
    planning_grid: Grid, route_start: Cell | None, band_px: float,
) -> MotionRequest:
    """Check the active leg before handing its waypoint to motion control."""
    index = state.waypoint_index
    if index >= len(waypoints):
        return _finish(state, MotionRequest(Mode.ARRET, reason="No waypoint remains on the route."))

    target = waypoints[index]
    # The previous waypoint anchors the planned leg. For the first leg, use the route start.
    leg_start = waypoints[index - 1] if index > 0 else route_start
    blocker = route_blocker((pose.x, pose.y), leg_start, target, planning_grid, band_px)
    if blocker is None:
        return MotionRequest(Mode.SUIVRE, waypoint_xy=target, waypoint_index=index)
    return _finish(state, MotionRequest(
        Mode.ARRET, reason=f"The segment to current waypoint {target} hits blocked map cell {blocker}.",
    ))


def step_navigation(
    state: NavigationState, pose: PosePixels, prox_horizontal: Sequence[int] | None,
    waypoints: Sequence[Cell] | None, planning_grid: Grid, config: LocalNavConfig,
    *, advance_waypoints: bool = False, route_start: Cell | None = None,
) -> MotionRequest:
    """Follow the route or delegate a detour on each fresh sensor reading.

    Keep the same state, grid, and waypoints for the current route. Pass
    the latest pose and proximity readings on each call; None means the
    proximity readings are unavailable. Motion control advances waypoints
    during normal route following, so callers may only pass
    advance_waypoints=False.
    """
    if advance_waypoints:
        raise ValueError("Motion control advances waypoints along the route.")
    if state.terminal_request is not None:
        return state.terminal_request
    if not waypoints or prox_horizontal is None:
        return _finish(state, MotionRequest(Mode.ARRET, reason="Trajet ou mesures absents."))
    band_px = LEG_TOLERANCE_M / config.resolution_m

    # Check the mapped leg first, then use the proximity sensors to detect a new obstacle.
    if state.detour is None:
        request = _follow_route(
            state, pose, waypoints, planning_grid, route_start, band_px,
        )
        # A clear front lets the waypoint request go straight to motion control.
        if request.mode is not Mode.SUIVRE or _front_level(prox_horizontal) < config.enter_threshold:
            return request

    # Start local avoidance only after detection. Keep using it until the
    # robot has reached a waypoint on the global route again.
    from .navigation_local import start_local_avoidance, step_local_navigation

    if state.detour is None:
        state.detour = start_local_avoidance(
            pose, prox_horizontal, waypoints, state.waypoint_index, planning_grid, config
        )
        if state.detour is None:
            return _finish(state, MotionRequest(Mode.ARRET, reason="Aucun côté libre pour le détour."))

    result = step_local_navigation(state.detour, pose, prox_horizontal, waypoints, planning_grid, config)

    # A motion request means the local module still decides the next action.
    if isinstance(result, MotionRequest):
        return _finish(state, result) if result.mode is Mode.ARRET else result

    # Resume at the reached waypoint, which can be farther along than the interrupted one.
    state.waypoint_index = result  # Local avoidance returns the waypoint it reached.
    state.detour = None
    return _follow_route(
        state, pose, waypoints, planning_grid, route_start, band_px,
    )
