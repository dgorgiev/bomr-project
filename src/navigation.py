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

# Initial estimates. Measure these on the physical setup.
DEFAULT_RESOLUTION_M = 0.002  # Metres per pixel in the rectified image.
DEFAULT_ROBOT_RADIUS_M = 0.05   # demi-largeur mesurée depuis le centre du marqueur (5 cm de chaque côté), avant 6 cm
DEFAULT_SAFETY_MARGIN_M = 0.02  # marge en + pr placer le chemin, avant 4 cm -> passages min 15 cm au lieu de 20
# écart max toléré au segment prévu avant d'arrêter (bruit cam, courbe au démarrage). La sécurité vient
# de la zone bleue (le centre n'y entre jamais), pas de cette tolérance -> pas liée à la marge ci-dessus
LEG_TOLERANCE_M = 0.04
WAYPOINT_MARGIN_STEP_PENALTY = 8
# chemin au milieu de l'espace libre : une case à moins de CENTER_PREF_M de la zone bleue coûte + cher
# (jusqu'à x(1+CENTER_WEIGHT) collé au bleu) -> l'A* préfère le centre des couloirs (idée du voronoï)
CENTER_PREF_M = 0.05
CENTER_WEIGHT = 8.0
SIMPLIFY_TOLERANCE_M = 0.01   # les lignes droites restent à moins de 1 cm du chemin centré


def prepare_map(
    raw_grid: Grid, *,
    resolution_m: float = DEFAULT_RESOLUTION_M,
    robot_radius_m: float = DEFAULT_ROBOT_RADIUS_M,
    safety_margin_m: float = 0.0,
) -> list[list[int]]:
    """Build a new map where 1 means the robot's centre cannot go there.

    The input map marks the obstacles themselves. This map also blocks
    nearby pixels to account for the robot's footprint. Pass a positive
    safety margin to ask for a stricter grid for waypoint placement.
    """
    height, width = len(raw_grid), len(raw_grid[0])

    # Convert the clearance from metres to pixels and round up.
    pad = ceil((robot_radius_m + safety_margin_m) / resolution_m)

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

            # Add back the top-left overlap because it was subtracted twice.
            count = bottom[right] - top[right] - bottom[left] + top[left]
            grid[y][x] = int(count > 0)

    return grid


def astar(
    planning_grid: Grid, start_cell: Cell, goal_cell: Cell, *, buffered_grid: Grid | None = None,
) -> list[Cell] | None:
    """Return the lowest-cost four-neighbor path, including the start and goal.

    Cells blocked only in the buffered grid cost more to enter. Return None
    if either endpoint is blocked in the planning grid or no route exists.
    """
    sx, sy = start_cell
    gx, gy = goal_cell

    # A free pixel in the raw map can be blocked after adding clearance.
    if planning_grid[sy][sx] or planning_grid[gy][gx]:
        return None

    height, width = len(planning_grid), len(planning_grid[0])
    start_h = abs(gx - sx) + abs(gy - sy)

    # Heap entries are (f, h, g, cell). g is the route cost so far and
    # h is the Manhattan distance to the goal, ignoring obstacles.
    frontier = [(start_h, start_h, 0, start_cell)]
    best_cost = {start_cell: 0}
    parents: dict[Cell, Cell] = {}  # Previous cell on the best known route.

    while frontier:
        _, _, cost, cell = heappop(frontier)
        if cost != best_cost[cell]:
            continue  # A cheaper route to this cell superseded this entry.

        # Finish when the goal is popped as the best candidate.
        if cell == goal_cell:
            # Follow the parents back to the start, then reverse the path.
            path = [cell]
            while cell in parents:
                cell = parents[cell]
                path.append(cell)
            return path[::-1]

        # Charge extra for steps close to the collision boundary.
        x, y = cell
        for nx, ny in ((x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)):
            # Check the bounds before using the cells as Python indices.
            if not (0 <= nx < width and 0 <= ny < height) or planning_grid[ny][nx]:
                continue

            neighbor = (nx, ny)
            new_cost = cost + 1
            if buffered_grid is not None and buffered_grid[ny][nx]:
                new_cost += WAYPOINT_MARGIN_STEP_PENALTY
            if new_cost < best_cost.get(neighbor, inf):
                best_cost[neighbor] = new_cost
                parents[neighbor] = cell
                h = abs(gx - nx) + abs(gy - ny)

                # f = g + h. On ties, prefer the smaller remaining estimate.
                heappush(frontier, (new_cost + h, h, new_cost, neighbor))

    return None


def _path_to_waypoints(
    path: list[Cell], collision_grid: Grid, waypoint_grid: Grid, *, allow_margin_crossings: bool = False,
) -> list[Cell] | None:
    """Connect candidate points while preferring clearance along each leg.

    Intermediate waypoints must clear the waypoint margin. A leg may use
    the detected-obstacle grid if an endpoint lies in the margin or the preferred
    route could not be followed through a narrow passage.
    """
    candidates = [path[0]]
    candidates.extend((x, y) for x, y in path[1:-1] if not waypoint_grid[y][x])
    candidates.append(path[-1])

    # Try the farthest visible candidate first. Backtrack if it leads to a dead end.
    goal_index = len(candidates) - 1
    route = [0]
    dead_ends = set()
    next_index = goal_index
    while route:
        anchor = route[-1]
        if anchor == goal_index:
            return [candidates[i] for i in route[1:]]
        ax, ay = candidates[anchor]
        while next_index > anchor:
            tx, ty = candidates[next_index]
            grid = (
                collision_grid if allow_margin_crossings or waypoint_grid[ay][ax] or waypoint_grid[ty][tx]
                else waypoint_grid
            )
            if next_index not in dead_ends and _segment_is_clear(
                candidates[anchor], candidates[next_index], grid,
            ):
                route.append(next_index)
                next_index = goal_index
                break
            next_index -= 1
        else:
            dead_ends.add(route.pop())
            next_index = anchor - 1
    return None


def prepare_route(
    raw_grid: Grid, start_xy: Cell, goal_xy: Cell, *,
    resolution_m: float = DEFAULT_RESOLUTION_M,
    robot_radius_m: float = DEFAULT_ROBOT_RADIUS_M,
    safety_margin_m: float = DEFAULT_SAFETY_MARGIN_M,
) -> tuple[list[list[int]], list[Cell] | None]:
    """Plan with clearance and return the collision grid used for live checks."""
    # zone bleue = obstacles gonflés du rayon du thymio (+ bords de la piste) : le CENTRE du robot
    # n'y entre jamais -> son corps ne roule jamais sur un obstacle noir (robot réduit à un point)
    collision_grid = prepare_map(raw_grid, resolution_m=resolution_m, robot_radius_m=robot_radius_m)
    # robot posé juste au bord de la zone (bruit cam, départ près d'un bord) : on part de la case
    # libre la + proche, ajoutée en 1er waypoint -> le robot sort d'abord de la zone puis suit le chemin
    # départ : jusqu'à 8 cm dans le bleu (robot reposé près d'un bord après un kidnapping), il s'en dégage
    # vers la case libre la + proche = en s'éloignant du bord/obstacle. but : 4 cm max
    free_start = _nearest_free(collision_grid, start_xy, ceil(0.08 / resolution_m))
    free_goal = _nearest_free(collision_grid, goal_xy, ceil(0.04 / resolution_m))
    if free_start is None or free_goal is None:
        return collision_grid, None   # robot ou but vraiment dans un obstacle
    prefix = [free_start] if free_start != start_xy else []
    collision_grid, waypoints = _plan_free(
        raw_grid, collision_grid, free_start, free_goal, resolution_m, robot_radius_m, safety_margin_m,
    )
    return collision_grid, None if waypoints is None else prefix + waypoints


def _nearest_free(grid: Grid, cell: Cell, max_px: int) -> Cell | None:
    # case libre la + proche (anneaux carrés croissants), None si rien à moins de max_px
    x0, y0 = cell
    height, width = len(grid), len(grid[0])
    for r in range(max_px + 1):
        ring = [(x0 + dx, y0 + dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1) if max(abs(dx), abs(dy)) == r]
        free = [(x, y) for x, y in ring if 0 <= x < width and 0 <= y < height and not grid[y][x]]
        if free:
            return min(free, key=lambda c: hypot(c[0] - x0, c[1] - y0))
    return None


def _plan_free(
    raw_grid: Grid, collision_grid: list[list[int]], start_xy: Cell, goal_xy: Cell,
    resolution_m: float, robot_radius_m: float, safety_margin_m: float,
) -> tuple[list[list[int]], list[Cell] | None]:
    """Planning once start and goal are free: path through the middle of the free space."""
    blocked = np.asarray(collision_grid, dtype=bool)
    # dégagement = distance (px) de chaque case libre à la zone bleue la + proche
    clearance = cv2.distanceTransform((~blocked).astype(np.uint8), cv2.DIST_L2, 5)
    path = _center_astar(blocked, clearance, start_xy, goal_xy, CENTER_PREF_M / resolution_m)
    if path is None:
        return collision_grid, None
    return collision_grid, _simplify_near_path(path, blocked, SIMPLIFY_TOLERANCE_M / resolution_m)


def _center_astar(
    blocked: np.ndarray, clearance: np.ndarray, start: Cell, goal: Cell, pref_px: float,
) -> list[Cell] | None:
    """A* 8 voisins, coût d'un pas x (1 + poids * proximité du bleu)^2 -> passe au centre des couloirs."""
    height, width = blocked.shape
    # surcoût par case : 0 si dégagement >= pref_px, CENTER_WEIGHT collé au bleu
    extra = (CENTER_WEIGHT * np.clip(1.0 - clearance / pref_px, 0.0, 1.0) ** 2).tolist()
    free = (~blocked).tolist()
    gx, gy = goal
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, sqrt(2)), (1, -1, sqrt(2)), (-1, 1, sqrt(2)), (-1, -1, sqrt(2))]
    best = {start: 0.0}
    parents: dict[Cell, Cell] = {}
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
                continue                                   # pas de coupe de coin en diagonale
            new_cost = cost + step * (1.0 + extra[ny][nx])
            if new_cost < best.get((nx, ny), inf):
                best[(nx, ny)] = new_cost
                parents[(nx, ny)] = cell
                heappush(frontier, (new_cost + hypot(gx - nx, gy - ny), new_cost, (nx, ny)))
    return None


def _simplify_near_path(path: list[Cell], blocked: np.ndarray, tolerance_px: float) -> list[Cell]:
    """Douglas-Peucker : on remplace un bout du chemin centré par une ligne droite seulement si
    aucun point du bout n'en est à + de tolerance_px (et que la ligne ne touche pas le bleu).
    -> peu de waypoints, mais le chemin reste au milieu des couloirs."""
    grid = blocked.astype(np.uint8).tolist()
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
        if far_d > tolerance_px or not _segment_is_clear(path[i], path[j], grid):
            keep.add(far)
            stack += [(i, far), (far, j)]
    return [path[k] for k in sorted(keep) if k != 0]


def _simplify_keep_clearance(path: list[Cell], blocked: np.ndarray, clearance: np.ndarray) -> list[Cell]:
    """Lignes droites les + longues possible, mais qui gardent le dégagement du chemin A*.

    Avant : la ligne la + longue rasait les coins de la zone bleue. Ici un raccourci i -> j n'est gardé
    que si chaque point du segment est au moins aussi loin du bleu que le chemin A* entre i et j.
    """
    def segment_ok(i: int, j: int, need: float) -> bool:
        (x0, y0), (x1, y1) = path[i], path[j]
        n = max(1, ceil(hypot(x1 - x0, y1 - y0)))
        for k in range(n + 1):
            x, y = round(x0 + (x1 - x0) * k / n), round(y0 + (y1 - y0) * k / n)
            if blocked[y, x] or clearance[y, x] < need:
                return False
        return True

    waypoints, i = [], 0
    while i < len(path) - 1:
        j, need = i + 1, float(clearance[path[i + 1][1], path[i + 1][0]])
        while j + 1 < len(path):
            cand_need = min(need, float(clearance[path[j + 1][1], path[j + 1][0]]))
            # 1 px de tolérance : la ligne droite peut passer 2 mm + près que le chemin en escalier
            if not segment_ok(i, j + 1, cand_need - 1.0):
                break
            j, need = j + 1, cand_need
        waypoints.append(path[j])
        i = j
    return waypoints


def _old_plan_free(
    raw_grid: Grid, collision_grid: list[list[int]], start_xy: Cell, goal_xy: Cell,
    resolution_m: float, robot_radius_m: float, safety_margin_m: float,
) -> tuple[list[list[int]], list[Cell] | None]:
    """Ancienne planification (chemin le + court, collé aux zones bleues), gardée pr comparer."""
    waypoint_grid = prepare_map(
        raw_grid, resolution_m=resolution_m,
        robot_radius_m=robot_radius_m, safety_margin_m=safety_margin_m,
    )
    if _segment_is_clear(start_xy, goal_xy, waypoint_grid):
        return collision_grid, [goal_xy]

    # Preserve the clearance found by A* when simplifying the planned path.
    path = astar(waypoint_grid, start_xy, goal_xy)
    if path is not None:
        return collision_grid, _path_to_waypoints(path, collision_grid, waypoint_grid)
    if _segment_is_clear(start_xy, goal_xy, collision_grid):
        return collision_grid, [goal_xy]

    path = astar(collision_grid, start_xy, goal_xy, buffered_grid=waypoint_grid)
    if path is None:
        return collision_grid, None
    waypoints = _path_to_waypoints(path, collision_grid, waypoint_grid)
    if waypoints is None:
        waypoints = _path_to_waypoints(path, collision_grid, waypoint_grid, allow_margin_crossings=True)
    return collision_grid, waypoints


def plan_global_path(
    raw_grid: Grid, start_xy: Cell, goal_xy: Cell, *,
    resolution_m: float = DEFAULT_RESOLUTION_M,
    robot_radius_m: float = DEFAULT_ROBOT_RADIUS_M,
    safety_margin_m: float = DEFAULT_SAFETY_MARGIN_M,
) -> list[Cell] | None:
    """Return just the waypoints when the caller needs no prepared grid."""
    return prepare_route(
        raw_grid, start_xy, goal_xy, resolution_m=resolution_m,
        robot_radius_m=robot_radius_m, safety_margin_m=safety_margin_m,
    )[1]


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
    return hypot(target[0] - pose.x, target[1] - pose.y) <= tolerance_px


def _row_is_clear(grid: Grid, row: int, first_col: int, last_col: int) -> bool:
    """Check an inclusive row slice and reject cells outside the arena."""
    return (
        0 <= row < len(grid)
        and 0 <= first_col <= last_col < len(grid[row])
        and not any(grid[row][first_col:last_col + 1])
    )


def _segment_is_clear(
    start_xy: tuple[float, float], goal_xy: tuple[float, float], planning_grid: Grid
) -> bool:
    """Check whether a straight segment touches only free cells."""
    return _segment_blocker(start_xy, goal_xy, planning_grid) is None


def _segment_blocker(
    start_xy: tuple[float, float], goal_xy: tuple[float, float], planning_grid: Grid
) -> Cell | None:
    """Return a touched cell that is occupied or outside the planning grid."""
    x0, y0 = start_xy
    x1, y1 = goal_xy
    dx, dy = x1 - x0, y1 - y0

    # Pixel centers are integers. Half a pixel reaches the cell boundary.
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
    t = 0.0 if length2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length2))
    return hypot(px - (ax + t * dx), py - (ay + t * dy))


def route_blocker(
    position: tuple[float, float], leg_start: Cell | None, target: Cell, planning_grid: Grid, band_px: float,
) -> Cell | None:
    """Case qui bloque vraiment le robot, ou None s'il peut continuer vers target.

    Avant : stop définitif dès que la ligne position -> waypoint touchait la zone bleue, même pour
    1 cm d'écart dû au bruit cam. Maintenant on ne s'arrête que si le centre est DANS la zone bleue
    (le corps touche un obstacle) ou si le robot s'est écarté de + de band_px du segment prévu
    (segment vérifié avec la marge de sécurité en + au moment de planifier).
    """
    blocker = _segment_blocker(position, target, planning_grid)
    if blocker is None:
        return None
    height, width = len(planning_grid), len(planning_grid[0])

    def blocked(px: float, py: float) -> bool:
        cx, cy = round(px), round(py)
        return not (0 <= cy < height and 0 <= cx < width) or bool(planning_grid[cy][cx])

    if blocked(*position):
        # centre un peu DANS la zone (départ près d'un bord, bruit cam) : ok seulement si on en sort
        # en allant vers target et que la suite est libre -> on s'éloigne, on ne s'enfonce jamais
        dx, dy = target[0] - position[0], target[1] - position[1]
        steps = max(1, ceil(2 * hypot(dx, dy)))          # 1 test tous les 0.5 px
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
    # léger écart au segment prévu (bruit cam, virage) : ok, il a été vérifié avec la marge en +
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
    planning_grid: Grid, tolerance_px: float, *, advance_waypoints: bool = True,
    route_start: Cell | None = None, band_px: float = 0.0,
) -> MotionRequest:
    """Advance past reached waypoints and stop at the last one."""
    position = (pose.x, pose.y)
    while state.waypoint_index < len(waypoints):
        i = state.waypoint_index
        target = waypoints[i]
        hold_reason = None
        if advance_waypoints and _waypoint_reached(pose, target, tolerance_px):
            if i + 1 == len(waypoints):
                return _finish(state, MotionRequest(Mode.ARRIVE, waypoint_index=i))
            next_target = waypoints[i + 1]
            blocker = _segment_blocker(position, next_target, planning_grid)
            if blocker is None:
                state.waypoint_index += 1
                continue
            hold_reason = f"The segment to next waypoint {next_target} hits blocked map cell {blocker}."

        # Keep the current waypoint if switching early would cut a corner.
        leg_start = waypoints[i - 1] if i > 0 else route_start
        blocker = route_blocker(position, leg_start, target, planning_grid, band_px)
        if blocker is None:
            return MotionRequest(Mode.SUIVRE, waypoint_xy=target, reason=hold_reason, waypoint_index=i)
        return _finish(state, MotionRequest(
            Mode.ARRET, reason=f"The segment to current waypoint {target} hits blocked map cell {blocker}.",
        ))
    return _finish(state, MotionRequest(Mode.ARRET, reason="No waypoint remains on the route."))


def step_navigation(
    state: NavigationState, pose: PosePixels, prox_horizontal: Sequence[int] | None,
    waypoints: Sequence[Cell] | None, planning_grid: Grid, config: LocalNavConfig,
    *, advance_waypoints: bool = True, route_start: Cell | None = None,
) -> MotionRequest:
    """Follow the route or delegate a detour on each fresh sensor reading.

    Keep the same state, grid, and waypoints for the current route. Pass
    the latest pose and proximity readings on each call; None means the
    proximity readings are unavailable. Set advance_waypoints=False when
    the motion controller owns progress along the route.
    """
    if state.terminal_request is not None:
        return state.terminal_request
    if not waypoints or prox_horizontal is None:
        return _finish(state, MotionRequest(Mode.ARRET, reason="Route or proximity readings are missing."))
    # écart toléré au segment prévu
    band_px = LEG_TOLERANCE_M / config.resolution_m

    if state.detour is None:
        request = _follow_route(
            state, pose, waypoints, planning_grid, config.waypoint_tolerance_px,
            advance_waypoints=advance_waypoints, route_start=route_start, band_px=band_px,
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
            return _finish(state, MotionRequest(Mode.ARRET, reason="Neither side is clear for a detour."))

    result = step_local_navigation(state.detour, pose, prox_horizontal, waypoints, planning_grid, config)

    # A motion request means the local module still decides the next action.
    if isinstance(result, MotionRequest):
        return _finish(state, result) if result.mode is Mode.ARRET else result

    state.waypoint_index = result  # Local avoidance returns the waypoint it reached.
    state.detour = None
    return _follow_route(
        state, pose, waypoints, planning_grid, config.waypoint_tolerance_px,
        advance_waypoints=advance_waypoints, route_start=route_start, band_px=band_px,
    )
