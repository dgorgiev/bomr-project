"""Avoid an obstacle and rejoin the global route."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from math import atan2, ceil, cos, floor, pi, sin

from .navigation import (
    Cell, Grid, Mode, MotionRequest, PosePixels, Velocity,
    _front_level, _row_is_clear, _segment_is_clear, _waypoint_reached,
)


class DetourSide(Enum):
    """Which side of the box the robot passes on."""

    GAUCHE = "gauche"
    DROITE = "droite"


@dataclass(frozen=True)
class LocalNavConfig:
    # Calibrate both thresholds with the demo box. Use a lower threshold
    # to confirm clearance so readings near one threshold do not cause switching.
    enter_threshold: int  # Start a detour at or above this reading.
    exit_threshold: int  # Count readings at or below this value as clear.
    clear_samples: int  # Consecutive readings needed to confirm clearance.
    waypoint_tolerance_px: float  # A waypoint counts as reached within this distance.
    resolution_m: float  # Metres per pixel, using the global map scale.
    avoid_speed_m_s: float
    avoid_turn_rad_s: float
    lookahead_s: float  # How far ahead to check the proposed motion.
    rejoin_clearance_m: float = 0.05  # Required progress after the last detection.
    rejoin_heading_tolerance_rad: float = pi / 18


@dataclass
class LocalNavState:
    """Keep track of one detour between sensor updates."""

    detour_side: DetourSide
    route_heading_rad: float  # Direction of the interrupted route.
    first_waypoint_index: int  # Start searching for a rejoin point here.
    last_obstacle_progress_px: float | None = None  # Along-route position at detection.
    clear_count: int = 0  # Number of clear readings in a row.
    rejoin_index: int | None = None  # Set once a rejoin point is selected.


def _heading_error(target: float, current: float) -> float:
    """Find the shortest signed turn from the current heading to the target."""
    return (target - current + pi) % (2 * pi) - pi


def _route_progress(x: float, y: float, heading: float) -> float:
    # Measure progress along the original heading. The image y axis points down.
    return x * cos(heading) - y * sin(heading)


def _detour_motion_is_clear(
    pose: PosePixels, velocity: Velocity, planning_grid: Grid, config: LocalNavConfig,
) -> bool:
    """Check the centre's motion on the grid that already includes clearance."""
    # Speed times seconds gives metres. Divide by metres per pixel for the grid.
    # Angular speed times seconds already gives the turn in radians.
    travel = velocity.forward_m_s * config.lookahead_s / config.resolution_m
    rotation = velocity.turn_rad_s * config.lookahead_s
    x, y, heading = pose.x, pose.y, pose.heading_rad
    if travel == 0 or abs(rotation) < 1e-9:
        # For an in-place turn the segment has zero length and checks the current cell.
        end = (x + travel * cos(heading), y - travel * sin(heading))
        return _segment_is_clear((x, y), end, planning_grid)

    # Cover each part of the lookahead arc with a square whose half-width
    # equals the distance travelled in that step. This also checks pixel corners.
    count = max(1, ceil(2 * abs(travel)), ceil(abs(rotation) / (pi / 12)))
    extent, step_angle = abs(travel / count), rotation / count
    half_angle = step_angle / 2
    # The chord joins the endpoints of an arc step and points along its middle heading.
    chord = (travel / count) * sin(half_angle) / half_angle
    for _ in range(count):
        left, right = ceil(x - extent - 0.5), floor(x + extent + 0.5)
        top, bottom = ceil(y - extent - 0.5), floor(y + extent + 0.5)
        if not all(
            _row_is_clear(planning_grid, row, left, right)
            for row in range(top, bottom + 1)
        ):
            return False
        x += chord * cos(heading + half_angle)
        y -= chord * sin(heading + half_angle)
        heading += step_angle
    return True


def start_local_avoidance(
    pose: PosePixels, prox_horizontal: Sequence[int], waypoints: Sequence[Cell],
    waypoint_index: int, planning_grid: Grid, config: LocalNavConfig,
) -> LocalNavState | None:
    """Choose a side when the global navigator detects an obstacle."""
    sides = [
        (prox_horizontal[0], DetourSide.GAUCHE, 1),
        (prox_horizontal[4], DetourSide.DROITE, -1),
    ]
    # Try the side with the weaker outer sensor reading first.
    # Check that a short move at 45 degrees fits in the cleared map.
    for _, side, sign in sorted(sides, key=lambda candidate: candidate[0]):
        probe = PosePixels(pose.x, pose.y, pose.heading_rad + sign * pi / 4)
        if _detour_motion_is_clear(probe, Velocity(config.avoid_speed_m_s, 0), planning_grid, config):
            target_x, target_y = waypoints[waypoint_index]
            heading = atan2(pose.y - target_y, target_x - pose.x)
            return LocalNavState(side, heading, waypoint_index)
    # Both test moves hit blocked cells. The global navigator requests a stop.
    return None


def _avoidance_velocity(
    front: int, flank: int, sign: int, course_error: float, config: LocalNavConfig,
) -> tuple[Velocity, str]:
    """Choose a motion and explain which sensor condition caused it.

    The sign selects the detour side. The course error is the turn needed
    to return to the original heading once the box is clear.
    """
    speed, turn = config.avoid_speed_m_s, config.avoid_turn_rad_s
    # Turn in place when the box is ahead. Follow its edge when it is beside us.
    if front >= config.enter_threshold:
        return Velocity(0, sign * turn), "Turning in place because the centre sensors see an obstacle ahead"
    if flank >= config.enter_threshold:
        # Slow down and turn away when the box is very close.
        return Velocity(speed / 2, sign * turn / 2), "Slowing and steering away from a close side obstacle"
    if flank > config.exit_threshold:
        # Above the midpoint, steer away from the box. Below it, steer
        # back toward the edge. Dividing by the span scales the correction.
        midpoint = (config.enter_threshold + config.exit_threshold) / 2
        span = config.enter_threshold - config.exit_threshold
        return Velocity(speed, sign * turn * (flank - midpoint) / span), "Following the edge of the obstacle"
    # When the box leaves the sensors' view, steer toward the original heading.
    return Velocity(speed, max(-turn / 2, min(turn / 2, course_error))), "Steering back toward the route heading"


def _aim_at_rejoin_point(
    pose: PosePixels, target: Cell, waypoint_index: int, config: LocalNavConfig,
) -> MotionRequest:
    # Face the rejoin point first so the sensors can check the way ahead.
    if not _waypoint_reached(pose, target, config.waypoint_tolerance_px):
        heading = atan2(pose.y - target[1], target[0] - pose.x)
        error = _heading_error(heading, pose.heading_rad)
        if abs(error) > config.rejoin_heading_tolerance_rad:
            limit = config.avoid_turn_rad_s
            turn = max(-limit, min(limit, 2 * error))
            return MotionRequest(
                Mode.REJOINDRE, velocity=Velocity(0, turn), reason=f"Aligning with rejoin waypoint {target}",
                waypoint_index=waypoint_index,
            )
    return MotionRequest(
        Mode.REJOINDRE, waypoint_xy=target, reason="Following a clear segment back to the route",
        waypoint_index=waypoint_index,
    )


def step_local_navigation(
    state: LocalNavState, pose: PosePixels, prox_horizontal: Sequence[int],
    waypoints: Sequence[Cell], planning_grid: Grid, config: LocalNavConfig,
) -> MotionRequest | int:
    """Process one sensor update during a detour.

    A motion request specifies a movement or a stop. A reached waypoint
    index hands control back to global navigation.
    """
    xy = (pose.x, pose.y)
    heading = state.route_heading_rad
    progress = _route_progress(pose.x, pose.y, heading)
    front_level = _front_level(prox_horizontal)

    if state.rejoin_index is not None:
        target = waypoints[state.rejoin_index]
        if front_level < config.enter_threshold:
            if not _segment_is_clear(xy, target, planning_grid):
                return MotionRequest(Mode.ARRET, reason="Le segment de reprise est bloqué sur la carte.")
            if _waypoint_reached(pose, target, config.waypoint_tolerance_px):
                return state.rejoin_index
            return _aim_at_rejoin_point(pose, target, state.rejoin_index, config)
        # Turning toward the rejoin point revealed the box again. Keep detouring.
        state.rejoin_index = None
        state.last_obstacle_progress_px = progress
        state.clear_count = 0

    # Positive rotation turns left. During the detour, the box is on the other side.
    sign = 1 if state.detour_side is DetourSide.GAUCHE else -1
    front = max(prox_horizontal[1:4])
    flank = prox_horizontal[4 if sign == 1 else 0]
    if front < config.enter_threshold and flank > config.exit_threshold:
        # Remember where the side sensor last saw the box during the detour.
        state.last_obstacle_progress_px = progress

    last_detection = state.last_obstacle_progress_px
    if last_detection is not None and front_level <= config.exit_threshold:
        state.clear_count += 1
        # Require clear readings and forward progress. A turn alone can
        # move the box out of the sensors' view before the robot has passed it.
        advance_m = (progress - last_detection) * config.resolution_m
        if state.clear_count >= config.clear_samples and advance_m >= config.rejoin_clearance_m:
            # Take the first waypoint ahead with a clear segment on the map.
            for i in range(state.first_waypoint_index, len(waypoints)):
                target = waypoints[i]
                target_progress = _route_progress(target[0], target[1], heading)
                if target_progress < progress - config.waypoint_tolerance_px:
                    continue
                if _segment_is_clear(xy, target, planning_grid):
                    state.rejoin_index = i
                    return _aim_at_rejoin_point(pose, target, i, config)
    else:
        # Any reading above the clearance threshold breaks the streak.
        state.clear_count = 0

    course_error = _heading_error(heading, pose.heading_rad)
    velocity, reason = _avoidance_velocity(front, flank, sign, course_error, config)
    if not _detour_motion_is_clear(pose, velocity, planning_grid, config):
        # The sensors guide the detour. The grid still limits where it can go.
        return MotionRequest(
            Mode.ARRET, reason=f"The inflated map blocks the requested detour. Detour decision was {reason.lower()}.",
        )
    return MotionRequest(Mode.EVITER, velocity=velocity, reason=reason)
