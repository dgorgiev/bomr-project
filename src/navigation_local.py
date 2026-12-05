"""Avoid an obstacle and rejoin the global route."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import logging
from math import atan2, cos, dist, hypot, pi, radians, sin

from .navigation import (
    Cell, Grid, Mode, MotionRequest, PosePixels, Velocity,
    _front_level, _segment_is_clear, _waypoint_reached,
)

LOG = logging.getLogger(__name__)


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
    rejoin_clearance_m: float = 0.04  # Required progress after the last detection.
    rejoin_heading_tolerance_rad: float = pi / 18
    straight_step_m: float = 0.06  # Distance between heading corrections.
    front_only_rejoin_m: float = 0.15  # Longer progress before inspecting a return without a flank reading.
    detour_side_probe_m: float = 0.15  # Preferred diagonal room when choosing a side.
    close_side_turn_threshold: int = 2500  # Side reading for a larger correction.
    close_side_turn_deg: float = 25.0  # Turn away by this angle when the side sensor reads high.


@dataclass
class LocalNavState:
    """Keep track of one detour between sensor updates."""

    detour_side: DetourSide
    route_heading_rad: float  # Direction of the interrupted route.
    first_waypoint_index: int  # Start searching for a rejoin point here.
    last_obstacle_progress_px: float | None = None  # Along-route position at detection.
    clear_count: int = 0  # Number of clear readings in a row.
    rejoin_index: int | None = None  # Set once a rejoin point is selected.
    front_pivoting: bool = False
    pivot_heading_rad: float | None = None
    pivot_direction: int = 0
    straight_start_xy: tuple[float, float] | None = None
    straight_flank_close: bool = False
    last_front_progress_px: float | None = None
    rejoin_sensor_checks: int = 0
    rejoin_retry_origin_xy: tuple[float, float] | None = None


def _heading_error(target: float, current: float) -> float:
    """Find the shortest signed turn from the current heading to the target."""
    # Wrap the difference so crossing the angle boundary only requires a short turn.
    return (target - current + pi) % (2 * pi) - pi


def _route_progress(x: float, y: float, heading: float) -> float:
    # Measure progress along the original heading. The image y axis points down.
    return x * cos(heading) - y * sin(heading)


def _straight_motion_is_clear(
    pose: PosePixels, distance_m: float, planning_grid: Grid, resolution_m: float,
) -> bool:
    # Convert the travel distance to pixels and project it along the robot's heading.
    travel = distance_m / resolution_m
    x, y, heading = pose.x, pose.y, pose.heading_rad
    end = (x + travel * cos(heading), y - travel * sin(heading))
    return _segment_is_clear((x, y), end, planning_grid)


def _detour_motion_is_clear(
    pose: PosePixels, velocity: Velocity, planning_grid: Grid, config: LocalNavConfig,
) -> bool:
    """Check straight travel or a stationary centre on the inflated map."""
    if velocity.forward_m_s != 0.0 and velocity.turn_rad_s != 0.0:
        return False  # The straight-line check cannot validate a curved command.

    # An in-place turn has zero travel, so this checks the current cell.
    distance_m = velocity.forward_m_s * config.lookahead_s
    return _straight_motion_is_clear(pose, distance_m, planning_grid, config.resolution_m)


def start_local_avoidance(
    pose: PosePixels, prox_horizontal: Sequence[int], waypoints: Sequence[Cell],
    waypoint_index: int, planning_grid: Grid, config: LocalNavConfig,
) -> LocalNavState | None:
    """Choose a side when the global navigator detects an obstacle."""
    left_level = max(prox_horizontal[0:2])
    right_level = max(prox_horizontal[3:5])
    sides = [
        (left_level, DetourSide.GAUCHE, 1),
        (right_level, DetourSide.DROITE, -1),
    ]
    # Prefer the side that clears a longer diagonal. When both pass the same
    # distance check, prefer the side with the weaker maximum sensor reading.
    sides.sort(key=lambda candidate: candidate[0])
    minimum_m = config.avoid_speed_m_s * config.lookahead_s
    preferred_m = config.detour_side_probe_m
    distances_m = sorted({
        minimum_m, max(minimum_m, preferred_m / 3),
        max(minimum_m, 2 * preferred_m / 3), max(minimum_m, preferred_m),
    }, reverse=True)
    # Check a line at 45 degrees on each side of the current heading.
    for distance_m in distances_m:
        for _, side, sign in sides:
            probe = PosePixels(pose.x, pose.y, pose.heading_rad + sign * pi / 4)
            if _straight_motion_is_clear(probe, distance_m, planning_grid, config.resolution_m):
                # Use the direction to the interrupted waypoint to measure progress past the box.
                target_x, target_y = waypoints[waypoint_index]
                heading = atan2(pose.y - target_y, target_x - pose.x)
                LOG.debug(
                    "Detour side %s: clear diagonal probe for %.0f mm (left IR %d, right IR %d).",
                    side.value, distance_m * 1000, left_level, right_level,
                )
                return LocalNavState(
                    side, heading, waypoint_index,
                    last_front_progress_px=_route_progress(pose.x, pose.y, heading),
                )
    # Both test moves hit blocked cells. The global navigator requests a stop.
    return None


def _avoidance_velocity(
    flank: int, sign: int, course_error: float, config: LocalNavConfig,
) -> tuple[Velocity, str]:
    """Choose a motion and explain which sensor condition caused it.

    The sign selects the detour side. The course error is the turn needed
    to return to the original heading once the box is clear.
    """
    # The caller uses this steering choice to set the heading of the next straight leg.
    speed, turn = config.avoid_speed_m_s, config.avoid_turn_rad_s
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


def _checked_rejoin_request(
    state: LocalNavState, pose: PosePixels, target: Cell, index: int,
    front_level: int, config: LocalNavConfig,
) -> MotionRequest | None:
    """Face the waypoint and confirm clear readings before driving back."""
    # Count these readings separately because the robot is now checking the return direction.
    request = _aim_at_rejoin_point(pose, target, index, config)
    if request.velocity is not None:
        # Start counting clear readings once the robot has finished turning toward the waypoint.
        state.rejoin_sensor_checks = 0
        return request
    if state.rejoin_sensor_checks >= config.clear_samples:
        return request
    if front_level > config.exit_threshold:
        return None  # The proposed return revealed the obstacle again.

    state.rejoin_sensor_checks += 1
    if state.rejoin_sensor_checks >= config.clear_samples:
        return request
    return MotionRequest(
        Mode.REJOINDRE, velocity=Velocity(0, 0), waypoint_index=index,
        reason="Holding still to check the return direction",
    )


def _step_detour_motion(
    state: LocalNavState, pose: PosePixels, front: int, flank: int, sign: int,
    course_error: float, config: LocalNavConfig,
) -> tuple[Velocity, str]:
    """Use the sensor-based steering decision as a pivot followed by a straight leg."""
    xy = (pose.x, pose.y)
    flank_close = flank >= config.enter_threshold
    tolerance = pi / 90  # Treat a heading error under two degrees as aligned.

    if front >= config.enter_threshold or (state.front_pivoting and front > config.exit_threshold):
        # Keep turning through small sensor changes. Once the front clears,
        # commit to a straight leg before correcting back toward the box.
        state.front_pivoting = True
        state.pivot_heading_rad = None
        state.straight_start_xy = xy
        state.straight_flank_close = flank_close
        return Velocity(0, sign * config.avoid_turn_rad_s), "Turning in place until the centre sensors clear"

    state.front_pivoting = False
    velocity, reason = _avoidance_velocity(flank, sign, course_error, config)
    if velocity.forward_m_s <= 0.0:
        return velocity, reason

    if state.pivot_heading_rad is not None:
        if flank_close and state.pivot_direction != sign:
            # The box is now close on the side. Reassess the turn away from it.
            state.straight_start_xy = None
        else:
            remaining = _heading_error(state.pivot_heading_rad, pose.heading_rad)
            # Keep the original turn direction. If we went past the target angle,
            # start the next leg instead of turning back to correct the overshoot.
            if state.pivot_direction * remaining > tolerance:
                return Velocity(0, state.pivot_direction * config.avoid_turn_rad_s), "Pivoting to align for the next straight detour leg"
            state.straight_start_xy = xy
            state.straight_flank_close = flank_close
        state.pivot_heading_rad = None

    straight_command = Velocity(velocity.forward_m_s, 0)
    # A new close reading from the side sensor can end a straight leg early.
    newly_close = flank_close and not state.straight_flank_close
    if state.straight_start_xy is not None and not newly_close:
        leg_distance_m = dist(state.straight_start_xy, xy) * config.resolution_m
        if leg_distance_m < config.straight_step_m:
            return straight_command, "Driving straight during the detour"

    # Convert the intended curve to a small heading correction, followed by
    # a straight leg. Use a larger turn away when the side sensor sees the box close.
    leg_time_s = config.straight_step_m / velocity.forward_m_s
    adjustment = max(-pi / 12, min(pi / 12, velocity.turn_rad_s * leg_time_s))
    if flank >= config.close_side_turn_threshold:
        adjustment = sign * radians(config.close_side_turn_deg)
    if abs(adjustment) > tolerance:
        state.pivot_heading_rad = pose.heading_rad + adjustment
        state.pivot_direction = 1 if adjustment > 0 else -1
        return Velocity(0, state.pivot_direction * config.avoid_turn_rad_s), "Pivoting to align for the next straight detour leg"

    state.straight_start_xy = xy
    state.straight_flank_close = flank_close
    return straight_command, "Driving straight during the detour"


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
    # Positive rotation turns left. During the detour, the box is on the other side.
    sign = 1 if state.detour_side is DetourSide.GAUCHE else -1
    # Use the middle sensors to steer away and the outer sensor facing the box to track its edge.
    front = max(prox_horizontal[1:4])
    flank = prox_horizontal[4 if sign == 1 else 0]

    # Keep checking a chosen return path until the robot reaches the waypoint.
    if state.rejoin_index is not None:
        index = state.rejoin_index
        target = waypoints[index]
        if front_level < config.enter_threshold:
            if not _segment_is_clear(xy, target, planning_grid):
                return MotionRequest(Mode.ARRET, reason="Le segment de reprise est bloqué sur la carte.")
            if _waypoint_reached(pose, target, config.waypoint_tolerance_px):
                return index
            request = _checked_rejoin_request(state, pose, target, index, front_level, config)
            if request is not None:
                return request
        # Give the robot room to move away before trying another return.
        LOG.debug("Rejoin waypoint %s interrupted by front IR %d. Continuing the detour.", target, front_level)
        # Measure clearance from this position and start both sensor counts over.
        state.rejoin_retry_origin_xy = xy
        state.rejoin_index = None
        state.rejoin_sensor_checks = 0
        state.last_front_progress_px = progress
        if state.last_obstacle_progress_px is not None:
            state.last_obstacle_progress_px = progress
        state.clear_count = 0
        state.front_pivoting = False
        # Turn away before moving again, even when only an outer sensor saw the box.
        turn_deg = config.close_side_turn_deg if flank >= config.close_side_turn_threshold else 15.0
        state.pivot_heading_rad = pose.heading_rad + sign * radians(turn_deg)
        state.pivot_direction = sign
        state.straight_start_xy = None

    if front >= config.enter_threshold:
        state.last_front_progress_px = progress
    if front < config.enter_threshold and flank > config.exit_threshold:
        # Remember where the side sensor last saw the box during the detour.
        state.last_obstacle_progress_px = progress

    # Give the robot extra room to pass the box when only the front sensors have seen it.
    front_only = state.last_obstacle_progress_px is None
    if front_only:
        last_detection = state.last_front_progress_px
        clearance_m = config.front_only_rejoin_m
    else:
        last_detection = state.last_obstacle_progress_px
        clearance_m = config.rejoin_clearance_m
    if last_detection is not None and front_level <= config.exit_threshold:
        state.clear_count += 1
        # The first attempt uses progress along the original route. After a
        # rejected return the robot may be rounding a corner in another direction.
        if state.rejoin_retry_origin_xy is None:
            advance_px = progress - last_detection
        else:
            # On a retry, measure straight-line distance from the last blocked position.
            advance_px = dist(xy, state.rejoin_retry_origin_xy)
        advance_m = advance_px * config.resolution_m
        # The sensors must stay clear and the robot must travel far enough before looking for a return.
        if state.clear_count >= config.clear_samples and advance_m >= clearance_m:
            # Take the first waypoint ahead with a clear segment on the map.
            for i in range(state.first_waypoint_index, len(waypoints)):
                target = waypoints[i]
                if i == 0:
                    dx, dy = cos(heading), -sin(heading)
                else:
                    previous = waypoints[i - 1]
                    dx, dy = target[0] - previous[0], target[1] - previous[1]
                # A bend can put a later waypoint to the left of the original
                # detour heading. Use the waypoint's incoming leg to tell if we passed it.
                distance_past = (pose.x - target[0]) * dx + (pose.y - target[1]) * dy
                # Scale the tolerance by leg length to match the units of this dot product.
                if distance_past > config.waypoint_tolerance_px * hypot(dx, dy):
                    continue
                if _segment_is_clear(xy, target, planning_grid):
                    state.rejoin_index = i
                    state.rejoin_sensor_checks = 0
                    request = _checked_rejoin_request(state, pose, target, i, front_level, config)
                    assert request is not None  # A candidate is only selected with clear readings.
                    return request
    else:
        # Measure retry clearance from the last position with a blocked sensor.
        state.clear_count = 0
        if state.rejoin_retry_origin_xy is not None:
            state.rejoin_retry_origin_xy = xy

    course_error = _heading_error(heading, pose.heading_rad)
    velocity, reason = _step_detour_motion(
        state, pose, front, flank, sign, course_error, config,
    )
    if not _detour_motion_is_clear(pose, velocity, planning_grid, config):
        # The sensors guide the detour. The grid still limits where it can go.
        return MotionRequest(
            Mode.ARRET, reason=f"The inflated map blocks the requested detour. Detour decision was {reason.lower()}.",
        )
    return MotionRequest(Mode.EVITER, velocity=velocity, reason=reason)
