"""
motion_control.py - Thymio motion control (Mamoun)
Follows the navigation waypoints from the Kalman pose -> motor targets.
2 modes: ROTATE (heading error > 60°: turns hard while moving slowly, on an arc through the waypoint)
         TRACK  (drives forward + corrects the heading).
Units: mm, rad. Frame: x right, y up.
Tags: [CALIBRATED] measured on the robot / [TUNED] adjusted from tests / [CHOSEN] picked, validated on the robot
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple

Pose = Tuple[float, float, float]    # x, y, theta
Point = Tuple[float, float]


# ---------------- Thymio constants ----------------

THYMIO_SPEED_TO_MM_S = 0.338   # [CALIBRATED] on the arena sheet
THYMIO_WHEEL_BASE_MM = 95.0    # Thymio cheat sheet (course)
THYMIO_TURN_FACTOR = 0.917     # [CALIBRATED] 


def wrap_angle(angle: float) -> float:
    # wraps an angle into [-pi, pi)
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clamp(value: float, low: float, high: float) -> float:
    # limits value to [low, high]
    return max(low, min(high, value))


@dataclass
class MotionConfig:
    # robot
    speed_to_mm_s: float = THYMIO_SPEED_TO_MM_S
    wheel_base_mm: float = THYMIO_WHEEL_BASE_MM
    turn_factor: float = THYMIO_TURN_FACTOR
    motor_limit: int = 300                  # [CHOSEN] Thymio units (max 500), keeps a margin

    # speeds
    v_cruise: float = 70.0                  # [CHOSEN] mm/s (~207 units, within the range of previous projects: 80-250)
    v_min: float = 15.0                     # [CHOSEN] mm/s, minimum speed when reaching the goal
    v_corner: float = 50.0                  # [TUNED] mm/s
    omega_max: float = 1.5                  # [CHOSEN] rad/s
    v_turn: float = 25.0                    # [CHOSEN] mm/s in ROTATE (moves while turning), turn radius v/omega ~ 2 cm

    # gains
    k_rho: float = 0.8                      # [CHOSEN] slows down near the waypoint: v = k_rho * distance
    k_alpha: float = 2.0                    # [TUNED] heading gain in TRACK. 
                                            
    k_rotate: float = 2.0                   # [CHOSEN] heading gain in ROTATE

    accel_max: float = 150.0                # [CHOSEN] mm/s², avoids jerks
    ang_accel_max: float = 8.0              # [TUNED] rad/s² 

    # thresholds
    rotate_enter: float = math.radians(60)  # [CHOSEN] ROTATE / TRACK hysteresis: enter above 60°,
    rotate_exit: float = math.radians(15)   # [CHOSEN] leave below 15°
    waypoint_radius: float = 25.0           # [CHOSEN] mm, waypoint reached
    goal_radius: float = 10.0               # [CHOSEN] mm, goal reached (Kalman ~±1 mm)
    sharp_corner: float = math.radians(45)  # [CHOSEN] slow down before a corner sharper than this


class Mode(Enum):
    IDLE = "idle"            # no path
    ROTATE = "rotate"        # large heading error: turns on a tight arc
    TRACK = "track"          # drives forward + corrects the heading
    OVERRIDE = "override"    # navigation drives directly (obstacle avoidance)
    FINISHED = "finished"    # goal reached
    WAIT_POSE = "wait_pose"  # no pose -> stop


@dataclass
class MotionCommand:
    left: int                # motor.left.target
    right: int               # motor.right.target
    mode: Mode
    waypoint_index: int      # waypoint being targeted


class RateLimiter:
    # limits the speed change between 2 steps (e.g. 150 mm/s² and dt = 0.05 s -> max 7.5 mm/s per step)
    def __init__(self, max_rate: float):
        # max_rate = max change per second
        self.max_rate, self.value = max_rate, 0.0   # value = speed currently applied

    def step(self, target: float, dt: float) -> float:
        # moves value towards target, by at most max_rate * dt
        d = self.max_rate * dt                          # max allowed change
        self.value += clamp(target - self.value, -d, d) # move towards the target without exceeding d
        return self.value

    def reset(self, value: float = 0.0) -> None:
        # forces the current value (0 after a stop)
        self.value = value


# ---------------- controller ----------------

class MotionController:
    # usage: ctrl.set_path(waypoints) then cmd = ctrl.step(pose, dt) at every loop iteration (0.05 s)

    def __init__(self, config: Optional[MotionConfig] = None):
        # creates the controller with its rate limiters and an empty path
        self.cfg = config or MotionConfig()      # default parameters if none given
        self._v = RateLimiter(self.cfg.accel_max)       # smoothing of v
        self._w = RateLimiter(self.cfg.ang_accel_max)   # smoothing of omega
        self.path: List[Point] = []              # waypoints
        self.index = 0                           # target waypoint
        self.mode = Mode.IDLE
        self._segment_start: Optional[Point] = None   # start of the current segment, used to detect a passed waypoint

    def set_path(self, waypoints: Sequence[Sequence[float]]) -> None:
        # loads a new path in mm (without the start point, last point = goal) and restarts from its 1st waypoint
        self.path = [(float(p[0]), float(p[1])) for p in waypoints]
        self.index = 0                  # restart from the first
        self._segment_start = None      # set at the next step
        self.mode = Mode.TRACK if self.path else Mode.IDLE   # empty path -> nothing to do

    @property
    def finished(self) -> bool:
        # True once the goal is reached
        return self.mode == Mode.FINISHED

    def step(self, pose: Optional[Pose], dt: float) -> MotionCommand:
        # one control step: pose (x, y, theta) -> wheel targets towards the current waypoint
        cfg = self.cfg

        if pose is None:            # safety: no pose -> stop
            self._v.reset()
            self._w.reset()
            return self._zero(Mode.WAIT_POSE)

        x, y, theta = pose[0], pose[1], wrap_angle(pose[2])

        # no path or already arrived -> motors at 0
        if self.mode in (Mode.IDLE, Mode.FINISHED):
            return self._zero(self.mode)

        if self._segment_start is None:     # first step on this path
            self._segment_start = (x, y)

        self._advance_waypoints(x, y)
        if self.index >= len(self.path):    # done
            self.mode = Mode.FINISHED
            self._v.reset()
            self._w.reset()
            return self._zero(Mode.FINISHED)

        # distance and angle to the target waypoint
        wx, wy = self.path[self.index]
        rho = math.hypot(wx - x, wy - y)
        alpha = wrap_angle(math.atan2(wy - y, wx - x) - theta)   # >0 = on the left

        # hysteresis 60°/15°, otherwise it oscillates between the 2 modes
        if self.mode == Mode.ROTATE:
            if abs(alpha) < cfg.rotate_exit:
                self.mode = Mode.TRACK
        elif abs(alpha) > cfg.rotate_enter:
            self.mode = Mode.ROTATE
        else:
            self.mode = Mode.TRACK

        if self.mode == Mode.ROTATE:
            # turn hard, omega proportional to the heading error
            w_ref = clamp(cfg.k_rotate * alpha, -cfg.omega_max, cfg.omega_max)
            # + move slowly instead of stopping. turn radius = v/w. the circle tangent to the heading
            # that passes through the waypoint has radius rho / (2 sin alpha) -> never turn wider than that
            # (otherwise, near the waypoint, the robot would circle around it without reaching it)
            v_ref = min(cfg.v_turn, abs(w_ref) * rho / (2.0 * max(abs(math.sin(alpha)), 1e-3)))
        else:
            # drive forward + correct the heading
            v_ref = cfg.v_cruise
            if self._must_slow_down():                 # goal or sharp corner ahead
                at_goal = self.index >= len(self.path) - 1
                v_ref = min(v_ref, max(cfg.v_min if at_goal else cfg.v_corner, cfg.k_rho * rho))
            v_ref *= max(0.0, math.cos(alpha))         # badly oriented -> slower (0 if >= 90°)
            w_ref = clamp(cfg.k_alpha * alpha, -cfg.omega_max, cfg.omega_max)

        return self._output(v_ref, w_ref, dt, self.mode)

    # (v, w) -> wheel targets (left, right). also used directly by the navigation (avoidance)
    def unicycle_to_wheels(self, v: float, omega: float) -> Tuple[int, int]:
        left, right, _ = self._wheels_and_scale(v, omega)
        return left, right

    # same + the reduction factor. if a wheel saturates, both wheels are scaled down equally (same turn radius)
    def _wheels_and_scale(self, v: float, omega: float) -> Tuple[int, int, float]:
        cfg = self.cfg
        half = omega / cfg.turn_factor * cfg.wheel_base_mm / 2.0   # wheel speed difference (corrected for slip)
        left = (v - half) / cfg.speed_to_mm_s       # mm/s -> Thymio units
        right = (v + half) / cfg.speed_to_mm_s
        biggest = max(abs(left), abs(right))
        scale = 1.0 if biggest <= cfg.motor_limit else cfg.motor_limit / biggest
        return int(round(left * scale)), int(round(right * scale)), scale

    # measured wheel speeds -> (v, w): the odometry used by the Kalman
    def wheels_to_unicycle(self, left: float, right: float) -> Tuple[float, float]:
        cfg = self.cfg
        vl, vr = left * cfg.speed_to_mm_s, right * cfg.speed_to_mm_s   # Thymio units -> mm/s
        omega = (vr - vl) / cfg.wheel_base_mm * cfg.turn_factor        # odometry formula from the course
        return (vl + vr) / 2.0, omega                                  # v = mean of the 2 wheels

    def _advance_waypoints(self, x: float, y: float) -> None:
        # moves to the next waypoint when the current one is reached or passed
        cfg = self.cfg
        while self.index < len(self.path):      # while: several waypoints can be validated at once
            wx, wy = self.path[self.index]
            final = self.index == len(self.path) - 1        # last = goal
            radius = cfg.goal_radius if final else cfg.waypoint_radius
            rho = math.hypot(wx - x, wy - y)
            reached = rho < radius                          # close enough?
            if not reached and self._segment_start is not None:
                # passed = projection on the segment is beyond the waypoint
                sx, sy = self._segment_start
                seg_x, seg_y = wx - sx, wy - sy
                seg_len = math.hypot(seg_x, seg_y)
                if seg_len > 1e-6:
                    along = ((x - wx) * seg_x + (y - wy) * seg_y) / seg_len
                    reached = along > 0.0 and rho < (2.0 if final else 3.0) * radius
            if not reached:
                break
            self._segment_start = (wx, wy)      # the next segment starts here
            self.index += 1

    def _must_slow_down(self) -> bool:
        # True before the goal or a sharp corner
        if self.index >= len(self.path) - 1:
            return True                     # the goal
        prev = self._segment_start or self.path[self.index]
        cur, nxt = self.path[self.index], self.path[self.index + 1]
        a_in = math.atan2(cur[1] - prev[1], cur[0] - prev[0])    # direction of the current segment
        a_out = math.atan2(nxt[1] - cur[1], nxt[0] - cur[0])     # direction of the next segment
        return abs(wrap_angle(a_out - a_in)) > self.cfg.sharp_corner

    def _output(self, v_ref: float, w_ref: float, dt: float, mode: Mode) -> MotionCommand:
        # smooths (v, w), then converts them into wheel targets
        v = self._v.step(v_ref, dt)
        w = self._w.step(w_ref, dt)
        left, right, scale = self._wheels_and_scale(v, w)
        if scale < 1.0:     # wheels limited -> keep the speed actually applied
            self._v.reset(v * scale)
            self._w.reset(w * scale)
        return MotionCommand(left, right, mode, self.index)

    def _zero(self, mode: Mode) -> MotionCommand:
        # command with both motors stopped
        return MotionCommand(0, 0, mode, self.index)


# ---------------- real Thymio (tdmclient) ----------------

class ThymioDriver:
    # reads the Thymio sensors and sends the motor targets through tdmclient
    VARIABLES = {"motor.left.target", "motor.right.target",
                 "motor.left.speed", "motor.right.speed", "prox.horizontal"}
    def __init__(self, node):
        # node = the locked Thymio (client.lock())
        self.node = node

    async def start(self) -> None:
        # waits for the first sensor values (required, otherwise node.v.* is never updated)
        await self.node.wait_for_variables(self.VARIABLES)

    def measured_speeds(self) -> Tuple[int, int]:
        # measured wheel speeds -> odometry for the Kalman
        return self.node.v.motor.left.speed, self.node.v.motor.right.speed

    def prox(self) -> List[int]:
        # horizontal proximity sensors (0..4 = front, left -> right; 5, 6 = back)
        return list(self.node.v.prox.horizontal)

    async def apply(self, cmd: MotionCommand) -> None:
        # sends the wheel targets of a command
        await self.node.set_variables({"motor.left.target": [cmd.left],
                                       "motor.right.target": [cmd.right]})

    async def stop(self) -> None:
        # motors at 0
        await self.node.set_variables({"motor.left.target": [0], "motor.right.target": [0]})
