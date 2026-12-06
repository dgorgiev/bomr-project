"""Run the Thymio with overhead vision and an interactive camera preview."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Awaitable
from contextlib import suppress
from dataclasses import replace
from math import cos, hypot, isfinite, sin
from threading import Event, Lock, Thread
from time import monotonic
from typing import TypeVar

import cv2
import numpy as np
from tdmclient import ClientAsync

from src import navigation as nav
from src.kalman import PoseEKF, UpdateStatus   # [Kalman] pose filter (wheels + camera)
from src.motion_control import Mode as MotionMode   # [Motion control] waypoint follower + Thymio driver
from src.motion_control import MotionCommand, MotionController, Pose, ThymioDriver
from src.navigation_local import LocalNavConfig
from src.vision import Image, Vision, VisionConfig, VisionResult

CONTROL_PERIOD_S = 0.05      # [Kalman + Motion control] loop period: 1 Kalman step + 1 controller step (20 Hz)
CAMERA_POSE_TIMEOUT_S = 0.4  # camera pose older than this = camera hidden ([Kalman] then runs on the wheels only)
# camera hidden: the robot keeps driving on the [Kalman] pose (odometry only), no time limit
MAP_CHANGE_CONFIRM_S = 1.0   # camera / goal moved: must last 1 s before stopping (hand in front of the camera)
# kidnapping by the ground sensors: lifted = both sensors < LIFT_THRESHOLD for LIFT_CONFIRM_S
# --lift-threshold 0 = disabled
LIFT_THRESHOLD = 60          # measured: white sheet ~1018, black obstacle 126-182, in the air 2-7 (peak 30)
LIFT_CONFIRM_S = 0.15
PUT_DOWN_CONFIRM_S = 0.5     # put down for 0.5 s before replanning (time to let go of the robot)
MOTOR_TIMEOUT_S = 0.5
WAYPOINT_TOLERANCE_MM = 5.0
STARTUP_TIMEOUT_S = 8.0
STATUS_LOG_PERIOD_S = 5.0
LOG = logging.getLogger(__name__)
T = TypeVar("T")
WINDOW = "Thymio"
BUTTONS = ("Start", "Stop", "Rescan", "Quit")
BUTTON_STEP = 108
BUTTON_WIDTH = 96
KEY_ACTIONS = {
    ord("g"): "Start", ord("s"): "Stop", ord("r"): "Rescan",
    ord("q"): "Quit", 27: "Quit",
}


async def wait_for_robot(operation: Awaitable[T], timeout: float, activity: str) -> T:
    try:
        return await asyncio.wait_for(operation, timeout=timeout)
    except asyncio.TimeoutError as error:
        raise RuntimeError(f"Timed out after {timeout:g} s while {activity}.") from error


class Camera:
    """Keep the latest frame available even if the camera blocks on a read."""

    def __init__(self, index: int) -> None:
        self.index = index
        self._lock = Lock()
        self._halt = Event()
        self._frame: tuple[float, Image] | None = None
        self._error: str | None = None
        self._count, self._count_since = 0, monotonic()   # to measure the real frames per second
        self._thread = Thread(target=self._capture, name="camera", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def fps(self) -> float:
        # frames/s received since the last call ([Kalman] the camera trust % depends on it)
        with self._lock:
            now = monotonic()
            rate = self._count / max(now - self._count_since, 1e-6)
            self._count, self._count_since = 0, now
        return rate

    def latest(self) -> tuple[float, Image] | None:
        with self._lock:
            if self._error is not None:
                raise RuntimeError(self._error)
            return self._frame

    def close(self) -> None:
        self._halt.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=1.0)

    def _capture(self) -> None:
        device = cv2.VideoCapture()
        try:
            # on Windows the default backend (MSMF) takes ~9 s to open the camera -> DSHOW (0.5 s)
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            if not device.open(self.index, backend):
                raise RuntimeError(f"Cannot open camera {self.index}. Check the camera index and permissions.")
            # default camera settings (resolution, format, fps)
            LOG.info("Camera %d opened. Waiting for its first frame.", self.index)
            while not self._halt.is_set():
                ok, frame = device.read()
                if ok and frame is not None and frame.size:
                    with self._lock:
                        self._frame = monotonic(), frame
                        self._count += 1
                else:
                    self._halt.wait(CONTROL_PERIOD_S)
        except (cv2.error, RuntimeError) as error:
            LOG.debug("Camera capture failed.", exc_info=True)
            with self._lock:
                self._error = str(error)
        finally:
            device.release()


class AcknowledgedThymioDriver(ThymioDriver):
    """Check that Device Manager accepts each motor command."""

    # [Motion control] extends ThymioDriver (motion_control.py): checked motor commands + ground sensors
    # + ground sensors: robot lifted = they no longer see the floor (kidnapping)
    VARIABLES = ThymioDriver.VARIABLES | {"prox.ground.delta"}

    def ground(self) -> list[int]:
        # (left, right), ~0 in the air, large on the white sheet
        return list(self.node.v.prox.ground.delta)

    # the Thymio turns on the red sensor LEDs by itself (+ circle, buttons...).
    # calling leds.xxx in a program disables this auto mode -> this small program is loaded at start
    LEDS_OFF_PROGRAM = """
call leds.prox.h(0, 0, 0, 0, 0, 0, 0, 0)
call leds.prox.v(0, 0)
call leds.circle(0, 0, 0, 0, 0, 0, 0, 0)
call leds.buttons(0, 0, 0, 0)
call leds.rc(0)
call leds.sound(0)
call leds.temperature(0, 0)
call leds.top(0, 0, 0)
call leds.bottom.left(0, 0, 0)
call leds.bottom.right(0, 0, 0)
"""

    async def leds_off(self) -> None:
        for activity, request in (
            ("load the LED program", lambda: self.node.compile(self.LEDS_OFF_PROGRAM)),
            ("run the LED program", self.node.run),
        ):
            reply = await request()
            if reply is not None:
                raise RuntimeError(f"Could not {activity} ({reply}).")

    async def apply(self, cmd: MotionCommand) -> None:
        await self._set_targets(cmd.left, cmd.right)

    async def stop(self) -> None:
        await self._set_targets(0, 0)

    async def _set_targets(self, left: int, right: int) -> None:
        reply = await self.node.set_variables({
            "motor.left.target": [left],
            "motor.right.target": [right],
        })
        if reply is not None:
            raise RuntimeError(f"Thymio rejected motor targets ({left}, {right}): {reply}")


class Mission:
    """Fuse robot feedback, plan one route per scan, and gate motor commands."""

    def __init__(self, vision: Vision) -> None:
        self.vision = vision
        resolution = vision.resolution_m
        self.mm_per_px = 1000 * resolution
        self.nav_config = LocalNavConfig(
            enter_threshold=2000,
            exit_threshold=1200,
            clear_samples=2,
            waypoint_tolerance_px=WAYPOINT_TOLERANCE_MM / self.mm_per_px,
            resolution_m=resolution,
            avoid_speed_m_s=0.05,
            avoid_turn_rad_s=0.4,
            lookahead_s=0.5,
        )
        self.controller = MotionController()   # [Motion control] follows the waypoints
        self.nav_state = nav.NavigationState()
        self.filter: PoseEKF | None = None     # [Kalman] created at the first camera pose
        self.last_pose_at: float | None = None   # time of the last camera pose accepted by the Kalman
        self.planning_grid: nav.Grid | None = None
        self.waypoints: list[nav.Cell] | None = None
        self.route_start: nav.Cell | None = None
        self.goal: nav.Cell | None = None
        self.target: nav.Cell | None = None
        self.driving = False
        self.mode = nav.Mode.ARRET
        self.status = "Waiting for the camera."
        self._last_nav_decision: tuple[nav.Mode, int, nav.Cell | None, str | None] | None = None

    def _tracking_is_fresh(self, now: float) -> bool:
        # True if the Kalman got a camera pose recently (camera not hidden)
        return self.last_pose_at is not None and now - self.last_pose_at <= CAMERA_POSE_TIMEOUT_S

    def _pose_is_trustworthy(self, now: float) -> bool:
        # camera ok, or camera hidden -> [Kalman] on odometry only, no time limit
        # (the camera only needs to have seen the robot once to start the Kalman)
        return self._tracking_is_fresh(now) or (self.filter is not None and self.last_pose_at is not None)

    def _stop_for_map_change(self, reason: str) -> None:
        LOG.warning("Robot stopped: %s", reason)
        self.pause()
        # Retain the grid so the app waits for an explicit Rescan.
        self.waypoints = None
        self.target = None
        self.controller.set_path(())   # [Motion control] empty path -> stops
        self.status = reason

    def _persists(self, name: str, condition: bool, at: float) -> bool:
        # True only if the condition has lasted more than MAP_CHANGE_CONFIRM_S
        # (a hand in front of the camera hides/distorts corners for 1 frame -> must not stop everything)
        since = getattr(self, "_since", {})
        self._since = since
        if not condition:
            since.pop(name, None)
            return False
        since.setdefault(name, at)
        return at - since[name] >= MAP_CHANGE_CONFIRM_S

    def _observe(self, result: VisionResult) -> Pose | None:
        now = monotonic()
        error_cm = result.calibration_error_cm
        shifted = self.planning_grid is not None and error_cm is not None and error_cm > self.vision.config.calib_warn_cm
        if self._persists("calib", shifted, now):
            self._stop_for_map_change(f"Camera calibration shifted ({error_cm:.1f} cm for 1 s). Rescan the arena.")
        moved = False
        if self.goal is not None and result.goal_xy is not None:
            distance_px = hypot(self.goal[0] - result.goal_xy[0], self.goal[1] - result.goal_xy[1])
            moved = distance_px * self.vision.resolution_m > 0.02 and self.waypoints is not None
        if self._persists("goal", moved, now):
            self._stop_for_map_change("Goal marker moved. Rescan the arena.")

        # robot not seen -> no measurement: the [Kalman] keeps going on odometry alone
        robot = result.robot_pose
        if robot is None:
            if self.planning_grid is None:
                if result.blind:
                    self.status = "Camera obstructed."
                elif not result.calibrated:
                    self.status = "Waiting for at least three correctly placed corner markers."
                else:
                    self.status = f"Waiting for robot marker {self.vision.config.robot_marker_id}."
            return None

        # [Kalman] camera measurement z = (x mm, y mm, theta rad), y flipped (image y down -> arena y up)
        return robot.x * self.mm_per_px, -robot.y * self.mm_per_px, robot.heading_rad

    def _plan(self, result: VisionResult) -> None:
        goal = result.goal_xy or self.goal
        if goal is None:
            self.status = f"Waiting for goal marker {self.vision.config.goal_marker_id}."
            return
        robot = result.robot_pose
        if result.raw_grid is None or robot is None:
            return
        height, width = result.raw_grid.shape
        cx, cy = robot.x, robot.y
        self.route_start = min(max(round(cx), 0), width - 1), min(max(round(cy), 0), height - 1)
        self.goal = goal
        # while retrying (no route), don't flood the terminal
        (LOG.debug if getattr(self, "_no_route_logged", False) else LOG.info)(
            "Planning route from %s to %s on the %d × %d arena grid.",
            self.route_start, goal, width, height,
        )
        planned_at = monotonic()
        self.planning_grid, self.waypoints = nav.prepare_route(
            result.raw_grid.tolist(), self.route_start, goal,
            resolution_m=self.vision.resolution_m,
        )
        # [Motion control] the planned waypoints, converted to mm, become the controller path
        self.controller.set_path([self._waypoint_mm(waypoint) for waypoint in self.waypoints or ()])
        self.status = (
            "Route ready. Press Start." if self.waypoints
            else "No clear route from here. Move the robot to a free (beige) spot: it replans by itself."
        )
        if not self.waypoints and not getattr(self, "_no_route_logged", False):
            LOG.info("Route search produced 0 waypoints: retrying on every frame until the robot is moved.")
            self._no_route_logged = True
        elif self.waypoints:
            self._no_route_logged = False
            LOG.info("Route search produced %d waypoints in %.2f s.", len(self.waypoints), monotonic() - planned_at)
        if not self.waypoints:
            # no route from here: retry on every frame (the robot may be moved), no Rescan needed
            self.planning_grid = None

    def _start(self) -> None:
        if not self.waypoints or self.nav_state.terminal_request is not None:
            LOG.warning("Start ignored. %s", self.status)
            return
        if not self._tracking_is_fresh(monotonic()):
            self.status = "Waiting for a fresh robot pose before starting."
            LOG.warning("Start ignored. %s", self.status)
            return
        self.driving = True

    def pause(self) -> None:
        if self.driving:
            self.status = "Paused. Press Start to resume."
        self.driving = False
        self._last_nav_decision = None
        self.controller.step(None, 0.0)   # [Motion control] no pose -> resets the speed limiters, motors at 0

    def _log_navigation_decision(
        self, request: nav.MotionRequest, index: int, pose: nav.PosePixels, proximity: list[int],
    ) -> None:
        decision = request.mode, index, request.waypoint_xy, request.reason
        if decision == self._last_nav_decision:
            return
        self._last_nav_decision = decision

        LOG.info(
            "Navigation %s at (%.1f, %.1f) px. Route index %d. Target %s. Front proximity %d (trigger %d). %s",
            request.mode.name, pose.x, pose.y, index + 1, request.waypoint_xy,
            max(proximity[:5]), self.nav_config.enter_threshold, request.reason or "",
        )
        if request.velocity is not None:
            LOG.info(
                "Navigation requested forward %.0f mm/s and turn %+.2f rad/s.",
                request.velocity.forward_m_s * 1000, request.velocity.turn_rad_s,
            )

    def update(
        self,
        observation: VisionResult | None,
        captured_at: float,
        wheels: tuple[int, int],
        proximity: list[int],
        dt: float,
        *,
        start_requested: bool,
        lifted: bool = False,
    ) -> MotionCommand | None:
        measurement = self._observe(observation) if observation is not None else None

        # ---- kidnapping detected by the ground sensors ----
        if lifted:
            if not getattr(self, "_lifted", False):
                self._lifted = True
                # restart automatically after replanning if the robot was driving
                self._resume_after_replan = self.driving or getattr(self, "_resume_after_replan", False)
                self.pause()
                LOG.warning("Robot lifted (ground sensors): motors stopped.")
            self.status = "Robot lifted. Put it down on a free (beige) spot."
            return None
        if getattr(self, "_lifted", False):
            # put down: wait for a camera pose to know WHERE it is, then start again from there
            if measurement is None:
                self.status = "Robot put down. Waiting for the camera to see it..."
                return None
            self._lifted = False
            LOG.warning("Robot put down at (%.0f, %.0f) mm: replanning from here.", measurement[0], measurement[1])
            self.filter = PoseEKF(measurement)   # [Kalman] new filter on the camera pose
            self._forget_route()
            self.last_pose_at = captured_at
            if observation is not None:
                self._plan(observation)
            return self._auto_resume(start_requested)

        # [Kalman] first camera pose -> create the filter. then every loop: predict (wheels) + update (camera)
        update_status = UpdateStatus.NO_MEASUREMENT
        if self.filter is None:
            if measurement is not None:
                self.filter = PoseEKF(measurement)
                update_status = UpdateStatus.ACCEPTED
        else:
            v, omega = self.controller.wheels_to_unicycle(*wheels)   # [Motion control] measured wheels -> (v, omega)
            update_status = self.filter.step(v, omega, dt, measurement)   # measurement None = hidden

        if update_status in (UpdateStatus.ACCEPTED, UpdateStatus.KIDNAPPED):   # [Kalman] camera pose used
            self.last_pose_at = captured_at
        if update_status is UpdateStatus.KIDNAPPED and self.waypoints is not None:
            # [Kalman] kidnapping seen by the camera (jump confirmed over 5 frames): replan + restart automatically
            self._resume_after_replan = self.driving or getattr(self, "_resume_after_replan", False)
            self.pause()
            self._forget_route()
            self.status = "Camera confirmed a pose jump. Replanning..."
            LOG.warning("Kidnapping detected by the camera: replanning.")
            return None
        if update_status is UpdateStatus.ACCEPTED and observation is not None and self.planning_grid is None:
            self._plan(observation)
            return self._auto_resume(start_requested)

        if start_requested:
            self._start()
        if not self.driving:
            return None
        return self._drive(dt, proximity)

    def _forget_route(self) -> None:
        # new position -> new route (the obstacle map is kept)
        self.planning_grid = None
        self.waypoints = None
        self.route_start = None
        self.target = None
        self.controller.set_path(())   # [Motion control] empty path -> stops
        self.nav_state = nav.NavigationState()

    def _auto_resume(self, start_requested: bool) -> None:
        # after a kidnapping: the robot restarts by itself as soon as the new route is ready
        if getattr(self, "_resume_after_replan", False) and self.waypoints:
            self._resume_after_replan = False
            LOG.info("New route ready after the kidnapping: restarting automatically.")
            start_requested = True
        if start_requested:
            self._start()
        return None

    def _drive(self, dt: float, proximity: list[int]) -> MotionCommand | None:
        now = monotonic()
        if not self._pose_is_trustworthy(now):
            self.pause()
            self.status = "Robot pose lost. Restore the camera view and press Start."
            LOG.warning("Robot stopped: %s", self.status)
            return None
        blind = not self._tracking_is_fresh(now)
        if blind != getattr(self, "_blind", False):
            self._blind = blind
            LOG.info("Camera lost: driving on odometry (Kalman)." if blind else "Camera back: Kalman corrected.")

        assert self.filter is not None and self.planning_grid is not None and self.waypoints is not None
        pose = self.filter.pose   # [Kalman] filtered pose, used by navigation and motion control
        x, y, heading = pose
        pose_px = nav.PosePixels(x / self.mm_per_px, -y / self.mm_per_px, heading)
        request = nav.step_navigation(
            self.nav_state, pose_px, proximity, self.waypoints, self.planning_grid, self.nav_config,
            advance_waypoints=False, route_start=self.route_start,
        )
        self.mode = request.mode
        index = request.waypoint_index
        route_index = self.nav_state.waypoint_index if index is None else index
        self._log_navigation_decision(request, route_index, pose_px, proximity)
        if request.mode in (nav.Mode.ARRET, nav.Mode.ARRIVE):
            self.pause()
            self.status = (
                "Goal reached. Rescan for a new route." if request.mode is nav.Mode.ARRIVE
                else f"{request.reason or 'Navigation stopped.'} Rescan to replan."
            )
            return None

        if request.velocity is not None:
            self.target = self.waypoints[index] if index is not None else None
            velocity = request.velocity
            # Convert the exact velocity that local navigation checked.
            # [Motion control] obstacle avoidance: navigation gives (v, omega), the controller only converts it
            self.controller.step(None, 0.0)
            self.controller.mode = MotionMode.OVERRIDE
            left, right = self.controller.unicycle_to_wheels(
                velocity.forward_m_s * 1000, velocity.turn_rad_s,
            )
            return MotionCommand(left, right, MotionMode.OVERRIDE, route_index)

        assert request.waypoint_xy is not None and index is not None
        if self.controller.index != index or self.controller.mode is MotionMode.OVERRIDE:
            # Navigation can pick a new route entry after a detour.
            # [Motion control] resync the controller waypoint with the navigation
            self.controller.index = index
            self.controller.mode = MotionMode.TRACK
            self.controller._segment_start = None
        command = self.controller.step(pose, dt)   # [Motion control] Kalman pose -> wheel targets
        if self.controller.finished:   # [Motion control] goal reached
            self.mode = nav.Mode.ARRIVE
            self.target = self.waypoints[-1]
            self.nav_state.terminal_request = nav.MotionRequest(nav.Mode.ARRIVE, waypoint_index=len(self.waypoints) - 1)
            self.pause()
            self.status = "Goal reached. Rescan for a new route."
            return None

        target = self.waypoints[command.waypoint_index]
        self.target = target
        position = pose_px.x, pose_px.y
        # stop only if the robot is really in the blue zone or far from the planned segment
        leg_start = self.waypoints[command.waypoint_index - 1] if command.waypoint_index > 0 else self.route_start
        band_px = nav.LEG_TOLERANCE_M / self.vision.resolution_m
        blocker = nav.route_blocker(position, leg_start, target, self.planning_grid, band_px)
        if blocker is not None:
            reason = f"The segment to waypoint {target} hits blocked map cell {blocker}."
            self.mode = nav.Mode.ARRET
            self.nav_state.terminal_request = nav.MotionRequest(nav.Mode.ARRET, reason=reason)
            self.nav_state.detour = None
            self.pause()
            self.status = f"{reason} Rescan to replan."
            return None
        if command.waypoint_index != index:
            LOG.info("Motion control advanced to waypoint %d. Target %s.", command.waypoint_index + 1, target)
        if self.nav_state.detour is None or command.waypoint_index != index:
            self.nav_state.waypoint_index = command.waypoint_index
            self.nav_state.detour = None
        return command

    def _waypoint_mm(self, waypoint: nav.Cell) -> tuple[float, float]:
        # grid cell (px) -> arena mm, y flipped: the frame used by [Kalman] and [Motion control]
        x, y = waypoint
        return x * self.mm_per_px, -y * self.mm_per_px


class Preview:
    """Display the raw camera, annotated arena, and clickable controls."""

    ROBOT_COLOR = (255, 200, 50)
    OBSTACLE_COLOR = (65, 70, 245)
    CLEARANCE_COLOR = (235, 105, 35)
    WAYPOINT_COLOR = (95, 220, 105)
    TARGET_COLOR = (55, 240, 255)
    GOAL_COLOR = (220, 105, 245)

    def __init__(self) -> None:
        self._action: str | None = None
        self._checks_visibility = False
        self._raw_grid: Image | None = None
        self._planning_grid: nav.Grid | None = None
        self._obstacles: np.ndarray | None = None
        self._clearance: np.ndarray | None = None
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, self._mouse)

    def _mouse(self, event: int, x: int, y: int, _flags: int, _data: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN or not 10 <= y <= 46 or x < 12:
            return
        index, offset = divmod(x - 12, BUTTON_STEP)
        if index < len(BUTTONS) and offset < BUTTON_WIDTH:
            action = BUTTONS[index]
            if self._action != "Quit" and (self._action != "Stop" or action == "Quit"):
                self._action = action

    def action(self) -> str | None:
        key = cv2.waitKey(1) & 0xFF
        if ord("A") <= key <= ord("Z"):
            key += ord("a") - ord("A")
        clicked, self._action = self._action, None
        keyboard = KEY_ACTIONS.get(key)
        try:
            visibility = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE)
            self._checks_visibility |= visibility >= 0
            if self._checks_visibility and visibility <= 0:
                return "Quit"
        except cv2.error:
            return "Quit"
        if "Quit" in (clicked, keyboard):
            return "Quit"
        if "Stop" in (clicked, keyboard):
            return "Stop"
        return clicked or keyboard

    @staticmethod
    def _text(image: Image, text: str, point: tuple[int, int], size: float = 0.56) -> None:
        cv2.putText(image, text, point, cv2.FONT_HERSHEY_SIMPLEX, size, (240, 240, 240), 1, cv2.LINE_AA)

    def show(self, raw: Image | None, result: VisionResult | None, mission: Mission) -> None:
        canvas = np.full((458, 940, 3), (30, 27, 24), dtype=np.uint8)
        for index, (label, color) in enumerate(zip(
            BUTTONS, ((75, 116, 36), (51, 58, 154), (103, 78, 49), (66, 62, 58)), strict=True,
        )):
            x = 12 + index * BUTTON_STEP
            cv2.rectangle(canvas, (x, 10), (x + BUTTON_WIDTH - 1, 46), color, cv2.FILLED)
            self._text(canvas, label, (x + 12, 34))
        self._text(canvas, "G Start  |  S Stop  |  R Rescan  |  Q Quit", (450, 34), 0.48)
        self._panel(canvas, 12, "Raw camera", raw)
        self._panel(canvas, 476, "Rectified arena", self._arena(result, mission))
        self._legend(canvas, mission)
        status = f"Driving  |  {mission.mode.name}" if mission.driving else mission.status
        if mission.filter is not None:
            std = mission.filter.position_std
            # [Kalman] camera hidden -> driving on the Kalman, show its growing uncertainty
            status += (f"  |  CAMERA HIDDEN - Kalman ±{std:.0f} mm" if getattr(mission, "_blind", False)
                       else f"  |  Kalman ±{std:.0f} mm")
        self._text(canvas, status, (12, 446))
        cv2.imshow(WINDOW, canvas)

    def _legend(self, canvas: Image, mission: Mission) -> None:
        tolerance_mm = mission.nav_config.waypoint_tolerance_px * mission.mm_per_px
        robot_radius_mm = nav.DEFAULT_ROBOT_RADIUS_M * 1000
        entries = (
            (476, 404, f"Robot radius {robot_radius_mm:g} mm", self.ROBOT_COLOR),
            (630, 404, "Fixed obstacle", self.OBSTACLE_COLOR),
            (784, 404, f"Collision zone {robot_radius_mm:g} mm", self.CLEARANCE_COLOR),
            (476, 423, f"Waypoint ({tolerance_mm:g} mm)", self.WAYPOINT_COLOR),
            (630, 423, "Active waypoint", self.TARGET_COLOR),
            (784, 423, "Goal", self.GOAL_COLOR),
        )
        for x, y, label, color in entries:
            cv2.rectangle(canvas, (x, y - 9), (x + 9, y), color, cv2.FILLED)
            self._text(canvas, label, (x + 16, y), 0.4)

    def _panel(self, canvas: Image, left: int, title: str, image: Image | None) -> None:
        self._text(canvas, title, (left, 70))
        panel = canvas[78:388, left:left + 452]
        panel[:] = (20, 18, 16)
        if image is not None:
            height, width = image.shape[:2]
            scale = min(panel.shape[0] / height, panel.shape[1] / width)
            w, h = max(1, round(width * scale)), max(1, round(height * scale))
            x, y = (panel.shape[1] - w) // 2, (panel.shape[0] - h) // 2
            panel[y:y + h, x:x + w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)

    def _shade_obstacles(self, image: Image, raw_grid: Image | None, planning_grid: nav.Grid | None) -> None:
        if raw_grid is not self._raw_grid or planning_grid is not self._planning_grid:
            self._raw_grid, self._planning_grid = raw_grid, planning_grid
            self._obstacles = raw_grid != 0 if raw_grid is not None else None
            self._clearance = np.asarray(planning_grid, dtype=bool) if planning_grid is not None else None
            if self._clearance is not None and self._obstacles is not None:
                self._clearance = self._clearance & ~self._obstacles

        for mask, color, opacity in (
            (self._clearance, self.CLEARANCE_COLOR, 0.55),
            (self._obstacles, self.OBSTACLE_COLOR, 0.65),
        ):
            if mask is not None:
                image[mask] = (1 - opacity) * image[mask] + opacity * np.array(color)

    def _arena(self, result: VisionResult | None, mission: Mission) -> Image | None:
        if result is None or result.top_view is None:
            return None
        image = result.top_view.copy()
        self._shade_obstacles(image, result.raw_grid, mission.planning_grid)
        waypoints = mission.waypoints or []
        if waypoints and mission.route_start is not None:
            route = np.array([mission.route_start, *waypoints], dtype=np.int32)
            cv2.polylines(image, [route], False, (235, 235, 235), 1, cv2.LINE_AA)

        goal = mission.goal if waypoints else result.goal_xy or mission.goal
        tolerance_px = max(1, round(mission.nav_config.waypoint_tolerance_px))
        for waypoint in waypoints:
            if waypoint != goal:
                active = waypoint == mission.target
                color = self.TARGET_COLOR if active else self.WAYPOINT_COLOR
                cv2.circle(image, waypoint, tolerance_px, color, 2 if active else 1, cv2.LINE_AA)
        if goal is not None:
            cv2.circle(image, goal, tolerance_px, self.GOAL_COLOR, 2, cv2.LINE_AA)
            center_color = self.TARGET_COLOR if goal == mission.target else self.GOAL_COLOR
            cv2.circle(image, goal, 2, center_color, cv2.FILLED, cv2.LINE_AA)

        if mission.filter is not None:   # [Kalman] draw the filtered pose, not the raw camera pose
            x, y, heading = mission.filter.pose
            self._draw_robot(image, x / mission.mm_per_px, -y / mission.mm_per_px, heading, mission)
        elif result.robot_pose is not None:
            pose = result.robot_pose
            self._draw_robot(image, pose.x, pose.y, pose.heading_rad, mission)
        return image

    def _draw_robot(self, image: Image, x: float, y: float, heading: float, mission: Mission) -> None:
        radius = max(1, round(nav.DEFAULT_ROBOT_RADIUS_M * 1000 / mission.mm_per_px))
        center = round(x), round(y)
        nose = round(x + radius * cos(heading)), round(y - radius * sin(heading))
        cv2.circle(image, center, radius, self.ROBOT_COLOR, 1, cv2.LINE_AA)
        cv2.arrowedLine(image, center, nose, self.ROBOT_COLOR, 2, cv2.LINE_AA)
        cv2.circle(image, center, 2, self.ROBOT_COLOR, cv2.FILLED, cv2.LINE_AA)


async def run(robot: AcknowledgedThymioDriver, client: ClientAsync, camera: Camera, vision: Vision) -> None:
    LOG.info("Opening the camera preview.")
    mission = Mission(vision)
    preview = Preview()
    raw = None
    result = None
    captured_at = 0.0
    previous = monotonic()
    camera_started_at = previous
    motors_active = False
    lifted, lift_raw, lift_since = False, False, previous    # "robot lifted" state (ground sensors)
    last_status = None
    next_status_log = previous
    preview.show(raw, result, mission)

    while True:
        now = monotonic()
        action = preview.action()
        if action is not None:
            LOG.info("%s requested.", action)
        if action == "Quit":
            return
        if action in ("Stop", "Rescan"):
            await wait_for_robot(robot.stop(), MOTOR_TIMEOUT_S, "sending the requested motor stop")
            LOG.info("Motor stop acknowledged.")
            motors_active = False
            mission.pause()
            if action == "Rescan":
                LOG.info("Clearing the existing calibration, map, and route.")
                vision.reset()
                mission = Mission(vision)
                result = None

        client.process_waiting_messages()
        if robot.node.status != client.NODE_STATUS_READY:
            raise RuntimeError("Lost the Thymio connection.")
        wheels = robot.measured_speeds()   # [Kalman] wheel speeds = odometry input
        proximity = robot.prox()
        if proximity is None or len(proximity) != 7 or not all(isfinite(v) for v in (*wheels, *proximity)):
            raise RuntimeError("The Thymio did not provide valid wheel and proximity readings.")
        # ground sensors -> lifted / put down, confirmed over a short time (avoids false positives)
        if LIFT_THRESHOLD > 0:
            off_ground = all(v < LIFT_THRESHOLD for v in robot.ground())
            if off_ground != lift_raw:
                lift_raw, lift_since = off_ground, now
            confirm = LIFT_CONFIRM_S if off_ground else PUT_DOWN_CONFIRM_S
            if off_ground != lifted and now - lift_since >= confirm:
                lifted = off_ground

        frame = camera.latest()
        observation = None
        if frame is not None and frame[0] > captured_at and now - frame[0] <= CAMERA_POSE_TIMEOUT_S:
            first_frame = raw is None
            captured_at, raw = frame
            if first_frame:
                # Give the window a chance to show video before the first vision pass.
                mission.status = "Camera connected. Looking for arena markers."
                height, width = raw.shape[:2]
                LOG.info("Received first camera frame (%d × %d). Starting vision.", width, height)
            else:
                result = observation = vision.process(raw)
        elif raw is None and now - camera_started_at >= STARTUP_TIMEOUT_S:
            raise RuntimeError(f"No frames received from camera {camera.index}.")

        # dt = real loop time, used by the Kalman prediction and the controller rate limiters
        command = mission.update(
            observation, captured_at, wheels, proximity, now - previous,
            start_requested=action == "Start", lifted=lifted,
        )
        previous = now
        if command is not None:
            await wait_for_robot(robot.apply(command), MOTOR_TIMEOUT_S, "sending wheel targets")   # [Motion control]
            motors_active = command.left != 0 or command.right != 0
        elif motors_active:
            await wait_for_robot(robot.stop(), MOTOR_TIMEOUT_S, "stopping the motors")
            motors_active = False
            LOG.info("Motor stop acknowledged.")

        status = mission.status
        if command is not None:
            status = (
                f"Driving {mission.mode.name}, waypoint {command.waypoint_index + 1}/"
                f"{len(mission.waypoints or ())}, controller {command.mode.name}."
            )
        if status != last_status or now >= next_status_log:
            LOG.info("%s", status)
            if result is not None:
                LOG.info(
                    "Camera %.0f fps. Vision frame age %.2f s, corners %s, calibrated %s, robot visible %s, goal visible %s.",
                    camera.fps(), monotonic() - captured_at, result.corner_ids, result.calibrated,
                    result.robot_pose is not None, result.goal_xy is not None,
                )
                LOG.debug("Calibration error (cm) %s, camera obstructed %s.", result.calibration_error_cm, result.blind)
            targets = (command.left, command.right) if command is not None else (0, 0)
            LOG.debug("Measured wheels %s, wheel targets %s, proximity %s.", wheels, targets, proximity)
            if mission.filter is not None:
                # [Kalman] what do we trust? Kalman gain K (camera hidden -> wheels only)
                ekf = mission.filter
                if not mission._tracking_is_fresh(monotonic()):
                    LOG.info("Kalman trust: camera hidden -> wheels 100 %% (±%.0f mm).", ekf.position_std)
                elif ekf.camera_gain is not None:
                    kp, ka = ekf.camera_gain
                    LOG.info(
                        "Kalman trust: position camera %.0f %% / wheels %.0f %%, angle camera %.0f %% / wheels %.0f %% (±%.0f mm).",
                        100 * kp, 100 * (1 - kp), 100 * ka, 100 * (1 - ka), ekf.position_std,
                    )
                x, y, heading = mission.filter.pose
                LOG.debug("Filtered pose (%.1f mm, %.1f mm, %.2f rad), target pixel %s.", x, y, heading, mission.target)
            last_status = status
            next_status_log = now + STATUS_LOG_PERIOD_S

        preview.show(raw, result, mission)
        await asyncio.sleep(max(0.0, CONTROL_PERIOD_S - (monotonic() - now)))


async def main(args: argparse.Namespace) -> None:
    global LIFT_THRESHOLD
    LIFT_THRESHOLD = args.lift_threshold
    LOG.info("Kidnapping: robot lifted when both ground sensors < %d (0 = off).", LIFT_THRESHOLD)
    LOG.info("Camera hidden: robot keeps driving on the Kalman (wheels only), no time limit.")
    defaults = VisionConfig()
    vision = Vision(replace(
        defaults, map_size_cm=tuple(args.arena_cm), aruco_dict=args.aruco_dict,
        robot_marker_id=args.robot_marker, goal_marker_id=args.goal_marker,
        corner_marker_ids=tuple(args.corner_markers),
        obstacle_ratio_max=args.obstacle_ratio,
    ))

    LOG.info(
        "Vision expects %s markers, robot %d, goal %d, and corners %s clockwise from top left.",
        vision.config.aruco_dict, vision.config.robot_marker_id,
        vision.config.goal_marker_id, vision.config.corner_marker_ids,
    )
    LOG.info("Connecting to Thymio 2 Device Manager.")
    with ClientAsync() as client:
        # TDM polls for command acknowledgements on the event loop.
        client.DEFAULT_SLEEP = 0.01
        LOG.info("Waiting up to %g s for %s.", STARTUP_TIMEOUT_S, args.robot_id or "a Thymio to appear")
        await wait_for_robot(
            client.wait_for_node(node_id=args.robot_id), STARTUP_TIMEOUT_S,
            "discovering a Thymio in Device Manager",
        )
        candidates = list(client.filter_nodes(client.nodes, node_id=args.robot_id))
        if len(candidates) != 1:
            ids = ", ".join(node.id_str for node in candidates)
            raise RuntimeError(f"Select one Thymio with --robot-id. Detected IDs: {ids}")
        selected = candidates[0]
        LOG.info("Discovered Thymio %s with node status %s.", selected.id_str, selected.status)
        if selected.status != client.NODE_STATUS_AVAILABLE:
            LOG.info("Waiting for Thymio %s to become available.", selected.id_str)
            await wait_for_robot(
                client.wait_for_status_set({client.NODE_STATUS_AVAILABLE}, node_id=selected.id_str),
                STARTUP_TIMEOUT_S, "waiting for the Thymio to become available",
            )
        LOG.info("Locking Thymio %s.", selected.id_str)
        node = await wait_for_robot(selected.lock(), STARTUP_TIMEOUT_S, "locking the Thymio")

        with node:
            robot = AcknowledgedThymioDriver(node)
            camera = None
            try:
                LOG.info("Thymio locked. Sending the initial motor stop.")
                await wait_for_robot(robot.stop(), MOTOR_TIMEOUT_S, "sending the initial motor stop")
                try:
                    await wait_for_robot(robot.leds_off(), STARTUP_TIMEOUT_S, "turning off the LEDs")
                    LOG.info("Thymio LEDs turned off.")
                except Exception as error:            # not critical if it fails: the robot still drives
                    LOG.warning("Could not turn off the Thymio LEDs. %s", error)
                await wait_for_robot(robot.stop(), MOTOR_TIMEOUT_S, "sending the motor stop after the LED program")
                LOG.info("Waiting for wheel speed and horizontal proximity feedback.")
                # [Motion control] ThymioDriver.start: waits for wheel speeds (Kalman) + proximity
                await wait_for_robot(
                    robot.start(), STARTUP_TIMEOUT_S, "waiting for wheel speed and proximity feedback",
                )
                LOG.info("Thymio sensors are ready. Opening camera %d.", args.camera)
                camera = Camera(args.camera)
                camera.start()
                await run(robot, client, camera, vision)
            finally:
                try:
                    LOG.info("Stopping the Thymio before releasing the connection.")
                    await wait_for_robot(robot.stop(), MOTOR_TIMEOUT_S, "sending the shutdown motor stop")
                    LOG.info("Shutdown motor stop acknowledged.")
                except Exception as error:
                    LOG.error("Could not confirm Thymio stop. %s", error, exc_info=LOG.isEnabledFor(logging.DEBUG))
                finally:
                    if camera is not None:
                        camera.close()
                    with suppress(cv2.error):
                        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    defaults = VisionConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--debug", action="store_true", help="include sensor diagnostics and error tracebacks")
    parser.add_argument("--robot-id", help="Thymio node ID, required if multiple robots are connected")
    parser.add_argument("--arena-cm", type=float, nargs=2, default=defaults.map_size_cm, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--aruco-dict", default=defaults.aruco_dict, help=f"Default: {defaults.aruco_dict}")
    parser.add_argument("--robot-marker", type=int, default=defaults.robot_marker_id, help="Default: 0")
    parser.add_argument("--goal-marker", type=int, default=defaults.goal_marker_id, help="Default: 1")
    parser.add_argument(
        "--corner-markers", type=int, nargs=4, default=defaults.corner_marker_ids,
        metavar=("TL", "TR", "BR", "BL"), help="Default: 10 11 12 13",
    )
    # obstacle = pixel darker than this ratio x the surrounding paper. lower it if shadows become obstacles
    parser.add_argument(
        "--obstacle-ratio", type=float, default=defaults.obstacle_ratio_max,
        help=f"obstacle if darker than this fraction of the surrounding paper (default: {defaults.obstacle_ratio_max})",
    )
    # ground sensor threshold for the lift detection (kidnapping)
    parser.add_argument("--lift-threshold", type=int, default=LIFT_THRESHOLD,
                        help=f"robot lifted if both ground sensors read below this, 0 = off (default: {LIFT_THRESHOLD})")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        asyncio.run(main(args))
    except KeyboardInterrupt:
        LOG.info("Interrupted by Ctrl+C.")
    except Exception as error:
        LOG.error("Run failed. %s", str(error) or type(error).__name__, exc_info=args.debug)
        raise SystemExit(1) from None
