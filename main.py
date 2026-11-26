"""Run the Thymio with overhead vision and an interactive camera preview."""

from __future__ import annotations

import argparse
import asyncio
import logging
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
from src.kalman import PoseEKF, UpdateStatus
from src.motion_control import Mode as MotionMode
from src.motion_control import MotionCommand, MotionController, Pose, ThymioDriver
from src.navigation_local import LocalNavConfig
from src.vision import Image, Vision, VisionConfig, VisionResult

CONTROL_PERIOD_S = 0.05
CAMERA_POSE_TIMEOUT_S = 0.4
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
        self._thread = Thread(target=self._capture, name="camera", daemon=True)

    def start(self) -> None:
        self._thread.start()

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
            if not device.open(self.index):
                raise RuntimeError(f"Cannot open camera {self.index}. Check the camera index and permissions.")
            LOG.info("Camera %d opened. Waiting for its first frame.", self.index)
            while not self._halt.is_set():
                ok, frame = device.read()
                if ok and frame is not None and frame.size:
                    with self._lock:
                        self._frame = monotonic(), frame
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
            enter_threshold=1800,
            exit_threshold=900,
            clear_samples=3,
            waypoint_tolerance_px=WAYPOINT_TOLERANCE_MM / self.mm_per_px,
            resolution_m=resolution,
            avoid_speed_m_s=0.04,
            avoid_turn_rad_s=0.8,
            lookahead_s=0.35,
        )
        self.controller = MotionController()
        self.nav_state = nav.NavigationState()
        self.filter: PoseEKF | None = None
        self.last_pose_at: float | None = None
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
        return self.last_pose_at is not None and now - self.last_pose_at <= CAMERA_POSE_TIMEOUT_S

    def _stop_for_map_change(self, reason: str) -> None:
        self.pause()
        # Retain the grid so the app waits for an explicit Rescan.
        self.waypoints = None
        self.target = None
        self.controller.set_path(())
        self.status = reason

    def _observe(self, result: VisionResult) -> Pose | None:
        error_cm = result.calibration_error_cm
        if self.planning_grid is not None and error_cm is not None and error_cm > self.vision.config.calib_warn_cm:
            self._stop_for_map_change("Camera calibration shifted. Rescan the arena.")
        if self.goal is not None and result.goal_xy is not None:
            distance_px = hypot(self.goal[0] - result.goal_xy[0], self.goal[1] - result.goal_xy[1])
            if distance_px * self.vision.resolution_m > 0.02 and self.waypoints is not None:
                self._stop_for_map_change("Goal marker moved. Rescan the arena.")

        if result.blind:
            self.last_pose_at = None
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
        self.route_start = min(round(robot.x), width - 1), min(round(robot.y), height - 1)
        self.goal = goal
        LOG.info(
            "Planning route from %s to %s on the %d × %d arena grid.",
            self.route_start, goal, width, height,
        )
        planned_at = monotonic()
        self.planning_grid, self.waypoints = nav.prepare_route(
            result.raw_grid.tolist(), self.route_start, goal,
            resolution_m=self.vision.resolution_m,
        )
        self.controller.set_path([self._waypoint_mm(waypoint) for waypoint in self.waypoints or ()])
        self.status = (
            "Route ready. Press Start." if self.waypoints
            else "No clear route between the robot and goal. Rescan after adjusting the arena."
        )
        LOG.info(
            "Route search produced %d waypoints in %.2f s.",
            len(self.waypoints or ()), monotonic() - planned_at,
        )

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
        self.controller.step(None, 0.0)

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
    ) -> MotionCommand | None:
        measurement = self._observe(observation) if observation is not None else None
        update_status = UpdateStatus.NO_MEASUREMENT
        if self.filter is None:
            if measurement is not None:
                self.filter = PoseEKF(measurement, captured_at=captured_at)
                update_status = UpdateStatus.ACCEPTED
        else:
            v, omega = self.controller.wheels_to_unicycle(*wheels)
            update_status = self.filter.step(v, omega, dt, measurement, captured_at=captured_at)

        if update_status in (UpdateStatus.ACCEPTED, UpdateStatus.KIDNAPPED):
            self.last_pose_at = captured_at
        if update_status is UpdateStatus.KIDNAPPED and self.waypoints is not None:
            self.pause()
            self.planning_grid = None
            self.waypoints = None
            self.route_start = None
            self.target = None
            self.controller.set_path(())
            self.nav_state = nav.NavigationState()
            self.status = "Camera confirmed a pose jump. Paused to replan."
            return None
        if update_status is UpdateStatus.ACCEPTED and observation is not None and self.planning_grid is None:
            self._plan(observation)

        if start_requested:
            self._start()
        if not self.driving:
            return None
        if not self._tracking_is_fresh(monotonic()):
            self.pause()
            self.status = "Robot pose lost. Restore the camera view and press Start."
            return None

        assert self.filter is not None and self.planning_grid is not None and self.waypoints is not None
        pose = self.filter.pose
        x, y, heading = pose
        pose_px = nav.PosePixels(x / self.mm_per_px, -y / self.mm_per_px, heading)
        request = nav.step_navigation(
            self.nav_state, pose_px, proximity, self.waypoints, self.planning_grid, self.nav_config,
            advance_waypoints=False,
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
            self.controller.step(None, 0.0)
            self.controller.mode = MotionMode.OVERRIDE
            left, right = self.controller.unicycle_to_wheels(
                velocity.forward_m_s * 1000, velocity.turn_rad_s,
            )
            return MotionCommand(left, right, MotionMode.OVERRIDE, route_index)

        assert request.waypoint_xy is not None and index is not None
        if self.controller.index != index or self.controller.mode is MotionMode.OVERRIDE:
            # Navigation can pick a new route entry after a detour.
            self.controller.index = index
            self.controller.mode = MotionMode.TRACK
            self.controller._segment_start = None
        command = self.controller.step(pose, dt)
        if self.controller.finished:
            self.mode = nav.Mode.ARRIVE
            self.target = self.waypoints[-1]
            self.nav_state.terminal_request = nav.MotionRequest(nav.Mode.ARRIVE, waypoint_index=len(self.waypoints) - 1)
            self.pause()
            self.status = "Goal reached. Rescan for a new route."
            return None

        target = self.waypoints[command.waypoint_index]
        self.target = target
        position = pose_px.x, pose_px.y
        blocker = nav._segment_blocker(position, target, self.planning_grid)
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

        if mission.filter is not None:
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
        wheels = robot.measured_speeds()
        proximity = robot.prox()
        if proximity is None or len(proximity) != 7 or not all(isfinite(v) for v in (*wheels, *proximity)):
            raise RuntimeError("The Thymio did not provide valid wheel and proximity readings.")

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

        command = mission.update(
            observation, captured_at, wheels, proximity, now - previous,
            start_requested=action == "Start",
        )
        previous = now
        if command is not None:
            await wait_for_robot(robot.apply(command), MOTOR_TIMEOUT_S, "sending wheel targets")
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
                    "Vision frame age %.2f s, corners %s, calibrated %s, robot visible %s, goal visible %s.",
                    monotonic() - captured_at, result.corner_ids, result.calibrated,
                    result.robot_pose is not None, result.goal_xy is not None,
                )
                LOG.debug("Calibration error (cm) %s, camera obstructed %s.", result.calibration_error_cm, result.blind)
            targets = (command.left, command.right) if command is not None else (0, 0)
            LOG.debug("Measured wheels %s, wheel targets %s, proximity %s.", wheels, targets, proximity)
            if mission.filter is not None:
                x, y, heading = mission.filter.pose
                LOG.debug("Filtered pose (%.1f mm, %.1f mm, %.2f rad), target pixel %s.", x, y, heading, mission.target)
            last_status = status
            next_status_log = now + STATUS_LOG_PERIOD_S

        preview.show(raw, result, mission)
        await asyncio.sleep(max(0.0, CONTROL_PERIOD_S - (monotonic() - now)))


async def main(args: argparse.Namespace) -> None:
    defaults = VisionConfig()
    vision = Vision(replace(
        defaults, map_size_cm=tuple(args.arena_cm), aruco_dict=args.aruco_dict,
        robot_marker_id=args.robot_marker, goal_marker_id=args.goal_marker,
        corner_marker_ids=tuple(args.corner_markers),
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
                LOG.info("Waiting for wheel speed and horizontal proximity feedback.")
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
