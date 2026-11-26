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
from src.kalman import PoseEKF
from src.motion_control import Mode as MotionMode
from src.motion_control import MotionCommand, MotionConfig, MotionController, Pose, ThymioDriver
from src.navigation_local import LocalNavConfig
from src.vision import Image, Vision, VisionConfig, VisionResult

CONTROL_PERIOD_S = 0.05
CAMERA_POSE_TIMEOUT_S = 0.4
MOTOR_TIMEOUT_S = 0.5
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
            waypoint_tolerance_px=0.010 / resolution,
            resolution_m=resolution,
            avoid_speed_m_s=0.04,
            avoid_turn_rad_s=0.8,
            lookahead_s=0.35,
        )
        # Navigation owns waypoint advancement. Keep the controller's stop radius
        # below the navigation tolerance when tracking a single waypoint.
        self.controller = MotionController(MotionConfig(goal_radius=5.0))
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

    def _tracking_is_fresh(self, now: float) -> bool:
        return self.last_pose_at is not None and now - self.last_pose_at <= CAMERA_POSE_TIMEOUT_S

    def _stop_for_map_change(self, reason: str) -> None:
        self.driving = False
        # Retain the grid so the app waits for an explicit Rescan.
        self.waypoints = None
        self.status = reason

    def _observe(self, result: VisionResult, captured_at: float) -> Pose | None:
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

        self.last_pose_at = captured_at
        if self.planning_grid is None:
            if result.goal_xy is None:
                self.status = f"Waiting for goal marker {self.vision.config.goal_marker_id}."
            elif result.raw_grid is not None:
                height, width = result.raw_grid.shape
                self.route_start = min(round(robot.x), width - 1), min(round(robot.y), height - 1)
                self.goal = result.goal_xy
                LOG.info(
                    "Planning route from %s to %s on the %d × %d arena grid.",
                    self.route_start, self.goal, width, height,
                )
                planned_at = monotonic()
                self.planning_grid, self.waypoints = nav.prepare_route(
                    result.raw_grid.tolist(), self.route_start, self.goal,
                    resolution_m=self.vision.resolution_m,
                )
                self.status = (
                    "Route ready. Press Start." if self.waypoints
                    else "No clear route between the robot and goal. Rescan after adjusting the arena."
                )
                LOG.info(
                    "Route search produced %d waypoints in %.2f s.",
                    len(self.waypoints or ()), monotonic() - planned_at,
                )

        return robot.x * self.mm_per_px, -robot.y * self.mm_per_px, robot.heading_rad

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
        measurement = self._observe(observation, captured_at) if observation is not None else None
        if self.filter is None:
            if measurement is not None:
                self.filter = PoseEKF(measurement)
        else:
            v, omega = self.controller.wheels_to_unicycle(*wheels)
            self.filter.step(v, omega, dt, measurement)

        if start_requested:
            self._start()
        if not self.driving:
            return None
        if not self._tracking_is_fresh(monotonic()):
            self.driving = False
            self.status = "Robot pose lost. Restore the camera view and press Start."
            return None

        assert self.filter is not None and self.planning_grid is not None and self.waypoints is not None
        pose = self.filter.pose
        x, y, heading = pose
        request = nav.step_navigation(
            self.nav_state, nav.PosePixels(x / self.mm_per_px, -y / self.mm_per_px, heading),
            proximity, self.waypoints, self.planning_grid, self.nav_config,
        )
        self.mode = request.mode
        if request.mode in (nav.Mode.ARRET, nav.Mode.ARRIVE):
            self.driving = False
            self.status = (
                "Goal reached. Rescan for a new route." if request.mode is nav.Mode.ARRIVE
                else f"{request.reason or 'Navigation stopped.'} Rescan to replan."
            )
            return None

        if request.velocity is not None:
            self.target = None
            velocity = request.velocity
            left, right = self.controller.unicycle_to_wheels(
                velocity.forward_m_s * 1000, velocity.turn_rad_s,
            )
            return MotionCommand(left, right, MotionMode.TRACK, self.nav_state.waypoint_index)

        assert request.waypoint_xy is not None
        if request.waypoint_xy != self.target:
            self.target = request.waypoint_xy
            wx, wy = self.target
            self.controller.set_path([(wx * self.mm_per_px, -wy * self.mm_per_px)])
        command = self.controller.step(pose, dt)
        if command.mode is MotionMode.FINISHED:
            self.driving = False
            self.status = "Stopped at a waypoint without a clear onward segment. Rescan to replan."
            self.waypoints = None
            return None
        return command


class Preview:
    """Display the raw camera, annotated arena, and clickable controls."""

    def __init__(self) -> None:
        self._action: str | None = None
        self._checks_visibility = False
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
        canvas = np.full((425, 940, 3), (30, 27, 24), dtype=np.uint8)
        for index, (label, color) in enumerate(zip(
            BUTTONS, ((75, 116, 36), (51, 58, 154), (103, 78, 49), (66, 62, 58)), strict=True,
        )):
            x = 12 + index * BUTTON_STEP
            cv2.rectangle(canvas, (x, 10), (x + BUTTON_WIDTH - 1, 46), color, cv2.FILLED)
            self._text(canvas, label, (x + 12, 34))
        self._text(canvas, "G Start  |  S Stop  |  R Rescan  |  Q Quit", (450, 34), 0.48)
        self._panel(canvas, 12, "Raw camera", raw)
        self._panel(canvas, 476, "Rectified arena", self._arena(result, mission))
        status = f"Driving  |  {mission.mode.name}" if mission.driving else mission.status
        self._text(canvas, status, (12, 410))
        cv2.imshow(WINDOW, canvas)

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

    @staticmethod
    def _arena(result: VisionResult | None, mission: Mission) -> Image | None:
        if result is None or result.top_view is None:
            return None
        image = result.top_view.copy()
        if result.raw_grid is not None:
            occupied = result.raw_grid != 0
            image[occupied] = (image[occupied] // 2) + (15, 35, 100)
        if mission.waypoints and mission.route_start is not None:
            route = np.array([mission.route_start, *mission.waypoints], dtype=np.int32)
            cv2.polylines(image, [route], False, (60, 215, 255), 2, cv2.LINE_AA)
        goal = result.goal_xy or mission.goal
        if goal is not None:
            cv2.drawMarker(image, goal, (45, 70, 245), cv2.MARKER_CROSS, 15, 2, cv2.LINE_AA)
        if mission.filter is not None:
            x, y, heading = mission.filter.pose
            cx, cy = round(x / mission.mm_per_px), round(-y / mission.mm_per_px)
            dx, dy = 18 * cos(heading), -18 * sin(heading)
            cv2.arrowedLine(image, (cx, cy), (round(cx + dx), round(cy + dy)), (255, 150, 50), 2, cv2.LINE_AA)
        return image


async def run(robot: ThymioDriver, client: ClientAsync, camera: Camera, vision: Vision) -> None:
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
        proximity = robot.node.var.get("prox.horizontal")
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

        status = mission.status
        if command is not None:
            status = (
                f"Driving {mission.mode.name}, waypoint {mission.nav_state.waypoint_index + 1}/"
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
            robot = ThymioDriver(node)
            camera = None
            try:
                LOG.info("Thymio locked. Sending the initial motor stop.")
                await wait_for_robot(robot.stop(), MOTOR_TIMEOUT_S, "sending the initial motor stop")
                LOG.info("Waiting for wheel speed feedback.")
                await wait_for_robot(robot.start(), STARTUP_TIMEOUT_S, "waiting for wheel speed feedback")
                LOG.info("Waiting for horizontal proximity readings.")
                await wait_for_robot(
                    node.wait_for_variables({"prox.horizontal"}), STARTUP_TIMEOUT_S,
                    "waiting for horizontal proximity readings",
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
