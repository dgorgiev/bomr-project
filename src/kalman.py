"""
kalman.py - EKF for the Thymio pose (Mamoun)
Fuses odometry (wheel speeds) and the camera pose. State [x, y, theta].
Kidnapping seen by the camera: camera far from the Kalman for several frames in a row -> reset on the camera. The main case (robot lifted) is handled by the ground sensors (main.py).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

import numpy as np

from .motion_control import THYMIO_SPEED_TO_MM_S, THYMIO_WHEEL_BASE_MM, Pose, wrap_angle

LOG = logging.getLogger(__name__)


@dataclass
class KalmanConfig:
    # odometry -> Q
    speed_to_mm_s: float = THYMIO_SPEED_TO_MM_S
    wheel_base_mm: float = THYMIO_WHEEL_BASE_MM
    wheel_speed_var: float = 50.0     # [CALIBRATED] wheel speed variance at a fixed target 
    model_pos_var: float = 12.1       # [CALIBRATED] mm²/s, position drift the wheels can't see (slip, calibration error)
    model_angle_var: float = 0.0048   # [CALIBRATED] rad²/s, same for the heading
                                      
                                     

    # camera -> R
    cam_pos_std: float = 0.52         # [CALIBRATED] mm 
    cam_angle_std: float = 0.0104     # [CALIBRATED] rad (0.6°)
                                      

    # initial P (quickly reduced by the first camera frame)
    init_pos_std: float = 10.0        # mm
    init_angle_std: float = 0.1       # rad

    # kidnapping seen by the camera: camera / Kalman gap > threshold for kidnap_frames frames in a row
    kidnap_dist_mm: float = 100.0     # >> camera noise (~0.5 mm) and normal re-alignment (~50 mm after 8 s hidden)
    kidnap_angle: float = 0.5         # rad (~30°), also protects against a misread marker
    kidnap_frames: int = 5            # ~0.25 s: a single bad detection is not enough


class UpdateStatus(Enum):
    NO_MEASUREMENT = "no_measurement"   # camera hidden
    ACCEPTED = "accepted"               # camera pose fused
    REJECTED = "rejected"               # camera pose far from the Kalman, ignored
    KIDNAPPED = "kidnapped"             # filter reset on the camera -> navigation must replan


class PoseEKF:
    # usage: status = ekf.step(v, omega, dt, camera_pose or None), then read ekf.pose

    def __init__(self, initial_pose: Pose, config: Optional[KalmanConfig] = None):
        # builds the filter: wheel noise -> (v, omega) noise, camera noise -> R, then initial state
        self.cfg = config or KalmanConfig()
        c = self.cfg
        wheel_var = c.speed_to_mm_s ** 2 * c.wheel_speed_var     # in (mm/s)^2
        self.var_v = wheel_var / 2.0                             # v = (vl+vr)/2
        self.var_omega = 2.0 * wheel_var / c.wheel_base_mm ** 2  # w = (vr-vl)/L
        # R = camera noise, diagonal (x, y, theta assumed independent)
        self.R = np.diag([c.cam_pos_std ** 2, c.cam_pos_std ** 2, c.cam_angle_std ** 2])
        self.reset(initial_pose)

    def reset(self, pose: Pose) -> None:
        # puts the state on a given pose and resets P (at start or after a kidnapping)
        c = self.cfg
        self.x = np.array([pose[0], pose[1], wrap_angle(pose[2])], dtype=float)   # state
        self.P = np.diag([c.init_pos_std ** 2, c.init_pos_std ** 2, c.init_angle_std ** 2])   # uncertainty
        self._far_count = 0                   # frames in a row where the camera is far from the Kalman
        self.camera_gain: tuple[float, float] | None = None   # camera share (position, angle) at the last correction

    @property
    def pose(self) -> Pose:
        # current estimate (x mm, y mm, theta rad)
        return float(self.x[0]), float(self.x[1]), float(self.x[2])

    @property
    def position_std(self) -> float:
        # position standard deviation in mm (worst of x and y), for display only
        return float(math.sqrt(max(self.P[0, 0], self.P[1, 1])))

    def predict(self, v: float, omega: float, dt: float) -> None:
        # step 1: prediction with the wheels (v mm/s, omega rad/s): moves the state, P grows
        if dt <= 0:
            return
        th = self.x[2] + omega * dt / 2.0     # angle at the middle of the step, more accurate in turns
        c, s = math.cos(th), math.sin(th)
        self.x += np.array([v * dt * c, v * dt * s, omega * dt])   # motion model g
        self.x[2] = wrap_angle(self.x[2])

        # F = Jacobian w.r.t. the state (G in the course)
        F = np.array([[1.0, 0.0, -v * dt * s],
                      [0.0, 1.0, v * dt * c],
                      [0.0, 0.0, 1.0]])
        # B = Jacobian w.r.t. (v, w), maps the wheel noise onto x, y, theta
        B = np.array([[dt * c, -0.5 * v * dt * dt * s],
                      [dt * s, 0.5 * v * dt * dt * c],
                      [0.0, dt]])
        Q = B @ np.diag([self.var_v, self.var_omega]) @ B.T          # wheel noise (course)
        cfg = self.cfg
        Q += np.diag([cfg.model_pos_var, cfg.model_pos_var, cfg.model_angle_var]) * dt   # + constant model noise
        self.P = F @ self.P @ F.T + Q      # uncertainty grows

    def update(self, z: Optional[Sequence[float]]) -> UpdateStatus:
        # step 2: correction with the camera (z = x, y, theta in mm, rad), or None if hidden
        if z is None:
            return UpdateStatus.NO_MEASUREMENT        # camera hidden -> odometry only
        z = np.asarray(z, dtype=float)

        innovation = z - self.x                       # camera - Kalman gap
        innovation[2] = wrap_angle(innovation[2])

        # kidnapping: camera far from the Kalman for kidnap_frames frames in a row -> re-align on the camera
        cfg = self.cfg
        if math.hypot(innovation[0], innovation[1]) > cfg.kidnap_dist_mm or abs(innovation[2]) > cfg.kidnap_angle:
            self._far_count += 1
            if self._far_count >= cfg.kidnap_frames:
                self.reset((float(z[0]), float(z[1]), float(z[2])))
                return UpdateStatus.KIDNAPPED
            LOG.debug("Camera far from the Kalman (%d/%d frames).", self._far_count, cfg.kidnap_frames)
            return UpdateStatus.REJECTED              # a single odd frame -> ignored
        self._far_count = 0

        S = self.P + self.R                    # H = I (the camera directly measures x, y, theta)
        K = np.linalg.solve(S, self.P.T).T       # K = P S^-1
        self.camera_gain = (float(K[0, 0]), float(K[2, 2]))   # camera share (position, angle), shown by main.py
        self.x = self.x + K @ innovation
        self.x[2] = wrap_angle(self.x[2])
        self.P = (np.eye(3) - K) @ self.P        # P = (I - K H) P
        # keep P symmetric: otherwise, with a small R, rounding errors make the filter unstable
        self.P = (self.P + self.P.T) / 2.0
        return UpdateStatus.ACCEPTED

    def step(self, v: float, omega: float, dt: float, z: Optional[Sequence[float]] = None) -> UpdateStatus:
        # one full step: wheels (predict) then camera (update)
        self.predict(v, omega, dt)
        return self.update(z)
