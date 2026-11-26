"""
kalman.py - EKF pour la pose du Thymio (Mamoun)
Fusion odométrie (roues) + caméra. Etat [x, y, theta].
cf. cours 7/8 slides 47-48. Ici Q = bruit mouvement, R = bruit cam (comme slides 42-46,
attention les slides 47-48 inversent Q et R).
La continuité des poses caméra distingue les sauts de pose de la dérive odométrique.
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
    # odométrie -> Q
    speed_to_mm_s: float = THYMIO_SPEED_TO_MM_S
    wheel_base_mm: float = THYMIO_WHEEL_BASE_MM
    wheel_speed_var: float = 50.0     # [CALIBRÉ] moyenne de 2 calibs (60 et 42)
    model_pos_var: float = 36.0       # mm²/s, uncertainty even at low speed
    model_angle_var: float = 0.0064   # rad²/s

    # cam -> R
    cam_pos_std: float = 3.0          # [À CONFIRMER - VISION] mm
    cam_angle_std: float = 0.03       # [À CONFIRMER - VISION] rad (~1.7°)
                                      # -> robot immobile 10s sous la cam, écart-type de x, y, theta

    # P initiale
    init_pos_std: float = 10.0        # [À CONFIRMER - VISION]
    init_angle_std: float = 0.1       # [À CONFIRMER - VISION]

    gate_chi2: float = 16.27          # 3-axis innovation threshold for odometry recovery
    kidnap_rejects: int = 5           # Consistent camera frames needed to confirm a jump

    travel_pos_var: float = 3.0       # mm² per mm driven
    turn_pos_var: float = 200.0       # mm² per rad turned, including slip and marker offset
    turn_angle_var: float = 0.04      # rad² per rad turned
    camera_max_speed_mm_s: float = 250.0
    camera_max_turn_rad_s: float = 4.0
    camera_jump_max_gap_s: float = 0.25


class UpdateStatus(Enum):
    NO_MEASUREMENT = "no_measurement"   # cam cachée
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    KIDNAPPED = "kidnapped"             # -> la nav doit replanifier


@dataclass(frozen=True)
class _CameraSample:
    pose: np.ndarray
    prediction_time: float
    captured_at: float | None

    def elapsed_since(self, earlier: _CameraSample) -> float:
        if self.captured_at is not None and earlier.captured_at is not None:
            return self.captured_at - earlier.captured_at
        return self.prediction_time - earlier.prediction_time


class PoseEKF:
    # usage : status = ekf.step(v, omega, dt, pose_cam ou None) puis ekf.pose

    def __init__(
        self, initial_pose: Pose, config: Optional[KalmanConfig] = None, *, captured_at: float | None = None,
    ):
        self.cfg = config or KalmanConfig()
        c = self.cfg
        wheel_var = c.speed_to_mm_s ** 2 * c.wheel_speed_var     # en (mm/s)^2
        self.var_v = wheel_var / 2.0                             # v = (vl+vr)/2
        self.var_omega = 2.0 * wheel_var / c.wheel_base_mm ** 2  # w = (vr-vl)/L
        # R = bruit cam, diagonale (x, y, theta supposés indépendants)
        self.R = np.diag([c.cam_pos_std ** 2, c.cam_pos_std ** 2, c.cam_angle_std ** 2])
        self._prediction_time = 0.0
        self.reset(initial_pose, captured_at=captured_at)

    def reset(self, pose: Pose, P: Optional[np.ndarray] = None, *, captured_at: float | None = None) -> None:
        # au départ ou après un kidnapping
        c = self.cfg
        self.x = np.array([pose[0], pose[1], wrap_angle(pose[2])], dtype=float)   # état
        self.P = P.copy() if P is not None else np.diag(                          # incertitude
            [c.init_pos_std ** 2, c.init_pos_std ** 2, c.init_angle_std ** 2])
        self._last_camera = _CameraSample(self.x.copy(), self._prediction_time, captured_at)
        self._jump_candidate: _CameraSample | None = None
        self._jump_elapsed = 0.0
        self._jump_count = 0

    @property
    def pose(self) -> Pose:
        return float(self.x[0]), float(self.x[1]), float(self.x[2])

    @property
    def position_std(self) -> float:
        # en mm, juste pr l'affichage
        return float(math.sqrt(max(self.P[0, 0], self.P[1, 1])))

    def predict(self, v: float, omega: float, dt: float) -> None:
        # étape 1 : prédiction avec les roues (v mm/s, omega rad/s)
        if dt <= 0:
            return
        self._prediction_time += dt
        th = self.x[2] + omega * dt / 2.0     # angle au milieu du pas, + précis en virage
        c, s = math.cos(th), math.sin(th)
        self.x += np.array([v * dt * c, v * dt * s, omega * dt])   # modèle de mouvement g
        self.x[2] = wrap_angle(self.x[2])

        # F = jacobienne / état (G dans le cours)
        F = np.array([[1.0, 0.0, -v * dt * s],
                      [0.0, 1.0, v * dt * c],
                      [0.0, 0.0, 1.0]])
        # B = jacobienne / (v, w), pr passer le bruit des roues sur x y theta
        B = np.array([[dt * c, -0.5 * v * dt * dt * s],
                      [dt * s, 0.5 * v * dt * dt * c],
                      [0.0, dt]])
        # Wheel-speed variance alone misses slip and motion of the camera marker during turns.
        Q = B @ np.diag([self.var_v, self.var_omega]) @ B.T
        cfg = self.cfg
        pos_var = cfg.model_pos_var + cfg.travel_pos_var * abs(v) + cfg.turn_pos_var * abs(omega)
        angle_var = cfg.model_angle_var + cfg.turn_angle_var * abs(omega)
        Q += np.diag([pos_var, pos_var, angle_var]) * dt
        self.P = F @ self.P @ F.T + Q      # l'incertitude augmente

    def _camera_motion_is_plausible(self, sample: _CameraSample, earlier: _CameraSample, dt: float) -> bool:
        dx, dy, dtheta = sample.pose - earlier.pose
        cfg = self.cfg
        return (
            math.hypot(dx, dy) <= cfg.camera_max_speed_mm_s * dt + 4 * cfg.cam_pos_std
            and abs(wrap_angle(dtheta)) <= cfg.camera_max_turn_rad_s * dt + 4 * cfg.cam_angle_std
        )

    def update(self, z: Optional[Sequence[float]], *, captured_at: float | None = None) -> UpdateStatus:
        """Correct from the camera and confirm a sudden jump across several frames."""
        if z is None:
            return UpdateStatus.NO_MEASUREMENT
        z = np.asarray(z, dtype=float)
        if z.shape != (3,) or not np.isfinite(z).all():
            LOG.debug("Rejected an invalid camera pose.")
            return UpdateStatus.REJECTED
        sample = _CameraSample(z.copy(), self._prediction_time, captured_at)
        latest = self._jump_candidate or self._last_camera
        if captured_at is not None and latest.captured_at is not None and captured_at <= latest.captured_at:
            return UpdateStatus.NO_MEASUREMENT

        camera_dt = sample.elapsed_since(self._last_camera)
        candidate = self._jump_candidate
        if candidate is not None:
            candidate_dt = sample.elapsed_since(candidate)
            if candidate_dt > self.cfg.camera_jump_max_gap_s:
                candidate = None
            else:
                # A sustained jump should not pass the old-track gate just by waiting.
                camera_dt = min(camera_dt, self._jump_elapsed)
        if not self._camera_motion_is_plausible(sample, self._last_camera, camera_dt):
            if candidate is not None and self._camera_motion_is_plausible(sample, candidate, candidate_dt):
                self._jump_count += 1
            else:
                self._jump_count = 1
            self._jump_candidate = sample
            self._jump_elapsed = camera_dt
            if self._jump_count >= self.cfg.kidnap_rejects:
                self.reset((float(z[0]), float(z[1]), float(z[2])), P=self.R, captured_at=captured_at)
                return UpdateStatus.KIDNAPPED
            LOG.debug(
                "Camera pose jumped beyond the recent track (%d/%d frames).",
                self._jump_count, self.cfg.kidnap_rejects,
            )
            return UpdateStatus.REJECTED

        self._last_camera = sample
        self._jump_candidate = None
        self._jump_count = 0
        innovation = z - self.x
        innovation[2] = wrap_angle(innovation[2])
        S = self.P + self.R
        d2 = float(innovation @ np.linalg.solve(S, innovation))
        if d2 > self.cfg.gate_chi2:
            # The camera track is continuous, so treat a large residual as wheel drift.
            self.P += 4 * self.R
            S = self.P + self.R
            LOG.debug(
                "Camera correcting wheel drift of %.1f mm and %+.1f degrees (innovation %.1f).",
                math.hypot(*innovation[:2]), math.degrees(innovation[2]), d2,
            )
        K = np.linalg.solve(S, self.P.T).T
        self.x = self.x + K @ innovation
        self.x[2] = wrap_angle(self.x[2])
        residual_gain = np.eye(3) - K
        self.P = residual_gain @ self.P @ residual_gain.T + K @ self.R @ K.T
        self.P = (self.P + self.P.T) / 2.0
        return UpdateStatus.ACCEPTED

    def step(self, v: float, omega: float, dt: float,
             z: Optional[Sequence[float]] = None, *, captured_at: float | None = None) -> UpdateStatus:
        # un pas complet : roues puis cam
        self.predict(v, omega, dt)
        return self.update(z, captured_at=captured_at)
