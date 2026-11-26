"""
kalman.py - EKF pour la pose du Thymio (Mamoun)
Fusion odométrie (roues) + caméra. Etat [x, y, theta].
cf. cours 7/8 slides 47-48. Ici Q = bruit mouvement, R = bruit cam (comme slides 42-46,
attention les slides 47-48 inversent Q et R).
+ rejet des mesures aberrantes (khi2) et détection kidnapping.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

import numpy as np

from .motion_control import THYMIO_SPEED_TO_MM_S, THYMIO_WHEEL_BASE_MM, Pose, wrap_angle


@dataclass
class KalmanConfig:
    # odométrie -> Q
    speed_to_mm_s: float = THYMIO_SPEED_TO_MM_S
    wheel_base_mm: float = THYMIO_WHEEL_BASE_MM
    wheel_speed_var: float = 50.0     # [CALIBRÉ] moyenne de 2 calibs (60 et 42)
    model_pos_var: float = 4.0        # [À RÉGLER] mm^2/s
    model_angle_var: float = 1e-3     # [À RÉGLER] rad^2/s

    # cam -> R
    cam_pos_std: float = 3.0          # [À CONFIRMER - VISION] mm
    cam_angle_std: float = 0.03       # [À CONFIRMER - VISION] rad (~1.7°)
                                      # -> robot immobile 10s sous la cam, écart-type de x, y, theta

    # P initiale
    init_pos_std: float = 10.0        # [À CONFIRMER - VISION]
    init_angle_std: float = 0.1       # [À CONFIRMER - VISION]

    gate_chi2: float = 16.27          # khi2 3 ddl 99.9%, pas toucher
    kidnap_rejects: int = 5           # [À RÉGLER] dépend de la fréquence cam


class UpdateStatus(Enum):
    NO_MEASUREMENT = "no_measurement"   # cam cachée
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    KIDNAPPED = "kidnapped"             # -> la nav doit replanifier


class PoseEKF:
    # usage : status = ekf.step(v, omega, dt, pose_cam ou None) puis ekf.pose

    def __init__(self, initial_pose: Pose, config: Optional[KalmanConfig] = None):
        self.cfg = config or KalmanConfig()
        c = self.cfg
        wheel_var = c.speed_to_mm_s ** 2 * c.wheel_speed_var     # en (mm/s)^2
        self.var_v = wheel_var / 2.0                             # v = (vl+vr)/2
        self.var_omega = 2.0 * wheel_var / c.wheel_base_mm ** 2  # w = (vr-vl)/L
        # R = bruit cam, diagonale (x, y, theta supposés indépendants)
        self.R = np.diag([c.cam_pos_std ** 2, c.cam_pos_std ** 2, c.cam_angle_std ** 2])
        self.reset(initial_pose)

    def reset(self, pose: Pose, P: Optional[np.ndarray] = None) -> None:
        # au départ ou après un kidnapping
        c = self.cfg
        self.x = np.array([pose[0], pose[1], wrap_angle(pose[2])], dtype=float)   # état
        self.P = P if P is not None else np.diag(                                 # incertitude
            [c.init_pos_std ** 2, c.init_pos_std ** 2, c.init_angle_std ** 2])
        self._rejects = 0       # nb de mesures rejetées d'affilée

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
        # Q = bruit roues + un peu de bruit en plus (glissement etc)
        Q = B @ np.diag([self.var_v, self.var_omega]) @ B.T
        Q += np.diag([self.cfg.model_pos_var, self.cfg.model_pos_var,
                      self.cfg.model_angle_var]) * dt
        self.P = F @ self.P @ F.T + Q      # l'incertitude augmente

    def update(self, z: Optional[Sequence[float]]) -> UpdateStatus:
        # étape 2 : correction avec la cam
        if z is None:
            return UpdateStatus.NO_MEASUREMENT     # cam cachée, on garde la prédiction
        z = np.asarray(z, dtype=float)
        innovation = z - self.x                     # écart mesure - prédiction
        innovation[2] = wrap_angle(innovation[2])   # pb à ±180° sinon
        S = self.P + self.R   # H = I
        S_inv = np.linalg.inv(S)

        d2 = float(innovation @ S_inv @ innovation)   # mahalanobis
        if d2 > self.cfg.gate_chi2:
            self._rejects += 1
            if self._rejects >= self.cfg.kidnap_rejects:
                # trop de rejets d'affilée = robot déplacé, on se recale sur la cam
                self.reset((z[0], z[1], z[2]), P=self.R.copy())
                return UpdateStatus.KIDNAPPED
            return UpdateStatus.REJECTED            # mesure isolée bizarre -> ignorée

        self._rejects = 0
        K = self.P @ S_inv                  # gain : confiance cam vs prédiction
        self.x = self.x + K @ innovation    # pose corrigée
        self.x[2] = wrap_angle(self.x[2])
        self.P = (np.eye(3) - K) @ self.P   # l'incertitude diminue
        self.P = (self.P + self.P.T) / 2.0   # reste symétrique
        return UpdateStatus.ACCEPTED

    def step(self, v: float, omega: float, dt: float,
             z: Optional[Sequence[float]] = None) -> UpdateStatus:
        # un pas complet : roues puis cam
        self.predict(v, omega, dt)
        return self.update(z)
