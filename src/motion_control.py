"""
motion_control_v1.py - motion control Thymio (Mamoun) - version de base
Suit les waypoints de la nav à partir de la pose du Kalman -> consignes moteurs.
2 modes : ROTATE (tourne sur place si alpha > 60°) / TRACK (avance + corrige le cap).
Unités : mm, rad. Repère x droite, y haut.
Tags : [CALIBRÉ] [À CONFIRMER - SOL] [À CONFIRMER - VISION] [À RÉGLER]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple

Pose = Tuple[float, float, float]    # x, y, theta
Point = Tuple[float, float]


# ---------------- constantes Thymio ----------------

THYMIO_SPEED_TO_MM_S = 0.312   # [À CONFIRMER - SOL] mesuré sur parquet (62cm en 10s à 200), cheat sheet dit 0.4
                               # refaire sur la piste : 0.312 * D_reelle / D_estimee
THYMIO_WHEEL_BASE_MM = 95.0    # [CALIBRÉ] cheat sheet
THYMIO_TURN_FACTOR = 1.0       # [À CONFIRMER - SOL] glissement en rotation, faire un 360 et mesurer -> A/360


def wrap_angle(angle: float) -> float:
    # ramène dans [-pi, pi)
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class MotionConfig:
    # robot
    speed_to_mm_s: float = THYMIO_SPEED_TO_MM_S
    wheel_base_mm: float = THYMIO_WHEEL_BASE_MM
    turn_factor: float = THYMIO_TURN_FACTOR
    motor_limit: int = 300                  # [À RÉGLER] max 500 mais on garde de la marge
    y_axis_down: bool = False               # [À CONFIRMER - VISION] si y de la cam vers le bas

    # vitesses
    v_cruise: float = 70.0                  # [À RÉGLER] mm/s
    v_min: float = 15.0                     # [À RÉGLER] vitesse mini en arrivant au but
    omega_max: float = 1.5                  # [À RÉGLER] rad/s
    omega_min_rotate: float = 0.35          # [À RÉGLER] en dessous le robot bouge plus

    # gains, réglés en simu pr l'instant
    k_rho: float = 0.8                      # [À RÉGLER] ralentissement près du but
    k_alpha: float = 2.5                    # [À RÉGLER] correction de cap
    k_rotate: float = 2.0                   # [À RÉGLER] rotation sur place

    # seuils
    rotate_enter: float = math.radians(60)  # [À RÉGLER]
    rotate_exit: float = math.radians(15)   # [À RÉGLER]
    waypoint_radius: float = 25.0           # [À RÉGLER] mm
    goal_radius: float = 10.0               # [À CONFIRMER - VISION] dépend de la précision cam


class Mode(Enum):
    IDLE = "idle"
    ROTATE = "rotate"
    TRACK = "track"
    FINISHED = "finished"
    WAIT_POSE = "wait_pose"  # pas de pose -> stop


@dataclass
class MotionCommand:
    left: int                # motor.left.target
    right: int               # motor.right.target
    mode: Mode
    waypoint_index: int
    waypoint_reached: bool = False


# ---------------- controleur ----------------

class MotionController:
    # usage : ctrl.set_path(waypoints) puis cmd = ctrl.step(pose, dt) toutes les 0.1s

    def __init__(self, config: Optional[MotionConfig] = None):
        self.cfg = config or MotionConfig()      # params par défaut si rien donné
        self.path: List[Point] = []              # waypoints
        self.index = 0                           # waypoint visé
        self.mode = Mode.IDLE

    def set_path(self, waypoints: Sequence[Sequence[float]]) -> None:
        # chemin en mm sans le point de départ
        self.path = [(float(p[0]), float(p[1])) for p in waypoints]
        self.index = 0                  # on repart du 1er
        self.mode = Mode.TRACK if self.path else Mode.IDLE   # chemin vide -> rien à faire

    @property
    def finished(self) -> bool:
        return self.mode == Mode.FINISHED

    def step(self, pose: Optional[Pose], dt: float) -> MotionCommand:
        cfg = self.cfg

        if pose is None:            # sécurité
            return self._zero(Mode.WAIT_POSE)

        # pas de chemin ou déjà arrivé -> moteurs à 0
        if self.mode in (Mode.IDLE, Mode.FINISHED):
            return self._zero(self.mode)

        x, y, theta = pose[0], pose[1], wrap_angle(pose[2])

        # waypoint atteint -> suivant
        reached = False
        while self.index < len(self.path):
            wx, wy = self.path[self.index]
            final = self.index == len(self.path) - 1        # dernier = but
            radius = cfg.goal_radius if final else cfg.waypoint_radius
            if math.hypot(wx - x, wy - y) >= radius:
                break
            self.index += 1
            reached = True

        if self.index >= len(self.path):    # fini
            self.mode = Mode.FINISHED
            cmd = self._zero(Mode.FINISHED)
            cmd.waypoint_reached = reached
            return cmd

        # distance + angle jusqu'au waypoint visé
        wx, wy = self.path[self.index]
        rho = math.hypot(wx - x, wy - y)
        alpha = wrap_angle(math.atan2(wy - y, wx - x) - theta)   # >0 = à gauche

        # hystérésis 60/15 sinon ça oscille entre les 2 modes
        if self.mode == Mode.ROTATE:
            if abs(alpha) < cfg.rotate_exit:
                self.mode = Mode.TRACK
        elif abs(alpha) > cfg.rotate_enter:
            self.mode = Mode.ROTATE
        else:
            self.mode = Mode.TRACK

        if self.mode == Mode.ROTATE:
            # tourne sur place, omega proportionnel à l'erreur d'angle
            v = 0.0
            w = clamp(cfg.k_rotate * alpha, -cfg.omega_max, cfg.omega_max)
            if abs(w) < cfg.omega_min_rotate:      # trop lent -> le robot bougerait pas
                w = math.copysign(cfg.omega_min_rotate, alpha)
        else:
            # avance + corrige le cap
            v = cfg.v_cruise
            if self.index == len(self.path) - 1:   # on vise le but -> ralentit en approche
                v = min(v, max(cfg.v_min, cfg.k_rho * rho))
            v *= max(0.0, math.cos(alpha))         # mal orienté -> moins vite
            w = clamp(cfg.k_alpha * alpha, -cfg.omega_max, cfg.omega_max)

        left, right = self.unicycle_to_wheels(v, w)
        return MotionCommand(left, right, self.mode, self.index, reached)

    # (v, w) -> roues. si ça sature on réduit les 2 roues pareil
    def unicycle_to_wheels(self, v: float, omega: float) -> Tuple[int, int]:
        cfg = self.cfg
        if cfg.y_axis_down:         # repère image -> sens de rotation inversé
            omega = -omega
        half = omega / cfg.turn_factor * cfg.wheel_base_mm / 2.0   # diff de vitesse entre les roues
        left = (v - half) / cfg.speed_to_mm_s       # mm/s -> unités thymio
        right = (v + half) / cfg.speed_to_mm_s
        biggest = max(abs(left), abs(right))
        scale = 1.0 if biggest <= cfg.motor_limit else cfg.motor_limit / biggest
        return int(round(left * scale)), int(round(right * scale))

    # roues mesurées -> (v, w), c'est l'odométrie pr le kalman
    def wheels_to_unicycle(self, left: float, right: float) -> Tuple[float, float]:
        cfg = self.cfg
        vl, vr = left * cfg.speed_to_mm_s, right * cfg.speed_to_mm_s   # unités thymio -> mm/s
        omega = (vr - vl) / cfg.wheel_base_mm * cfg.turn_factor        # formule odométrie du cours
        return (vl + vr) / 2.0, (-omega if cfg.y_axis_down else omega) # v = moyenne des 2 roues

    def _zero(self, mode: Mode) -> MotionCommand:
        return MotionCommand(0, 0, mode, self.index)


# ---------------- vrai thymio (tdmclient) ----------------

class ThymioDriver:
    VARIABLES = {"motor.left.target", "motor.right.target",
                 "motor.left.speed", "motor.right.speed"}

    def __init__(self, node):
        self.node = node                    # le thymio (client.lock())

    async def start(self) -> None:
        # obligatoire sinon node.v.* pas mis à jour
        await self.node.wait_for_variables(self.VARIABLES)

    def measured_speeds(self) -> Tuple[int, int]:
        # vitesses mesurées des roues -> odométrie du kalman
        return self.node.v.motor.left.speed, self.node.v.motor.right.speed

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
