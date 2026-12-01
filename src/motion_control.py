"""
motion_control_v1.py - motion control Thymio (Mamoun)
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

THYMIO_SPEED_TO_MM_S = 0.338   # [CALIBRÉ] feuille de la piste, calibrate.py x3 (0.338 / 0.333 / 0.342 -> moyenne), 0.312 sur parquet
THYMIO_WHEEL_BASE_MM = 95.0    # [CALIBRÉ] cheat sheet
THYMIO_TURN_FACTOR = 0.917     # [CALIBRÉ] calibrate.py x3 (0.920 / 0.927 / 0.903 -> moyenne) : le robot tourne ~8% de - que les roues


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
    v_min: float = 15.0                     # [À RÉGLER]
    omega_max: float = 1.5                  # [À RÉGLER] rad/s
    omega_min_rotate: float = 0.35          # [À RÉGLER] en dessous le robot bouge plus

    # gains, réglés en simu pr l'instant
    k_rho: float = 0.8                      # [À RÉGLER]
    k_alpha: float = 1.2                    # 2.5 -> 1.2 : avec le retard de la cam ça zigzaguait (simu : 9-13 inversions de cap/m -> 2.5)
    k_rotate: float = 2.0                   # [À RÉGLER]

    accel_max: float = 150.0                # [À RÉGLER] mm/s^2, anti à-coups
    ang_accel_max: float = 8.0              # 4 -> 8 rad/s^2 : le limiteur ajoutait du retard sur omega, + d'oscillations

    # seuils
    rotate_enter: float = math.radians(60)  # [À RÉGLER]
    rotate_exit: float = math.radians(15)   # [À RÉGLER]
    waypoint_radius: float = 25.0           # [À RÉGLER] mm
    goal_radius: float = 10.0               # [À CONFIRMER - VISION] dépend de la précision cam
    sharp_corner: float = math.radians(45)  # [À RÉGLER] ralentit avant si virage > ça


class Mode(Enum):
    IDLE = "idle"
    ROTATE = "rotate"
    TRACK = "track"
    OVERRIDE = "override"    # nav a la main (évitement)
    FINISHED = "finished"
    WAIT_POSE = "wait_pose"  # pas de pose -> stop


@dataclass
class MotionCommand:
    left: int                # motor.left.target
    right: int               # motor.right.target
    mode: Mode
    waypoint_index: int
    waypoint_reached: bool = False


class RateLimiter:
    # limite la variation de vitesse entre 2 pas
    # ex avec 150 mm/s^2 et dt=0.1 -> max 15 mm/s de diff par pas
    def __init__(self, max_rate: float):
        self.max_rate, self.value = max_rate, 0.0   # value = vitesse appliquée en ce moment

    def step(self, target: float, dt: float) -> float:
        d = self.max_rate * dt                          # variation max autorisée
        self.value += clamp(target - self.value, -d, d) # on va vers la cible sans dépasser d
        return self.value

    def reset(self, value: float = 0.0) -> None:
        self.value = value


# ---------------- controleur ----------------

class MotionController:
    # usage : ctrl.set_path(waypoints) puis cmd = ctrl.step(pose, dt) toutes les 0.1s

    def __init__(self, config: Optional[MotionConfig] = None):
        self.cfg = config or MotionConfig()      # params par défaut si rien donné
        self._v = RateLimiter(self.cfg.accel_max)       # lissage de v
        self._w = RateLimiter(self.cfg.ang_accel_max)   # lissage de omega
        self.path: List[Point] = []              # waypoints
        self.index = 0                           # waypoint visé
        self.mode = Mode.IDLE
        self._segment_start: Optional[Point] = None   # début du segment, sert à voir si on a dépassé
        self._override: Optional[Tuple[float, float]] = None   # (v, w) de la nav ou None
        self._resync_pending = False             # True juste après un évitement
        self.final_is_goal = True                # le dernier point du path est le vrai but ?

    def set_path(self, waypoints: Sequence[Sequence[float]], final_is_goal: bool = True) -> None:
        # chemin en mm sans le point de départ
        # final_is_goal=False : le dernier point n'est qu'un waypoint intermédiaire donné par la nav
        #   -> pas de ralentissement et pas d'arrêt dessus, c'est la nav qui décide qd passer au suivant
        self.final_is_goal = final_is_goal
        self.path = [(float(p[0]), float(p[1])) for p in waypoints]
        self.index = 0                  # on repart du 1er
        self._segment_start = None      # fixé au prochain step
        self._override = None
        self.mode = Mode.TRACK if self.path else Mode.IDLE   # chemin vide -> rien à faire

    def set_override(self, v: float, omega: float) -> None:
        # appelé par la nav qd elle veut éviter un obstacle
        self._override = (float(v), float(omega))

    def clear_override(self) -> None:
        if self._override is not None:
            self._resync_pending = True     # on reprendra au waypoint le + proche
        self._override = None

    @property
    def finished(self) -> bool:
        return self.mode == Mode.FINISHED

    def step(self, pose: Optional[Pose], dt: float) -> MotionCommand:
        cfg = self.cfg

        if pose is None:            # sécurité
            self._v.reset()
            self._w.reset()
            return self._zero(Mode.WAIT_POSE)

        x, y, theta = pose[0], pose[1], wrap_angle(pose[2])

        # évitement en cours : on applique direct la commande de la nav
        if self._override is not None:
            if self.path:
                self.mode = Mode.OVERRIDE
            return self._output(*self._override, dt, Mode.OVERRIDE)

        # pas de chemin ou déjà arrivé -> moteurs à 0
        if self.mode in (Mode.IDLE, Mode.FINISHED):
            return self._zero(self.mode)

        if self._segment_start is None:     # 1er pas sur ce chemin
            self._segment_start = (x, y)
        if self._resync_pending:            # on sort d'un évitement
            self._resync(x, y)
            self._resync_pending = False
            self.mode = Mode.TRACK

        reached = self._advance_waypoints(x, y)
        if self.index >= len(self.path):    # fini
            self.mode = Mode.FINISHED
            self._v.reset()
            self._w.reset()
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
            v_ref = 0.0
            w_ref = clamp(cfg.k_rotate * alpha, -cfg.omega_max, cfg.omega_max)
            if abs(w_ref) < cfg.omega_min_rotate:      # trop lent -> le robot bougerait pas
                w_ref = math.copysign(cfg.omega_min_rotate, alpha)
        else:
            # avance + corrige le cap
            v_ref = cfg.v_cruise
            if self._must_slow_down():                 # but ou virage serré pas loin
                v_ref = min(v_ref, max(cfg.v_min, cfg.k_rho * rho))
            v_ref *= max(0.0, math.cos(alpha))         # mal orienté -> moins vite (0 si >= 90°)
            w_ref = clamp(cfg.k_alpha * alpha, -cfg.omega_max, cfg.omega_max)

        cmd = self._output(v_ref, w_ref, dt, self.mode)
        cmd.waypoint_reached = reached
        return cmd

    # (v, w) -> roues. renvoie juste (left, right), utilisé aussi direct par la nav (évitement)
    def unicycle_to_wheels(self, v: float, omega: float) -> Tuple[int, int]:
        left, right, _ = self._wheels_and_scale(v, omega)
        return left, right

    # pareil + le facteur de réduction. si ça sature on réduit les 2 roues pareil
    def _wheels_and_scale(self, v: float, omega: float) -> Tuple[int, int, float]:
        cfg = self.cfg
        if cfg.y_axis_down:         # repère image -> sens de rotation inversé
            omega = -omega
        half = omega / cfg.turn_factor * cfg.wheel_base_mm / 2.0   # diff de vitesse entre les roues (corrigée du glissement)
        left = (v - half) / cfg.speed_to_mm_s       # mm/s -> unités thymio
        right = (v + half) / cfg.speed_to_mm_s
        biggest = max(abs(left), abs(right))
        scale = 1.0 if biggest <= cfg.motor_limit else cfg.motor_limit / biggest
        return int(round(left * scale)), int(round(right * scale)), scale

    # roues mesurées -> (v, w), c'est l'odométrie pr le kalman
    def wheels_to_unicycle(self, left: float, right: float) -> Tuple[float, float]:
        cfg = self.cfg
        vl, vr = left * cfg.speed_to_mm_s, right * cfg.speed_to_mm_s   # unités thymio -> mm/s
        omega = (vr - vl) / cfg.wheel_base_mm * cfg.turn_factor        # formule odométrie du cours
        return (vl + vr) / 2.0, (-omega if cfg.y_axis_down else omega) # v = moyenne des 2 roues

    def _advance_waypoints(self, x: float, y: float) -> bool:
        # waypoint atteint ou dépassé -> suivant
        cfg, reached_any = self.cfg, False
        while self.index < len(self.path):      # while car on peut en valider plusieurs d'un coup
            wx, wy = self.path[self.index]
            final = self.index == len(self.path) - 1        # dernier = but
            if final and not self.final_is_goal:
                break                                       # pas le vrai but : la nav s'en occupe
            radius = cfg.goal_radius if final else cfg.waypoint_radius
            rho = math.hypot(wx - x, wy - y)
            reached = rho < radius                          # assez proche ?
            if not reached and self._segment_start is not None:
                # dépassé = projeté sur le segment après le waypoint
                sx, sy = self._segment_start
                seg_x, seg_y = wx - sx, wy - sy
                seg_len = math.hypot(seg_x, seg_y)
                if seg_len > 1e-6:
                    along = ((x - wx) * seg_x + (y - wy) * seg_y) / seg_len
                    reached = along > 0.0 and rho < (2.0 if final else 3.0) * radius
            if not reached:
                break
            self._segment_start = (wx, wy)      # le segment suivant part d'ici
            self.index += 1
            reached_any = True
        return reached_any

    def _resync(self, x: float, y: float) -> None:
        # après évitement
        if self.index < len(self.path):
            self.index = min(range(self.index, len(self.path)),
                             key=lambda i: math.hypot(self.path[i][0] - x, self.path[i][1] - y))
            self._segment_start = (x, y)

    def _must_slow_down(self) -> bool:
        # avant le but ou un virage serré
        if self.index >= len(self.path) - 1:
            return self.final_is_goal       # ralentit seulement si c'est le vrai but
        prev = self._segment_start or self.path[self.index]
        cur, nxt = self.path[self.index], self.path[self.index + 1]
        a_in = math.atan2(cur[1] - prev[1], cur[0] - prev[0])    # direction segment actuel
        a_out = math.atan2(nxt[1] - cur[1], nxt[0] - cur[0])     # direction segment suivant
        return abs(wrap_angle(a_out - a_in)) > self.cfg.sharp_corner

    def _output(self, v_ref: float, w_ref: float, dt: float, mode: Mode) -> MotionCommand:
        # lisse (v, w) puis convertit en consignes roues
        v = self._v.step(v_ref, dt)
        w = self._w.step(w_ref, dt)
        left, right, scale = self._wheels_and_scale(v, w)
        if scale < 1.0:     # roues bridées -> on garde la vitesse réellement appliquée
            self._v.reset(v * scale)
            self._w.reset(w * scale)
        return MotionCommand(left, right, mode, self.index)

    def _zero(self, mode: Mode) -> MotionCommand:
        return MotionCommand(0, 0, mode, self.index)


# ---------------- vrai thymio (tdmclient) ----------------

class ThymioDriver:
    VARIABLES = {"motor.left.target", "motor.right.target",
                 "motor.left.speed", "motor.right.speed", "prox.horizontal"}
    def __init__(self, node):
        self.node = node                    # le thymio (client.lock())

    async def start(self) -> None:
        # obligatoire sinon node.v.* pas mis à jour
        await self.node.wait_for_variables(self.VARIABLES)

    def measured_speeds(self) -> Tuple[int, int]:
        # vitesses mesurées des roues -> odométrie du kalman
        return self.node.v.motor.left.speed, self.node.v.motor.right.speed

    def prox(self) -> List[int]:
        # 0..4 = devant, gauche -> droite
        return list(self.node.v.prox.horizontal)

    async def apply(self, cmd: MotionCommand) -> None:
        await self.node.set_variables({"motor.left.target": [cmd.left],
                                       "motor.right.target": [cmd.right]})

    async def stop(self) -> None:
        # moteurs à 0
        await self.node.set_variables({"motor.left.target": [0], "motor.right.target": [0]})
