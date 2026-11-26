"""
motion_control.py - motion control Thymio (Mamoun)
Suit les waypoints de la nav à partir de la pose du Kalman -> consignes moteurs.
2 modes : ROTATE (tourne sur place si alpha > 60°) / TRACK (avance + corrige le cap).
Unités : mm, rad. Repère x droite, y haut.
Tags : [CALIBRÉ] [À CONFIRMER - SOL] [À CONFIRMER - VISION] [À RÉGLER]
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Sequence, Tuple

Pose = Tuple[float, float, float]    # x, y, theta
Point = Tuple[float, float]
LOG = logging.getLogger(__name__)


# ---------------- constantes Thymio ----------------

THYMIO_SPEED_TO_MM_S = 0.312   # [À CONFIRMER - SOL] mesuré sur parquet (62cm en 10s à 200), cheat sheet dit 0.4
                               # refaire sur la piste : 0.312 * D_reelle / D_estimee
THYMIO_WHEEL_BASE_MM = 95.0    # [CALIBRÉ] cheat sheet
THYMIO_TURN_FACTOR = 1.0       # [À CONFIRMER - SOL] glissement en rotation, faire un 360 et mesurer -> A/360
WAYPOINT_TOLERANCE_MM = 5.0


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
    k_alpha: float = 2.5                    # [À RÉGLER]
    k_rotate: float = 2.0                   # [À RÉGLER]

    accel_max: float = 150.0                # [À RÉGLER] mm/s^2, anti à-coups
    ang_accel_max: float = 4.0              # [À RÉGLER]

    # seuils
    rotate_enter: float = math.radians(60)  # [À RÉGLER]
    rotate_exit: float = math.radians(15)   # [À RÉGLER]
    waypoint_radius: float = WAYPOINT_TOLERANCE_MM
    goal_radius: float = WAYPOINT_TOLERANCE_MM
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
        d = self.max_rate * max(dt, 0.0)                 # variation max autorisée
        self.value += clamp(target - self.value, -d, d) # on va vers la cible sans dépasser d
        return self.value

    def reset(self, value: float = 0.0) -> None:
        self.value = value


# ---------------- controleur ----------------

class MotionController:
    # usage : ctrl.set_path(waypoints) puis cmd = ctrl.step(pose, dt) toutes les 0.1s

    def __init__(self, config: Optional[MotionConfig] = None, *, manage_waypoints: bool = True):
        self.cfg = config or MotionConfig()      # params par défaut si rien donné
        self._manage_waypoints = manage_waypoints
        self._v = RateLimiter(self.cfg.accel_max)       # lissage de v
        self._w = RateLimiter(self.cfg.ang_accel_max)   # lissage de omega
        self.path: List[Point] = []              # waypoints
        self.index = 0                           # waypoint visé
        self.mode = Mode.IDLE
        self._segment_start: Optional[Point] = None   # début du segment pour calculer le virage suivant
        self._override: Optional[Tuple[float, float]] = None   # (v, w) de la nav ou None
        self._limit_override = True
        self._resync_pending = False             # True juste après un évitement
        self.final_is_goal = True                # le dernier point du path est le vrai but ?
        self._following_waypoint: Optional[Point] = None

    def set_path(
        self, waypoints: Sequence[Sequence[float]], final_is_goal: bool = True, *,
        following_waypoint: Optional[Point] = None,
    ) -> None:
        # chemin en mm sans le point de départ
        # final_is_goal=False : le dernier point n'est qu'un waypoint intermédiaire donné par la nav
        #   -> pas de ralentissement et pas d'arrêt dessus, c'est la nav qui décide qd passer au suivant
        self.final_is_goal = final_is_goal
        self._following_waypoint = following_waypoint
        self.path = [(float(p[0]), float(p[1])) for p in waypoints]
        self.index = 0                  # on repart du 1er
        self._segment_start = None      # fixé au prochain step
        self._override = None
        self._resync_pending = False
        self.mode = Mode.TRACK if self.path else Mode.IDLE   # chemin vide -> rien à faire

    def select_waypoint(self, index: int) -> None:
        """Track a waypoint that navigation selected on the loaded route."""
        if not 0 <= index < len(self.path):
            raise IndexError(f"Waypoint index {index} is outside the loaded route.")
        if index == self.index and self._override is None and not self._resync_pending:
            return

        self.index = index
        self._segment_start = None
        self._override = None
        self._resync_pending = False
        self.mode = Mode.TRACK

    def finish_path(self) -> None:
        """Record arrival at the route's goal and clear motion state."""
        self.reset_motion()
        self._resync_pending = False
        self.index = len(self.path)
        self.mode = Mode.FINISHED

    def set_override(self, v: float, omega: float, *, rate_limit: bool = True) -> None:
        # appelé par la nav qd elle veut éviter un obstacle
        self._override = (float(v), float(omega))
        self._limit_override = rate_limit

    def clear_override(self) -> None:
        if self._override is not None:
            self._resync_pending = True     # on reprendra au waypoint le + proche
        self._override = None

    def reset_motion(self) -> None:
        """Clear speed history when the caller has commanded an immediate stop."""
        self.clear_override()
        self._v.reset()
        self._w.reset()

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
            return self._output(*self._override, dt, Mode.OVERRIDE, rate_limit=self._limit_override)

        # pas de chemin ou déjà arrivé -> moteurs à 0
        if self.mode in (Mode.IDLE, Mode.FINISHED):
            return self._zero(self.mode)

        if self._segment_start is None:     # 1er pas sur ce chemin
            self._segment_start = (x, y)
        if self._resync_pending:            # on sort d'un évitement
            if self._manage_waypoints:
                self._resync(x, y)
            self._resync_pending = False
            self.mode = Mode.TRACK

        reached = self._manage_waypoints and self._advance_waypoints(x, y)
        if self.index >= len(self.path):    # fini
            self.finish_path()
            cmd = self._zero(Mode.FINISHED)
            cmd.waypoint_reached = reached
            return cmd

        # distance + angle jusqu'au waypoint visé
        wx, wy = self.path[self.index]
        rho = math.hypot(wx - x, wy - y)
        alpha = wrap_angle(math.atan2(wy - y, wx - x) - theta)   # >0 = à gauche

        # hystérésis 60/15 sinon ça oscille entre les 2 modes
        previous_mode = self.mode
        if self.mode == Mode.ROTATE:
            if abs(alpha) < cfg.rotate_exit:
                self.mode = Mode.TRACK
        elif abs(alpha) > cfg.rotate_enter:
            self.mode = Mode.ROTATE
        else:
            self.mode = Mode.TRACK

        if self.mode is not previous_mode:
            if self.mode is Mode.ROTATE:
                LOG.info(
                    "Turning %s in place. Heading error %+.1f° exceeds the %.1f° turn threshold.",
                    "left" if alpha > 0 else "right", math.degrees(alpha), math.degrees(cfg.rotate_enter),
                )
            else:
                LOG.info(
                    "Resuming forward tracking. Heading error %+.1f° is within the %.1f° alignment threshold.",
                    math.degrees(alpha), math.degrees(cfg.rotate_exit),
                )

        if self.mode == Mode.ROTATE:
            # tourne sur place, omega proportionnel à l'erreur d'angle
            self._v.reset()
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
        # waypoint atteint -> suivant
        cfg, reached_any = self.cfg, False
        while self.index < len(self.path):      # while car on peut en valider plusieurs d'un coup
            wx, wy = self.path[self.index]
            final = self.index == len(self.path) - 1        # dernier = but
            if final and not self.final_is_goal:
                break                                       # pas le vrai but : la nav s'en occupe
            radius = cfg.goal_radius if final else cfg.waypoint_radius
            if math.hypot(wx - x, wy - y) > radius:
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
        if self.index == len(self.path) - 1:
            if self.final_is_goal:
                return True
            nxt = self._following_waypoint
            if nxt is None:
                return False
        else:
            nxt = self.path[self.index + 1]
        prev = self._segment_start or self.path[self.index]
        cur = self.path[self.index]
        a_in = math.atan2(cur[1] - prev[1], cur[0] - prev[0])    # direction segment actuel
        a_out = math.atan2(nxt[1] - cur[1], nxt[0] - cur[0])     # direction segment suivant
        return abs(wrap_angle(a_out - a_in)) > self.cfg.sharp_corner

    def _output(
        self, v_ref: float, w_ref: float, dt: float, mode: Mode, *, rate_limit: bool = True,
    ) -> MotionCommand:
        # lisse (v, w) puis convertit en consignes roues
        v, w = v_ref, w_ref
        if rate_limit:
            v = self._v.step(v_ref, dt)
            w = self._w.step(w_ref, dt)
        left, right, scale = self._wheels_and_scale(v, w)
        if not rate_limit or scale < 1.0:  # garde la vitesse réellement appliquée
            self._v.reset(v * scale)
            self._w.reset(w * scale)
        return MotionCommand(left, right, mode, self.index)

    def _zero(self, mode: Mode) -> MotionCommand:
        return MotionCommand(0, 0, mode, self.index)


# ---------------- vrai thymio (tdmclient) ----------------

class ThymioDriver:
    VARIABLES = {"motor.left.target", "motor.right.target",
                 "motor.left.speed", "motor.right.speed"}
    PROXIMITY = "prox.horizontal"

    def __init__(self, node):
        self.node = node                    # le thymio (client.lock())

    async def start(self) -> None:
        # obligatoire sinon node.v.* pas mis à jour
        await self.node.wait_for_variables(self.VARIABLES)

    def measured_speeds(self) -> Tuple[int, int]:
        # vitesses mesurées des roues -> odométrie du kalman
        return self.node.v.motor.left.speed, self.node.v.motor.right.speed

    def prox(self) -> Optional[List[int]]:
        # 0..4 = devant, gauche -> droite
        return self.node.var.get(self.PROXIMITY)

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
