"""
main_v1.py - boucle principale motion control + kalman (Mamoun) - version de base
Lancer : python main_v1.py  (Thymio Suite ouvert + robot connecté)
Stop : Ctrl+C, les moteurs se coupent.
Vision et nav pas encore branchées -> voir les [À REMPLACER].
Pour l'instant le robot fait juste un carré de 20cm en odométrie seule.
"""

from __future__ import annotations

import asyncio          # tdmclient marche en async
import math
import time             # pr mesurer le vrai dt
from typing import List, Optional, Tuple

from kalman_v1 import PoseEKF                                        # partie kalman
from motion_control_v1 import MotionController, Pose, ThymioDriver   # partie motion control

DT = 0.1            # [À RÉGLER] selon la fréquence de la cam

START_POSE: Pose = (0.0, 0.0, 0.0)   # [À REMPLACER - VISION]
GOAL = (0.0, 0.0)                    # [À REMPLACER - VISION]
FAKE_PATH = [(200.0, 0.0), (200.0, 200.0), (0.0, 200.0), (0.0, 0.0)]   # carré 20cm pr tester


# ---------------- vision (à remplacer) ----------------

def get_camera_pose() -> Optional[Pose]:
    # [À REMPLACER - VISION] (x_mm, y_mm, theta_rad) ou None si robot pas visible
    return None


def get_goal() -> Tuple[float, float]:
    # [À REMPLACER - VISION] (x_mm, y_mm)
    return GOAL


# ---------------- nav (à remplacer) ----------------

def plan_path(pose: Pose, goal: Tuple[float, float]) -> List[Tuple[float, float]]:
    # [À REMPLACER - NAVIGATION] liste de waypoints en mm, sans le départ, dernier = but
    return FAKE_PATH


# ---------------- boucle ----------------

async def run(node, client) -> None:
    # init
    robot = ThymioDriver(node)
    await robot.start()                 # abonnement aux capteurs

    ctrl = MotionController()
    camera_pose = get_camera_pose()     # pose de départ = cam si elle voit le robot, sinon START_POSE
    ekf = PoseEKF(camera_pose if camera_pose is not None else START_POSE)
    ctrl.set_path(plan_path(ekf.pose, get_goal()))   # chemin initial
    print(f"Départ {ekf.pose}, chemin : {ctrl.path}")

    t, t_prev, last_mode = 0.0, time.monotonic(), None   # t = temps depuis le départ
    try:
        while not ctrl.finished:        # un tour toutes les DT jusqu'au but
            now = time.monotonic()
            dt, t_prev = now - t_prev, now          # vrai dt, pas tjrs 0.1 pile

            # odométrie + cam -> kalman
            v, omega = ctrl.wheels_to_unicycle(*robot.measured_speeds())   # roues -> (v, w)
            ekf.step(v, omega, dt, get_camera_pose())                      # prédiction + correction
            pose = ekf.pose

            # motion control -> moteurs
            cmd = ctrl.step(pose, dt)
            await robot.apply(cmd)

            # print seulement qd ça change
            if cmd.mode != last_mode or cmd.waypoint_reached:
                extra = "  (waypoint atteint)" if cmd.waypoint_reached else ""
                print(f"t={t:5.1f}s  mode={cmd.mode.value:<9} waypoint={cmd.waypoint_index}  "
                      f"pose=({pose[0]:5.0f}, {pose[1]:5.0f}, {math.degrees(pose[2]):6.1f}°)  "
                      f"±{ekf.position_std:3.0f} mm{extra}")
                last_mode = cmd.mode

            await client.sleep(DT)      # attend + laisse tdmclient mettre à jour les capteurs
            t += dt
    finally:
        await robot.stop()      # dans tous les cas (fin, Ctrl+C, erreur)

    x, y, th = ekf.pose
    print(f"\nFin : but atteint = {ctrl.finished}, temps = {t:.1f} s, "
          f"pose estimée = ({x:.0f} mm, {y:.0f} mm, {math.degrees(th):.1f}°)")


async def main() -> None:
    from tdmclient import ClientAsync
    with ClientAsync() as client:               # connexion à Thymio Suite
        print("Recherche du Thymio...")
        with await client.lock() as node:       # on prend le contrôle du robot
            await run(node, client)


if __name__ == "__main__":
    asyncio.run(main())
