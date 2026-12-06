"""Figures and hardware-free experiments for the navigation section of report.ipynb."""
from math import atan2
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Patch, Polygon, Rectangle
import numpy as np

from main import Mission
from src import navigation as nav
from src.vision import Vision


NAVY, BLUE, RED = "#11385a", "#94b7ee", "#bb4035"
ORANGE, TEAL, GREY = "#b95609", "#007e70", "#65778b"


def show_grid(raw, grid, cfg):
    """Compare the camera mask with its square-padded collision grid."""
    colors = ListedColormap(["#fafaf6", BLUE, RED])
    height, width = raw.shape
    extent = np.array([-0.5, width - 0.5, height - 0.5, -0.5]) * cfg.resolution_m * 100
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), dpi=140)
    layers = [2 * raw, np.where(raw, 2, grid)]
    titles = ["A   Fixed obstacles from vision", "B   Collision grid for the robot centre"]
    for ax, layer, title in zip(axes, layers, titles):
        ax.imshow(layer, extent=extent, cmap=colors, vmin=0, vmax=2, interpolation="nearest")
        ax.set(xlabel="x (cm)", ylabel="y (cm)")
        ax.set_title(title, loc="left")
    axes[1].annotate("5 cm border", (2.5, 15), (11, 13), color=NAVY,
                     arrowprops=dict(arrowstyle="->", color=NAVY))
    axes[1].annotate("Square padding", (34, 38), (18, 49), color=NAVY,
                     arrowprops=dict(arrowstyle="->", color=NAVY))
    fig.legend(handles=[Patch(color=RED, label="Occupied"), Patch(color=BLUE, label="Buffer"),
                        Patch(facecolor="#fafaf6", edgecolor=GREY, label="Free")],
               loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    plt.show()


def show_search():
    """Show the diagonal rule and the cost multiplier used by A*."""
    fig, (allowed, blocked, cost) = plt.subplots(
        1, 3, figsize=(10.3, 3.6), dpi=140, gridspec_kw={"width_ratios": [1, 1, 1.9]})
    for ax, valid in [(allowed, True), (blocked, False)]:
        for x, y in [(0, 0), (1, 1), (0, 1), (1, 0)]:
            is_blocked = (x, y) == (1, 0) and not valid
            ax.add_patch(Rectangle((x, y), 1, 1, edgecolor=GREY,
                                   facecolor=BLUE if is_blocked else "#fafaf6"))
            if x != y:
                ax.text(x + .5, y + .5, "Free" if not is_blocked else "Blocked",
                        ha="center", va="center", fontsize=10, color=NAVY)
        ax.annotate("", (1.5, 1.5), (.5, .5),
                    arrowprops=dict(arrowstyle="-|>", lw=2.5, color=TEAL if valid else RED))
        ax.plot(.5, .5, "o", color=NAVY)
        if not valid:
            ax.plot(1, 1, "x", color=RED, markersize=12, markeredgewidth=3)
        ax.set(xlim=(-.05, 2.05), ylim=(-.05, 2.05), aspect="equal")
        ax.axis("off")
        ax.set_title("Allowed diagonal" if valid else "Corner cut", loc="left")
    pref_mm = nav.CENTER_PREF_M * 1000
    d = np.linspace(0, 1.5 * pref_mm, 180)
    relative_cost = 1 + nav.CENTER_WEIGHT * np.maximum(0, 1 - d / pref_mm)**2
    cost.plot(d, relative_cost, color=NAVY, lw=2.5)
    cost.fill_between(d, 1, relative_cost, color=BLUE, alpha=.45)
    for x, y in [(pref_mm / 2, 1 + nav.CENTER_WEIGHT / 4), (pref_mm, 1)]:
        cost.plot(x, y, "o", color=ORANGE)
        cost.annotate(f"{x:g} mm · {y:g}×", (x, y), xytext=(1, 10), textcoords="offset points")
    cost.set(xlim=(0, d[-1]), ylim=(0, 10), xlabel="Distance from blue zone (mm)",
             ylabel="Move cost / step length")
    cost.set_title("Cost of entering a free cell", loc="left")
    cost.grid(alpha=.18)
    fig.tight_layout(w_pad=1.3)
    plt.show()


def panel(ax, title):
    ax.set(xlim=(0, 10), ylim=(0, 8), aspect="equal")
    ax.axis("off")
    ax.set_title(title, loc="left")


def arrow(ax, start, end, color, style="-"):
    ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", lw=2, ls=style, color=color))


def show_sensors():
    """Illustrate detection, the two map probes and one possible detour."""
    fig = plt.figure(figsize=(11, 8.5), dpi=140, layout="constrained")
    rows = fig.add_gridspec(2, 2, height_ratios=(1, .9))
    robot = fig.add_subplot(rows[0, 0])
    probes = fig.add_subplot(rows[0, 1])
    path = fig.add_subplot(rows[1, :])
    for ax, title in ((robot, "A   Detect the cup"), (probes, "B   Test both sides on the map")):
        panel(ax, title)
        ax.set_ylim(0, 11)

    def cup(ax, x, y):
        ax.add_patch(Circle((x, y), 1, facecolor="#fff1df", edgecolor=ORANGE, lw=2))
        ax.text(x, y, "Cup", ha="center", va="center", color=ORANGE, weight="bold")

    def sensor(ax, x, y, i, color):
        ax.text(x, y, str(i), ha="center", va="center", color="white", weight="bold",
                bbox=dict(boxstyle="circle", facecolor=color, edgecolor="white"))

    body = [(2, 1.4), (8, 1.4), (8, 4.85), (7.1, 5.65), (6, 6.1),
            (5, 6.2), (4, 6.1), (2.9, 5.65), (2, 4.85)]
    robot.add_patch(Polygon(body, facecolor="#eff4fa", edgecolor=NAVY, lw=1.6))
    positions = [(2.18, 5), (3.5, 5.88), (5, 6.2), (6.5, 5.88), (7.82, 5),
                 (3.4, 1.4), (6.6, 1.4)]
    for i, (x, y) in enumerate(positions):
        color = GREY if i > 4 else ORANGE if i == 2 else NAVY
        sensor(robot, x, y, i, color)
    cup(robot, 5, 8.65)
    robot.plot([5, 5], [6.3, 7.65], ":", lw=2.5, color=ORANGE)
    arrow(robot, (5, 2.6), (5, 5.15), NAVY)
    robot.text(3.35, 3.15, "Left", ha="center", color=NAVY)
    robot.text(6.65, 3.15, "Right", ha="center", color=NAVY)
    robot.text(5, 10.25, "Absent from the map", ha="center", color=ORANGE)
    robot.text(5, .18, "Rear sensors unused", ha="center", color=GREY)

    origin = (5, 2.6)
    probes.add_patch(Rectangle((7.35, 4.7), 2.45, 2.6, color=BLUE))
    arrow(probes, origin, (5, 9), GREY, ":")
    arrow(probes, origin, (.9, 6.7), TEAL, "--")
    arrow(probes, origin, (9.1, 6.7), RED, "--")
    probes.plot(*origin, "o", color=NAVY, ms=9)
    probes.text(5, 9.4, "Heading", ha="center", color=GREY)
    probes.text(1.35, 7.75, "Clear", ha="center", color=TEAL, weight="bold")
    probes.text(8.4, 7.75, "Blocked", ha="center", color=RED, weight="bold")
    for x in (3.95, 6.05):
        probes.text(x, 5.35, "45°", ha="center", color=NAVY)
    probes.text(5, 1.15, "Dashed lines test for space", ha="center", color=NAVY)

    path.set(xlim=(.75, 11.85), ylim=(0, 6.55), aspect="equal")
    path.axis("off")
    path.set_title("C   Pivot in place, then drive straight", loc="left")
    # The robot pivots right and then back left at each axle position.
    cup_center = np.array([6.83, 2.54])
    cup_radius = 1.16
    stops = np.array([(2.1, 2.6), (4.15, 4.23), (6.2, 4.96), (8.25, 5.18), (10.55, 3.9)])
    exit_heading = np.deg2rad(-65)
    pose_scale = .19
    body_at_axle = (np.asarray(body) - (5, 2.5)) * pose_scale
    flank_offset = (np.asarray(positions[4]) - (5, 2.5)) * pose_scale

    def direction(angle):
        return np.array([np.cos(angle), np.sin(angle)])

    def rotation(angle):
        # The outline in A faces up. Rotate it to the direction of the straight leg.
        x, y = direction(angle - np.pi / 2)
        return np.array([[x, y], [-y, x]])

    def robot_at(axle, angle, checking=False):
        outline = body_at_axle @ rotation(angle) + axle
        color = GREY if checking else NAVY
        style = "--" if checking else "-"
        path.add_patch(Polygon(outline, facecolor="none" if checking else "#eff4fa",
                               edgecolor=color, ls=style, lw=1.5, zorder=4 if checking else 3))
        nose = axle + .64 * direction(angle)
        path.annotate("", nose, axle, arrowprops=dict(
            arrowstyle="-|>", color=color, linestyle=style), zorder=5)

    def pivot_arrow(axle, start, end, radius=.96, color=ORANGE, style="-"):
        angles = np.linspace(start, end, 20)
        arc = axle + radius * np.column_stack([np.cos(angles), np.sin(angles)])
        path.plot(*arc[:-3].T, color=color, ls=style, lw=1.8, zorder=6)
        path.annotate("", arc[-1], arc[-5],
                      arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8), zorder=6)

    # Continue past the last pivot so its corrected heading also leads to a straight leg.
    end = stops[-1] + 1.9 * direction(exit_heading)
    route = np.vstack([stops, end])
    legs = np.diff(route, axis=0)
    headings = np.arctan2(legs[:, 1], legs[:, 0])
    for start, end, heading in zip(route, route[1:], headings):
        unit = direction(heading)
        path.plot(*np.array([start, end]).T, color=TEAL, lw=1.6, zorder=1)
        arrow(path, start + .92 * unit, end - .45 * unit, TEAL)

    path.add_patch(Circle(cup_center, cup_radius, facecolor="#fff1df", edgecolor=ORANGE, lw=2))
    path.text(*cup_center, "Cup", ha="center", va="center", color=ORANGE, weight="bold")

    for i, axle in enumerate(stops):
        after = headings[i]
        incoming = headings[i - 1] if i else after
        check = min(incoming, after) - np.deg2rad(25)
        robot_at(axle, after)
        robot_at(axle, check, checking=True)
        pivot_arrow(axle, incoming, check, radius=1.24, color=GREY, style="--")
        pivot_arrow(axle, check, after)
        path.plot(*axle, "o", color=NAVY, ms=3, zorder=7)
        path.text(axle[0], axle[1] + .76, str(i + 1), ha="center", color=NAVY)

        # Trace the line of sight from sensor 4 in the dashed pose.
        flank = axle + flank_offset @ rotation(check)
        ray = flank - cup_center
        cup_edge = cup_center + cup_radius * ray / np.linalg.norm(ray)
        path.plot(*np.array([flank, cup_edge]).T, ":", color=ORANGE, lw=1.6, alpha=.62, zorder=2)
        path.plot(*flank, "o", color=ORANGE, ms=3.5, zorder=7)

    for x, style, color, label in (
        (1.05, "--", GREY, "Check right"),
        (4.58, "-", ORANGE, "Turn back left"),
        (8.61, "-", TEAL, "Drive straight"),
    ):
        path.plot([x, x + .54], [.34, .34], style, color=color, lw=1.6)
        path.text(x + .65, .34, label, va="center", color=color)
    plt.show()


def show_detour(cfg):
    """Illustrate a left correction and selection between two candidates."""
    fig, (move, join) = plt.subplots(1, 2, figsize=(10, 4.3), dpi=140)
    panel(move, "A   Two possible left corrections")
    p = np.array([1., 2.5])
    move.plot([1, 8], [2.5, 2.5], ":", color=GREY)
    move.text(6, 1.9, "Initial heading", color=GREY)
    for angle, color in [(15, NAVY), (cfg.close_side_turn_deg, ORANGE)]:
        rad = np.deg2rad(angle)
        tip = p + 6 * np.array([np.cos(rad), np.sin(rad)])
        arrow(move, p, tip, color)
        move.text(tip[0] + .12, tip[1], f"{angle:g}°", color=color, weight="bold")
    move.plot(*p, "o", color=NAVY)
    move.text(.6, 1.6, "Pivot here", color=NAVY)
    move.text(.6, 6.8, f"Sensor 4 ≥ {cfg.close_side_turn_threshold} · turn away", color=ORANGE)
    move.text(.6, 6.1, "Ordinary correction · maximum shown", color=NAVY)

    panel(join, "B   Which waypoint can we rejoin?")
    robot, first, second = (1.3, 1.6), (3.1, 6.1), (8.4, 6.1)
    join.add_patch(Rectangle((1.25, 3.1), 2, 1.7, color=BLUE))
    join.add_patch(Rectangle((1.8, 3.55), .85, .8, color=RED))
    join.plot([first[0], second[0]], [6.1, 6.1], "s--", color=GREY, ms=6)
    arrow(join, robot, first, NAVY, "--")
    arrow(join, robot, second, TEAL)
    join.plot(*robot, "o", color=NAVY)
    join.text(3.1, 6.8, "Skip W1", ha="center", color=RED, weight="bold")
    join.text(8.4, 6.8, "Try W2", ha="center", color=TEAL, weight="bold")
    join.text(1.3, .9, "Robot", ha="center", color=NAVY)
    join.text(6.8, 1.5, "Face W2 and check\nthe front sensors again.", ha="center", color=TEAL)
    fig.tight_layout()
    plt.show()


def settings():
    """Load the same navigation settings as the demo without opening any devices."""
    return Mission(Vision()).nav_config


def example_map(cfg):
    cm_per_px = cfg.resolution_m * 100
    # A circular obstacle and a bar force a detour on a 72 × 60 cm map.
    y, x = np.indices((300, 360)) * cm_per_px
    disk = (x - 39)**2 + (y - 30)**2 <= 4**2
    bar = (x >= 46) & (abs(y - 30) <= 3)
    raw = (disk | bar).astype(np.uint8)
    start, goal = (285, 235), (280, 65)

    return raw, start, goal


def show_route(raw, start, goal, grid, waypoints, cfg):
    cm_per_px = cfg.resolution_m * 100
    assert waypoints and waypoints[-1] == goal
    legs = list(zip([start] + waypoints[:-1], waypoints))
    assert all(nav._segment_is_clear(a, b, grid) for a, b in legs)

    # Expose the pixel path before simplification. Both endpoints are already free.
    blocked = np.asarray(grid, dtype=bool)
    clearance = cv2.distanceTransform((~blocked).astype(np.uint8), cv2.DIST_L2, 5)
    preferred = nav.CENTER_PREF_M / cfg.resolution_m
    pixel_path = nav._center_astar(blocked, clearance, start, goal, preferred)

    # A constant clearance at the preference removes the penalty on the same grid.
    uniform = np.full_like(clearance, preferred)
    baseline = nav._center_astar(blocked, uniform, start, goal, preferred)
    colors = ListedColormap(["#fafaf6", "#94b7ee", "#bb4035"])
    layers = np.where(raw, 2, blocked.astype(int))
    height, width = layers.shape
    extent = np.array([-0.5, width - 0.5, height - 0.5, -0.5]) * cm_per_px
    path_cm = np.asarray(pixel_path) * cm_per_px
    baseline_cm = np.asarray(baseline) * cm_per_px
    route_cm = np.asarray([start] + waypoints) * cm_per_px

    fig, (arena, detail) = plt.subplots(1, 2, figsize=(10, 4.8), dpi=140)
    for ax in (arena, detail):
        ax.imshow(layers, cmap=colors, vmin=0, vmax=2, extent=extent, interpolation="nearest")
        ax.plot(*path_cm.T, color="#cc680a", lw=2.5, label="A* with 5 cm preference")
        ax.plot(*route_cm.T, "o-", color="#11385a", ms=5, lw=1.5, label="Waypoint route")
        ax.set(xlabel="x (cm)", ylabel="y (cm)")
    arena.plot(*baseline_cm.T, "--", color="#006d62", lw=1.7, label="A* distance only")
    for point, name in [(route_cm[0], "Start"), (route_cm[-1], "Goal")]:
        arena.annotate(name, point, xytext=(5, 5), textcoords="offset points")
    arena.add_patch(plt.Rectangle((23, 14), 12, 10, fill=False, ls="--", ec="#445468"))
    arena.set_title("A   Planned route", loc="left")
    detail.set(xlim=(23, 35), ylim=(24, 14))
    detail.set_title("B   Bend inside the dashed box", loc="left")
    paths, _ = arena.get_legend_handles_labels()
    zones = [Patch(color=colors(2), label="Fixed obstacle"), Patch(color=colors(1), label="Collision zone")]
    fig.legend(handles=zones + paths, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    plt.show()


def replay(step_navigation, cfg):
    """Show and check the local navigation decisions for a sequence of test inputs."""
    # Each row gives a test pose and the two right-front readings (indices 3 and 4).
    # The other sensors are zero. The target is east of the starting point.
    clear_grid = np.zeros((420, 420), dtype=int).tolist()
    test_route = [(300, 200), (350, 200)]
    test_state = nav.NavigationState()
    face_target = atan2(170 - 200, 300 - 155)
    test_inputs = [
        # x, y, heading (rad), inner right, outer right
        (100, 200, 0.00,    0,    0),  # Track normally.
        (105, 200, 0.00, 2300,    0),  # Pivot left.
        (105, 200, 0.55,    0, 2600),  # Object on the right.
        (123, 189, 0.55,    0,    0),
        (131, 184, 0.55,    0,    0),  # First return attempt.
        (131, 184, 0.00,    0, 2582),  # Abort the return.
        (143, 177, 0.44,    0,    0),
        (155, 170, 0.44,    0,    0),  # Retry beyond 40 mm.
        (155, 170, face_target, 0, 0), # Face the waypoint and check twice.
        (155, 170, face_target, 0, 0),
        (300, 200, face_target, 0, 0), # Supply a pose at the waypoint.
    ]
    print(f"Clear-grid replay. Route (px) {test_route}")
    print("Supplied poses show (x, y) in px and heading in rad.")
    print(f"Right IR 3/4 shown. Other readings are 0. Trigger ≥ {cfg.enter_threshold}.")
    print("Actions show a target (px) or speed (m/s) / turn (rad/s).")

    modes = []
    for step, (px, py, theta, inner, outer) in enumerate(test_inputs, start=1):
        sensor_values = [0, 0, 0, inner, outer, 0, 0]
        request = step_navigation(
            test_state, nav.PosePixels(px, py, theta), sensor_values,
            test_route, clear_grid, cfg, route_start=(100, 200)
        )
        mode = request.mode.name
        action = ""
        if request.waypoint_xy is not None:
            action = f" → {request.waypoint_xy}"
        elif request.velocity is not None:
            velocity = request.velocity
            action = f" → {velocity.forward_m_s:.2f}/{velocity.turn_rad_s:+.2f}"
        print(f"{step:02d} {mode:9} ({px}, {py}) {theta:+.2f} IR {inner}/{outer}{action}")
        if modes and modes[-1] == "REJOINDRE" and mode == "EVITER":
            print("    Return interrupted. Avoidance resumed.")
        if request.reason:
            print(f"    {request.reason}")
        if not modes or modes[-1] != mode:
            modes.append(mode)

    expected_modes = ["SUIVRE", "EVITER", "REJOINDRE", "EVITER", "REJOINDRE", "SUIVRE"]
    assert modes == expected_modes, f"Unexpected mode sequence: {modes}"
    assert test_state.detour is None and request.waypoint_xy == test_route[0], "Route following did not resume."
    print("Replay passed. Mode sequence matched and following resumed.")
    print(" → ".join(modes))
