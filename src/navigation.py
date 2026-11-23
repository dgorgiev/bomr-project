"""Navigation globale du Thymio (grille en pixels).

La vision fournit un map binaire rectangulaire vu du dessus, corrigé
de la perspective. Un pixel de la map correspond à une case. 0 indique
une case libre et 1 un obstacle. Si la vision produit un masque 0/255,
elle doit le normaliser en 0/1 avant l'appel.

La localisation fournit le départ (x, y) dans la map. La vision
fournit le but dans le même repère. L'origine est en haut à gauche,
x augmente vers la droite et y vers le bas. La lecture est grille[y][x].
Les positions fournies doivent être des indices entiers de pixels.
"""

from collections.abc import Iterator, Sequence
from heapq import heappop, heappush
from math import ceil, inf
from operator import index


Grid = Sequence[Sequence[int]]
Cell = tuple[int, int]

# Valeurs d'essai, à remplacer par nos mesures avant de rouler.
# Échelle : 0,002 m/px = 5 px/cm. Mesurer une distance connue dans
# le masque corrigé, suivant x et y, pour vérifier l'échelle.
DEFAULT_RESOLUTION_M = 0.002
# Rayon : 8 cm à titre indicatif. Mesurer la plus grande distance
# entre le point suivi par la localisation et le bord du robot.
DEFAULT_ROBOT_RADIUS_M = 0.08
# Marge : commencer à 2 cm. Mesurer l'erreur de localisation et
# l'écart de suivi, surtout dans les virages et les passages étroits.
DEFAULT_SAFETY_MARGIN_M = 0.02


def _grid_shape(grid: Grid) -> tuple[int, int]:
    """Vérifier le masque et renvoyer (largeur, hauteur)."""
    error = "La grille doit être rectangulaire et non vide."
    try:
        height = len(grid)
        width = len(grid[0]) if height else 0
        rectangular = width > 0 and all(len(row) == width for row in grid)
    except TypeError:
        raise ValueError(error) from None
    if not rectangular:
        raise ValueError(error)
    if any(value not in (0, 1) for row in grid for value in row):
        raise ValueError("La grille doit contenir uniquement 0 et 1.")
    return width, height


def prepare_map(
    raw_grid: Grid,
    *,
    resolution_m: float = DEFAULT_RESOLUTION_M,
    robot_radius_m: float = DEFAULT_ROBOT_RADIUS_M,
    safety_margin_m: float = DEFAULT_SAFETY_MARGIN_M,
) -> list[list[int]]:
    """Produire une grille où chaque case interdite bloque le centre du robot.

    Le modèle entoure le robot par un disque, puis utilise une fenêtre
    carrée qui contient ce disque. Cette approximation ajoute de la
    marge dans les diagonales et peut fermer certains passages.

    Les réglages sont fixés par l'équipe. La résolution doit être finie
    et strictement positive. Le rayon et la marge doivent être finis et
    positifs ou nuls.
    """
    width, height = _grid_shape(raw_grid)

    # On arrondit vers le haut pour garder au moins le dégagement demandé.
    clearance_px = (robot_radius_m + safety_margin_m) / resolution_m
    if clearance_px >= min(width, height):
        return [[1] * width for _ in range(height)]
    padding = ceil(clearance_px)
    if padding == 0:
        return [[int(value) for value in row] for row in raw_grid]

    # La bande située à moins de padding pixels du bord reste interdite.
    # On crée une nouvelle matrice pour conserver le masque brut intact.
    planning_grid = [[1] * width for _ in range(height)]
    if 2 * padding >= min(width, height):
        return planning_grid

    # sums[y][x] compte les obstacles avant la ligne y et la colonne x.
    # La ligne et la colonne de zéros simplifient les calculs aux bords.
    # Ces sommes cumulées évitent de parcourir un carré entier par pixel.
    sums = [[0] * (width + 1) for _ in range(height + 1)]
    for y, raw_row in enumerate(raw_grid):
        row_total = 0
        previous_row = sums[y]
        current_row = sums[y + 1]
        for x, value in enumerate(raw_row, start=1):
            row_total += int(value)
            current_row[x] = previous_row[x] + row_total

    for y in range(padding, height - padding):
        top = sums[y - padding]
        bottom = sums[y + padding + 1]
        for x in range(padding, width - padding):
            left = x - padding
            right = x + padding + 1
            # On compte les obstacles du carré centré sur (x, y).
            # Les deux bandes extérieures sont retirées, puis leur
            # intersection est rajoutée car elle a été retirée deux fois.
            obstacle_count = bottom[right] - top[right] - bottom[left] + top[left]
            planning_grid[y][x] = int(obstacle_count > 0)

    return planning_grid


def _require_free_cell(grid: Grid, cell: Cell, name: str) -> Cell:
    """Vérifier les coordonnées avant d'indexer la matrice."""
    try:
        x, y = cell
        x, y = index(x), index(y)
    except (TypeError, ValueError):
        raise ValueError(f"{name} doit être un point (x, y) en pixels entiers.") from None

    # Python accepte les indices négatifs. Il faut donc les rejeter ici.
    if not (0 <= y < len(grid) and 0 <= x < len(grid[0])):
        raise ValueError(f"{name} {(x, y)} est hors de la grille.")
    if grid[y][x] == 1:
        raise ValueError(f"{name} {(x, y)} est dans une case interdite.")
    return x, y


def _free_neighbors(planning_grid: Grid, cell: Cell) -> Iterator[Cell]:
    """Parcourir les quatre voisins libres, chacun à un coût de 1."""
    x, y = cell
    width, height = len(planning_grid[0]), len(planning_grid)
    for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        nx, ny = x + dx, y + dy
        if 0 <= nx < width and 0 <= ny < height and planning_grid[ny][nx] == 0:
            yield nx, ny


def _manhattan_distance(cell: Cell, goal_cell: Cell) -> int:
    """Estimer le nombre de pas restants sur une grille sans obstacles."""
    x, y = cell
    goal_x, goal_y = goal_cell
    return abs(goal_x - x) + abs(goal_y - y)


def _reconstruct_path(came_from: dict[Cell, Cell], goal_cell: Cell) -> list[Cell]:
    """Suivre les parents du but vers le départ, puis inverser la liste."""
    path = [goal_cell]
    while path[-1] in came_from:
        path.append(came_from[path[-1]])
    path.reverse()
    return path


def astar(planning_grid: Grid, start_cell: Cell, goal_cell: Cell) -> list[Cell] | None:
    """Renvoyer le plus court chemin en pixels, départ et but inclus.

    Un départ ou un but invalide lève ValueError. Deux cases libres
    sans chemin entre elles donnent None.
    """
    _grid_shape(planning_grid)
    return _astar_on_valid_grid(planning_grid, start_cell, goal_cell)


def _astar_on_valid_grid(
    planning_grid: Grid, start_cell: Cell, goal_cell: Cell
) -> list[Cell] | None:
    """Chercher sur une grille 0/1 rectangulaire déjà vérifiée."""
    start = _require_free_cell(planning_grid, start_cell, "Le départ")
    goal = _require_free_cell(planning_grid, goal_cell, "Le but")

    # g_score : meilleur coût connu depuis le départ.
    # came_from : parent de chaque case sur son meilleur chemin connu.
    g_score = {start: 0}
    came_from: dict[Cell, Cell] = {}

    # La file trie d'abord par f = g + h. À f égal, le plus petit h
    # donne la priorité au candidat estimé le plus proche du but.
    start_h = _manhattan_distance(start, goal)
    frontier = [(start_h, start_h, 0, start)]

    while frontier:
        _, _, current_g, current = heappop(frontier)
        # Si un meilleur chemin a été trouvé après l'ajout de cette
        # entrée, l'ancienne priorité est devenue obsolète.
        if current_g != g_score[current]:
            continue
        # On termine quand le but est retiré de la file de priorité.
        if current == goal:
            return _reconstruct_path(came_from, goal)

        for neighbor in _free_neighbors(planning_grid, current):
            candidate_g = current_g + 1
            if candidate_g < g_score.get(neighbor, inf):
                g_score[neighbor] = candidate_g
                came_from[neighbor] = current
                h = _manhattan_distance(neighbor, goal)
                heappush(frontier, (candidate_g + h, h, candidate_g, neighbor))

    # La file est vide : aucune case accessible restante à explorer.
    return None


def _path_to_waypoints(path: list[Cell]) -> list[Cell]:
    """Garder les changements de direction et le but."""
    waypoints = []
    for i in range(1, len(path) - 1):
        previous_x, previous_y = path[i - 1]
        x, y = path[i]
        next_x, next_y = path[i + 1]
        incoming = (x - previous_x, y - previous_y)
        outgoing = (next_x - x, next_y - y)
        # Enlever un pixel aligné garde le même segment. Aux virages,
        # on conserve le point pour éviter de tracer un raccourci.
        if incoming != outgoing:
            waypoints.append(path[i])
    waypoints.append(path[-1])
    return waypoints


def plan_global_path(
    raw_grid: Grid,
    start_xy: Cell,
    goal_xy: Cell,
    *,
    resolution_m: float = DEFAULT_RESOLUTION_M,
    robot_radius_m: float = DEFAULT_ROBOT_RADIUS_M,
    safety_margin_m: float = DEFAULT_SAFETY_MARGIN_M,
) -> list[Cell] | None:
    """Renvoyer les points à suivre en pixels pour le contrôle moteur.

    Le départ est omis de la liste des points à suivre, sauf quand il
    est aussi le but. Aucun chemin donne None. Un masque ou un point
    invalide lève ValueError.
    """
    planning_grid = prepare_map(
        raw_grid,
        resolution_m=resolution_m,
        robot_radius_m=robot_radius_m,
        safety_margin_m=safety_margin_m,
    )
    # prepare_map a déjà vérifié le masque brut et produit une grille 0/1.
    path = _astar_on_valid_grid(planning_grid, start_xy, goal_xy)
    if path is None:
        return None
    return _path_to_waypoints(path)


# Essais à faire avec le robot :
# - Échelle : vérifier le nombre de pixels sur plusieurs distances
#   mesurées dans le masque, au centre et près des bords.
# - Rayon : inclure toute partie qui dépasse, depuis le point suivi.
# - Marge : tester plusieurs valeurs après avoir mesuré les écarts du
#   robot. Vérifier qu'il passe dans les couloirs et garde sa distance
#   aux obstacles dans les virages, à la vitesse de démonstration.
