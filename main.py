

import pygame
import sys
import time
import math
import random
import heapq
import collections
from dataclasses import dataclass, field
from typing import List, Any

from entities    import Table, Customer, Robot, MENU, parse_order_text, OrderItem, is_busy_hour
from kitchen     import KitchenQueue
from data_loader import load_csv, get_knn_food_data, get_naive_bayes_data, get_kmeans_data
from ai_models   import KNNRecommender, NaiveBayesComplaintPredictor, KMeansClusterer

# ── Window / Grid constants ───────────────────────────────────
CELL       = 36
GRID_ROWS  = 16
GRID_COLS  = 22
GRID_W     = GRID_COLS * CELL      # 792
GRID_H     = GRID_ROWS * CELL      # 576
PANEL_W    = 760
INFO_H     = 52
WIN_W      = GRID_W + PANEL_W
WIN_H      = 980
FPS        = 12
MOVE_DELAY = 6

# Right panel geometry
PNL_X     = GRID_W + 4
PNL_W     = PANEL_W - 8
PNL_ALGO_H = 110    # Search algorithm stats panel (NEW)
PNL_KNN_H  = 270
PNL_NB_H   = 300
PNL_KM_H   = 260
PNL_GAP    = 4

EMPTY        = 0
WALL         = 1
TABLE_CELL   = 2
KITCHEN_CELL = 3

# ── Colours ───────────────────────────────────────────────────
C_BG          = ( 14,  14,  26)
C_FLOOR_A     = ( 32,  32,  48)
C_FLOOR_B     = ( 38,  38,  56)
C_WALL        = ( 52,  52,  72)
C_WALL_EDGE   = ( 36,  36,  54)
C_KITCHEN     = ( 20,  90,  42)
C_KITCHEN_BD  = (  0, 200, 100)
C_PANEL_BG    = ( 18,  18,  32)
C_PANEL_BD    = ( 45,  45,  70)
C_ACCENT      = (  0, 200, 200)
C_WHITE       = (230, 230, 245)
C_GRAY        = (130, 130, 160)
C_DARK        = ( 24,  24,  42)
C_BLACK       = (  0,   0,   0)
C_GOLD        = (255, 200,  50)
C_ORANGE      = (255, 145,  35)
C_RED         = (215,  55,  55)
C_GREEN       = ( 55, 200,  85)
C_YELLOW      = (250, 210,  40)
C_PURPLE      = (170,  90, 255)
C_BLUE        = ( 60, 140, 255)
C_BUSY        = (255, 115,  25)
C_ROBOT       = (  0, 215, 215)

# Table colours
C_TBL_EMPTY   = ( 60,  60,  95)
C_TBL_OCC     = ( 65, 125, 210)
C_TBL_WAIT    = (200, 130,  25)
C_TBL_UNHAPPY = (190,  45,  45)
C_TBL_VIP     = (145,  90, 235)
C_TBL_VIP_BAD = (175,  35,  75)

CLUSTER_COLORS = {
    "vip":     (180, 120, 255),
    "regular": ( 60, 180, 255),
    "atrisk":  (255,  80,  80),
}

# Algorithm highlight colours (visited / path)
ALGO_VISITED_COLORS = {
    "astar":      (50,  110, 190, 55),
    "bfs":        (50,  180, 100, 55),
    "dfs":        (180,  80, 180, 55),
    "bestfirst":  (190, 160,  30, 55),
}
ALGO_PATH_COLOR = (60, 200, 110, 100)

# ── Table / grid layout ───────────────────────────────────────
TABLE_DEFS = [
    (2,  4,  False), (2,  10, False), (2,  17, True),
    (6,  4,  False), (6,  10, False), (6,  17, True),
    (11, 6,  False), (11, 14, False),
]
KITCHEN_POS = (8, 1)
OBSTACLES   = [
    (4, 7),(4, 8),(4, 13),(4, 14),
    (1, 19),(2, 19),(3, 19),
    (9, 8),(9, 9),(9, 15),(9, 16),
    (12, 4),(13, 4),(12, 10),(13, 10),(12, 17),(13, 17),
    (7, 18),(5, 2),(6, 2),
]


# ── Bill snapshot ─────────────────────────────────────────────
@dataclass
class BillSnapshot:
    table_id:        str
    is_premium:      bool
    customer_name:   str
    orders:          List[Any]
    satisfaction:    int
    wait_minutes:    float
    complaint_count: int
    busy_hour:       bool


# ── Search algorithm stats (shown in panel) ───────────────────
@dataclass
class SearchStats:
    algorithm:      str = "A*"
    nodes_explored: int = 0
    path_length:    int = 0
    last_start:     str = "-"
    last_goal:      str = "-"


# ── Grid builder ──────────────────────────────────────────────
def build_grid(table_positions):
    grid = [[EMPTY] * GRID_COLS for _ in range(GRID_ROWS)]
    for c in range(GRID_COLS):
        grid[0][c] = grid[GRID_ROWS-1][c] = WALL
    for r in range(GRID_ROWS):
        grid[r][0] = grid[r][GRID_COLS-1] = WALL
    for (r, c) in OBSTACLES:
        if 0 < r < GRID_ROWS-1 and 0 < c < GRID_COLS-1:
            grid[r][c] = WALL
    kr, kc = KITCHEN_POS
    grid[kr][kc] = KITCHEN_CELL
    for (r, c) in table_positions:
        grid[r][c] = TABLE_CELL
    return grid


# ══════════════════════════════════════════════════════════════
#  SEARCH ALGORITHMS  — all 4 implemented here
# ══════════════════════════════════════════════════════════════

def _heuristic(a, b):
    """Manhattan distance — used by A* and Best First."""
    return abs(a[0]-b[0]) + abs(a[1]-b[1])


def _neighbors(grid, row, col):
    """Return walkable neighbours of a cell."""
    result = []
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
        nr, nc = row+dr, col+dc
        if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS:
            if grid[nr][nc] not in (WALL, TABLE_CELL):
                result.append((nr, nc))
    return result


def _reconstruct(came_from, start, goal):
    """Trace back path from goal to start."""
    path, c = [], goal
    while c != start:
        path.append(c)
        c = came_from[c]
    path.append(start)
    path.reverse()
    return path


def search_astar(grid, start, goal):
    """
    A* Search — uses g(n) + h(n).
    Expands fewest nodes because it balances cost + heuristic.
    Most efficient of the four algorithms.
    """
    open_set  = []
    heapq.heappush(open_set, (0, start))
    came_from = {start: None}
    g_score   = {start: 0}
    visited   = []

    while open_set:
        _, cur = heapq.heappop(open_set)
        visited.append(cur)
        if cur == goal:
            return _reconstruct(came_from, start, goal), visited
        for nb in _neighbors(grid, cur[0], cur[1]):
            ng = g_score[cur] + 1
            if nb not in g_score or ng < g_score[nb]:
                g_score[nb]   = ng
                came_from[nb] = cur
                f = ng + _heuristic(nb, goal)
                heapq.heappush(open_set, (f, nb))
    return [], visited


def search_bfs(grid, start, goal):
    """
    BFS — Breadth First Search.
    Explores layer by layer (rings outward).
    Guarantees shortest path. Explores many nodes.
    """
    queue     = collections.deque([start])
    came_from = {start: None}
    visited   = []

    while queue:
        cur = queue.popleft()
        visited.append(cur)
        if cur == goal:
            return _reconstruct(came_from, start, goal), visited
        for nb in _neighbors(grid, cur[0], cur[1]):
            if nb not in came_from:
                came_from[nb] = cur
                queue.append(nb)
    return [], visited


def search_dfs(grid, start, goal):
    """
    DFS — Depth First Search.
    Dives deep along one path before backtracking.
    Does NOT guarantee shortest path. Explores in long snaking lines.
    """
    stack     = [start]
    came_from = {start: None}
    visited   = []

    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.append(cur)
        if cur == goal:
            return _reconstruct(came_from, start, goal), visited
        for nb in _neighbors(grid, cur[0], cur[1]):
            if nb not in came_from:
                came_from[nb] = cur
                stack.append(nb)
    return [], visited


def search_bestfirst(grid, start, goal):
    """
    Best First Search — uses only h(n), ignores g(n).
    Greedy: always moves toward goal. Fast but not always optimal.
    """
    open_set  = []
    heapq.heappush(open_set, (_heuristic(start, goal), start))
    came_from = {start: None}
    visited   = []

    while open_set:
        _, cur = heapq.heappop(open_set)
        if cur in visited:
            continue
        visited.append(cur)
        if cur == goal:
            return _reconstruct(came_from, start, goal), visited
        for nb in _neighbors(grid, cur[0], cur[1]):
            if nb not in came_from:
                came_from[nb] = cur
                heapq.heappush(open_set, (_heuristic(nb, goal), nb))
    return [], visited


# Map algorithm name → function
SEARCH_FUNCTIONS = {
    "astar":     search_astar,
    "bfs":       search_bfs,
    "dfs":       search_dfs,
    "bestfirst": search_bestfirst,
}

ALGO_DISPLAY_NAMES = {
    "astar":     "A*  (g+h)",
    "bfs":       "BFS  (breadth-first)",
    "dfs":       "DFS  (depth-first)",
    "bestfirst": "Best First  (greedy h)",
}

ALGO_DESCRIPTIONS = {
    "astar":     "Optimal + fast. Uses cost + heuristic.",
    "bfs":       "Optimal. Expands rings outward. Slow.",
    "dfs":       "NOT optimal. Dives deep first. Erratic path.",
    "bestfirst": "Greedy. Fast but not always optimal.",
}


# ── Font wrapper ──────────────────────────────────────────────
class Fonts:
    def __init__(self):
        try:
            self.title  = pygame.font.SysFont("Segoe UI Emoji", 15, bold=True)
            self.normal = pygame.font.SysFont("Segoe UI Emoji", 13)
            self.small  = pygame.font.SysFont("Segoe UI Emoji", 11)
            self.micro  = pygame.font.SysFont("Segoe UI Emoji", 10)
        except Exception:
            self.title  = pygame.font.SysFont(None, 16, bold=True)
            self.normal = pygame.font.SysFont(None, 14)
            self.small  = pygame.font.SysFont(None, 12)
            self.micro  = pygame.font.SysFont(None, 11)

    def render(self, surf, text, color, x, y, style="normal", max_w=None):
        f = {"title": self.title, "normal": self.normal,
             "small": self.small, "micro": self.micro}.get(style, self.normal)
        lbl = f.render(str(text), True, color)
        if max_w and lbl.get_width() > max_w:
            while lbl.get_width() > max_w and len(text) > 2:
                text = text[:-1]
            lbl = f.render(str(text)+"…", True, color)
        surf.blit(lbl, (x, y))
        return lbl.get_height()


# ── Draw helpers ──────────────────────────────────────────────
def _panel_bg(surf, x, y, w, h, border_col):
    bg = pygame.Surface((w, h), pygame.SRCALPHA)
    bg.fill((18, 18, 34, 245))
    surf.blit(bg, (x, y))
    pygame.draw.rect(surf, border_col, pygame.Rect(x, y, w, h), 2)


def _hbar(surf, x, y, w, h, value, maxv, fill_col, bg_col=C_WALL):
    pygame.draw.rect(surf, bg_col, pygame.Rect(x, y, w, h))
    filled = int(w * min(value / max(maxv, 0.001), 1.0))
    if filled > 0:
        pygame.draw.rect(surf, fill_col, pygame.Rect(x, y, filled, h))
    pygame.draw.rect(surf, C_PANEL_BD, pygame.Rect(x, y, w, h), 1)


def draw_grid(surf, grid, visited_set, path_set, current_algo):
    """Draw the restaurant grid with exploration highlights."""
    visited_col = ALGO_VISITED_COLORS.get(current_algo, (50, 110, 190, 55))

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            x, y = c * CELL, r * CELL
            rect = pygame.Rect(x, y, CELL, CELL)
            cell = grid[r][c]

            if cell == WALL:
                pygame.draw.rect(surf, C_WALL, rect)
                pygame.draw.rect(surf, C_WALL_EDGE, rect, 1)
            elif cell == KITCHEN_CELL:
                pygame.draw.rect(surf, C_KITCHEN, rect)
                pygame.draw.rect(surf, C_KITCHEN_BD, rect, 2)
            else:
                col = C_FLOOR_A if (r+c) % 2 == 0 else C_FLOOR_B
                pygame.draw.rect(surf, col, rect)

                # Show explored nodes (algorithm working)
                if (r, c) in visited_set and cell == EMPTY:
                    s = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
                    s.fill(visited_col)
                    surf.blit(s, (x, y))

                # Show final path
                if (r, c) in path_set and cell != TABLE_CELL:
                    s = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
                    s.fill(ALGO_PATH_COLOR)
                    surf.blit(s, (x, y))

                pygame.draw.rect(surf, (24, 24, 40), rect, 1)


def draw_tables(surf, tables, fonts, kitchen_queue):
    for t in tables:
        x, y = t.col * CELL, t.row * CELL
        rect = pygame.Rect(x, y, CELL, CELL)

        if t.state == "empty":
            col = C_TBL_EMPTY
        elif t.is_premium:
            col = C_TBL_VIP_BAD if (t.customer and t.customer.mood == "unhappy") else C_TBL_VIP
        elif t.customer and t.customer.mood == "unhappy":
            col = C_TBL_UNHAPPY
        elif t.state in ("waiting", "serving"):
            col = C_TBL_WAIT
        else:
            col = C_TBL_OCC

        pygame.draw.rect(surf, col, rect)
        pygame.draw.rect(surf, C_GOLD if t.is_premium else C_BLACK, rect,
                         3 if t.is_premium else 1)
        fonts.render(surf, t.table_id, C_WHITE, x+3, y+3, "small")
        if t.is_premium:
            fonts.render(surf, "VIP", C_GOLD, x+3, y+CELL-13, "micro")

        if t.kmeans_color_key:
            dot_col = CLUSTER_COLORS.get(t.kmeans_color_key, C_GRAY)
            pygame.draw.circle(surf, dot_col, (x+CELL-6, y+7), 5)

        if t.customer:
            mood_icon = {"happy": "😊", "neutral": "😐", "unhappy": "😠"}.get(t.customer.mood, "😊")
            fonts.render(surf, mood_icon, C_WHITE, x+CELL-17, y+CELL-16, "micro")

            sat  = t.customer.satisfaction
            bw   = int((CELL-4) * sat / 100)
            bcol = C_GREEN if sat >= 70 else (C_YELLOW if sat >= 40 else C_RED)
            pygame.draw.rect(surf, C_DARK, pygame.Rect(x+2, y+CELL-5, CELL-4, 4))
            pygame.draw.rect(surf, bcol,  pygame.Rect(x+2, y+CELL-5, bw, 4))

            if t.nb_complaint_prob > 0.6:
                pygame.draw.circle(surf, C_RED,    (x+CELL-6, y+CELL-10), 4)
            elif t.nb_complaint_prob > 0.35:
                pygame.draw.circle(surf, C_ORANGE, (x+CELL-6, y+CELL-10), 3)

            if t.state == "waiting":
                ready   = kitchen_queue.get_ready_for_table(t.table_id)
                pending = kitchen_queue.get_pending_for_table(t.table_id)
                if ready:
                    fonts.render(surf, "RDY", C_GREEN, x+2, y+CELL//2+2, "micro")
                elif pending:
                    mn = min(kitchen_queue.time_remaining(o) for o in pending)
                    fonts.render(surf, f"{int(mn)}s", C_YELLOW, x+2, y+CELL//2+2, "micro")

            if t.wave_flag and t.state in ("occupied", "greeted", "ordering"):
                fonts.render(surf, "👋", C_YELLOW, x+2, y+CELL//2-6, "micro")
            if t.input_active:
                pygame.draw.rect(surf, C_YELLOW, rect, 3)

        if t.popup_text:
            _draw_popup(surf, fonts, t.popup_text, x-4, y-50, 230)
        if t.final_review and t.review_display_timer > 0:
            _draw_review_banner(surf, fonts, t)


def _draw_popup(surf, fonts, text, bx, by, max_w=210):
    by = max(by, 2)
    words, lines, cur = text.split(), [], ""
    for w in words:
        test = (cur+" "+w).strip()
        if fonts.normal.size(test)[0] > max_w-12:
            if cur: lines.append(cur)
            cur = w
        else:
            cur = test
    if cur: lines.append(cur)
    lh = fonts.small.get_height() + 2
    bh = len(lines)*lh + 8
    bw = min(max_w, max(fonts.small.size(l)[0] for l in lines)+14)
    bg = pygame.Surface((bw, bh), pygame.SRCALPHA)
    bg.fill((8, 8, 28, 220))
    surf.blit(bg, (bx, by))
    pygame.draw.rect(surf, C_ACCENT, pygame.Rect(bx, by, bw, bh), 1)
    for i, line in enumerate(lines):
        fonts.render(surf, line, C_WHITE, bx+6, by+4+i*lh, "small")


def _draw_review_banner(surf, fonts, table):
    rv = table.final_review
    x, y = table.col*CELL, table.row*CELL
    bw, bh = 190, 46
    bx = max(0, min(x-28, GRID_W-bw))
    by = max(0, y-54)
    bg = pygame.Surface((bw, bh), pygame.SRCALPHA)
    bg.fill((10, 10, 40, min(255, table.review_display_timer*3)))
    surf.blit(bg, (bx, by))
    pygame.draw.rect(surf, rv["border"], pygame.Rect(bx, by, bw, bh), 2)
    fonts.render(surf, rv["stars"],   rv["color"],   bx+5, by+3,  "small")
    fonts.render(surf, rv["text"],    C_WHITE,        bx+5, by+20, "micro")
    fonts.render(surf, rv["nb_line"], rv["nb_color"], bx+5, by+32, "micro")


def draw_kitchen_label(surf, fonts, kitchen_queue):
    kr, kc = KITCHEN_POS
    kx, ky = kc*CELL, kr*CELL
    level = kitchen_queue.load_level()
    hcol  = {"ok": C_GREEN, "busy": C_ORANGE, "overloaded": C_RED}[level]
    label = {"ok": "KITCHEN", "busy": "KITCHEN!", "overloaded": "OVERLOAD!"}[level]
    n     = kitchen_queue.total_active()
    fonts.render(surf, f"{label}({n})", hcol, kx+2, ky-15, "micro")


def draw_robot(surf, robot, fonts):
    x = robot.col * CELL + CELL//2
    y = robot.row * CELL + CELL//2
    bc = C_ROBOT if not robot.carrying else C_YELLOW
    pygame.draw.circle(surf, (0, 0, 0), (x+2, y+2), 14)
    pygame.draw.circle(surf, bc,        (x, y),      14)
    pygame.draw.circle(surf, C_BLACK,   (x, y),      14, 2)
    pygame.draw.circle(surf, C_BLACK,   (x-4, y-4),   3)
    pygame.draw.circle(surf, C_BLACK,   (x+4, y-4),   3)
    if robot.carrying:
        pygame.draw.rect(surf, C_GOLD, pygame.Rect(x-9, y-22, 18, 5))
        n = min(len(robot.carrying), 3)
        for fi in range(n):
            pygame.draw.circle(surf, C_ORANGE, (x-6+fi*6, y-20), 3)
    fonts.render(surf, robot.expression, C_WHITE, x-8, y-30, "small")


# ══════════════════════════════════════════════════════════════
#  PANEL 0 — SEARCH ALGORITHM VISUALIZER  (NEW PANEL)
# ══════════════════════════════════════════════════════════════

def draw_algo_buttons(surf, fonts, current_algo, x, y, w, h):
    """
    Shows 4 algorithm buttons + live stats.
    Returns list of (rect, algo_key) for click detection.
    """
    _panel_bg(surf, x, y, w, h, C_ACCENT)
    cx, cy = x+10, y+8

    fonts.render(surf, "▐ SEARCH ALGORITHM  —  SELECT & COMPARE", C_ACCENT, cx, cy, "title")
    cy += 20
    pygame.draw.line(surf, C_PANEL_BD, (x+6, cy), (x+w-6, cy))
    cy += 6

    # Draw 4 algorithm buttons
    btn_w   = (w - 20) // 4 - 4
    btn_h   = 26
    buttons = []
    bx      = cx

    for key in ["astar", "bfs", "dfs", "bestfirst"]:
        is_active = (key == current_algo)
        col_map   = {"astar": C_ACCENT, "bfs": C_GREEN, "dfs": C_PURPLE, "bestfirst": C_YELLOW}
        btn_col   = col_map[key]
        rect      = pygame.Rect(bx, cy, btn_w, btn_h)

        if is_active:
            pygame.draw.rect(surf, btn_col, rect)
            fonts.render(surf, ALGO_DISPLAY_NAMES[key].split("(")[0].strip(),
                         C_BLACK, bx+5, cy+7, "small")
        else:
            pygame.draw.rect(surf, C_DARK, rect)
            pygame.draw.rect(surf, btn_col, rect, 2)
            fonts.render(surf, ALGO_DISPLAY_NAMES[key].split("(")[0].strip(),
                         btn_col, bx+5, cy+7, "small")

        buttons.append((rect, key))
        bx += btn_w + 5

    return buttons


def draw_search_stats(surf, fonts, stats, current_algo, x, y, w, buttons_bottom_y):
    """Draw stats row below the buttons."""
    cy = buttons_bottom_y + 8

    col_map = {"astar": C_ACCENT, "bfs": C_GREEN, "dfs": C_PURPLE, "bestfirst": C_YELLOW}
    acol = col_map.get(current_algo, C_WHITE)

    # Algorithm description
    desc = ALGO_DESCRIPTIONS.get(current_algo, "")
    fonts.render(surf, desc, acol, x+10, cy, "small")
    cy += 16

    # Stats: nodes explored, path length, legend
    fonts.render(surf, f"Nodes Explored: {stats.nodes_explored}", C_WHITE, x+10, cy, "small")
    fonts.render(surf, f"Path Length: {stats.path_length}", C_WHITE, x+200, cy, "small")

    # Colour legend
    visited_col = ALGO_VISITED_COLORS.get(current_algo, (50, 110, 190, 55))
    pygame.draw.rect(surf, visited_col[:3], pygame.Rect(x+370, cy+2, 12, 10))
    fonts.render(surf, "= Explored", C_GRAY, x+385, cy, "small")
    pygame.draw.rect(surf, (60, 200, 110), pygame.Rect(x+480, cy+2, 12, 10))
    fonts.render(surf, "= Final Path", C_GRAY, x+495, cy, "small")


# ══════════════════════════════════════════════════════════════
#  PANEL 1 — KNN FOOD RECOMMENDER
# ══════════════════════════════════════════════════════════════

def draw_knn_panel(surf, fonts, knn_rec, last_recs, last_neighbours,
                   x, y, w, h, csv_row_count):
    _panel_bg(surf, x, y, w, h, C_GREEN)
    cx, cy = x+10, y+8

    fonts.render(surf, "▐ KNN FOOD RECOMMENDER", C_GREEN, cx, cy, "title")
    fonts.render(surf, f"Training records: {csv_row_count}   k={knn_rec.k}",
                 C_GRAY, cx+280, cy+2, "micro")
    cy += 22
    pygame.draw.line(surf, C_PANEL_BD, (x+6, cy), (x+w-6, cy))
    cy += 6

    if not last_recs:
        fonts.render(surf,
            "Checkout a customer to see KNN recommendations + neighbour reasoning.",
            C_GRAY, cx, cy, "small")
        cy += 16
        fonts.render(surf,
            "KNN finds the k=5 most similar past customers and votes on what they ordered.",
            C_GRAY, cx, cy, "micro")
        return

    col_w = (w - 20) // 2

    # Left: recommendations with confidence bars
    fonts.render(surf, "Top Recommendations:", C_WHITE, cx, cy, "small")
    cy_recs = cy + 16
    for rec in last_recs:
        item  = rec["item"]
        conf  = rec["confidence"]
        votes = rec["voters"]
        em    = MENU.get(item, {}).get("emoji", "🍽")
        price = MENU.get(item, {}).get("price", 0)
        cat   = MENU.get(item, {}).get("category", "")
        cat_col = {"premium": C_PURPLE, "main": C_ACCENT,
                   "starter": C_GREEN, "drink": C_BLUE}.get(cat, C_WHITE)

        fonts.render(surf, f"{em} {item.capitalize()}", cat_col, cx, cy_recs, "normal")
        fonts.render(surf, f"${price}  {votes} vote(s)", C_GRAY, cx+120, cy_recs, "micro")
        cy_recs += 14
        _hbar(surf, cx, cy_recs, col_w-20, 10, conf, 100,
              cat_col if conf >= 50 else C_ORANGE)
        fonts.render(surf, f"{conf}%", C_WHITE, cx+col_w-14, cy_recs, "micro")
        cy_recs += 18

    # Right: neighbour breakdown — this is the KEY part showing HOW KNN works
    nx = x + col_w + 20
    fonts.render(surf, "Nearest Neighbours (how KNN voted):", C_WHITE, nx, cy, "small")
    cy_nb = cy + 16

    for i, nb in enumerate(last_neighbours[:5]):
        dist  = nb["distance"]
        prof  = nb["profile"]
        items = ", ".join(nb["items"])
        prem  = "VIP" if len(prof) > 2 and prof[2] == 1 else "REG"
        pcol  = C_GOLD if prem == "VIP" else C_GRAY
        dist_col = C_GREEN if dist < 2 else (C_YELLOW if dist < 5 else C_ORANGE)

        # Neighbour number + distance (distance shows similarity)
        fonts.render(surf, f"#{i+1}  dist={dist:.2f}  [{prem}]  wait={prof[0]:.0f}m",
                     dist_col, nx, cy_nb, "micro")
        cy_nb += 12
        fonts.render(surf, f"     voted: {items[:36]}", pcol, nx, cy_nb, "micro")
        cy_nb += 14
        pygame.draw.line(surf, C_PANEL_BD, (nx, cy_nb), (nx+col_w-10, cy_nb))
        cy_nb += 4

    # Explanation line
    fonts.render(surf,
        "Smaller dist = more similar customer. Their orders get more weight.",
        C_GRAY, cx, y+h-16, "micro")


# ══════════════════════════════════════════════════════════════
#  PANEL 2 — NAIVE BAYES COMPLAINT PREDICTOR
# ══════════════════════════════════════════════════════════════

def draw_nb_panel(surf, fonts, nb_pred, tables, is_busy, x, y, w, h, nb_accuracy):
    _panel_bg(surf, x, y, w, h, C_RED)
    cx, cy = x+10, y+8

    busy_str  = "BUSY HOUR" if is_busy else "Quiet Hour"
    busy_col  = C_BUSY if is_busy else C_GREEN
    threshold = nb_pred.get_risk_threshold(is_busy)

    fonts.render(surf, "▐ NAIVE BAYES  —  COMPLAINT PREDICTOR", C_RED, cx, cy, "title")
    fonts.render(surf, f"Accuracy: {nb_accuracy}%",
                 C_GREEN if nb_accuracy >= 80 else C_ORANGE, cx+400, cy+2, "micro")
    cy += 22
    pygame.draw.line(surf, C_PANEL_BD, (x+6, cy), (x+w-6, cy))
    cy += 7

    fonts.render(surf, f"Mode: {busy_str}", busy_col, cx, cy, "normal")
    fonts.render(surf,
        f"Complaint threshold: {threshold:.1f} sim-min  (NB-derived, changes each hour)",
        C_YELLOW, cx+170, cy+2, "micro")
    cy += 20

    # Feature contribution bars — shows WHY a prediction was made
    dummy_pt = [threshold, 1 if is_busy else 0, 0]
    contribs = nb_pred.feature_contribution(dummy_pt)
    feat_names  = ["wait_time", "busy_hour", "complaint_count"]
    feat_labels = ["Wait Time →", "Busy Hour →", "Prior Complaints →"]
    feat_cols   = [C_ORANGE,     C_BUSY,       C_RED]

    fonts.render(surf, "Feature Contribution to Complaint Probability:", C_GRAY, cx, cy, "small")
    cy += 14
    bar_w = 200
    for fname, flabel, fcol in zip(feat_names, feat_labels, feat_cols):
        val = contribs.get(fname, 0)
        fonts.render(surf, f"{flabel:<20}", C_GRAY, cx, cy, "micro")
        _hbar(surf, cx+140, cy+1, bar_w, 11, val, 1.0, fcol)
        fonts.render(surf, f"{val*100:.0f}%", C_WHITE, cx+145+bar_w, cy, "micro")
        cy += 16

    pygame.draw.line(surf, C_PANEL_BD, (x+6, cy+2), (x+w-6, cy+2))
    cy += 10

    # Per-table live risk
    active = [t for t in tables if t.customer]
    if not active:
        fonts.render(surf,
            "Seat a customer to see live Naive Bayes risk scores.",
            C_GRAY, cx, cy, "small")
        return

    fonts.render(surf, "Live Customer Risk (updates every tick):", C_WHITE, cx, cy, "small")
    cy += 16

    col_w2 = (w - 26) // 2
    row_h  = 48
    for idx, t in enumerate(active[:8]):
        col_pos = idx % 2
        row_pos = idx // 2
        tx = cx + col_pos * (col_w2 + 6)
        ty = cy + row_pos * row_h

        c  = t.customer
        cp = t.nb_complaint_prob
        risk_col = C_RED if cp > 0.6 else (C_ORANGE if cp > 0.35 else C_GREEN)
        wm = c.get_wait_minutes()

        prem_tag = " [VIP]" if t.is_premium else ""
        fonts.render(surf, f"{t.table_id}{prem_tag}  {c.name[:9]}", C_WHITE, tx, ty, "small")
        fonts.render(surf, f"wait={wm:.1f}m  complaints={c.complaint_count}",
                     C_GRAY, tx, ty+13, "micro")
        _hbar(surf, tx, ty+26, col_w2-28, 10, cp, 1.0, risk_col)
        fonts.render(surf, f"{int(cp*100)}%", risk_col, tx+col_w2-24, ty+26, "micro")
        if t.nb_explanation:
            fonts.render(surf, t.nb_explanation[:40], risk_col, tx, ty+38, "micro")


# ══════════════════════════════════════════════════════════════
#  PANEL 3 — K-MEANS LIVE CLUSTERING
# ══════════════════════════════════════════════════════════════

def draw_kmeans_panel(surf, fonts, km_clusterer, tables, x, y, w, h):
    _panel_bg(surf, x, y, w, h, C_PURPLE)
    cx, cy = x+10, y+8

    fonts.render(surf, "▐ K-MEANS  —  LIVE CUSTOMER CLUSTERING  (k=3)", C_PURPLE, cx, cy, "title")
    cy += 22
    pygame.draw.line(surf, C_PANEL_BD, (x+6, cy), (x+w-6, cy))
    cy += 7

    if not km_clusterer.fitted:
        fonts.render(surf, "Seat customers to trigger K-Means clustering.", C_GRAY, cx, cy, "small")
        return

    summary = km_clusterer.cluster_summary()
    label_icons = {
        "VIP Customers":     "👑",
        "Regular Customers": "👤",
        "At-Risk Customers": "⚠️",
    }

    live_counts = {
        KMeansClusterer.LABEL_VIP:     0,
        KMeansClusterer.LABEL_REGULAR: 0,
        KMeansClusterer.LABEL_AT_RISK: 0,
    }
    for t in tables:
        if t.customer and t.kmeans_label:
            live_counts[t.kmeans_label] = live_counts.get(t.kmeans_label, 0) + 1

    total_live = sum(live_counts.values()) or 1

    # Cluster cards
    card_w = (w - 28) // 3
    card_h = 82
    card_x = cx
    for info in summary:
        clabel   = info["label"]
        ckey     = info["color_key"]
        ccol     = CLUSTER_COLORS[ckey]
        centroid = info["centroid"]
        icon     = label_icons.get(clabel, "●")
        live_n   = live_counts.get(clabel, 0)

        bg2 = pygame.Surface((card_w, card_h), pygame.SRCALPHA)
        bg2.fill((ccol[0]//5, ccol[1]//5, ccol[2]//5, 190))
        surf.blit(bg2, (card_x, cy))
        pygame.draw.rect(surf, ccol, pygame.Rect(card_x, cy, card_w, card_h), 2)

        fonts.render(surf, f"{icon} {clabel}", ccol, card_x+5, cy+4, "small", max_w=card_w-8)
        fonts.render(surf, f"Live count: {live_n}", C_WHITE, card_x+5, cy+20, "micro")
        if len(centroid) >= 3:
            fonts.render(surf, f"Centroid wait: {centroid[0]:.1f}m", C_GRAY, card_x+5, cy+33, "micro")
            fonts.render(surf, f"Complaints:    {centroid[1]:.1f}",  C_GRAY, card_x+5, cy+46, "micro")
            fonts.render(surf, f"VIP fraction:  {centroid[2]:.2f}", C_GRAY, card_x+5, cy+59, "micro")
        _hbar(surf, card_x+5, cy+72, card_w-12, 7, live_n, total_live, ccol)
        card_x += card_w + 6

    cy += card_h + 10

    # Scatter plot (left) + assignment list (right)
    half_w = (w - 26) // 2
    sc_x, sc_y = cx + 30, cy + 12
    sc_w = half_w - 36
    sc_h = h - (cy - y) - 28

    fonts.render(surf, "Scatter: Wait(x) vs Complaints(y)", C_GRAY, cx, cy, "micro")

    pygame.draw.rect(surf, (28, 28, 50), pygame.Rect(sc_x, sc_y, sc_w, sc_h))
    pygame.draw.rect(surf, C_PANEL_BD,   pygame.Rect(sc_x, sc_y, sc_w, sc_h), 1)

    fonts.render(surf, "0",     C_GRAY, sc_x-16, sc_y+sc_h-8, "micro")
    fonts.render(surf, "25",    C_GRAY, sc_x+sc_w-12, sc_y+sc_h-8, "micro")
    fonts.render(surf, "wait→", C_GRAY, sc_x+sc_w//2-14, sc_y+sc_h+2, "micro")
    fonts.render(surf, "5",     C_GRAY, sc_x-14, sc_y+2, "micro")
    fonts.render(surf, "cc↑",   C_GRAY, sc_x-28, sc_y+sc_h//2-6, "micro")

    for gi in range(1, 5):
        gx = sc_x + int(gi * sc_w / 5)
        gy = sc_y + int(gi * sc_h / 5)
        pygame.draw.line(surf, (38, 38, 60), (gx, sc_y), (gx, sc_y+sc_h))
        pygame.draw.line(surf, (38, 38, 60), (sc_x, gy), (sc_x+sc_w, gy))

    max_wt, max_cc = 30.0, 6.0
    live_seated = [t for t in tables if t.customer]

    if not live_seated:
        fonts.render(surf, "Seat customers", C_GRAY, sc_x+4, sc_y+sc_h//2-6, "micro")
    else:
        # Draw centroid X markers
        if km_clusterer.fitted and km_clusterer.centroids:
            for ci, cen in enumerate(km_clusterer.centroids):
                lbl  = km_clusterer.label_map.get(ci, "regular")
                ckey = {"VIP Customers": "vip", "At-Risk Customers": "atrisk"}.get(lbl, "regular")
                dcol = CLUSTER_COLORS[ckey]
                cx2  = sc_x + int(min(cen[0] / max_wt, 1.0) * sc_w)
                cy2  = sc_y + sc_h - int(min(cen[1] / max_cc, 1.0) * sc_h)
                pygame.draw.line(surf, dcol, (cx2-6, cy2-6), (cx2+6, cy2+6), 2)
                pygame.draw.line(surf, dcol, (cx2+6, cy2-6), (cx2-6, cy2+6), 2)

        for t in live_seated:
            wt   = t.customer.get_wait_minutes()
            cc   = t.customer.complaint_count
            dcol = CLUSTER_COLORS.get(t.kmeans_color_key, C_GRAY)
            px2  = sc_x + int(min(wt / max_wt, 1.0) * sc_w)
            py2  = sc_y + sc_h - int(min(cc / max_cc, 1.0) * sc_h)
            pygame.draw.circle(surf, dcol,   (px2, py2), 7)
            pygame.draw.circle(surf, C_WHITE, (px2, py2), 7, 1)
            fonts.render(surf, t.table_id, C_WHITE, px2+6, py2-7, "micro")

    # Right: assignment list
    list_x = cx + half_w + 12
    fonts.render(surf, "Live Table Assignments:", C_WHITE, list_x, cy, "small")
    ly = cy + 16
    active = [t for t in tables if t.customer and t.kmeans_label]
    if not active:
        fonts.render(surf, "No seated customers.", C_GRAY, list_x, ly, "micro")
    else:
        for t in active:
            ccol4 = CLUSTER_COLORS.get(t.kmeans_color_key, C_GRAY)
            c = t.customer
            wm = c.get_wait_minutes()
            prem = "[V]" if t.is_premium else "   "
            fonts.render(surf, f"{t.table_id} {prem} {c.name[:8]}", ccol4, list_x, ly, "small")
            ly += 13
            fonts.render(surf, f"  {t.kmeans_label}", C_GRAY, list_x, ly, "micro")
            ly += 11
            fonts.render(surf, f"  wait={wm:.1f}m  cc={c.complaint_count}", C_GRAY, list_x, ly, "micro")
            ly += 13
            pygame.draw.line(surf, C_PANEL_BD, (list_x, ly), (list_x+half_w-10, ly))
            ly += 4
            if ly > y + h - 12:
                break


# ── Bill popup ────────────────────────────────────────────────
def draw_bill_popup(surf, fonts, snapshot, knn_recs, nb_pred):
    bw, bh = 460, 400
    bx = GRID_W//2 - bw//2
    by = GRID_H//2 - bh//2
    bg = pygame.Surface((bw, bh), pygame.SRCALPHA)
    bg.fill((8, 8, 36, 250))
    surf.blit(bg, (bx, by))
    border = C_GOLD if snapshot.is_premium else C_ACCENT
    pygame.draw.rect(surf, border, pygame.Rect(bx, by, bw, bh), 2)

    cy = by + 12
    fonts.render(surf,
        f"BILL  —  Table {snapshot.table_id}" + (" [VIP]" if snapshot.is_premium else ""),
        C_GOLD if snapshot.is_premium else C_ACCENT, bx+12, cy, "title")
    cy += 24
    pygame.draw.line(surf, C_GRAY, (bx+8, cy), (bx+bw-8, cy))
    cy += 6

    total = 0
    for item in snapshot.orders:
        em = MENU[item.item_name]["emoji"]
        fonts.render(surf, f"  {em} {item.item_name.capitalize():<14} ${item.price}",
                     C_WHITE, bx+12, cy, "normal")
        cy += 17
        total += item.price

    if snapshot.is_premium:
        sur = int(total * 0.15)
        fonts.render(surf, f"  Premium surcharge 15%   +${sur}", C_GOLD, bx+12, cy, "small")
        cy += 16
        total += sur

    pygame.draw.line(surf, C_GRAY, (bx+8, cy), (bx+bw-8, cy))
    cy += 6
    fonts.render(surf, f"  TOTAL: ${total}", C_YELLOW, bx+12, cy, "title")
    cy += 22

    sat = snapshot.satisfaction
    stars, rcol = (
        ("★★★★★ Excellent!", C_GREEN)     if sat >= 70 else
        ("★★★☆☆ Good",       C_YELLOW)   if sat >= 45 else
        ("★☆☆☆☆ Disappointed", C_RED)
    )
    fonts.render(surf, f"Review: {stars}", rcol, bx+12, cy, "small")
    cy += 18

    wm   = snapshot.wait_minutes
    busy = int(snapshot.busy_hour)
    cc   = snapshot.complaint_count
    _, probs, explanation = nb_pred.predict_explain([wm, busy, cc])
    cp   = probs.get("complaint", 0)
    nb_c = C_RED if cp > 0.6 else (C_ORANGE if cp > 0.35 else C_GREEN)
    fonts.render(surf, f"NB Complaint Risk: {int(cp*100)}%  — {explanation[:45]}",
                 nb_c, bx+12, cy, "micro")
    cy += 12
    _hbar(surf, bx+12, cy, bw-24, 8, cp, 1.0, nb_c)
    cy += 14

    pygame.draw.line(surf, C_PURPLE, (bx+8, cy), (bx+bw-8, cy))
    cy += 6
    fonts.render(surf, "KNN Next-Visit Recommendations:", C_ACCENT, bx+12, cy, "small")
    cy += 15

    if knn_recs:
        for rec in knn_recs:
            item  = rec["item"]
            conf  = rec["confidence"]
            em    = MENU.get(item, {}).get("emoji", "🍽")
            price = MENU.get(item, {}).get("price", 0)
            fonts.render(surf, f"  {em} {item.capitalize():<14}${price}   {conf}% confidence",
                         C_WHITE, bx+12, cy, "small")
            cy += 14
            _hbar(surf, bx+12, cy, bw-24, 7, conf, 100, C_ACCENT)
            cy += 11
    else:
        fonts.render(surf, "  Not enough history yet.", C_GRAY, bx+12, cy, "small")

    fonts.render(surf, "[ Click or press any key to close ]", C_GRAY, bx+12, cy+10, "micro")


# ── Order input overlay ───────────────────────────────────────
def draw_order_input(surf, fonts, active_table):
    if not active_table or not active_table.input_active:
        return
    bw, bh = 520, 160
    bx = GRID_W//2 - bw//2
    by = GRID_H//2 - bh//2
    bg = pygame.Surface((bw, bh), pygame.SRCALPHA)
    bg.fill((8, 8, 38, 245))
    surf.blit(bg, (bx, by))
    pygame.draw.rect(surf, C_ACCENT, pygame.Rect(bx, by, bw, bh), 2)

    cy = by + 10
    fonts.render(surf,
        f"Order for {active_table.customer.name}"
        + (" (VIP)" if active_table.is_premium else "")
        + f"  — Table {active_table.table_id}",
        C_GOLD if active_table.is_premium else C_YELLOW, bx+12, cy, "title")
    cy += 22

    fonts.render(surf, "Type your order: 'burger and water please'",
                 C_GRAY, bx+12, cy, "small")
    cy += 18

    field_rect = pygame.Rect(bx+12, cy, bw-24, 28)
    pygame.draw.rect(surf, C_DARK, field_rect)
    pygame.draw.rect(surf, C_ACCENT, field_rect, 2)
    fonts.render(surf, active_table.text_input+"|", C_WHITE, field_rect.x+6, field_rect.y+6, "normal")
    cy += 36

    menu_str = "  ".join(f"{MENU[k]['emoji']}{k}" for k in MENU)
    fonts.render(surf, menu_str[:80], C_GRAY, bx+12, cy, "micro")
    cy += 14
    fonts.render(surf, "Enter = confirm    Esc = cancel", C_GRAY, bx+12, cy, "micro")


# ── Info bar ──────────────────────────────────────────────────
def draw_info_bar(surf, fonts, tables, kitchen_queue, is_busy, robot, current_algo):
    by = WIN_H - INFO_H
    pygame.draw.rect(surf, C_DARK, pygame.Rect(0, by, WIN_W, INFO_H))
    pygame.draw.line(surf, C_ACCENT, (0, by), (WIN_W, by), 1)

    waiting = sum(1 for t in tables if t.state == "waiting")
    eating  = sum(1 for t in tables if t.state == "eating")
    empty   = sum(1 for t in tables if t.state == "empty")
    unhappy = sum(1 for t in tables if t.customer and t.customer.mood == "unhappy")
    busy_str = "BUSY HOUR" if is_busy else "Quiet Hour"
    bcol = C_BUSY if is_busy else C_GREEN

    algo_col = {"astar": C_ACCENT, "bfs": C_GREEN, "dfs": C_PURPLE, "bestfirst": C_YELLOW}
    fonts.render(surf, f"● {busy_str}", bcol, 10, by+6, "title")
    fonts.render(surf,
        f"  Waiting:{waiting}  Eating:{eating}  Empty:{empty}  "
        f"Unhappy:{unhappy}  Kitchen:{kitchen_queue.total_active()}  "
        f"Deliveries:{robot.total_deliveries}",
        C_WHITE, 130, by+8, "normal")
    fonts.render(surf,
        f"Search: {ALGO_DISPLAY_NAMES[current_algo]}   |   "
        "Click empty table=seat   Click occupied=order/bill   R=reset   ESC=quit",
        C_GRAY, 10, by+30, "micro")


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    pygame.init()
    surf  = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("AI Restaurant — A* | BFS | DFS | Best First | KNN | NB | K-Means")
    clock = pygame.time.Clock()
    fonts = Fonts()

    # ── Load CSV and train models ────────────────────────────
    csv_rows              = load_csv()
    knn_pros, knn_items   = get_knn_food_data(csv_rows)
    nb_feats, nb_labels   = get_naive_bayes_data(csv_rows)
    km_points             = get_kmeans_data(csv_rows)

    knn_rec = KNNRecommender(k=5)
    knn_rec.train(knn_pros, knn_items)

    nb_pred = NaiveBayesComplaintPredictor()
    nb_pred.train(nb_feats, nb_labels)
    nb_accuracy = nb_pred.evaluate(nb_feats, nb_labels)

    km_clust = KMeansClusterer(k=3)
    km_clust.fit(km_points)

    # ── Scene state ──────────────────────────────────────────
    tables        = [Table(f"T{i+1}", r, c, is_premium=vip)
                     for i, (r, c, vip) in enumerate(TABLE_DEFS)]
    grid          = build_grid([(t.row, t.col) for t in tables])
    robot         = Robot(*KITCHEN_POS)
    kitchen_queue = KitchenQueue()

    visited_set     = set()
    path_set        = set()
    active_input    = None
    show_bill       = None
    bill_recs       = []
    bill_auto_close = 0
    move_timer      = 0
    last_recs       = []
    last_neighbours = []

    # ── Search algorithm state ───────────────────────────────
    current_algo = "astar"   # default
    stats        = SearchStats()
    algo_buttons = []        # filled each frame by draw_algo_buttons

    # ── Panel Y positions ────────────────────────────────────
    py_algo = 2
    py_knn  = py_algo + PNL_ALGO_H + PNL_GAP
    py_nb   = py_knn  + PNL_KNN_H  + PNL_GAP
    py_km   = py_nb   + PNL_NB_H   + PNL_GAP

    # ── Helper: get adjacent walkable cell ───────────────────
    def adjacent_walkable(table):
        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = table.row+dr, table.col+dc
            if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS:
                if grid[nr][nc] not in (WALL, TABLE_CELL):
                    return (nr, nc)
        return None

    # ── Helper: route robot using selected algorithm ──────────
    def route_to(row, col, task, target_table=None):
        nonlocal visited_set, path_set, stats
        start = (robot.row, robot.col)
        goal  = (row, col)
        if start == goal:
            robot.is_moving    = False
            robot.task         = task
            robot.target_table = target_table
            return

        # Call whichever search algorithm is selected
        search_fn = SEARCH_FUNCTIONS[current_algo]
        path, vis = search_fn(grid, start, goal)

        robot.set_path(path, vis)
        robot.task         = task
        robot.target_table = target_table
        visited_set = set(vis)
        path_set    = set(path)

        # Update stats panel
        stats.algorithm      = ALGO_DISPLAY_NAMES[current_algo]
        stats.nodes_explored = len(vis)
        stats.path_length    = len(path)
        stats.last_start     = str(start)
        stats.last_goal      = str(goal)

    # ── K-Means refresh ──────────────────────────────────────
    def refresh_kmeans():
        seated_pts    = []
        seated_tables = [t for t in tables if t.customer]
        for t in seated_tables:
            wm   = t.customer.get_wait_minutes()
            cc   = t.customer.complaint_count
            prem = int(t.is_premium)
            seated_pts.append([wm, cc, prem])

        if len(seated_pts) >= 3:
            km_clust.fit(seated_pts)
        elif len(seated_pts) > 0:
            km_clust.fit(km_points + seated_pts)
        else:
            km_clust.fitted = False
            for t in tables:
                t.kmeans_label     = ""
                t.kmeans_color_key = "regular"
            return

        for t in seated_tables:
            wm   = t.customer.get_wait_minutes()
            cc   = t.customer.complaint_count
            prem = int(t.is_premium)
            t.kmeans_label     = km_clust.assign([wm, cc, prem])
            t.kmeans_color_key = _label_to_color_key(t.kmeans_label)

    def _label_to_color_key(label):
        if "VIP" in label:     return "vip"
        if "At-Risk" in label: return "atrisk"
        return "regular"

    # ── NB update per table ───────────────────────────────────
    def update_nb_for_table(t):
        if not t.customer:
            t.nb_complaint_prob = 0.0
            t.nb_explanation    = ""
            return
        wm   = t.customer.get_wait_minutes()
        busy = int(t.customer.busy_hour)
        cc   = t.customer.complaint_count
        _, probs, explanation = nb_pred.predict_explain([wm, busy, cc])
        t.nb_complaint_prob = probs.get("complaint", 0)
        t.nb_explanation    = explanation

    # ── Robot task assignment ─────────────────────────────────
    def assign_robot():
        if robot.is_moving:
            return
        if robot.task == "deliver" and robot.carrying:
            return

        # Deliver ready items (priority queue ordering)
        delivery_targets = sorted(
            [(t, kitchen_queue.get_ready_for_table(t.table_id))
             for t in tables if t.state in ("waiting", "eating")
             if kitchen_queue.get_ready_for_table(t.table_id)],
            key=lambda x: x[0].priority_score
        )
        if delivery_targets:
            tbl, items = delivery_targets[0]
            all_items  = sum([kitchen_queue.get_ready_for_table(t.table_id)
                              for t, _ in delivery_targets], [])
            if robot.is_at(*KITCHEN_POS):
                robot.carrying       = all_items
                robot._pending_items = None
                dest = adjacent_walkable(tbl)
                if dest:
                    route_to(*dest, "deliver", tbl)
                    robot.set_expression("🍽", 40)
            else:
                robot._pending_items = all_items
                robot.carrying       = []
                route_to(*KITCHEN_POS, "go_kitchen", tbl)
                robot.set_expression("🍽", 40)
            return

        # Greet seated customers
        for tbl in tables:
            if tbl.state == "occupied" and tbl.customer:
                tbl.state     = "greeted"
                tbl.wave_flag = True
                tbl.set_popup(f"Hi {tbl.customer.name}! Click table to order.", 460)
                robot.set_expression("👋", 55)

        # Billing
        billing = [t for t in tables if t.state == "billing"]
        if billing:
            tbl  = billing[0]
            dest = adjacent_walkable(tbl)
            if dest:
                route_to(*dest, "bill", tbl)
                robot.set_expression("🧾", 50)
                return

        # Return to kitchen when idle
        if not robot.is_at(*KITCHEN_POS) and not robot.is_moving:
            route_to(*KITCHEN_POS, "idle", None)

    # ── Place order ───────────────────────────────────────────
    def place_order(table):
        items = parse_order_text(table.text_input)
        if not items:
            table.set_popup("Couldn't parse. Try: 'burger water'", 280)
            return False
        table.input_active = False
        table.state        = "waiting"
        table.wave_flag    = False
        for item_name in items:
            oi = OrderItem(item_name, table.table_id)
            table.orders.append(oi)
            if table.customer:
                table.customer.orders.append(oi)
            kitchen_queue.add_order(oi, table.table_id)
        wait = max(MENU[i]["prep_time"] for i in items)
        table.set_popup(f"Ordered: {', '.join(items)}! ~{wait}s", 300)
        table.text_input = ""
        refresh_kmeans()
        return True

    # ── Build review ──────────────────────────────────────────
    def build_review(table):
        c    = table.customer
        sat  = c.satisfaction if c else 50
        wm   = c.get_wait_minutes() if c else 1
        busy = int(c.busy_hour) if c else 0
        cc   = c.complaint_count if c else 0
        _, probs, _ = nb_pred.predict_explain([wm, busy, cc])
        cp   = probs.get("complaint", 0)
        stars, rcol, rtext = (
            ("★★★★★", C_GREEN,  "Excellent!") if sat >= 70 else
            ("★★★☆☆", C_YELLOW, "Good")       if sat >= 45 else
            ("★☆☆☆☆", C_RED,    "Disappointed")
        )
        nb_c = C_RED if cp > 0.6 else (C_ORANGE if cp > 0.35 else C_GREEN)
        return {"stars": stars, "color": rcol, "text": rtext,
                "border": rcol, "nb_line": f"NB risk: {int(cp*100)}%", "nb_color": nb_c}

    # ── Finish bill ───────────────────────────────────────────
    def finish_bill(table):
        nonlocal show_bill, bill_recs, bill_auto_close, last_recs, last_neighbours
        if not table or not table.customer:
            return
        c  = table.customer
        rv = build_review(table)
        table.final_review         = rv
        table.review_display_timer = 90

        snapshot = BillSnapshot(
            table_id        = table.table_id,
            is_premium      = table.is_premium,
            customer_name   = c.name,
            orders          = list(c.orders),
            satisfaction    = c.satisfaction,
            wait_minutes    = c.get_wait_minutes(),
            complaint_count = c.complaint_count,
            busy_hour       = c.busy_hour,
        )

        profile = [c.get_wait_minutes(), c.complaint_count, int(c.is_premium)]
        ordered = [o.item_name for o in c.orders]
        if ordered:
            knn_rec.add_record(profile, ordered)

        recs             = knn_rec.recommend(profile, menu_keys=set(MENU.keys()))
        neighbours       = knn_rec.get_neighbour_details(profile)
        last_recs        = recs
        last_neighbours  = neighbours
        bill_recs        = recs
        show_bill        = snapshot
        bill_auto_close  = FPS * 6

        robot.total_deliveries += 1
        table.clear()
        table.final_review         = rv
        table.review_display_timer = 90
        robot.task         = None
        robot.target_table = None
        robot.carrying     = []
        robot.delivery_queue = []
        refresh_kmeans()

    # ── Main loop ─────────────────────────────────────────────
    running = True
    while running:
        busy = is_busy_hour()

        if bill_auto_close > 0:
            bill_auto_close -= 1
            if bill_auto_close == 0:
                show_bill = None
                bill_recs = []

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if show_bill:
                    show_bill = None; bill_recs = []; bill_auto_close = 0; continue

                if active_input and active_input.input_active:
                    if event.key == pygame.K_RETURN:
                        place_order(active_input)
                        active_input = None
                    elif event.key == pygame.K_ESCAPE:
                        active_input.input_active = False
                        active_input = None
                    elif event.key == pygame.K_BACKSPACE:
                        active_input.text_input = active_input.text_input[:-1]
                    else:
                        if len(active_input.text_input) < 80:
                            active_input.text_input += event.unicode
                    continue

                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    for t in tables: t.clear()
                    robot            = Robot(*KITCHEN_POS)
                    kitchen_queue    = KitchenQueue()
                    visited_set      = set()
                    path_set         = set()
                    active_input     = None
                    show_bill        = None
                    bill_auto_close  = 0
                    last_recs        = []
                    last_neighbours  = []
                    stats            = SearchStats()
                    knn_rec.profiles   = list(knn_pros)
                    knn_rec.item_lists = list(knn_items)

            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = pygame.mouse.get_pos()

                if show_bill:
                    show_bill = None; bill_recs = []; bill_auto_close = 0; continue

                if active_input and active_input.input_active:
                    active_input.input_active = False; active_input = None; continue

                # Check algorithm button clicks (right panel, algo panel area)
                clicked_algo = False
                for rect, key in algo_buttons:
                    if rect.collidepoint(mx, my):
                        current_algo = key
                        # Clear path display so new algo is visible on next route
                        visited_set  = set()
                        path_set     = set()
                        stats        = SearchStats()
                        stats.algorithm = ALGO_DISPLAY_NAMES[key]
                        clicked_algo = True
                        break

                if not clicked_algo and mx < GRID_W and my < GRID_H:
                    cc2, rr = mx // CELL, my // CELL
                    ct = next((t for t in tables if t.row == rr and t.col == cc2), None)
                    if ct:
                        if ct.state == "empty":
                            cust = Customer(is_premium=ct.is_premium)
                            ct.seat_customer(cust)
                            ct.state     = "greeted"
                            ct.wave_flag = True
                            ct.set_popup(f"Welcome {cust.name}! Click to order.", 400)
                            refresh_kmeans()
                        elif ct.state in ("occupied", "greeted", "ordering") and ct.customer:
                            ct.input_active = True
                            active_input    = ct
                            ct.state        = "ordering"
                            ct.wave_flag    = True
                            ct.set_popup("Listening…", 180)
                        elif ct.state == "eating":
                            ct.state = "billing"
                            ct.set_popup("Requesting bill…", 200)

        # ── Tick ─────────────────────────────────────────────
        kitchen_queue.tick()

        for table in tables:
            table.tick_popup()
            table.satisfaction_decay(nb_pred, busy)
            update_nb_for_table(table)
            if table.state == "eating" and table.sit_time:
                if (time.time() - table.sit_time) > 60 and not table.popup_text:
                    table.set_popup("Finished! Click table for bill.", 500)

        robot.tick_expression()

        if int(time.time()) % 5 == 0:
            refresh_kmeans()

        # ── Robot movement ────────────────────────────────────
        move_timer += 1
        if move_timer >= MOVE_DELAY:
            move_timer = 0
            if robot.is_moving:
                robot.move_one_step()
                if not robot.is_moving:
                    task = robot.task
                    tbl  = robot.target_table

                    if task == "go_kitchen":
                        pending = getattr(robot, "_pending_items", None)
                        if pending:
                            robot.carrying       = pending
                            robot._pending_items = None
                        elif tbl:
                            ready = kitchen_queue.get_ready_for_table(tbl.table_id)
                            robot.carrying = list(ready) if ready else []
                        if robot.delivery_queue:
                            first_dest, first_tbl = robot.delivery_queue.pop(0)
                            route_to(*first_dest, "deliver", first_tbl)
                            robot.set_expression("🍽", 40)
                        elif tbl:
                            dest = adjacent_walkable(tbl)
                            if dest and robot.carrying:
                                route_to(*dest, "deliver", tbl)
                                robot.set_expression("🍽", 40)
                        else:
                            robot.task = robot.target_table = None
                            robot.carrying = []

                    elif task == "deliver" and tbl:
                        items_for_tbl = [i for i in robot.carrying
                                         if i.table_id == tbl.table_id] or list(robot.carrying)
                        for item in items_for_tbl:
                            kitchen_queue.mark_served(item)
                            tbl.served_orders.append(item)
                            if item in tbl.orders:    tbl.orders.remove(item)
                            if item in robot.carrying: robot.carrying.remove(item)
                        if not kitchen_queue.get_pending_for_table(tbl.table_id):
                            tbl.state    = "eating"
                            tbl.sit_time = time.time()
                            tbl.set_popup("Enjoy your meal! 🍽", 260)
                            if tbl.customer:
                                tbl.customer.update_satisfaction(+20 if tbl.is_premium else +12)
                        else:
                            tbl.set_popup("More coming!", 180)
                        robot.set_expression("😊", 55)
                        if robot.delivery_queue:
                            nd, nt = robot.delivery_queue.pop(0)
                            route_to(*nd, "deliver", nt)
                        else:
                            visited_set = path_set = set()
                            robot.task = robot.target_table = None
                            robot.carrying = []

                    elif task == "bill" and tbl:
                        robot.set_expression("💳", 65)
                        visited_set = path_set = set()
                        finish_bill(tbl)

                    elif task == "idle":
                        robot.task = robot.target_table = None
                        visited_set = path_set = set()
            else:
                assign_robot()

        # ── Draw ─────────────────────────────────────────────
        surf.fill(C_BG)

        draw_grid(surf, grid, visited_set, path_set, current_algo)
        draw_tables(surf, tables, fonts, kitchen_queue)
        draw_kitchen_label(surf, fonts, kitchen_queue)
        draw_robot(surf, robot, fonts)

        pygame.draw.line(surf, C_PANEL_BD, (GRID_W, 0), (GRID_W, WIN_H), 2)

        # Panel 0: Search algo switcher + stats
        algo_buttons = draw_algo_buttons(surf, fonts, current_algo,
                                         PNL_X, py_algo, PNL_W, PNL_ALGO_H)
        draw_search_stats(surf, fonts, stats, current_algo,
                          PNL_X, py_algo, PNL_W, py_algo + 60)

        # Panel 1: KNN
        draw_knn_panel(surf, fonts, knn_rec, last_recs, last_neighbours,
                       PNL_X, py_knn, PNL_W, PNL_KNN_H, len(knn_rec.profiles))

        # Panel 2: Naive Bayes
        draw_nb_panel(surf, fonts, nb_pred, tables, busy,
                      PNL_X, py_nb, PNL_W, PNL_NB_H, nb_accuracy)

        # Panel 3: K-Means
        draw_kmeans_panel(surf, fonts, km_clust, tables,
                          PNL_X, py_km, PNL_W, PNL_KM_H)

        draw_info_bar(surf, fonts, tables, kitchen_queue, busy, robot, current_algo)

        if active_input:
            draw_order_input(surf, fonts, active_input)
        if show_bill:
            draw_bill_popup(surf, fonts, show_bill, bill_recs, nb_pred)

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()