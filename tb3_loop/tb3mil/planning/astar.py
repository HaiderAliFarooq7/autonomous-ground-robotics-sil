import heapq
import numpy as np
from tb3mil.environment.grid_map import GridMap
from tb3mil.planning.heuristics import octile


class AStarPlanner:
    def __init__(self, grid_map, heuristic=octile):
        self.map = grid_map
        self.heuristic = heuristic
        self.expanded = 0

    def plan(self, start, goal, allowed=None):
        start = tuple(start)
        goal = tuple(goal)
        if not self.map.is_free(*start) or not self.map.is_free(*goal):
            return None
        W, H = self.map.W, self.map.H
        cs = self.map.cell_size
        g_cost = np.full((W, H), np.inf, dtype=np.float64)
        parent = np.full((W, H, 2), -1, dtype=np.int32)
        closed = np.zeros((W, H), dtype=bool)
        g_cost[start] = 0.0
        open_heap = [(self.heuristic(start, goal, cs), 0.0, start)]
        self.expanded = 0
        while open_heap:
            f_cur, g_cur, node = heapq.heappop(open_heap)
            if closed[node]:
                continue
            closed[node] = True
            self.expanded += 1
            if node == goal:
                return self._reconstruct(parent, start, goal)
            for (ni, nj), cost in self.map.neighbors(*node):
                if closed[ni, nj] or (allowed is not None and not allowed[ni, nj]):
                    continue
                g_new = g_cur + cost
                if g_new < g_cost[ni, nj]:
                    g_cost[ni, nj] = g_new
                    parent[ni, nj] = node
                    f_new = g_new + self.heuristic((ni, nj), goal, cs)
                    heapq.heappush(open_heap, (f_new, g_new, (ni, nj)))
        return None

    def _reconstruct(self, parent, start, goal):
        path, node = [], goal
        while node != start:
            path.append(node)
            node = tuple(int(v) for v in parent[node])
        path.append(start)
        path.reverse()
        return path
