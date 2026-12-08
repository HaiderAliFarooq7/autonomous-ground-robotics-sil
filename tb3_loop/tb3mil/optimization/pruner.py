import numpy as np
from tb3mil.environment.grid_map import GridMap


class WaypointPruner:
    def __init__(self, grid_map, safety_margin=0):
        self.map = grid_map
        self.margin = safety_margin

    def prune(self, path):
        if len(path) <= 2:
            return list(path)
        pruned = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if self._los(path[i], path[j]):
                    break
                j -= 1
            pruned.append(path[j])
            i = j
        return pruned

    def _los(self, a, b):
        for ci, cj in self._bresenham(a[0], a[1], b[0], b[1]):
            for di in range(-self.margin, self.margin + 1):
                for dj in range(-self.margin, self.margin + 1):
                    if not self.map.is_free(ci + di, cj + dj):
                        return False
        return True

    @staticmethod
    def _bresenham(x0, y0, x1, y1):
        cells = []
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        x, y = x0, y0
        sx = 1 if x1 > x0 else -1
        sy = 1 if y1 > y0 else -1
        if dx >= dy:
            err = dx // 2
            while x != x1:
                cells.append((x, y))
                err -= dy
                if err < 0:
                    y += sy
                    err += dx
                x += sx
        else:
            err = dy // 2
            while y != y1:
                cells.append((x, y))
                err -= dx
                if err < 0:
                    x += sx
                    err += dy
                y += sy
        cells.append((x1, y1))
        return cells
