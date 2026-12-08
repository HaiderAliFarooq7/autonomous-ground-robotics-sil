import heapq
import numpy as np
from tb3mil.environment.grid_map import GridMap
from tb3mil.planning.astar import AStarPlanner


class PathMemory:
    def __init__(self, grid_map, corridor_grow=6):
        self.corridor_grow = corridor_grow
        self.map = grid_map
        self.planner = AStarPlanner(grid_map)
        self.regions = []
        self.cell_label = {}
        self.adj_graph = {}
        self.gateways = {}
        self.query_cache = {}
        self.hits = 0
        self.misses = 0
        self._decompose()
        self.centroids = [np.mean(np.array(r, dtype=float), axis=0) for r in self.regions]
        self._build_adjacency()

    def _decompose(self):
        for j in range(self.map.H):
            current = None
            for i in range(self.map.W):
                if self.map.is_free(i, j):
                    if current is None:
                        current = len(self.regions)
                        self.regions.append([])
                    self.regions[current].append((i, j))
                    self.cell_label[(i, j)] = current
                else:
                    current = None

    def _build_adjacency(self):
        for idx in range(len(self.regions)):
            self.adj_graph[idx] = {}
        for (i, j), rid in self.cell_label.items():
            for (ni, nj), cost in self.map.neighbors(i, j):
                nrid = self.cell_label.get((ni, nj), -1)
                if nrid != -1 and nrid != rid:
                    cen_a, cen_b = self.centroids[rid], self.centroids[nrid]
                    d = float(np.hypot(cen_a[0] - cen_b[0], cen_a[1] - cen_b[1]))
                    self.adj_graph[rid][nrid] = d
                    self.gateways.setdefault((rid, nrid), []).append(((i, j), (ni, nj)))

    def _dijkstra_regions(self, r_s, r_g):
        dist = {r_s: 0.0}
        prev = {}
        heap = [(0.0, r_s)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist.get(u, float('inf')):
                continue
            if u == r_g:
                break
            for v, w in self.adj_graph[u].items():
                nd = d + w
                if nd < dist.get(v, float('inf')):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))
        if r_g not in dist:
            return None
        seq, node = [], r_g
        while node != r_s:
            seq.append(node)
            node = prev[node]
        seq.append(r_s)
        seq.reverse()
        return seq

    @staticmethod
    def _run(a, b):
        j = a[1]
        step = 1 if b[0] >= a[0] else -1
        return [(i, j) for i in range(a[0], b[0] + step, step)]

    def retrieve(self, start, goal):
        start = tuple(start)
        goal = tuple(goal)
        key = (start, goal)
        if key in self.query_cache:
            self.hits += 1
            return list(self.query_cache[key])
        self.misses += 1
        r_s = self.cell_label.get(start)
        r_g = self.cell_label.get(goal)
        if r_s is None or r_g is None:
            path = self.planner.plan(start, goal)
        elif r_s == r_g:
            path = self._run(start, goal)
        else:
            seq = self._dijkstra_regions(r_s, r_g)
            if seq is None:
                path = None
            else:
                path = [start]
                cur = start
                for k in range(len(seq) - 1):
                    options = self.gateways[(seq[k], seq[k + 1])]
                    a, b = min(options, key=lambda ab: np.hypot(ab[0][0] - cur[0], ab[0][1] - cur[1])
                               + np.hypot(goal[0] - ab[1][0], goal[1] - ab[1][1]))
                    path.extend(self._run(cur, a)[1:])
                    path.append(b)
                    cur = b
                path.extend(self._run(cur, goal)[1:])
                path = self._refine(seq, start, goal, path)
        if path is not None:
            self.query_cache[key] = list(path)
        return path

    def _refine(self, seq, start, goal, fallback):
        mask = np.zeros((self.map.W, self.map.H), dtype=bool)
        for rid in seq:
            for (i, j) in self.regions[rid]:
                mask[i, j] = True
        grown = mask.copy()
        for _ in range(self.corridor_grow):
            nxt = grown.copy()
            nxt[1:, :] |= grown[:-1, :]
            nxt[:-1, :] |= grown[1:, :]
            nxt[:, 1:] |= grown[:, :-1]
            nxt[:, :-1] |= grown[:, 1:]
            grown = nxt
        refined = self.planner.plan(start, goal, allowed=grown)
        return refined if refined is not None else fallback
