import os
import numpy as np


def _read_pgm(path):
    with open(path, 'rb') as f:
        data = f.read()
    if data[:2] != b'P5':
        from PIL import Image
        return np.array(Image.open(path).convert('L'), dtype=np.float64)
    tokens = []
    pos = 2
    while len(tokens) < 3:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b'#':
            while data[pos:pos + 1] != b'\n':
                pos += 1
            continue
        start = pos
        while not data[pos:pos + 1].isspace():
            pos += 1
        tokens.append(data[start:pos])
    pos += 1
    w, h, maxval = int(tokens[0]), int(tokens[1]), int(tokens[2])
    dtype = np.uint8 if maxval < 256 else '>u2'
    arr = np.frombuffer(data, dtype=dtype, count=w * h, offset=pos).reshape(h, w)
    return arr.astype(np.float64) * (255.0 / maxval)


def _read_map_yaml(path):
    cfg = {}
    with open(path) as f:
        for line in f:
            line = line.split('#')[0].strip()
            if ':' not in line:
                continue
            k, v = line.split(':', 1)
            cfg[k.strip()] = v.strip().strip('"').strip("'")
    cfg['resolution'] = float(cfg['resolution'])
    cfg['origin'] = [float(x) for x in cfg['origin'].strip('[]').split(',')]
    cfg['negate'] = int(float(cfg.get('negate', 0)))
    cfg['occupied_thresh'] = float(cfg.get('occupied_thresh', 0.65))
    cfg['free_thresh'] = float(cfg.get('free_thresh', 0.25))
    img = os.path.expanduser(cfg['image'])
    if not os.path.isabs(img):
        img = os.path.join(os.path.dirname(os.path.abspath(path)), img)
    cfg['image'] = img
    return cfg


class GridMap:
    MOVES_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    MOVES_8 = MOVES_4 + [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    def __init__(self, width, height, cell_size=0.2, origin=(0.0, 0.0)):
        self.W = width
        self.H = height
        self.cell_size = cell_size
        self.ox, self.oy = origin
        self.grid = np.zeros((width, height), dtype=np.uint8)
        self.raw = None
        self.fine_occ = None
        self.fine_res = None
        self._edt = None
        self._edt_res = None

    @classmethod
    def from_nav2_map(cls, yaml_path, cell_size=0.1):
        cfg = _read_map_yaml(yaml_path)
        res = cfg['resolution']
        pix = _read_pgm(cfg['image'])
        p = pix / 255.0 if cfg['negate'] else (255.0 - pix) / 255.0
        free = p < cfg['free_thresh']
        free = free[::-1, :].T
        fine_occ = ~free
        factor = max(1, int(round(cell_size / res)))
        wf, hf = fine_occ.shape
        wc = -(-wf // factor)
        hc = -(-hf // factor)
        padded = np.ones((wc * factor, hc * factor), dtype=bool)
        padded[:wf, :hf] = fine_occ
        coarse = padded.reshape(wc, factor, hc, factor).any(axis=(1, 3))
        gm = cls(wc, hc, cell_size=res * factor, origin=(cfg['origin'][0], cfg['origin'][1]))
        gm.grid = coarse.astype(np.uint8)
        gm.raw = gm.grid.copy()
        gm.fine_occ = fine_occ
        gm.fine_res = res
        return gm

    def add_rectangle(self, x0, y0, x1, y1):
        self.grid[x0:x1, y0:y1] = 1

    def inflate_obstacles(self, robot_radius):
        from scipy.ndimage import binary_dilation, generate_binary_structure
        if self.raw is None:
            self.raw = self.grid.copy()
        r_cells = int(np.ceil(robot_radius / self.cell_size))
        struct = generate_binary_structure(2, 2)
        inflated = binary_dilation(self.raw, structure=struct, iterations=r_cells)
        self.grid = inflated.astype(np.uint8)

    def is_free(self, i, j):
        return 0 <= i < self.W and 0 <= j < self.H and self.grid[i, j] == 0

    def neighbors(self, i, j, connectivity=8):
        moves = self.MOVES_8 if connectivity == 8 else self.MOVES_4
        for di, dj in moves:
            ni, nj = i + di, j + dj
            if not self.is_free(ni, nj):
                continue
            if di != 0 and dj != 0:
                if not (self.is_free(i + di, j) and self.is_free(i, j + dj)):
                    continue
                cost = self.cell_size * np.sqrt(2)
            else:
                cost = self.cell_size
            yield (ni, nj), cost

    def cell_to_world(self, i, j):
        return (self.ox + i * self.cell_size + self.cell_size / 2,
                self.oy + j * self.cell_size + self.cell_size / 2)

    def world_to_cell(self, x, y):
        return (int(np.floor((x - self.ox) / self.cell_size)),
                int(np.floor((y - self.oy) / self.cell_size)))

    def snap_free(self, cell, max_radius=15):
        i, j = cell
        if self.is_free(i, j):
            return (i, j)
        for r in range(1, max_radius + 1):
            best = None
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    if max(abs(di), abs(dj)) != r:
                        continue
                    if self.is_free(i + di, j + dj):
                        d = di * di + dj * dj
                        if best is None or d < best[0]:
                            best = (d, (i + di, j + dj))
            if best is not None:
                return best[1]
        return None

    def _build_clearance(self):
        from scipy.ndimage import distance_transform_edt
        if self.fine_occ is not None:
            occ, res = self.fine_occ, self.fine_res
        else:
            occ = (self.raw if self.raw is not None else self.grid).astype(bool)
            res = self.cell_size
        self._edt = distance_transform_edt(~occ) * res - res / 2.0
        self._edt_res = res

    def clearance(self, x, y):
        if self._edt is None:
            self._build_clearance()
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        i = np.floor((x - self.ox) / self._edt_res).astype(int)
        j = np.floor((y - self.oy) / self._edt_res).astype(int)
        inside = (i >= 0) & (i < self._edt.shape[0]) & (j >= 0) & (j < self._edt.shape[1])
        out = np.zeros(np.shape(x))
        out[inside] = np.maximum(self._edt[i[inside], j[inside]], 0.0)
        return out

    def extent(self):
        return (self.ox, self.ox + self.W * self.cell_size,
                self.oy, self.oy + self.H * self.cell_size)
