import os
import sys
import numpy as np

out = sys.argv[1] if len(sys.argv) > 1 else 'test_map'
res = 0.05
size = 5.4
ox = oy = -2.7
n = int(size / res)
img = np.full((n, n), 254, dtype=np.uint8)
wall = int(0.1 / res)
img[:wall, :] = 0
img[-wall:, :] = 0
img[:, :wall] = 0
img[:, -wall:] = 0
yy, xx = np.mgrid[0:n, 0:n]
wx = ox + (xx + 0.5) * res
wy = oy + (n - 1 - yy + 0.5) * res
for cx, cy in [(-1.1, -1.1), (-1.1, 0.0), (-1.1, 1.1), (0.0, -1.1), (0.0, 0.0),
               (0.0, 1.1), (1.1, -1.1), (1.1, 0.0), (1.1, 1.1)]:
    img[np.hypot(wx - cx, wy - cy) < 0.15] = 0
with open(out + '.pgm', 'wb') as f:
    f.write(b'P5\n%d %d\n255\n' % (n, n))
    f.write(img.tobytes())
with open(out + '.yaml', 'w') as f:
    f.write('image: %s\nmode: trinary\nresolution: %s\norigin: [%s, %s, 0]\nnegate: 0\n'
            'occupied_thresh: 0.65\nfree_thresh: 0.25\n' % (os.path.basename(out) + '.pgm', res, ox, oy))
