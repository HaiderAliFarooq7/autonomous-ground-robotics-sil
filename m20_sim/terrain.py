"""Shared geometry of the M20 test building: ground floor, a staircase and a first-floor platform (metres, world frame)."""
import math
import re
import os

PLATFORM = dict(x0=1.4, x1=4.95, y0=1.9, y1=3.95, h=1.0)
STAIRS = dict(x0=1.6, x1=2.7, y_top=1.9, n=6, tread=0.28, h=1.0)
STAIR_X = (STAIRS['x0'] + STAIRS['x1']) / 2.0          # centre line of the staircase
STAIR_Y0 = STAIRS['y_top'] - STAIRS['n'] * STAIRS['tread']
BASE_PT = (STAIR_X, STAIR_Y0 - 0.8)                     # approach point on the ground floor (facing +y)
TOP_PT = (STAIR_X, STAIRS['y_top'] + 1.0)               # approach point on the first floor (facing -y)
SLOPE = STAIRS['h'] / (STAIRS['n'] * STAIRS['tread'])


def on_stairs(x, y):
    return STAIRS['x0'] <= x <= STAIRS['x1'] and STAIR_Y0 <= y < STAIRS['y_top']


def height(x, y):
    """floor height under (x, y)."""
    if on_stairs(x, y):
        k = int((y - STAIR_Y0) / STAIRS['tread']) + 1
        return min(k, STAIRS['n']) * STAIRS['h'] / STAIRS['n']
    p = PLATFORM
    if p['x0'] <= x <= p['x1'] and p['y0'] <= y <= p['y1']:
        return p['h']
    return 0.0


def pitch_on_stairs(x, y, yaw):
    """body pitch (rad, positive = nose down) that follows the stair slope for the current heading."""
    return -math.atan(SLOPE * math.sin(yaw)) if on_stairs(x, y) else 0.0


# low gate in a partition wall across the room (clearance 0.52 m): the standing M20 (~0.87 m with its camera mast) cannot pass, so it must lie down
GATE = dict(cx=-3.0, y=-1.5, half=0.8, thick=0.15, clear_lo=0.52, clear_hi=0.62)
if os.environ.get('M20_PHYSICS') == '1':    # the SDK walking policy has no lying-down crawl: keep the lintel above the standing robot
    GATE.update(clear_lo=1.0, clear_hi=1.1)


def floor_of(x, y):
    return 1 if height(x, y) > 0.5 else 0


def near_gate(x, y, d_before=2.0):
    g = GATE
    return abs(x - g['cx']) < g['half'] + 0.35 and abs(y - g['y']) < d_before


# ---------------------------------------------------------------- big building layout (shared by the world builder and the person simulator)
ARENA = (-10.0, -7.0, 10.0, 7.0)                     # x0, y0, x1, y1
BOXES = [(-2.0, 1.4, 1.2, 1.2), (3.9, -0.3, 1.0, 1.2), (-7.0, 3.0, 1.5, 1.0), (-6.5, -0.3, 1.0, 1.0), (-1.5, 5.5, 2.0, 0.8),
         (3.0, 5.8, 1.5, 0.8), (8.5, 1.0, 1.2, 1.2), (8.5, 5.5, 1.5, 1.5),
         (-7.0, -3.5, 2.0, 1.0), (-3.0, -5.0, 1.2, 1.2), (1.0, -3.2, 1.6, 0.8), (4.0, -5.5, 1.0, 2.0), (8.5, -4.5, 1.2, 1.2), (-8.5, -6.0, 1.0, 1.0)]
CYLS = [(-4.0, 4.5, 0.35), (-8.5, 5.5, 0.4), (9.2, 3.0, 0.4), (-5.5, -2.5, 0.35), (0.0, -6.0, 0.4), (6.5, -4.8, 0.45), (9.0, -6.0, 0.35)]
T_WALL = 0.15
DOOR_X = (7.8, 9.2)                                   # ordinary doorway (no lintel) in the y=-1.5 partition: people and the robot can use it
PARTS = [(ARENA[0], GATE['cx'] - GATE['half'], GATE['y']),      # (x0, x1, y) horizontal partition pieces
         (GATE['cx'] + GATE['half'], DOOR_X[0], GATE['y']), (DOOR_X[1], ARENA[2], GATE['y'])]
VWALLS = [(7.0, -1.5, 3.0), (7.0, 4.2, 7.0)]          # (x, y0, y1) vertical partition with a door at y 3.0..4.2


def human_obstacles():
    """static obstacles on the ground floor as seen by a person: rectangles (x0,y0,x1,y1) and circles (x,y,r)."""
    t = T_WALL / 2
    R = [(x - sx / 2, y - sy / 2, x + sx / 2, y + sy / 2) for x, y, sx, sy in BOXES]
    R += [(a, GATE['y'] - t, b, GATE['y'] + t) for a, b, _ in PARTS]
    R.append((GATE['cx'] - GATE['half'], GATE['y'] - t, GATE['cx'] + GATE['half'], GATE['y'] + t))   # low gate: a person cannot pass
    R += [(x - t, y0, x + t, y1) for x, y0, y1 in VWALLS]
    R.append((PLATFORM['x0'] - 0.1, STAIR_Y0 - 0.1, PLATFORM['x1'], PLATFORM['y1']))                 # stairs + first-floor block
    return R, list(CYLS)


def rough(x, y):
    """difficult terrain where the M20 should walk on its legs instead of rolling (stairs and the 0.7 m before/after them)."""
    return STAIRS['x0'] - 0.25 <= x <= STAIRS['x1'] + 0.25 and STAIR_Y0 - 0.7 <= y <= STAIRS['y_top'] + 0.7

# named places the operator and the AI planner can use (free spots with >= 0.8 m clearance, checked against human_obstacles)
PLACES = {'north-west corner': (-8.5, 4.25), 'north-east corner': (8.0, 3.75), 'south-west corner': (-8.75, -4.5),
          'south-east corner': (7.75, -6.0), 'centre': (0.0, 0.0), 'doorway': (8.5, -0.6), 'gate': (-3.0, -2.55), 'stairs': BASE_PT}
PLACE_ALIASES = {'nw corner': 'north-west corner', 'top left': 'north-west corner', 'ne corner': 'north-east corner', 'top right': 'north-east corner',
                 'sw corner': 'south-west corner', 'bottom left': 'south-west corner', 'se corner': 'south-east corner', 'bottom right': 'south-east corner',
                 'center': 'centre', 'middle': 'centre', 'door': 'doorway', 'entrance': 'doorway', 'exit': 'doorway', 'steps': 'stairs', 'low gate': 'gate', 'staircase': 'stairs', 'stair': 'stairs'}
for _k in list(PLACES):
    PLACE_ALIASES[_k] = _k
    PLACE_ALIASES[_k.replace('-', ' ')] = _k
    PLACE_ALIASES[_k.replace('-', '')] = _k


def match_place(text, cutoff=0.8):
    """named place mentioned in free text, tolerant to typos ('goo to the dor' -> doorway); None if nothing close"""
    import difflib
    t = ' ' + re.sub(r'[^a-z ]', ' ', text.lower().replace('-', ' ')) + ' '
    if re.search(r'corner|end|side', t):     # 'the corner on the far right at the bottom' -> south-east corner
        ns = 'north' if re.search(r' (top|upper|north|back|far end) ', t) else 'south' if re.search(r' (bottom|lower|south|front) ', t) else None
        ew = 'west' if re.search(r' (left|west) ', t) else 'east' if re.search(r' (right|east) ', t) else None
        if ns and ew:
            return '%s-%s corner' % (ns, ew)
    for a in sorted(PLACE_ALIASES, key=len, reverse=True):
        if ' %s ' % a.replace('-', ' ') in t:
            return PLACE_ALIASES[a]
    words = t.split()
    grams = words + [' '.join(words[i:i + 2]) for i in range(len(words) - 1)] + [' '.join(words[i:i + 3]) for i in range(len(words) - 2)]
    best, score = None, cutoff
    for g in grams:
        if len(g) < 3:
            continue
        for a in PLACE_ALIASES:
            r = difflib.SequenceMatcher(None, g, a.replace('-', ' ')).ratio()
            if r > score:
                best, score = PLACE_ALIASES[a], r
    return best
