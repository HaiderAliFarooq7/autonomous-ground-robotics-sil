import math

ARENA = dict(x0=-5.0, x1=5.0, y0=-4.0, y1=4.0, wall=0.15, wall_h=0.6)
BOXES = [(-2.0, 1.4, 1.2, 1.2), (2.8, 1.0, 1.0, 1.6), (2.2, -1.0, 0.8, 0.8)]
CYLS = [(0.0, 2.0, 0.3)]
ROBOT_START = (-4.2, 0.6, 0.0)
CAM = dict(x=0.0, y=-4.6, z=4.5, roll=0.0, pitch=0.65, yaw=math.pi / 2,
           hfov=1.5, width=640, height=480)
PEOPLE = {
    'person_walker': dict(stops=[(-4.0, 3.2, 0.0), (4.0, 3.2, 0.0)], speed=0.8),
    'person_runner': dict(stops=[(-3.0, -2.3, 2.0), (3.0, -2.3, 2.0)], speed=2.5),
    'person_stayer': dict(stops=[(-3.5, -0.8, 4.0), (0.8, -0.8, 55.0)], speed=0.9),
}
STAY_POINT = (0.8, -0.8)
MAP_RES = 0.05
MAP_PAD = 0.5
ACTOR_Z = 0.0

# --- dashboard / mapping / 360 additions ---
CAM_HFOV = 1.62          # 92.8 deg: four cameras at 90 deg spacing overlap, no gaps in the 360 view
RING_W, RING_H = 960, 720   # ring camera resolution
PANO_W, PANO_H, PANO_LAT = 1920, 480, 50.0   # equirectangular size, vertical span in degrees
SURVEY = [(-3.6, -2.8), (0.0, -3.0), (3.8, -3.0), (4.1, -0.2), (3.8, 2.9), (1.0, 3.1), (-1.2, 3.2),
          (-4.0, 3.0), (-3.7, 0.0), (-0.6, 0.4), (1.0, -2.0), (-4.2, 0.6)]
PERSON_H = 1.7           # m, used for range-from-bbox in the 360 view
