import subprocess, threading, time, math

WORLD = "camera_world"
PATHS = {
    "person_walker": [(0,-14,3.32),(6,-14,0.5),(100,-14,0.5),(106,-14,-3.17),(112,-14,3.32)],
    "person_runner": [(0,-19,-1.5),(5,-6,-1.5),(5.5,-6,-1.5),(10.5,-19,-1.5),(11,-19,-1.5)],
    "person_stayer": [(0,-11,2.5),(30,-11,2.5),(36,-11,-0.5),(66,-11,-0.5),(72,-11,2.5)],
}

def pos(path, t):
    t = t % path[-1][0]
    for a, b in zip(path, path[1:]):
        if a[0] <= t <= b[0]:
            k = 0 if b[0] == a[0] else (t - a[0]) / (b[0] - a[0])
            x = a[1] + k * (b[1] - a[1])
            y = a[2] + k * (b[2] - a[2])
            return x, y, math.atan2(b[2] - a[2], b[1] - a[1]), (a[1], a[2]) != (b[1], b[2])
    return path[0][1], path[0][2], 0.0, False

def run(name, path):
    t0 = time.time()
    last_yaw = 0.0
    while True:
        x, y, yaw, moving = pos(path, time.time() - t0)
        if moving:
            last_yaw = yaw
        req = (f'name: "{name}", position: {{x: {x:.3f}, y: {y:.3f}, z: 0.0}}, '
               f'orientation: {{z: {math.sin(last_yaw/2):.4f}, w: {math.cos(last_yaw/2):.4f}}}')
        subprocess.run(["ign", "service", "-s", f"/world/{WORLD}/set_pose",
                        "--reqtype", "ignition.msgs.Pose", "--reptype", "ignition.msgs.Boolean",
                        "--timeout", "300", "--req", req],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

for n, p in PATHS.items():
    threading.Thread(target=run, args=(n, p), daemon=True).start()
print("moving people... Ctrl+C to stop")
while True:
    time.sleep(1)
