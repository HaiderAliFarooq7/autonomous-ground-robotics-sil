"""HTTP dashboard server (stdlib only, no ROS imports) so it can be tested without a robot.
State is pushed in by dashboard_node.py (or a fake feeder in tests)."""
import csv
import io
import json
import mimetypes
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
import yaml

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'web')


class State:
    def __init__(self, loc_file, static_yaml=None, results_dir=None):
        self.cv = threading.Condition()
        self.frames = {}          # name -> (jpeg bytes, seq)
        self.data = {}            # json-able live state
        self.events = []
        self.lidar_png = None
        self.lidar_meta = None
        self.lidar_ver = 0
        self.loc_file = loc_file
        self.results_dir = results_dir
        self.lock = threading.Lock()
        self.locations = []
        self.callbacks = {}
        self.teleop = None
        self.static_png, self.static_meta = None, None
        if static_yaml and os.path.exists(static_yaml):
            self.load_static(static_yaml)
        if loc_file and os.path.exists(loc_file):
            try:
                self.locations = json.load(open(loc_file))
            except Exception:
                self.locations = []

    def load_static(self, yml):
        meta = yaml.safe_load(open(yml))
        img = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(yml)), meta['image']), cv2.IMREAD_GRAYSCALE)
        self.static_png = grid_png(np.where(img > 250, 0, np.where(img < 10, 100, -1)).astype(np.int8))
        h, w = img.shape
        self.static_meta = dict(res=meta['resolution'], ox=meta['origin'][0], oy=meta['origin'][1], w=w, h=h)

    def set_frame(self, name, jpeg):
        with self.cv:
            seq = self.frames.get(name, (None, 0))[1] + 1
            self.frames[name] = (jpeg, seq)
            self.cv.notify_all()

    def set_lidar(self, grid, res, ox, oy):
        """grid: int8 (H,W) row 0 = bottom (y min)."""
        self.lidar_png = grid_png(grid)
        self.lidar_meta = dict(res=res, ox=ox, oy=oy, w=grid.shape[1], h=grid.shape[0])
        self.lidar_ver += 1

    def event(self, msg):
        self.events.append(dict(t=time.strftime('%H:%M:%S'), msg=msg))
        self.events = self.events[-60:]

    def save_locations(self):
        if self.loc_file:
            os.makedirs(os.path.dirname(self.loc_file) or '.', exist_ok=True)
            json.dump(self.locations, open(self.loc_file, 'w'), indent=1)


def grid_png(g):
    """int8 occupancy (row0 = bottom) -> RGBA PNG, row0 = top. unknown transparent."""
    g = g[::-1]
    out = np.zeros(g.shape + (4,), np.uint8)
    out[g == 0] = (236, 240, 244, 255)
    out[g == 100] = (24, 28, 36, 255)
    ok, buf = cv2.imencode('.png', out)
    return buf.tobytes()


def make_handler(state):
    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *a):
            pass

        def send(self, code, body, ctype='application/json', extra=None):
            if isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def body_json(self):
            n = int(self.headers.get('Content-Length', 0) or 0)
            try:
                return json.loads(self.rfile.read(n) or b'{}')
            except Exception:
                return {}

        def do_GET(self):
            p = urlparse(self.path).path
            try:
                if p in ('/', '/index.html'):
                    return self.page('index.html')
                if p in ('/third', '/vr', '/xr'):
                    return self.page({'/third': 'third.html', '/vr': 'vr.html', '/xr': 'xr.html'}[p])
                if p.startswith('/web/'):
                    return self.static(WEB, p[5:])
                if p.startswith('/files/') and state.results_dir:
                    return self.static(state.results_dir, p[7:])
                if p == '/state.json':
                    d = dict(state.data)
                    d['locations'] = state.locations
                    d['events'] = state.events[-25:]
                    d['maps'] = dict(static=state.static_meta, lidar=state.lidar_meta, lidar_ver=state.lidar_ver)
                    d['server_t'] = time.time()
                    return self.send(200, json.dumps(d))
                if p == '/map/static.png' and state.static_png:
                    return self.send(200, state.static_png, 'image/png')
                if p == '/map/lidar.png' and state.lidar_png:
                    return self.send(200, state.lidar_png, 'image/png')
                if p.startswith('/snap/'):
                    name = p[6:].rsplit('.', 1)[0]
                    fr = state.frames.get(name)
                    if not fr:
                        return self.send(404, '{"error":"no frame"}')
                    return self.send(200, fr[0], 'image/jpeg')
                if p.startswith('/stream/'):
                    return self.stream(p[8:].rsplit('.', 1)[0])
                if p == '/api/locations':
                    return self.send(200, json.dumps(state.locations))
                if p == '/api/locations.csv':
                    buf = io.StringIO()
                    w = csv.writer(buf)
                    w.writerow(['id', 'name', 'category', 'x', 'y', 'note', 'created'])
                    for l in state.locations:
                        w.writerow([l.get(k, '') for k in ('id', 'name', 'category', 'x', 'y', 'note', 'created')])
                    return self.send(200, buf.getvalue(), 'text/csv', {'Content-Disposition': 'attachment; filename=locations.csv'})
                if p == '/api/trials':
                    f = os.path.join(state.results_dir or '', 'summary.json')
                    return self.send(200, open(f).read() if os.path.exists(f) else '{}')
                return self.send(404, '{"error":"not found"}')
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            p = urlparse(self.path).path
            b = self.body_json()
            if p == '/api/locations':
                try:
                    loc = dict(id=int(time.time() * 1000) % 10 ** 9, name=str(b['name'])[:60], category=str(b.get('category', 'place'))[:30],
                               x=round(float(b['x']), 2), y=round(float(b['y']), 2), note=str(b.get('note', ''))[:200],
                               created=time.strftime('%Y-%m-%d %H:%M'))
                except Exception:
                    return self.send(400, '{"error":"need name,x,y"}')
                with state.lock:
                    state.locations.append(loc)
                    state.save_locations()
                state.event('location saved: %s (%.2f, %.2f)' % (loc['name'], loc['x'], loc['y']))
                return self.send(200, json.dumps(loc))
            if p == '/api/teleop':
                cb = state.callbacks.get('teleop')
                try:
                    lim = (0.5, 0.4, 0.7)
                    vx, vy, wz = [max(-l, min(l, float(b.get(k, 0.0)))) for k, l in zip(('vx', 'vy', 'wz'), lim)]
                except Exception:
                    return self.send(400, '{"error":"need vx,vy,wz"}')
                if cb:
                    cb(vx, vy, wz)
                state.teleop = dict(vx=vx, vy=vy, wz=wz, t=time.time())
                return self.send(200, '{"ok":true}')
            if p == '/api/goto':
                cb = state.callbacks.get('goto')
                try:
                    x, y = float(b['x']), float(b['y'])
                except Exception:
                    return self.send(400, '{"error":"need x,y"}')
                if cb:
                    cb(x, y)
                state.event('go to (%.2f, %.2f)' % (x, y))
                return self.send(200, '{"ok":true}')
            if p == '/api/say':
                cb = state.callbacks.get('say')
                txt = str(b.get('text', ''))[:200]
                if not cb or not txt:
                    return self.send(400, '{"error":"need text"}')
                state.event('you: %s' % txt)
                cb(txt)
                return self.send(200, '{"ok":true}')
            if p == '/api/cmd':
                cmd = b.get('cmd', '')
                cb = state.callbacks.get('cmd')
                if cmd not in ('survey_start', 'survey_stop', 'save_map', 'reset_map', 'explore', 'follow', 'home', 'patrol', 'stop') or not cb:
                    return self.send(400, '{"error":"unknown cmd"}')
                state.event('command: %s' % cmd)
                return self.send(200, json.dumps(dict(ok=True, result=cb(cmd))))
            return self.send(404, '{"error":"not found"}')

        def do_DELETE(self):
            p = urlparse(self.path).path
            if p.startswith('/api/locations/'):
                try:
                    lid = int(p.rsplit('/', 1)[1])
                except ValueError:
                    return self.send(400, '{"error":"bad id"}')
                with state.lock:
                    state.locations = [l for l in state.locations if l['id'] != lid]
                    state.save_locations()
                return self.send(200, '{"ok":true}')
            return self.send(404, '{}')

        def page(self, name):
            return self.send(200, open(os.path.join(WEB, name), 'rb').read(), 'text/html; charset=utf-8')

        def static(self, root, rel):
            full = os.path.realpath(os.path.join(root, unquote(rel)))
            if not full.startswith(os.path.realpath(root) + os.sep) or not os.path.isfile(full):
                return self.send(404, '{}')
            ctype = mimetypes.guess_type(full)[0] or 'application/octet-stream'
            return self.send(200, open(full, 'rb').read(), ctype)

        def stream(self, name):
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()
            last = -1
            try:
                while True:
                    with state.cv:
                        state.cv.wait_for(lambda: state.frames.get(name, (None, -1))[1] != last, timeout=2.0)
                        fr = state.frames.get(name)
                    if not fr or fr[1] == last:
                        continue
                    last = fr[1]
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n' % len(fr[0]))
                    self.wfile.write(fr[0])
                    self.wfile.write(b'\r\n')
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
    return H


def serve(state, port=8080, host='0.0.0.0', https_port=0, cert=None, key=None):
    srv = ThreadingHTTPServer((host, port), make_handler(state))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if https_port and cert and os.path.exists(cert):
        import ssl
        s2 = ThreadingHTTPServer((host, https_port), make_handler(state))
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert, key)
        s2.socket = ctx.wrap_socket(s2.socket, server_side=True)
        s2.daemon_threads = True
        threading.Thread(target=s2.serve_forever, daemon=True).start()
    return srv
