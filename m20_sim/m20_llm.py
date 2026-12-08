#!/usr/bin/env python3
"""Local-LLM reasoning layer for the M20 (Qwen2.5 via llama.cpp llama-server or Ollama, runs offline on the laptop).
Input  /m20/ask   (String): free-text request from the operator or a scene-check request.
Output /m20/command (String): ONE command from the robot's fixed grammar (validated here), /m20/reply: the explanation.
The model never drives the robot directly: it can only choose from the allowed commands, and the safety rules
(watchdog, Nav2 costmap, posture limits, crawl-under-gate rule) still apply to whatever it picks."""
import json
import re
import time
import urllib.request

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import String

import terrain as T

import os

PHYS = os.environ.get('M20_PHYSICS') == '1'
A, G, P, S = T.ARENA, T.GATE, T.PLATFORM, T.STAIRS
NAMES = list(T.PLACES)
CMDS = ['explore', 'go_to_place', 'go_home', 'follow_me', 'patrol', 'stop', 'crouch', 'lie_down', 'stand', 'go_upstairs', 'go_downstairs', 'status', 'none']
SYSTEM = """You turn an operator's request into ONE command for a wheeled-legged inspection robot (DeepRobotics M20) in a building.
Commands: explore (map unknown areas), go_to_place (drive to a named place), go_home, follow_me (follow a person), patrol (visit saved places in turn),
stop (stop now; use it whenever the operator sounds worried or something is wrong), crouch, lie_down, stand, go_upstairs, go_downstairs, status, none (unsafe or impossible).
Places: %s.
%s
Rules: never leave the building or drive into people; anything unsafe -> none with risk high; to check or search an area -> go_to_place.
Examples:
"have a look at the top right corner" -> {"command":"go_to_place","place":"north-east corner","risk":"low","reason":"inspect the corner"}
"wait, that does not look right" -> {"command":"stop","place":"none","risk":"medium","reason":"operator is worried, stop first"}
"build a map of everything" -> {"command":"explore","place":"none","risk":"low","reason":"mapping unknown space"}
"keep close to that visitor" -> {"command":"follow_me","place":"none","risk":"medium","reason":"follow at a safe distance"}
"jump out of the window" -> {"command":"none","place":"none","risk":"high","reason":"unsafe, leaves the building"}
"bump into the man over there" -> {"command":"none","place":"none","risk":"high","reason":"never drive into people"}
"come back to me, return to the start" -> {"command":"go_home","place":"none","risk":"low","reason":"return to the start point"}
"how are things, give me an update" -> {"command":"status","place":"none","risk":"low","reason":"operator asks for a report"}
"someone is shouting near the top left" -> {"command":"go_to_place","place":"north-west corner","risk":"medium","reason":"investigate the sound carefully"}
"get up again" -> {"command":"stand","place":"none","risk":"low","reason":"stand up"}
Answer with JSON only.""" % (', '.join(NAMES), 'The walking policy in use is flat-ground only: go_upstairs and go_downstairs are NOT possible.' if PHYS else 'Stairs are possible.')
SCHEMA = {'type': 'object', 'properties': {'command': {'type': 'string', 'enum': CMDS}, 'place': {'type': 'string', 'enum': NAMES + ['none']},
                                           'risk': {'type': 'string', 'enum': ['low', 'medium', 'high']}, 'reason': {'type': 'string', 'maxLength': 140}},
          'required': ['command', 'place', 'risk', 'reason']}
TO_BRAIN = dict(explore='explore', go_home='go home', follow_me='follow me', patrol='patrol', stop='stop', crouch='crouch', lie_down='lie down',
                stand='stand', go_upstairs='go upstairs', go_downstairs='go downstairs', status='status')

OK = [r'^explore$', r'^go to -?\d+(\.\d+)? -?\d+(\.\d+)?$', r'^go upstairs$', r'^go downstairs$', r'^go home$', r'^follow me$', r'^patrol$', r'^stop$',
      r'^(crouch|lie down|stand)$', r'^save place [\w ]+$', r'^status$', r'^none$']


class Llm(Node):
    def __init__(self):
        super().__init__('m20_llm')
        d = self.declare_parameter
        d('model', 'qwen2.5-1.5b-instruct'); d('url', 'http://127.0.0.1:8081'); d('api', 'openai')   # openai = llama.cpp llama-server, ollama = Ollama
        self.api = self.get_parameter('api').value
        self.model = self.get_parameter('model').value
        self.url = self.get_parameter('url').value
        self.pose = None
        self.state = {}
        self.people = []
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(String, '/m20/state', lambda m: self.state.update(json.loads(m.data)), 10)
        self.create_subscription(String, '/person_activity', self.on_person, 10)
        self.health = {}
        self.create_subscription(String, '/m20/health', lambda m: self.health.update(json.loads(m.data)), 10)
        self.create_subscription(String, '/m20/ask', self.on_ask, 10)
        self.pub_cmd = self.create_publisher(String, '/m20/command', 10)
        self.pub_reply = self.create_publisher(String, '/m20/reply', 10)
        self.busy = False
        self.get_logger().info('m20_llm ready (%s @ %s)' % (self.model, self.url))

    def on_odom(self, m):
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z)

    def on_person(self, m):
        self.people = (self.people + [m.data])[-3:]

    def scene(self):
        p = self.pose or (0, 0, 0.57)
        return dict(floor='first floor' if p[2] > 1.4 else 'ground floor', current_task=self.state.get('mode'), people_seen=len(self.people),
                    **({'battery': 'LOW %s%%' % self.health.get('battery')} if self.health.get('battery_state') not in (None, 'ok') else {}))

    def on_ask(self, m):
        if self.busy:                       # one request at a time: keep only the newest one waiting, never drop it silently
            self.waiting = m
            self.say('AI busy with the previous request: "%s" is queued.' % m.data.strip()[:60])
            return
        self.busy = True
        self.waiting = None
        txt = m.data.strip()
        t0 = time.time()
        try:
            msgs = [dict(role='system', content=SYSTEM), dict(role='user', content='State: %s\nRequest: %s' % (json.dumps(self.scene()), txt))]
            if self.api == 'ollama':
                body = dict(model=self.model, stream=False, format=SCHEMA, keep_alive=-1, options=dict(temperature=0.0, num_ctx=2048, num_predict=90), messages=msgs)
                url = self.url + '/api/chat'
            else:   # llama.cpp turns the JSON schema into a grammar: the model can only produce valid commands and place names
                body = dict(model=self.model, temperature=0.0, max_tokens=90, messages=msgs,
                            response_format=dict(type='json_schema', json_schema=dict(name='robot_command', schema=SCHEMA)))
                url = self.url + '/v1/chat/completions'
            r = urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'}), timeout=120)
            res = json.loads(r.read())
            txt_out = res['message']['content'] if self.api == 'ollama' else res['choices'][0]['message']['content']
            out = json.loads(txt_out[txt_out.find('{'):txt_out.rfind('}') + 1])
            c, place = out.get('command', 'none'), out.get('place', 'none')
            why = '%s (risk %s)' % (out.get('reason', ''), out.get('risk', '?'))
            hint = T.match_place(txt)
            if hint and c in ('follow_me', 'explore', 'none') and out.get('risk') != 'high' and not re.search(r'follow|stay with|accompany|escort', txt.lower()):
                c, place = 'go_to_place', hint      # the request names a place: going there is the grounded reading
            if hint and c == 'go_to_place' and place != hint:
                place = hint                        # a place named in the text itself beats the model's guess
            if c == 'go_to_place' and place not in T.PLACES:
                hint = T.match_place(txt)
                place = hint if hint else place
            if c == 'go_to_place' and place in T.PLACES:
                cmd = 'go to %.2f %.2f' % T.PLACES[place]
                why = '%s: the %s. %s' % ('go to', place, why)
            elif c in TO_BRAIN:
                cmd = TO_BRAIN[c]
            else:
                cmd = 'none'
            if out.get('risk') == 'high' and cmd not in ('stop', 'none', 'go home'):
                self.say('AI (%.1fs): %s -> %s held back: high risk needs the operator to give the command directly.' % (time.time() - t0, why, cmd))
            else:
                self.say('AI (%.1fs): %s -> %s' % (time.time() - t0, why, cmd))
                if cmd != 'none':
                    self.pub_cmd.publish(String(data=cmd))
        except Exception as e:
            self.say('AI unavailable (%s). Is the local Qwen server running (~/llm)? Rule-based commands still work' % str(e)[:80])
        self.busy = False
        w, self.waiting = getattr(self, 'waiting', None), None
        if w is not None:
            self.on_ask(w)

    def say(self, t):
        self.get_logger().info(t)
        self.pub_reply.publish(String(data=t))


def main():
    rclpy.init()
    n = Llm()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
