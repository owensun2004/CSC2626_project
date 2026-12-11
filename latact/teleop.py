"""Keyboard teleoperation of the Adroit hand in the latent action space of a frozen decoder, in the browser.

The simulation runs on this machine (headless, EGL); a small web page streams the camera and reads the keyboard:
  1 .. 8        select latent dimension z1 .. z8 (keys 1-9 for larger latents)
  Up / Down     increase / decrease the selected dimension (held: changes at `z_speed` per second)
  Left / Right  select the previous / next dimension
  Space         set the selected dimension back to 0   (Shift+Space: all dimensions to 0)
  P pause, R reset the episode (the current one is saved first)
Latents keep their value when the key is released (an unconditional decoder maps z to an absolute pose). Every
env step decodes the current z (chunked decoders: one z -> H actions, re-decoded every H steps). Each episode is
saved to <out_dir>/ep_XXX/{rollout.npz, video.mp4, result.json}, so teleop sessions double as latent-space demos.

  python -m latact.teleop --config latact/configs/teleop.yaml [--set env.task=door decoder.checkpoint=...]
then open http://localhost:<port> (over SSH: VS Code forwards the port automatically when run in its terminal;
otherwise `ssh -L 8765:localhost:8765 <host>`).
"""
import argparse
import io
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import yaml
from PIL import Image

from latact.envs import SUCCESS_STEPS, make_env
from latact.llm_agent import Camera, Decoder, ball_dropped, resolve, set_dotted, world_positions

KEYS = {"ArrowUp", "ArrowDown"}


class Teleop:
    def __init__(self, cfg):
        self.cfg = cfg
        ec, dc = cfg["env"], cfg["decoder"]
        self.task = ec["task"]
        env0 = make_env(self.task, "std", "none")
        act_dim = env0.action_space.shape[0]
        env0.close()
        self.dec = Decoder(resolve(dc["checkpoint"], dc.get("cache_dir")), act_dim, dc.get("repeat", 1))
        self.env = make_env(self.task, "std", self.dec.cond_mode, render=ec.get("camera") is None,
                            width=ec["image_size"], height=ec["image_size"], max_episode_steps=ec["episode_steps"])
        self.cam = Camera(self.env, ec["image_size"], ec.get("camera"))
        self.out_dir = cfg["logging"]["out_dir"].format(task=self.task, time=time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.out_dir, exist_ok=True)
        yaml.safe_dump(cfg, open(os.path.join(self.out_dir, "config.yaml"), "w"), sort_keys=False)
        self.lock = threading.Lock()
        self.z = np.zeros(self.dec.dim)
        self.sel, self.held, self.paused, self.reset_req = 0, set(), False, False
        self.ep, self.jpeg, self.frame_id, self.status = 0, b"", 0, {}
        self.new_episode()

    # ------------------------------------------------------------------------------------------- episode
    def new_episode(self):
        ec = self.cfg["env"]
        self.o, _ = self.env.reset(seed=ec["seed"] + self.ep)
        self.t, self.ret, self.goal, self.queue, self.end = 0, 0.0, 0, [], None
        self.hist, self.frames = [], []
        self.render()

    def save_episode(self):
        if not self.hist:
            return
        d = os.path.join(self.out_dir, f"ep_{self.ep:03d}")
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, "rollout.npz"), **{k: np.array([h[k] for h in self.hist]) for k in self.hist[0]})
        if self.cfg["logging"].get("video", True) and self.frames:
            import imageio.v2 as imageio

            fps = self.cfg["control"]["steps_per_s"] / self.cfg["control"]["render_every"]
            imageio.mimsave(os.path.join(d, "video.mp4"), self.frames, fps=fps)
        res = dict(episode=self.ep, seed=self.cfg["env"]["seed"] + self.ep, steps=self.t, end=self.end or "reset",
                   ret=self.ret, goal_steps=self.goal, success=bool(self.goal > SUCCESS_STEPS[self.task]))
        json.dump(res, open(os.path.join(d, "result.json"), "w"), indent=1)
        print(f"saved {d}: {res}", flush=True)
        self.ep += 1

    # ----------------------------------------------------------------------------------------------- sim
    def render(self):
        f = self.cam()
        if self.cfg["logging"].get("video", True):
            self.frames.append(f)
        buf = io.BytesIO()
        Image.fromarray(f).save(buf, format="JPEG", quality=85)
        u = self.env.unwrapped
        with self.lock:
            self.jpeg, self.frame_id = buf.getvalue(), self.frame_id + 1
            self.status = dict(task=self.task, episode=self.ep, t=self.t, T=self.cfg["env"]["episode_steps"],
                               ret=round(self.ret, 2), goal=self.goal, need=SUCCESS_STEPS[self.task],
                               end=self.end, paused=self.paused, z=np.round(self.z, 2).tolist(), sel=self.sel,
                               clip=self.cfg["control"]["z_clip"], decoder=os.path.basename(self.cfg["decoder"]["checkpoint"]),
                               world={k: np.round(v, 3).tolist() for k, v in world_positions(self.task, u).items()})

    def step(self):
        cc = self.cfg["control"]
        dt = 1.0 / cc["steps_per_s"]
        with self.lock:
            up, down = "ArrowUp" in self.held, "ArrowDown" in self.held
            if up != down:
                self.z[self.sel] += (1 if up else -1) * cc["z_speed"] * dt
                self.z = np.clip(self.z, -cc["z_clip"], cc["z_clip"])
            z, reset, paused = self.z.copy(), self.reset_req, self.paused
            self.reset_req = False
        if reset:
            self.save_episode()
            self.new_episode()
            return
        if paused or self.end:
            self.render()
            return
        if not self.queue:
            self.queue = self.dec.decode(z, self.o["cond"])
        state, act, world = self.o["policy"].copy(), self.queue.pop(0), world_positions(self.task, self.env.unwrapped)
        self.o, r, term, trunc, info = self.env.step(act)
        self.ret += float(r)
        self.goal += int(info["success"])
        self.hist.append(dict(t=self.t, z=z, state=state, action=act, reward=float(r), success=float(info["success"]),
                              **{f"world_{k}": v for k, v in world.items()}))
        self.t += 1
        if ball_dropped(self.task, self.env, self.cfg["env"]):
            self.end = "ball fell off the table"
        elif term or trunc:
            self.end = "time limit" if trunc else "terminated"
        if self.end or self.t % cc["render_every"] == 0:
            self.render()
        if self.end and cc.get("auto_reset", True):
            self.render()
            time.sleep(1.0)
            with self.lock:
                self.reset_req = True

    def run(self):
        dt = 1.0 / self.cfg["control"]["steps_per_s"]
        nxt = time.time()
        while True:
            self.step()
            nxt += dt
            time.sleep(max(0.0, nxt - time.time()))
            if time.time() - nxt > 0.5:  # cannot keep up: do not try to catch up
                nxt = time.time()

    # ------------------------------------------------------------------------------------------- input
    def key(self, k, down, shift=False):
        with self.lock:
            if k in KEYS:
                (self.held.add if down else self.held.discard)(k)
            elif not down:
                return
            elif k.isdigit() and 1 <= int(k) <= self.dec.dim:
                self.sel = int(k) - 1
            elif k == "ArrowLeft":
                self.sel = (self.sel - 1) % self.dec.dim
            elif k == "ArrowRight":
                self.sel = (self.sel + 1) % self.dec.dim
            elif k == " ":
                if shift:
                    self.z[:] = 0
                else:
                    self.z[self.sel] = 0
            elif k in "pP":
                self.paused = not self.paused
            elif k in "rR":
                self.reset_req = True

    def release_all(self):
        with self.lock:
            self.held.clear()


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>latent teleop</title>
<style>
body{font-family:system-ui,sans-serif;background:#16181d;color:#e6e6e6;margin:0;display:flex;gap:24px;padding:20px}
img{width:min(70vh,60vw);image-rendering:auto;border-radius:6px;background:#000}
#side{min-width:340px}.dim{display:flex;align-items:center;gap:8px;margin:5px 0;font-variant-numeric:tabular-nums}
.lbl{width:34px;padding:2px 4px;border-radius:4px;text-align:center}.sel .lbl{background:#e0a030;color:#000;font-weight:700}
.bar{position:relative;width:220px;height:16px;background:#2a2d35;border-radius:3px}
.mid{position:absolute;left:50%;top:0;bottom:0;width:1px;background:#777}
.fill{position:absolute;top:2px;bottom:2px;background:#4a90d9;border-radius:2px}.sel .fill{background:#e0a030}
.val{width:52px;text-align:right}small{color:#999}table{border-collapse:collapse}td{padding:1px 8px 1px 0}
.ok{color:#5c5}.bad{color:#e66}kbd{background:#333;border-radius:3px;padding:0 4px}
</style></head><body>
<img id="cam" src="/stream">
<div id="side"><h3 id="hdr" style="margin:0 0 8px"></h3><div id="dims"></div><p id="info"></p><table id="world"></table>
<p><small><kbd>1</kbd>..<kbd>8</kbd> select dim &nbsp; <kbd>&uarr;</kbd><kbd>&darr;</kbd> change it &nbsp;
<kbd>&larr;</kbd><kbd>&rarr;</kbd> prev/next dim<br><kbd>Space</kbd> zero dim &nbsp; <kbd>Shift</kbd>+<kbd>Space</kbd> zero all
&nbsp; <kbd>P</kbd> pause &nbsp; <kbd>R</kbd> reset (saves episode)</small></p></div>
<script>
const handled=new Set(["ArrowUp","ArrowDown","ArrowLeft","ArrowRight"," ","p","P","r","R","1","2","3","4","5","6","7","8","9"]);
function send(k,down,shift){fetch("/key",{method:"POST",body:JSON.stringify({key:k,down:down,shift:shift})})}
addEventListener("keydown",e=>{if(!handled.has(e.key))return;e.preventDefault();if(e.repeat)return;send(e.key,true,e.shiftKey)});
addEventListener("keyup",e=>{if(!handled.has(e.key))return;e.preventDefault();send(e.key,false,e.shiftKey)});
addEventListener("blur",()=>fetch("/release",{method:"POST"}));
async function poll(){try{const s=await (await fetch("/state")).json();
 document.getElementById("hdr").textContent=`${s.task} - episode ${s.episode}`+(s.paused?"  [paused]":"");
 let h="";s.z.forEach((v,i)=>{const w=Math.min(Math.abs(v)/s.clip,1)*50;const l=v>=0?50:50-w;
  h+=`<div class="dim ${i==s.sel?"sel":""}"><span class="lbl">z${i+1}</span><div class="bar"><div class="mid"></div>`+
  `<div class="fill" style="left:${l}%;width:${w}%"></div></div><span class="val">${v.toFixed(2)}</span></div>`});
 document.getElementById("dims").innerHTML=h;
 document.getElementById("info").innerHTML=`t = ${s.t} / ${s.T} &nbsp; return ${s.ret}<br>at goal: `+
  `<span class="${s.goal>s.need?"ok":""}">${s.goal}</span> steps (success &gt; ${s.need})`+
  (s.end?`<br><span class="bad">${s.end}</span>`:"")+`<br><small>${s.decoder}</small>`;
 document.getElementById("world").innerHTML=Object.entries(s.world).map(([k,v])=>
  `<tr><td>${k}</td><td>${v.map(x=>x.toFixed(3)).join(", ")}</td></tr>`).join("");
}catch(e){} setTimeout(poll,100)}
poll();
</script></body></html>"""


def make_handler(tel):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/state":
                with tel.lock:
                    s = json.dumps(tel.status)
                self._send(s.encode(), "application/json")
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with tel.lock:
                            fid, jpg = tel.frame_id, tel.jpeg
                        if fid != last and jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                            last = fid
                        time.sleep(0.01)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/key":
                tel.key(str(body.get("key", "")), bool(body.get("down")), bool(body.get("shift")))
            elif self.path == "/release":
                tel.release_all()
            self._send(b"{}", "application/json")

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="latact/configs/teleop.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. env.task=door")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    for kv in args.set:
        k, v = kv.split("=", 1)
        set_dotted(cfg, k, v)
    torch.set_num_threads(cfg.get("torch_threads", 1))
    tel = Teleop(cfg)
    srv = ThreadingHTTPServer((cfg["server"]["host"], cfg["server"]["port"]), make_handler(tel))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"teleop: {tel.task}, decoder {cfg['decoder']['checkpoint']} (z dim {tel.dec.dim}, chunk {tel.dec.chunk})\n"
          f"open http://localhost:{cfg['server']['port']}   episodes -> {tel.out_dir}", flush=True)
    try:
        tel.run()
    except KeyboardInterrupt:
        tel.save_episode()


if __name__ == "__main__":
    main()
