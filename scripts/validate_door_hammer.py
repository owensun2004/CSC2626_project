"""CPU (gymnasium-robotics + sign-fixed reward) vs GPU (MJX-Warp, per-env door-frame / nail-board position) checks for door / hammer.
  A. same demo state -> std obs + reward + success
  B. same demo state + demo action -> next std obs / reward
  C. open-loop replay of all 25 demos from their initial state: per-episode success (DAPG criterion) and return
python scripts/validate_door_hammer.py door
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

from latact.demos import iter_demo_states
from latact.envs import SUCCESS_STEPS, door_reward, hammer_reward, make_env
from latact.mjx_env import AdroitMJX

task = sys.argv[1]
src = f"raw_d4rl/{task}-human-v1.hdf5"
key = {"door": "door_body_pos", "hammer": "board_pos"}[task]
rew = {"door": door_reward, "hammer": hammer_reward}[task]
env = make_env(task)
env.reset(seed=0)
u = env.unwrapped
body = u.door_body_id if task == "door" else u.target_body_id
rows = []
for e, t, O, A in iter_demo_states(task, src, env):
    rows.append(dict(e=e, t=t, qpos=u.data.qpos.copy(), qvel=u.data.qvel.copy(), anchor=u.model.body_pos[body].copy(), act=A))
rng = np.random.RandomState(0)
R = [rows[i] for i in rng.choice(len(rows), 512, replace=False)]
out = {}

# CPU: state -> obs/reward, and one step
o0, r0, o1, r1 = [], [], [], []
for r in R:
    u.set_env_state({"qpos": r["qpos"], "qvel": r["qvel"], key: r["anchor"]})
    o0.append(u._get_obs()); r0.append(rew(u))
    o, rr, *_ = env.step(r["act"])
    o1.append(u._get_obs()); r1.append(rr)
g = AdroitMJX(task, len(R))
st = lambda k: jnp.asarray(np.stack([r[k] for r in R]))
d = jax.jit(g.init_data)(st("qpos"), st("qvel"), st("anchor"))
z = jnp.zeros((len(R), 3))
go0, (gr0, _) = np.asarray(g.std_obs(d, z)), g.reward(d, z)
d1 = jax.jit(g.physics)(d, st("act"), st("anchor"))
go1, (gr1, _) = np.asarray(g.std_obs(d1, z)), g.reward(d1, z)
mask = np.ones(go0.shape[1], bool)
if task == "hammer":
    mask[45] = False  # nail impact touch sensor (needs contact forces; excluded)
f = lambda a, b: dict(median=float(np.median(np.abs(a - b))), p99=float(np.percentile(np.abs(a - b), 99)), max=float(np.abs(a - b).max()))
out["A_obs"], out["A_rew"] = f(go0[:, mask], np.array(o0)[:, mask]), f(np.asarray(gr0), np.array(r0))
out["B_obs"], out["B_rew"] = f(go1[:, mask], np.array(o1)[:, mask]), f(np.asarray(gr1), np.array(r1))

# C. open-loop demo replay
eps = {}
for r in rows:
    eps.setdefault(r["e"], []).append(r)
E = len(eps)
T = max(len(v) for v in eps.values())
cpu_s, cpu_r = [], []
for e, v in eps.items():
    u.set_env_state({"qpos": v[0]["qpos"], "qvel": v[0]["qvel"], key: v[0]["anchor"]})
    G = ret = 0
    for r in v:
        _, rr, _, _, info = env.step(r["act"])
        ret += rr; G += info["success"]
    cpu_s.append(G > SUCCESS_STEPS[task]); cpu_r.append(ret)
g2 = AdroitMJX(task, E)
v0 = [eps[e][0] for e in eps]
d = jax.jit(g2.init_data)(jnp.asarray(np.stack([r["qpos"] for r in v0])), jnp.asarray(np.stack([r["qvel"] for r in v0])),
                          jnp.asarray(np.stack([r["anchor"] for r in v0])))
acts = np.zeros((T, E, g2.act_dim), np.float32)
alive = np.zeros((T, E), bool)
for j, e in enumerate(eps):
    for i, r in enumerate(eps[e]):
        acts[i, j], alive[i, j] = r["act"], True
anc = jnp.asarray(np.stack([r["anchor"] for r in v0]))
phys, rw = jax.jit(g2.physics), jax.jit(lambda d: g2.reward(d, jnp.zeros((E, 3))))
G, ret = np.zeros(E), np.zeros(E)
for i in range(T):
    d = phys(d, jnp.asarray(acts[i]), anc)
    rr, s = rw(d)
    G += np.asarray(s) * alive[i]; ret += np.asarray(rr) * alive[i]
out["C_success_cpu"], out["C_success_gpu"] = float(np.mean(cpu_s)), float(np.mean(G > SUCCESS_STEPS[task]))
out["C_return_corr"] = float(np.corrcoef(cpu_r, ret)[0, 1])
out["C_return_mean_cpu_gpu"] = [float(np.mean(cpu_r)), float(np.mean(ret))]
print(json.dumps(out, indent=1))
json.dump(out, open(f"media/validate_{task}.json", "w"), indent=1)
