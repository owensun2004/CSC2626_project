"""CPU MuJoCo vs GPU MJX-Warp equivalence checks.

  A. state loading: same demo state -> features (every variant), reward, success
  B. one-step dynamics: same demo state + same demo action -> next obs / reward / success
  C. open-loop demo replay: success rate & per-episode return on CPU vs GPU
  D. noisy-policy rollouts from identical initial states: return distributions
  E. (pen) how often anything touches the target pen's collision geom on CPU (justifies fixed-orientation target)
python -m latact.validate_mjx --task relocate --out media/validate_relocate.json
"""
import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from latact.demos import iter_demo_states
from latact.envs import FEATURE_MODES, SUCCESS_STEPS, make_env
from latact.mjx_env import AdroitMJX


def cpu_demo_states(task, src, n_eps=25):
    env = make_env(task)
    env.reset(seed=0)
    u = env.unwrapped
    rows = []
    for e, t, O, A in iter_demo_states(task, src, env, n_eps):
        if task == "relocate":
            goal, anchor = u.model.site_pos[u.target_obj_site_id].copy(), u.model.body_pos[u.obj_body_id].copy()
        else:
            goal, anchor = u.model.body_quat[u.target_obj_body_id].copy(), np.zeros(3)
        rows.append(dict(e=e, t=t, qpos=u.data.qpos.copy(), qvel=u.data.qvel.copy(), goal=goal, anchor=anchor, obs=O, act=A))
    return rows


def summarize(diff):
    diff = np.abs(np.asarray(diff))
    return dict(median=float(np.median(diff)), p99=float(np.percentile(diff, 99)), max=float(diff.max()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--src", default=None)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    task, src = a.task, a.src or f"raw_d4rl/{a.task}-human-v1.hdf5"
    rows = cpu_demo_states(task, src)
    rng = np.random.RandomState(0)
    eps_len = {}
    for r in rows:
        eps_len[r["e"]] = r["t"] + 1
    idx = rng.choice([i for i, r in enumerate(rows) if 0 < r["t"] < eps_len[r["e"]] - 1], a.n, replace=False)
    R = [rows[i] for i in idx]
    out = {}

    # ---- CPU side ----
    env = make_env(task)
    env.reset(seed=0)
    u = env.unwrapped
    default_anchor = make_env(task).unwrapped.model.body_pos[u.obj_body_id].copy()
    cpu_f0, cpu_f1, cpu_r, cpu_s, cpu_touch = {k: [] for k in FEATURE_MODES}, [], [], [], []
    for r, i in zip(R, idx):
        sd = dict(qpos=r["qpos"], qvel=r["qvel"])
        sd.update(dict(obj_pos=r["anchor"], target_pos=r["goal"]) if task == "relocate" else dict(desired_orien=r["goal"]))
        u.set_env_state(sd)
        env.prev = rows[i - 1]["obs"].astype(np.float32)
        f = env._feats(u._get_obs().astype(np.float32))
        for k in FEATURE_MODES:
            cpu_f0[k].append(f[k])
        env.prev = None
        o, rew, te, tr, info = env.step(r["act"])
        cpu_f1.append(o["policy"])
        cpu_touch.append(env.contacts())
        cpu_r.append(rew)
        cpu_s.append(info["success"])

    # ---- GPU side ----
    g = AdroitMJX(task, len(R))
    qpos = np.stack([r["qpos"] for r in R]).astype(np.float32)
    off = np.zeros((len(R), 3), np.float32)
    if task == "relocate":
        off = np.stack([r["anchor"] - default_anchor for r in R]).astype(np.float32)
        qpos[:, 30:33] += off
    goal = jnp.asarray(np.stack([r["goal"] for r in R]), jnp.float32)
    d = jax.jit(g.init_data)(jnp.asarray(qpos), jnp.asarray(np.stack([r["qvel"] for r in R])))
    std0 = g.std_obs(d, goal)
    prev = jnp.asarray(np.stack([rows[i - 1]["obs"] for i in idx]), jnp.float32)
    gf0 = g.features(std0, prev, d, jnp.asarray(off))
    out["A_state_load_feature_err"] = {k: summarize(np.asarray(gf0[k]) - np.stack(cpu_f0[k])) for k in FEATURE_MODES if k != "none"}
    d1 = jax.jit(g.physics)(d, jnp.asarray(np.stack([r["act"] for r in R]), jnp.float32))
    std1 = np.asarray(g.std_obs(d1, goal))
    r1, s1 = map(np.asarray, g.reward(d1, goal))
    out["B_one_step"] = dict(std_obs_err=summarize(std1 - np.stack(cpu_f1)), reward_err=summarize(r1 - np.array(cpu_r)),
                             success_agree=float((s1 == np.array(cpu_s)).mean()),
                             cpu_reward_scale=float(np.std(cpu_r)),
                             touch_after_step_err=summarize(np.log1p(np.maximum(np.asarray(d1.sensordata[:, g.touch]), 0)) - np.stack(cpu_touch)),
                             touch_after_step_active_agree=float(((np.asarray(d1.sensordata[:, g.touch]) > 0) == (np.stack(cpu_touch) > 0)).mean()),
                             touch_scale=float(np.stack(cpu_touch).std()))
    print(json.dumps(out, indent=1), flush=True)

    # ---- C: open-loop demo replay ----
    starts = [i for i, r in enumerate(rows) if r["t"] == 0]
    E = len(starts)
    L = max(eps_len.values())
    acts = np.zeros((L, E, rows[0]["act"].shape[0]), np.float32)
    for e, s in enumerate(starts):
        n = eps_len[rows[s]["e"]]
        acts[:n, e] = [rows[s + t]["act"] for t in range(n)]
        acts[n:, e] = acts[n - 1, e]
    cpu_goal, cpu_ret = [], []
    for e, s in enumerate(starts):
        r0 = rows[s]
        sd = dict(qpos=r0["qpos"], qvel=r0["qvel"])
        sd.update(dict(obj_pos=r0["anchor"], target_pos=r0["goal"]) if task == "relocate" else dict(desired_orien=r0["goal"]))
        u.set_env_state(sd)
        gs = ret = 0.0
        for t in range(eps_len[r0["e"]]):
            o, rew, te, tr, info = env.step(acts[t, e])
            gs += info["success"]
            ret += rew
        cpu_goal.append(gs)
        cpu_ret.append(ret)
    g2 = AdroitMJX(task, E)
    q0 = np.stack([rows[s]["qpos"] for s in starts]).astype(np.float32)
    if task == "relocate":
        q0[:, 30:33] += np.stack([rows[s]["anchor"] - default_anchor for s in starts])
    goal0 = jnp.asarray(np.stack([rows[s]["goal"] for s in starts]), jnp.float32)
    d = jax.jit(g2.init_data)(jnp.asarray(q0), jnp.asarray(np.stack([rows[s]["qvel"] for s in starts])))

    @jax.jit
    def replay(d, acts):
        def body(d, a):
            d = g2.physics(d, a)
            r, s = g2.reward(d, goal0)
            return d, (r, s)
        return jax.lax.scan(body, d, acts)[1]

    rr, ss = map(np.asarray, replay(d, jnp.asarray(acts)))
    lens = np.array([eps_len[rows[s]["e"]] for s in starts])
    mask = np.arange(L)[:, None] < lens[None]
    gpu_goal, gpu_ret = (ss * mask).sum(0), (rr * mask).sum(0)
    thr = SUCCESS_STEPS[task]
    out["C_open_loop_replay"] = dict(cpu_success=float((np.array(cpu_goal) > thr).mean()), gpu_success=float((gpu_goal > thr).mean()),
                                     cpu_return=float(np.mean(cpu_ret)), gpu_return=float(np.mean(gpu_ret)),
                                     per_episode_return_corr=float(np.corrcoef(cpu_ret, gpu_ret)[0, 1]))
    print(json.dumps(out["C_open_loop_replay"], indent=1), flush=True)

    # ---- D: noisy-policy rollouts (demo-action-mean + noise is chaotic; compare distributions) ----
    K, rng = 64, np.random.RandomState(1)
    noise = rng.uniform(-1, 1, (200, K, acts.shape[-1])).astype(np.float32)
    g3 = AdroitMJX(task, K)
    st, _ = jax.jit(g3.reset)(jax.random.PRNGKey(0))
    goals, anchors = np.asarray(st.goal), np.asarray(st.anchor)

    @jax.jit
    def roll(st, acts):
        def body(st, a):
            st, _, r, dn, s, _ = g3.step(st, a)
            return st, (r, s)
        return jax.lax.scan(body, st, acts)[1]

    gr, gs = map(np.asarray, roll(st, jnp.asarray(noise)))
    cr = []
    for k in range(K):
        env.reset(seed=k)
        if task == "relocate":
            u.model.body_pos[u.obj_body_id] = default_anchor + anchors[k]
            u.model.site_pos[u.target_obj_site_id] = goals[k]
        else:
            u.model.body_quat[u.target_obj_body_id] = goals[k]
        u.set_state(u.init_qpos, u.init_qvel)
        cr.append(sum(env.step(noise[t, k])[1] for t in range(200)))
    out["D_random_rollouts"] = dict(cpu_return_mean=float(np.mean(cr)), gpu_return_mean=float(gr.sum(0).mean()),
                                    cpu_return_std=float(np.std(cr)), gpu_return_std=float(gr.sum(0).std()))
    if task == "pen":
        m = u.model
        tgt_geoms = [gi for gi in range(m.ngeom) if m.geom_bodyid[gi] == u.target_obj_body_id and m.geom_contype[gi]]
        hits = tot = 0
        for r in rows:
            u.set_env_state(dict(qpos=r["qpos"], qvel=r["qvel"], desired_orien=r["goal"]))
            tot += 1
            hits += any(u.data.contact[i].geom1 in tgt_geoms or u.data.contact[i].geom2 in tgt_geoms for i in range(u.data.ncon))
        out["E_target_pen_contact_frac_in_demos"] = hits / tot
    print(json.dumps({k: v for k, v in out.items() if k[0] in "DE"}, indent=1), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
