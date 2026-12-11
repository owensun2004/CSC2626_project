"""CPU MuJoCo vs GPU MJX-Warp equivalence checks.

  A. state loading: same demo state -> features (every variant), reward, success
  B. one-step dynamics: same demo state + same demo action -> next obs / reward / success
  C. open-loop demo replay: success rate & per-episode return on CPU vs GPU
  D. noisy-policy rollouts from identical initial states: return distributions
  E. (pen) how often anything touches the target pen's collision geom on CPU
python -m latact.validate_mjx --task relocate --out media/validate_relocate.json
"""
import argparse
import hashlib
import json
from pathlib import Path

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
        elif task == "pen":
            goal = u.model.body_quat[u.target_obj_body_id].copy()
            anchor = goal.copy()
        else:
            body = u.door_body_id if task == "door" else u.target_body_id
            goal = anchor = u.model.body_pos[body].copy()
        rows.append(dict(e=e, t=t, qpos=u.data.qpos.copy(), qvel=u.data.qvel.copy(), goal=goal, anchor=anchor, obs=O, act=A))
    env.close()
    return rows


def state_dict(task, r):
    extra = {"relocate": dict(obj_pos=r["anchor"], target_pos=r["goal"]),
             "pen": dict(desired_orien=r["goal"]),
             "door": dict(door_body_pos=r["anchor"]),
             "hammer": dict(board_pos=r["anchor"])}[task]
    return dict(qpos=r["qpos"], qvel=r["qvel"], **extra)


def summarize(diff):
    diff = np.abs(np.asarray(diff))
    return dict(median=float(np.median(diff)), p99=float(np.percentile(diff, 99)), max=float(diff.max()))


def source_hashes():
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ["envs.py", "mjx_env.py", "demos.py"]}


def validation_checks(report):
    """Explicit preflight criteria; retain all detailed errors in the report."""
    b, c = report["B_one_step"], report["C_open_loop_replay"]
    return dict(
        collision_geometry=(report.get("A_geometry_err", {}).get("max", float("inf")) < 1e-4
                            and report.get("A_geometry_rotation_err", {}).get("max", 0.0) < 1e-4),
        loaded_standard_obs=report["A_state_load_feature_err"]["std"]["max"] < 1e-4,
        one_step_obs=b["std_obs_err"]["median"] < 1e-3 and b["std_obs_err"]["p99"] < 0.1,
        one_step_reward=b["reward_err"]["median"] < 0.1,
        one_step_success=b["success_agree"] >= 0.98,
        demo_replay_success=abs(c["cpu_success"] - c["gpu_success"]) <= 0.12,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--src", default=None)
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--n_episodes", type=int, default=25)
    p.add_argument("--rollouts", type=int, default=64)
    p.add_argument("--strict", action="store_true", help="fail on substantial one-step disagreement")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    task, src = a.task, a.src or f"raw_d4rl/{a.task}-human-v1.hdf5"
    rows = cpu_demo_states(task, src, a.n_episodes)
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
    base = make_env(task)
    default_anchor = base.unwrapped.model.body_pos[u.obj_body_id].copy() if task == "relocate" else np.zeros(3)
    base.close()
    cpu_f0, cpu_f1, cpu_r, cpu_s, cpu_touch = {k: [] for k in FEATURE_MODES}, [], [], [], []
    cpu_geom, cpu_geom_rot = [], []
    for r, i in zip(R, idx):
        u.data.ctrl[:] = 0
        u.set_env_state(state_dict(task, r))
        cpu_geom.append(u.data.geom_xpos.copy())
        cpu_geom_rot.append(u.data.geom_xmat.copy().reshape(-1, 3, 3))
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
    elif task in ["door", "hammer", "pen"]:
        off = np.stack([r["anchor"] for r in R]).astype(np.float32)
    goal = jnp.asarray(np.stack([r["goal"] for r in R]), jnp.float32)
    d = jax.jit(g.init_data)(jnp.asarray(qpos), jnp.asarray(np.stack([r["qvel"] for r in R])), jnp.asarray(off))
    std0 = g.std_obs(d, goal)
    prev = jnp.asarray(np.stack([rows[i - 1]["obs"] for i in idx]), jnp.float32)
    gf0 = g.features(std0, prev, d, jnp.asarray(off))
    out["A_geometry_err"] = summarize(np.asarray(d.geom_xpos) - np.stack(cpu_geom))
    out["A_geometry_rotation_err"] = summarize(np.asarray(d.geom_xmat) - np.stack(cpu_geom_rot))
    out["A_state_load_feature_err"] = {k: summarize(np.asarray(gf0[k]) - np.stack(cpu_f0[k])) for k in FEATURE_MODES if k != "none"}
    d1 = jax.jit(g.physics)(d, jnp.asarray(np.stack([r["act"] for r in R]), jnp.float32), jnp.asarray(off))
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
        env.reset(seed=e)
        u.set_env_state(state_dict(task, r0))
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
    off0 = np.stack([rows[s]["anchor"] for s in starts]).astype(np.float32)
    if task == "relocate":
        off0 -= default_anchor
    goal0 = jnp.asarray(np.stack([rows[s]["goal"] for s in starts]), jnp.float32)
    d = jax.jit(g2.init_data)(jnp.asarray(q0), jnp.asarray(np.stack([rows[s]["qvel"] for s in starts])), jnp.asarray(off0))

    @jax.jit
    def replay(d, acts):
        def body(d, a):
            d = g2.physics(d, a, jnp.asarray(off0))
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
    K, rng = a.rollouts, np.random.RandomState(1)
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
        elif task == "pen":
            u.model.body_quat[u.target_obj_body_id] = goals[k]
        else:
            body = u.door_body_id if task == "door" else u.target_body_id
            u.model.body_pos[body] = anchors[k]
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
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out["checks"] = validation_checks(out)
    out["checks_passed"] = all(out["checks"].values())
    out["source_hashes"] = source_hashes()
    out["task"] = task
    out["validation_args"] = vars(a)
    json.dump(out, open(a.out, "w"), indent=1)
    env.close()
    if a.strict:
        if not out["checks_passed"]:
            raise RuntimeError(f"CPU/GPU parity failed: {out['checks']}; inspect {a.out} before training")


if __name__ == "__main__":
    main()
