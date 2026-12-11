"""Convert D4RL v1 Adroit hdf5 demos into per-step feature arrays for every state variant.

The D4RL v1 files store exact per-step qpos/qvel, so we load each state into the simulator and
recompute every feature variant (incl. full privileged state + contacts) exactly as the live env would.
NOTE: in relocate-human-v1 the stored infos/obj_pos, palm_pos, target_pos are inconsistent with the stored
observations (up to 0.48 m off). We instead recover the object anchor & target from the observation
(obj = palm_FK - obs[30:33], target = palm_FK - obs[33:36]), which reproduces observations to <3 mm.

Usage: python -m latact.demos --task relocate --src raw_d4rl/relocate-human-v1.hdf5 --out data/relocate_human.npz
       python -m latact.demos --task door --minari D4RL/door/human-v2 --out data/door_human.npz   (door / hammer)
"""
import argparse

import h5py
import numpy as np

from latact.envs import DT, FEATURE_MODES, make_env


def episode_bounds(f):
    ends = np.where(f["timeouts"][:] | f["terminals"][:])[0]
    if len(ends) == 0 or ends[-1] != len(f["actions"]) - 1:
        ends = np.r_[ends, len(f["actions"]) - 1]
    return np.r_[0, ends[:-1] + 1], ends


def iter_demo_states(task, src, env, max_episodes=None):
    """Yields (episode, step_index, stored_obs, action) after loading the exact demo state into `env`."""
    f = h5py.File(src, "r")
    O, A = f["observations"][:], f["actions"][:]
    extra = {"relocate": [], "pen": ["desired_orien"], "door": ["door_body_pos"], "hammer": ["board_pos"]}[task]
    I = {k: f["infos"][k][:] for k in ["qpos", "qvel"] + extra}
    starts, ends = episode_bounds(f)
    if max_episodes:
        starts, ends = starts[:max_episodes], ends[:max_episodes]
    u = env.unwrapped
    for e, (s, t_end) in enumerate(zip(starts, ends)):
        if task == "relocate":
            u.set_state(I["qpos"][s], I["qvel"][s])
            palm = u.data.site_xpos[u.S_grasp_site_id].copy()
            anchor = palm - O[s, 30:33] - I["qpos"][s][30:33]
            target = palm - O[s, 33:36]
            sd = lambda i: dict(qpos=I["qpos"][i], qvel=I["qvel"][i], obj_pos=anchor, target_pos=target)
        elif task == "pen":
            sd = lambda i: dict(qpos=I["qpos"][i], qvel=I["qvel"][i], desired_orien=I["desired_orien"][i])
        else:
            sd = lambda i: dict(qpos=I["qpos"][i], qvel=I["qvel"][i], **{k: I[k][i] for k in extra})
        for i in range(s, t_end + 1):
            u.set_env_state(sd(i))
            yield e, i - s, O[i], A[i]
    f.close()


def convert(task, src, out, max_episodes=None):
    env = make_env(task)
    env.reset(seed=0)
    u = env.unwrapped
    feats = {k: [] for k in FEATURE_MODES}
    acts, ep_id, t_id, rec_err = [], [], [], []
    n_eps = 0
    for e, t, O_i, A_i in iter_demo_states(task, src, env, max_episodes):
        if t == 0:
            env.prev = None
            n_eps += 1
        o = u._get_obs().astype(np.float32)
        rec_err.append(np.abs(o - O_i).max())
        # use the *stored* observation for std features so policies/decoders see the true demo obs
        fd = env._feats(O_i.astype(np.float32))
        env.prev = O_i.astype(np.float32)
        for k in FEATURE_MODES:
            feats[k].append(fd[k])
        acts.append(A_i)
        ep_id.append(e)
        t_id.append(t)
    print(f"{task}: {n_eps} episodes, {len(acts)} steps, obs reconstruction max err {np.max(rec_err):.4f}")
    np.savez_compressed(
        out,
        actions=np.asarray(acts, np.float32),
        episode=np.asarray(ep_id),
        t=np.asarray(t_id),
        **{f"feat_{k}": np.asarray(v, np.float32) for k, v in feats.items()},
        reconstruction_max_error=np.max(rec_err),
    )
    env.close()


def load_demos(path, cond_mode="none", obs_mode=None, val_episodes=5, seed=0):
    """Returns dict(train=..., val=...) each with 'a', 'cond' (and 'obs' if obs_mode) arrays.
    Held-out split is by whole episode (last `val_episodes` of a fixed permutation)."""
    d = np.load(path)
    eps = np.unique(d["episode"])
    if val_episodes < 0 or (val_episodes and val_episodes >= len(eps)):
        raise ValueError("val_episodes must leave at least one training episode")
    perm = np.random.RandomState(seed).permutation(eps)
    val = set(perm[-val_episodes:].tolist()) if val_episodes else set()
    m = np.array([e in val for e in d["episode"]])
    out = {}
    for name, mask in [("train", ~m), ("val", m)]:
        out[name] = {"a": d["actions"][mask], "cond": d[f"feat_{cond_mode}"][mask], "episode": d["episode"][mask]}
        if obs_mode:
            out[name]["obs"] = d[f"feat_{obs_mode}"][mask]
    return out


def convert_minari(task, dataset_id, out):
    """Minari D4RL v2 human demos (e.g. D4RL/door/human-v2) -> the same npz layout as convert(), for door / hammer
    whose D4RL v1 files are not available here. Minari stores observations and actions but no simulator state, so only
    the features computable from the observation are written (none, hand where defined, std, priv_approx); there is
    no feat_priv and the demo cannot be replayed in the simulator (no images)."""
    import minari

    from latact.envs import STD_HAND_TASKS, hand_from_std

    ds = minari.load_dataset(dataset_id)
    feats = {k: [] for k in ["none", "std", "priv_approx"]}
    if task in STD_HAND_TASKS:
        feats["hand"] = []
    acts, ep_id, t_id = [], [], []
    for e, ep in enumerate(ds.iterate_episodes()):
        O = np.asarray(ep.observations, np.float32)[: len(ep.actions)]  # obs has one more entry (final obs)
        vel = np.vstack([np.zeros_like(O[:1]), np.diff(O, axis=0) / DT])
        feats["none"].append(np.zeros((len(O), 0), np.float32))
        feats["std"].append(O)
        feats["priv_approx"].append(np.concatenate([O, vel], 1))
        if "hand" in feats:
            feats["hand"].append(hand_from_std(task, O))
        acts.append(np.asarray(ep.actions, np.float32))
        ep_id.append(np.full(len(O), e))
        t_id.append(np.arange(len(O)))
    print(f"{task}: {len(acts)} episodes, {sum(map(len, acts))} steps from {dataset_id}")
    np.savez_compressed(out, actions=np.concatenate(acts), episode=np.concatenate(ep_id), t=np.concatenate(t_id),
                        source=dataset_id, **{f"feat_{k}": np.concatenate(v) for k, v in feats.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--src", help="D4RL v1 hdf5 (relocate / pen)")
    p.add_argument("--minari", help="Minari dataset id, e.g. D4RL/door/human-v2 (door / hammer)")
    p.add_argument("--out", required=True)
    p.add_argument("--max_episodes", type=int, default=None)
    a = p.parse_args()
    if a.minari:
        convert_minari(a.task, a.minari, a.out)
    else:
        convert(a.task, a.src, a.out, a.max_episodes)
