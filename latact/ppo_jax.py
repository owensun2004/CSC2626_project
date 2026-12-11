"""Fully-on-GPU PPO (JAX) over the MJX-Warp Adroit envs, acting through a frozen action representation.

  z ~ N(mu(obs), diag(exp(logstd))),  a = clip(decode(z, cond), -1, 1)    (logprob of z, proposal Eq. 7)

python -m latact.ppo_jax --task pen --obs_mode std --rep reps/pen/vae_hand_z8_b0.001.pt --seed 0 --out runs_gpu/x
Logs train.csv with the same columns as the CPU trainer (latact/ppo.py) so the plots work for both.
"""
import argparse
import csv
import json
import os
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

# Keep frozen Torch decoders and CPU policy evaluation numerically consistent
# on GPUs whose default matmuls use reduced-precision TensorFloat32.
jax.config.update("jax_default_matmul_precision", "highest")

from latact.envs import ACT_DIM, REWARD_VERSION, SUCCESS_STEPS
from latact.mjx_env import AdroitMJX

# ---------------------------------------------------------------- decoders (frozen, torch -> jax)


def jax_decoder(rep_path, act_dim):
    """Returns (dim, cond_mode, decode(z, cond) -> a, chunk) for a saved representation.
    For a chunked VAE, decode returns (B, chunk * act_dim): `chunk` consecutive actions in time order."""
    from latact.action_reps import load_rep

    rep = load_rep(rep_path, act_dim)
    return decoder_for_rep(rep)


def decoder_for_rep(rep):
    if rep.kind == "full_chunk":
        return rep.dim, "none", lambda z, c: z, rep.chunk
    if rep.kind == "hybrid":
        shared_dim, _, shared_decode, _ = decoder_for_rep(rep.shared)

        if rep.chunk != 1:
            def hybrid_chunk_decode(z, c):
                a = jnp.zeros((*z.shape[:-1], rep.chunk, rep.act_dim), dtype=z.dtype)
                hand = shared_decode(z[..., :shared_dim], c).reshape(*z.shape[:-1], rep.chunk, rep.shared.act_dim)
                arm = z[..., shared_dim:].reshape(*z.shape[:-1], rep.chunk, len(rep.direct_indices))
                a = a.at[..., jnp.array(rep.shared_indices)].set(hand)
                a = a.at[..., jnp.array(rep.direct_indices)].set(arm)
                return a.reshape(*z.shape[:-1], rep.chunk * rep.act_dim)
            return rep.dim, "none", hybrid_chunk_decode, rep.chunk

        def hybrid_decode(z, c):
            a = jnp.zeros((*z.shape[:-1], rep.act_dim), dtype=z.dtype)
            a = a.at[..., jnp.array(rep.shared_indices)].set(shared_decode(z[..., :shared_dim], c))
            return a.at[..., jnp.array(rep.direct_indices)].set(z[..., shared_dim:])

        return rep.dim, "none", hybrid_decode, 1
    if rep.kind == "full":
        return rep.dim, "none", lambda z, c: z, 1
    if rep.kind in ("pca", "dct"):
        mean, W, scale = (jnp.asarray(t.numpy()) for t in (rep.mean, rep.W, rep.scale))
        return rep.dim, "none", lambda z, c: mean + (z * scale) @ W.T, 1
    v = rep.vae
    sd = {k: jnp.asarray(t.numpy()) for k, t in v.state_dict().items()}
    mods = list(v.dec)
    cm, cs = sd["c_mean"], sd["c_std"]

    zm, zs = sd.get("z_mean", 0.0), sd.get("z_std", 1.0)  # SAE / VQ: undo code whitening (identity for VAEs)
    cb = sd["codebook"] if getattr(v, "snap", False) else None  # VQ with snap: nearest codebook vector

    def decode(z, c):
        u = z * zs + zm
        if cb is not None:
            u = cb[jnp.argmin(((u[:, None, :] - cb[None]) ** 2).sum(-1), -1)]
        x = jnp.concatenate([u, jnp.clip((c - cm) / cs, -10, 10)], -1)
        for i, mod in enumerate(mods):
            name = type(mod).__name__
            if name == "Linear":
                x = x @ sd[f"dec.{i}.weight"].T + sd[f"dec.{i}.bias"]
            elif name == "LayerNorm":
                mu, var = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
                x = (x - mu) / jnp.sqrt(var + mod.eps) * sd[f"dec.{i}.weight"] + sd[f"dec.{i}.bias"]
            elif name == "ELU":
                x = jax.nn.elu(x)
            else:
                raise ValueError(name)
        return jnp.tanh(x)

    return rep.dim, rep.cond_mode, decode, rep.chunk


# ---------------------------------------------------------------- networks


def init_mlp(key, sizes, last_scale):
    params = []
    keys = jax.random.split(key, len(sizes) - 1)
    for i, (k, a, b) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
        scale = last_scale if i == len(sizes) - 2 else np.sqrt(2)
        params.append(dict(w=jax.nn.initializers.orthogonal(scale)(k, (a, b)), b=jnp.zeros(b)))
    return params


def mlp(params, x):
    for i, p in enumerate(params):
        x = x @ p["w"] + p["b"]
        if i < len(params) - 1:
            x = jax.nn.silu(x)
    return x


def gauss_logp(z, mu, logstd):
    return jnp.sum(-0.5 * ((z - mu) / jnp.exp(logstd)) ** 2 - logstd - 0.5 * jnp.log(2 * jnp.pi), -1)


# ---------------------------------------------------------------- running stats


def rms_update(rms, x):
    mean, var, count = rms
    x = x.reshape(-1, x.shape[-1]) if x.ndim > 1 else x.reshape(-1)
    bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
    d, tot = bm - mean, count + bc
    return (mean + d * bc / tot, (var * count + bv * bc + d**2 * count * bc / tot) / tot, tot)


def rms_norm(rms, x):
    return jnp.clip((x - rms[0]) / jnp.sqrt(rms[1] + 1e-8), -10, 10)


def initial_logstd(rep_path, act_dim, latent_logstd, direct_logstd=None):
    from latact.action_reps import load_rep
    rep = load_rep(rep_path, act_dim)
    values = np.full(rep.dim, latent_logstd, dtype=np.float32)
    if direct_logstd is not None:
        if rep.kind != "hybrid" or not rep.direct_indices:
            raise ValueError("Direct exploration scale requires a hybrid arm/hand representation")
        values[rep.shared.dim:] = direct_logstd
    return values


# ---------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="pen")
    p.add_argument("--obs_mode", default="std")
    p.add_argument("--rep", default="full")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--total_steps", type=int, default=100_000_000)
    p.add_argument("--num_envs", type=int, default=4096)
    p.add_argument("--unroll", type=int, default=32)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent_coef", type=float, default=0.0)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--init_logstd", type=float, default=0.0)
    p.add_argument("--direct_init_logstd", type=float, default=None)
    p.add_argument("--hidden", default="512,256,128")
    p.add_argument("--repeat", type=int, default=1, help="execute each decoded action R times (action-repeat control)")
    p.add_argument("--bc_demos", default=None)
    p.add_argument("--bc_steps", type=int, default=5000)
    p.add_argument("--bc_val_episodes", type=int, default=0, help="hold out episodes from BC; use 5 to match representation training")
    p.add_argument("--demo_split_seed", type=int, default=0)
    p.add_argument("--bc_only", action="store_true", help="save and evaluate a BC checkpoint without PPO")
    p.add_argument("--bc_checkpoint", default=None, help="initialize PPO from a separately trained bc.pkl")
    p.add_argument("--actor_checkpoint", default=None, help="initialize the actor and observation statistics from a supervised transfer fit")
    p.add_argument("--eval_initial", action="store_true", help="evaluate the policy before any PPO update")
    p.add_argument("--eval_every", type=int, default=5_000_000)
    p.add_argument("--eval_envs", type=int, default=256)
    p.add_argument("--naccd_per_env", type=int, default=8)
    p.add_argument("--graph_mode", default=None, help="warp graph mode override, e.g. NONE")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    if sum(bool(x) for x in (args.bc_checkpoint, args.bc_demos, args.actor_checkpoint)) > 1:
        p.error("choose only one of --bc_checkpoint, --bc_demos, --actor_checkpoint")
    if args.bc_only and not args.bc_demos:
        p.error("--bc_only requires --bc_demos")
    if args.bc_demos and args.bc_steps < 1:
        p.error("--bc_steps must be positive")
    batch = args.num_envs * args.unroll
    if args.minibatches < 1 or batch % args.minibatches:
        p.error("num_envs * unroll must be divisible by minibatches")
    if not args.bc_only and args.total_steps < batch:
        p.error("total_steps must include at least one PPO rollout")
    args.reward_version = REWARD_VERSION
    args.matmul_precision = "highest"
    from latact.validate_mjx import source_hashes
    args.simulator_source_hashes = source_hashes()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(f"{args.out}/args.json", "w"), indent=1)

    zdim, cond_mode, decode, CH = jax_decoder(args.rep, ACT_DIM[args.task])
    if args.repeat > 1:  # each of the CH decoded actions is executed R times -> one decision per CH * R env steps
        base_decode, R, CH0 = decode, args.repeat, CH
        decode = lambda z, c: jnp.repeat(base_decode(z, c).reshape(z.shape[0], CH0, -1), R, axis=1).reshape(z.shape[0], -1)
        CH = CH0 * R
    # chunked reps: one policy decision (z) per CH env steps. Episodes are fixed 200-step time limits and all envs start
    # together, so with 200 % CH == 0 an episode always ends on the last step of a chunk.
    if CH < 1 or 200 % CH:
        p.error("representation chunk length must divide the 200-step episode")
    if CH > 1 and (args.bc_demos or args.bc_checkpoint):
        p.error("BC initialization is not supported for chunked representations")
    if not args.bc_only and args.total_steps < batch * CH:
        p.error("total_steps must include at least one PPO rollout, including all chunk actions")
    G = args.gamma**CH  # discount per decision
    ekw = dict(naccd_per_env=args.naccd_per_env, graph_mode=args.graph_mode)
    env = AdroitMJX(args.task, args.num_envs, args.obs_mode, cond_mode, **ekw)
    eval_env = AdroitMJX(args.task, args.eval_envs, args.obs_mode, cond_mode, **ekw)
    key = jax.random.PRNGKey(args.seed)
    key, k_env, k_pi, k_v = jax.random.split(key, 4)
    est, (obs, cond) = jax.jit(env.reset)(k_env)
    obs_dim = obs.shape[-1]
    H = [int(h) for h in args.hidden.split(",")]
    params = dict(pi=init_mlp(k_pi, [obs_dim] + H + [zdim], 0.01), v=init_mlp(k_v, [obs_dim] + H + [1], 1.0),
                  logstd=jnp.asarray(initial_logstd(args.rep, ACT_DIM[args.task], args.init_logstd, args.direct_init_logstd)))
    obs_rms, ret_rms = (jnp.zeros(obs_dim), jnp.ones(obs_dim), 1e-4), (jnp.zeros(()), jnp.ones(()), 1e-4)

    if args.bc_demos:  # BC init of the policy mean in latent space (TA suggestion)
        from latact.action_reps import load_rep
        import torch

        from latact.demos import load_demos
        d = load_demos(args.bc_demos, cond_mode, args.obs_mode,
                       val_episodes=args.bc_val_episodes, seed=args.demo_split_seed)
        tr, va = d["train"], d["val"]
        rep = load_rep(args.rep, ACT_DIM[args.task])
        meta = getattr(rep, "meta", {})
        if args.bc_val_episodes and (meta.get("val_episodes", args.bc_val_episodes) != args.bc_val_episodes or meta.get("split_seed", args.demo_split_seed) != args.demo_split_seed):
            p.error("BC and representation demo splits differ")
        with torch.no_grad():
            Z = rep.encode(torch.as_tensor(tr["a"]), torch.as_tensor(tr["cond"])).numpy()
        X = jnp.asarray(tr["obs"])
        obs_rms = rms_update(obs_rms, X)
        Xn, Z = rms_norm(obs_rms, X), jnp.asarray(Z)
        opt_bc = optax.adam(1e-3)
        ost = opt_bc.init(params["pi"])

        @jax.jit
        def bc_step(pi, ost, k):
            idx = jax.random.randint(k, (512,), 0, X.shape[0])
            l, g = jax.value_and_grad(lambda pi: jnp.mean((mlp(pi, Xn[idx]) - Z[idx]) ** 2))(pi)
            u, ost = opt_bc.update(g, ost)
            return optax.apply_updates(pi, u), ost, l

        for i in range(args.bc_steps):
            key, k = jax.random.split(key)
            params["pi"], ost, l = bc_step(params["pi"], ost, k)
        print(f"BC init: latent MSE {float(l):.4f}", flush=True)
        metrics = dict(train_steps=len(tr["a"]), train_episodes=np.unique(tr["episode"]).tolist(),
                       val_episodes=np.unique(va["episode"]).tolist(), final_minibatch_latent_mse=float(l))
        if len(va["a"]):
            pred = mlp(params["pi"], rms_norm(obs_rms, jnp.asarray(va["obs"])))
            decoded = decode(pred, jnp.asarray(va["cond"]))
            metrics["val_action_mse"] = float(jnp.mean((decoded - jnp.asarray(va["a"])) ** 2))
        json.dump(metrics, open(f"{args.out}/bc_metrics.json", "w"), indent=2)

    if args.bc_checkpoint:
        ck = pickle.load(open(args.bc_checkpoint, "rb"))
        for field in ["task", "obs_mode", "rep", "hidden", "seed", "bc_val_episodes", "demo_split_seed"]:
            if ck["args"].get(field) != getattr(args, field):
                p.error(f"BC checkpoint mismatch for {field}")
        params["pi"] = jax.tree.map(jnp.asarray, ck["params"]["pi"])
        obs_rms = jax.tree.map(jnp.asarray, ck["obs_rms"])
        key = jnp.asarray(ck["key"])
        print(f"Loaded BC policy from {args.bc_checkpoint}; initial exploration sigma={np.exp(args.init_logstd):g}", flush=True)

    if args.actor_checkpoint:
        from latact.policy_transfer import load_actor
        ck = load_actor(args.actor_checkpoint, args.task, args.obs_mode, args.rep, H, args.seed)
        for got, expected in zip(ck["params"]["pi"], params["pi"], strict=True):
            if got["w"].shape != expected["w"].shape or got["b"].shape != expected["b"].shape:
                p.error("Transferred actor dimensions do not match PPO")
        params["pi"] = jax.tree.map(jnp.asarray, ck["params"]["pi"])
        obs_rms = tuple(jnp.asarray(x) for x in ck["obs_rms"])
        args.actor_checkpoint_sha256 = __import__("hashlib").sha256(open(args.actor_checkpoint, "rb").read()).hexdigest()
        json.dump(vars(args), open(f"{args.out}/args.json", "w"), indent=1)
        print(f"Loaded supervised actor {args.actor_checkpoint}; fresh critic and configured exploration", flush=True)

    N, T = args.num_envs, args.unroll
    # BC-only execution still constructs the optimizer, but never performs a PPO update.
    n_updates = max(1, args.total_steps // (N * T * CH))  # T = decisions per env per update
    sched = optax.linear_schedule(args.lr, 0.0, n_updates * args.epochs * args.minibatches)
    opt = optax.chain(optax.clip_by_global_norm(args.max_grad_norm), optax.adam(sched, eps=1e-5))
    opt_state = opt.init(params)

    def policy_act(params, obs_rms, obs, cond, k, deterministic=False):
        x = rms_norm(obs_rms, obs)
        mu = mlp(params["pi"], x)
        z = mu if deterministic else mu + jnp.exp(params["logstd"]) * jax.random.normal(k, mu.shape)
        return x, z, jnp.clip(decode(z, cond), -1, 1)

    def value(params, x):
        return mlp(params["v"], x)[..., 0]

    @jax.jit
    def update(carry, _):
        params, opt_state, obs_rms, ret_rms, est, obs, cond, key, ep, disc = carry

        def env_step(c, k):
            est, obs, cond, ep, disc, ret_rms = c
            x, z, a = policy_act(params, obs_rms, obs, cond, k)
            lp = gauss_logp(z, mlp(params["pi"], x), params["logstd"])
            v = value(params, x)
            def sub(c2, ak):  # one env step of the chunk; r_disc = sum_k gamma^k r_k
                est, _, _, rd, rr, sg, gk, _, _, _ = c2
                est, (o2, c2_), r, done, succ, fo = env.step(est, ak)
                return (est, o2, c2_, rd + gk * r, rr + r, sg + succ, gk * args.gamma, done.astype(jnp.float32), succ, fo), None

            zN_ = jnp.zeros(obs.shape[0])
            (est, obs2, cond2, r, r_raw, succ_sum, _, done, succ, final_obs), _ = jax.lax.scan(
                sub, (est, obs, cond, zN_, zN_, zN_, jnp.float32(1.0), zN_, zN_, obs), a.reshape(a.shape[0], CH, -1).swapaxes(0, 1))
            done = done > 0.5  # bool, as returned by env.step (only the chunk's last step can end an episode)
            disc = disc * G + r
            ret_rms = rms_update(ret_rms, disc)
            rn = r / jnp.sqrt(ret_rms[1] + 1e-8)
            rn = rn + done * G * value(params, rms_norm(obs_rms, final_obs))  # truncation bootstrap
            ep_ret, ep_goal = ep[0] + r_raw, ep[1] + succ_sum
            stats = jnp.stack([done.sum(), (done * ep_ret).sum(), (done * (ep_goal > SUCCESS_STEPS[args.task])).sum(),
                               (done * (ep_goal > 0)).sum(), (done * succ).sum()])
            ep = (jnp.where(done, 0, ep_ret), jnp.where(done, 0, ep_goal))
            disc = jnp.where(done, 0, disc)
            return (est, obs2, cond2, ep, disc, ret_rms), (x, obs, z, lp, v, rn, done, stats)

        key, *ks = jax.random.split(key, T + 1)
        (est, obs, cond, ep, disc, ret_rms), (xs, raw_obs, zs, lps, vs, rs, dones, stats) = jax.lax.scan(
            env_step, (est, obs, cond, ep, disc, ret_rms), jnp.stack(ks))
        nv = value(params, rms_norm(obs_rms, obs))

        def gae(c, t):
            last, nextv = c
            nonterm = 1.0 - dones[t]
            delta = rs[t] + G * nextv * nonterm - vs[t]
            last = delta + G * args.lam * nonterm * last
            return (last, vs[t]), last

        _, adv = jax.lax.scan(gae, (jnp.zeros(N), nv), jnp.arange(T), reverse=True)
        rets = adv + vs
        B = N * T
        flat = lambda a: a.reshape((B,) + a.shape[2:])
        data = (flat(xs), flat(zs), flat(lps), flat(adv), flat(rets))

        def loss_fn(params, mb):
            x, z, lp_old, a, ret = mb
            mu = mlp(params["pi"], x)
            lp = gauss_logp(z, mu, params["logstd"])
            ratio = jnp.exp(lp - lp_old)
            a = (a - a.mean()) / (a.std() + 1e-8)
            pg = jnp.maximum(-a * ratio, -a * jnp.clip(ratio, 1 - args.clip, 1 + args.clip)).mean()
            vl = 0.5 * ((value(params, x) - ret) ** 2).mean()
            ent = jnp.sum(params["logstd"] + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
            kl = ((ratio - 1) - (lp - lp_old)).mean()
            return pg + args.vf_coef * vl - args.ent_coef * ent, (pg, vl, ent, kl)

        def epoch(c, k):
            params, opt_state = c
            perm = jax.random.permutation(k, B).reshape(args.minibatches, -1)

            def mb_step(c, idx):
                params, opt_state = c
                (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(params, jax.tree.map(lambda d: d[idx], data))
                u, opt_state = opt.update(g, opt_state, params)
                return (optax.apply_updates(params, u), opt_state), jnp.stack(aux)

            return jax.lax.scan(mb_step, (params, opt_state), perm)

        key, *ks = jax.random.split(key, args.epochs + 1)
        (params, opt_state), aux = jax.lax.scan(epoch, (params, opt_state), jnp.stack(ks))
        obs_rms = rms_update(obs_rms, raw_obs)
        return (params, opt_state, obs_rms, ret_rms, est, obs, cond, key, ep, disc), (aux.mean((0, 1)), stats.sum(0))

    @jax.jit
    def evaluate(params, obs_rms, key):
        est, (obs, cond) = eval_env.reset(key)

        def step(c, _):
            est, obs, cond, ret, goal, last = c
            _, _, a = policy_act(params, obs_rms, obs, cond, None, deterministic=True)

            def sub(c2, ak):
                est, _, _, ret, goal, _ = c2
                est, (obs, cond), r, done, succ, _ = eval_env.step(est, ak)
                return (est, obs, cond, ret + r, goal + succ, succ), None

            return jax.lax.scan(sub, (est, obs, cond, ret, goal, last), a.reshape(a.shape[0], CH, -1).swapaxes(0, 1))[0], None

        z = jnp.zeros(args.eval_envs)
        (_, _, _, ret, goal, last), _ = jax.lax.scan(step, (est, obs, cond, z, z, z), None, length=eval_env.horizon // CH)
        return dict(eval_return=ret.mean(), eval_success=(goal > SUCCESS_STEPS[args.task]).mean(),
                    eval_any_success=(goal > 0).mean(), eval_final_success=last.mean(), eval_goal_steps=goal.mean())

    if args.bc_demos:
        ck = dict(params=jax.tree.map(np.asarray, params), obs_rms=jax.tree.map(np.asarray, obs_rms),
                  key=np.asarray(key), args=vars(args))
        pickle.dump(ck, open(f"{args.out}/bc.pkl", "wb"))
    if args.eval_initial or args.bc_only:
        initial = {k: float(v) for k, v in evaluate(params, obs_rms, jax.random.fold_in(key, 10000)).items()}
        json.dump(dict(step=0, **initial), open(f"{args.out}/initial_eval.json", "w"), indent=2)
        print(f"Initial deterministic evaluation: {initial}", flush=True)
    if args.bc_only:
        print("BC checkpoint saved; PPO was not run.", flush=True)
        return

    zN = jnp.zeros(N)
    carry = (params, opt_state, obs_rms, ret_rms, est, obs, cond, key, (zN, zN), zN)
    print(f"task={args.task} obs={args.obs_mode}({obs_dim}) rep={args.rep} cond={cond_mode} z_dim={zdim} "
          f"envs={N} unroll={T} chunk={CH} updates={n_updates}", flush=True)
    f = open(f"{args.out}/train.csv", "w", newline="")
    w, t0, next_eval, best = None, time.time(), 0, -1.0
    for u in range(n_updates):
        carry, (aux, stats) = update(carry, None)
        step = (u + 1) * N * T * CH
        row = dict(step=step, update=u)
        if step >= next_eval or u == n_updates - 1:
            aux, stats = np.asarray(aux), np.asarray(stats)
            row.update(sps=int(step / (time.time() - t0)), pg_loss=aux[0], v_loss=aux[1], entropy=aux[2], approx_kl=aux[3],
                       std=float(jnp.exp(carry[0]["logstd"]).mean()), n_eps=int(stats[0]))
            if stats[0] > 0:
                row.update(train_return=stats[1] / stats[0], train_success=stats[2] / stats[0],
                           train_any_success=stats[3] / stats[0], train_final_success=stats[4] / stats[0])
            key, k = jax.random.split(carry[7])
            row.update({k_: float(v) for k_, v in evaluate(carry[0], carry[2], k).items()})
            next_eval += args.eval_every
            ck = dict(params=jax.tree.map(np.asarray, carry[0]), obs_rms=jax.tree.map(np.asarray, carry[2]), args=vars(args))
            pickle.dump(ck, open(f"{args.out}/last.pkl", "wb"))
            score = row["eval_success"] + 1e-6 * row["eval_return"]
            if score > best:
                best = score
                pickle.dump(ck, open(f"{args.out}/best.pkl", "wb"))
            print(" ".join(f"{k_}={v:.3g}" if isinstance(v, float) else f"{k_}={v}" for k_, v in row.items()), flush=True)
            if w is None:
                w = csv.DictWriter(f, fieldnames=["step", "update", "sps", "pg_loss", "v_loss", "entropy", "approx_kl", "std",
                                                  "n_eps", "train_return", "train_success", "train_any_success",
                                                  "train_final_success", "eval_return", "eval_success", "eval_any_success",
                                                  "eval_final_success", "eval_goal_steps"])
                w.writeheader()
            w.writerow(row)
            f.flush()


if __name__ == "__main__":
    main()
