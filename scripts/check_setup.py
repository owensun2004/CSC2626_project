"""Check Adroit simulation, optional rendering, datasets, and short PPO runs."""
import argparse
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from latact.envs import FEATURE_MODES, TASKS, make_env


ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    p.add_argument("--render", action="store_true", help="also render an RGB frame per task")
    p.add_argument("--data", action="store_true", help="require prepared demo datasets")
    p.add_argument("--train", action="store_true", help="run one small CPU PPO update per task")
    p.add_argument("--gpu", action="store_true", help="require the GPU extra and a JAX CUDA device")
    args = p.parse_args()
    for package in ["torch", "gymnasium-robotics", "mujoco", "numpy"]:
        print(f"{package} {version(package)}", flush=True)
    for task in args.tasks:
        dims = {}
        for mode in FEATURE_MODES:
            env = make_env(task, obs_mode=mode)
            try:
                obs, _ = env.reset(seed=0)
                dims[mode] = obs["policy"].shape[0]
                for _ in range(3):
                    obs, reward, _, _, _ = env.step(np.zeros(env.action_space.shape, np.float32))
                    assert np.isfinite(reward) and np.isfinite(obs["policy"]).all()
                    assert env.observation_space.contains(obs)
            finally:
                env.close()
        print(f"{task}: simulation OK, feature dimensions {dims}", flush=True)
        if args.render:
            env = make_env(task, render=True, width=64, height=64)
            try:
                env.reset(seed=0)
                frame = env.render()
                assert frame.shape == (64, 64, 3) and frame.dtype == np.uint8
                assert frame.std() > 0
            finally:
                env.close()
            print(f"{task}: RGB rendering OK", flush=True)
        if args.data:
            with np.load(ROOT / "data" / f"{task}_human.npz") as d:
                n = len(d["actions"])
                assert n > 0 and np.isfinite(d["actions"]).all()
                assert len(np.unique(d["episode"])) > 5
                for mode, dim in dims.items():
                    x = d[f"feat_{mode}"]
                    assert x.shape == (n, dim) and np.isfinite(x).all()
                print(f"{task}: {n} demo steps, {len(np.unique(d['episode']))} episodes OK", flush=True)
        if args.train:
            with tempfile.TemporaryDirectory(prefix=f"latact-{task}-") as out:
                subprocess.run([
                    sys.executable, "-m", "latact.ppo", "--task", task,
                    "--total_steps", "32", "--num_envs", "2", "--num_steps", "16",
                    "--epochs", "1", "--minibatch", "32", "--eval_episodes", "1", "--out", out,
                ], cwd=ROOT, check=True)
                assert (Path(out) / "best.pt").exists()
            print(f"{task}: PPO update, evaluation, and checkpoint OK", flush=True)
    if args.gpu:
        import jax
        import latact.ppo_jax  # noqa: F401
        from latact.mjx_env import AdroitMJX

        devices = jax.devices()
        assert any(d.platform == "gpu" for d in devices), f"No JAX GPU available: {devices}"
        print(f"JAX GPU devices: {devices}", flush=True)
        for task in args.tasks:
            env = AdroitMJX(task, 2, horizon=2)
            state, (obs, cond) = jax.jit(env.reset)(jax.random.PRNGKey(0))
            step = jax.jit(env.step)
            for _ in range(2):
                state, (obs, cond), reward, done, _, _ = step(state, jax.numpy.zeros((2, env.act_dim)))
                assert np.isfinite(np.asarray(obs)).all() and np.isfinite(np.asarray(reward)).all()
            assert np.asarray(done).all() and (np.asarray(state.t) == 0).all()
            print(f"{task}: GPU reset, step, and auto-reset OK", flush=True)
    print("All requested setup checks passed.", flush=True)


if __name__ == "__main__":
    main()
