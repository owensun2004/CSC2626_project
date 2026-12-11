"""Shared-joint source BC and expansion into a task's native state/action actor."""
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn

HIDDEN = [512, 256, 128]


def actor(input_dim, output_dim, hidden=HIDDEN):
    net = []
    for i, (a, b) in enumerate(zip([input_dim, *hidden], [*hidden, output_dim])):
        layer = nn.Linear(a, b)
        nn.init.orthogonal_(layer.weight, .01 if i == len(hidden) else np.sqrt(2))
        nn.init.zeros_(layer.bias)
        net.append(layer)
        if i < len(hidden):
            net.append(nn.SiLU())
    return nn.Sequential(*net)


def export_actor(net):
    return [dict(w=m.weight.detach().cpu().numpy().T.copy(), b=m.bias.detach().cpu().numpy().copy())
            for m in net if isinstance(m, nn.Linear)]


def import_actor(net, pi):
    layers = [m for m in net if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for layer, params in zip(layers, pi, strict=True):
            layer.weight.copy_(torch.as_tensor(params['w'].T))
            layer.bias.copy_(torch.as_tensor(params['b']))


def expand_actor(source_pi, input_dim, output_dim, common_obs, common_actions):
    """Preserve the source function; new observation columns and output rows are zero.

    Both interfaces normalize these common joints using the same physical control
    ranges, so copying the first-layer columns preserves input semantics exactly.
    """
    pi = [dict(w=p['w'].copy(), b=p['b'].copy()) for p in source_pi]
    if len(common_obs) != pi[0]['w'].shape[0] or len(common_actions) != pi[-1]['w'].shape[1]:
        raise ValueError('Common BC interface dimensions differ')
    first = np.zeros((input_dim, pi[0]['w'].shape[1]), np.float32)
    first[common_obs] = pi[0]['w']
    last = np.zeros((pi[-1]['w'].shape[0], output_dim), np.float32)
    last[:, common_actions] = pi[-1]['w']
    bias = np.zeros(output_dim, np.float32)
    bias[common_actions] = pi[-1]['b']
    pi[0]['w'], pi[-1]['w'], pi[-1]['b'] = first, last, bias
    return pi


def normalize(x, rms):
    return np.clip((x-rms[0])/np.sqrt(rms[1]+1e-8), -10, 10).astype(np.float32)


def physical_joint_interface(mapping):
    import mujoco
    from latact.envs import make_env
    result = {}
    for task in mapping['tasks']:
        env = make_env(task)
        try:
            m = env.unwrapped.model
            indices = mapping['tasks'][task]['indices']
            qadr = m.jnt_qposadr[m.actuator_trnid[:, 0]].astype(int)
            # Robot joints are the prefix of standard Pen/Hammer observations.
            if task in ('pen', 'hammer'):
                assert np.array_equal(qadr, np.arange(m.nu)), (task, qadr)
            mid = m.actuator_ctrlrange.mean(1)
            half = np.diff(m.actuator_ctrlrange, axis=1)[:, 0]/2
            assert (half > 0).all()
            result[task] = dict(qpos_indices=qadr.tolist(), shared_qpos=qadr[indices].tolist(),
                                joint_mean=mid.tolist(), joint_std=half.tolist(),
                                shared_mean=mid[indices].tolist(), shared_std=half[indices].tolist())
        finally:
            env.close()
    for task in result:
        for name in ('shared_mean', 'shared_std'):
            np.testing.assert_allclose(result[task][name], result['pen'][name], atol=1e-7)
    return result


def target_rms(obs, task, interfaces):
    mean, var = obs.mean(0).astype(np.float32), obs.var(0).clip(1e-6).astype(np.float32)
    n = len(interfaces[task]['joint_mean'])
    mean[:n] = interfaces[task]['joint_mean']
    var[:n] = np.square(interfaces[task]['joint_std']) - 1e-8
    return mean, var, float(len(obs))


def load_actor(path, task, obs_mode, rep, hidden, seed):
    with Path(path).open('rb') as f:
        ck = pickle.load(f)
    if ck.get('format') != 'supervised_actor_v1':
        raise ValueError('Unknown supervised actor checkpoint format')
    for name, expected in dict(task=task, obs_mode=obs_mode, rep=rep, hidden=list(hidden), seed=seed).items():
        if ck['args'].get(name) != expected:
            raise ValueError(f'Supervised actor mismatch for {name}: {ck["args"].get(name)} != {expected}')
    for p in ck['params']['pi']:
        if not all(np.isfinite(a).all() for a in p.values()):
            raise ValueError('Nonfinite actor')
    mean, var, count = ck['obs_rms']
    if not (np.isfinite(mean).all() and np.isfinite(var).all() and (var >= 0).all() and count > 0):
        raise ValueError('Invalid observation normalization')
    return ck
