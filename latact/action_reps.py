"""Action representations: z (policy output) -> full actuator command a.

All latent spaces are *whitened* so that z ~ N(0, I) roughly covers the demonstration action distribution.
This makes a fresh PPO policy (mean 0, std 1) explore the same region regardless of representation.

  IdentityRep : z = a (full action space baseline, no whitening; env clips to [-1, 1])
  LinearRep   : a = mean + W (scale * z)      W: orthonormal columns (PCA eigenvectors or DCT-II basis)
  VAERep      : a = tanh(Decoder(z, cond))    conditional VAE decoder, frozen (also wraps SAE / VQ-VAE decoders)
  RepeatRep   : any rep, each action executed R times (action-repeat control)
Every rep has .chunk (default 1). A chunked VAE (chunk = H) decodes one z into H consecutive actions, returned
flattened as (B, H * act_dim) in time order; the policy picks a new z every H env steps.
"""
import numpy as np
import torch
import torch.nn as nn
from scipy.fft import dct


def mlp(i, o, h=256, n=3, act=nn.ELU, ln=True):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h)] + ([nn.LayerNorm(h)] if ln else []) + [act()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class CVAE(nn.Module):
    """q(z | c, a) and f(c, z). c is normalized internally with fixed demo statistics."""

    def __init__(self, act_dim, cond_dim, z_dim, hidden=256, layers=3):
        super().__init__()
        self.act_dim, self.cond_dim, self.z_dim = act_dim, cond_dim, z_dim
        self.enc = mlp(act_dim + cond_dim, 2 * z_dim, hidden, layers)
        self.dec = mlp(z_dim + cond_dim, act_dim, hidden, layers)
        self.register_buffer("c_mean", torch.zeros(cond_dim))
        self.register_buffer("c_std", torch.ones(cond_dim))

    def set_cond_stats(self, c):
        c = torch.as_tensor(c, dtype=torch.float32)
        if c.shape[1]:
            self.c_mean.copy_(c.mean(0))
            self.c_std.copy_(c.std(0).clamp_min(1e-3))

    def nc(self, c):
        return ((c - self.c_mean) / self.c_std).clamp(-10, 10)

    def encode(self, a, c):
        mu, logvar = self.enc(torch.cat([a, self.nc(c)], -1)).chunk(2, -1)
        return mu, logvar.clamp(-12, 6)

    def decode(self, z, c):
        return torch.tanh(self.dec(torch.cat([z, self.nc(c)], -1)))

    def forward(self, a, c):
        mu, logvar = self.encode(a, c)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.decode(z, c), mu, logvar


class SAE(CVAE):
    """Sparse autoencoder with the same MLPs as CVAE: h = ReLU(enc(a, c)) (8-D, pushed to sparsity by an L1 penalty),
    a = tanh(dec(h, c)). No KL / sampling. For PPO the code is whitened after training: z = (h - z_mean) / z_std, so
    unit-Gaussian exploration covers the demo codes like the other reps; decode() undoes the whitening."""

    def __init__(self, act_dim, cond_dim, z_dim, hidden=256, layers=3):
        super().__init__(act_dim, cond_dim, z_dim, hidden, layers)
        self.enc = mlp(act_dim + cond_dim, z_dim, hidden, layers)
        self.register_buffer("z_mean", torch.zeros(z_dim))
        self.register_buffer("z_std", torch.ones(z_dim))

    def code(self, a, c):  # raw sparse code h >= 0
        return torch.relu(self.enc(torch.cat([a, self.nc(c)], -1)))

    def encode(self, a, c):
        return (self.code(a, c) - self.z_mean) / self.z_std, None

    def decode(self, z, c):
        return torch.tanh(self.dec(torch.cat([z * self.z_std + self.z_mean, self.nc(c)], -1)))

    def forward(self, a, c):
        h = self.code(a, c)
        return torch.tanh(self.dec(torch.cat([h, self.nc(c)], -1))), h


class VQ(CVAE):
    """VQ-VAE with the same MLPs as CVAE: e = enc(a, c) (z_dim), q = nearest of K codebook vectors, a = tanh(dec(q, c)).
    For PPO, z is whitened with the training-code statistics: u = z * z_std + z_mean. snap=True: u is snapped to the
    nearest code before decoding (a discrete action space explored by a Gaussian); snap=False: u is decoded as is
    (continuous inputs between codes, which the decoder never saw in training)."""

    def __init__(self, act_dim, cond_dim, z_dim, hidden=256, layers=3, K=512):
        super().__init__(act_dim, cond_dim, z_dim, hidden, layers)
        self.K, self.snap = K, True
        self.enc = mlp(act_dim + cond_dim, z_dim, hidden, layers)
        self.codebook = nn.Parameter(torch.randn(K, z_dim))
        self.register_buffer("z_mean", torch.zeros(z_dim))
        self.register_buffer("z_std", torch.ones(z_dim))

    def code(self, a, c):
        return self.enc(torch.cat([a, self.nc(c)], -1))

    def quantize(self, e):
        i = torch.cdist(e, self.codebook).argmin(-1)
        return self.codebook[i], i

    def encode(self, a, c):
        return (self.quantize(self.code(a, c))[0] - self.z_mean) / self.z_std, None

    def decode(self, z, c):
        u = z * self.z_std + self.z_mean
        if self.snap:
            u = self.quantize(u)[0]
        return torch.tanh(self.dec(torch.cat([u, self.nc(c)], -1)))

    def forward(self, a, c):
        e = self.code(a, c)
        q, i = self.quantize(e)
        return torch.tanh(self.dec(torch.cat([e + (q - e).detach(), self.nc(c)], -1))), e, q, i


class RepeatRep(nn.Module):
    """Action repeat (control for chunked VAEs): every decoded action is executed R times; the policy decides every
    base.chunk * R env steps. Set by ppo_jax --repeat R (saved in the checkpoint args), not stored in the rep file."""

    def __init__(self, base, R):
        super().__init__()
        self.base, self.R = base, R
        self.kind, self.cond_mode, self.dim, self.act_dim = base.kind, base.cond_mode, base.dim, base.act_dim
        self.chunk = base.chunk * R

    def decode(self, z, c=None):
        a = self.base.decode(z, c)
        return a.reshape(len(a), self.base.chunk, -1).repeat_interleave(self.R, 1).reshape(len(a), -1)

    def encode(self, a, c=None):
        return self.base.encode(a, c)


class IdentityRep(nn.Module):
    kind, cond_mode, chunk = "full", "none", 1

    def __init__(self, act_dim):
        super().__init__()
        self.dim = self.act_dim = act_dim

    def decode(self, z, c=None):
        return z

    def encode(self, a, c=None):
        return a


class FullChunkRep(nn.Module):
    """Directly predict H independent native action vectors, without a learned decoder."""
    kind, cond_mode = "full_chunk", "none"

    def __init__(self, act_dim, chunk):
        super().__init__()
        if act_dim < 1 or chunk < 1:
            raise ValueError("Action dimension and chunk length must be positive")
        self.act_dim, self.chunk, self.dim = act_dim, chunk, act_dim * chunk

    def decode(self, z, c=None):
        return z

    def encode(self, a, c=None):
        return a


class LinearRep(nn.Module):
    cond_mode, chunk = "none", 1

    def __init__(self, mean, W, scale, kind):
        super().__init__()
        self.kind = kind
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("W", torch.as_tensor(W, dtype=torch.float32))  # (act_dim, k)
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        self.act_dim, self.dim = self.W.shape

    def decode(self, z, c=None):
        return self.mean + (z * self.scale) @ self.W.T

    def encode(self, a, c=None):
        return ((a - self.mean) @ self.W) / self.scale


class VAERep(nn.Module):
    kind = "vae"

    def __init__(self, vae: CVAE, cond_mode, chunk=1):
        super().__init__()
        self.vae, self.cond_mode, self.chunk = vae, cond_mode, chunk
        self.dim, self.act_dim = vae.z_dim, vae.act_dim // chunk  # act_dim = per-step action size

    def decode(self, z, c):
        return self.vae.decode(z, c)

    def encode(self, a, c):
        return self.vae.encode(a, c)[0]


class HybridRep(nn.Module):
    """A shared hand decoder plus native, directly controlled arm outputs.

    Policy outputs are [shared latent, direct commands]; action indices always
    refer to the target simulator's native actuator ordering.
    """
    kind, cond_mode, chunk = "hybrid", "none", 1

    def __init__(self, shared, act_dim, shared_indices):
        super().__init__()
        self.shared = shared
        indices = list(shared_indices)
        if shared.cond_mode != "none" or shared.chunk < 1:
            raise ValueError("Hybrid transfer requires an unconditional decoder")
        if len(indices) != shared.act_dim or len(set(indices)) != len(indices):
            raise ValueError("Shared indices must map each decoder output exactly once")
        if any(i < 0 or i >= act_dim for i in indices):
            raise ValueError("Shared actuator index outside native action space")
        self.shared_indices = indices
        self.direct_indices = [i for i in range(act_dim) if i not in indices]
        self.chunk = shared.chunk
        self.act_dim, self.dim = act_dim, shared.dim + self.chunk * len(self.direct_indices)

    def decode(self, z, c):
        if self.chunk != 1:
            a = z.new_zeros((*z.shape[:-1], self.chunk, self.act_dim))
            a[..., self.shared_indices] = self.shared.decode(z[..., :self.shared.dim], c).reshape(
                *z.shape[:-1], self.chunk, self.shared.act_dim)
            a[..., self.direct_indices] = z[..., self.shared.dim:].reshape(
                *z.shape[:-1], self.chunk, len(self.direct_indices))
            return a.flatten(-2)
        a = z.new_zeros((*z.shape[:-1], self.act_dim))
        a[..., self.shared_indices] = self.shared.decode(z[..., :self.shared.dim], c)
        a[..., self.direct_indices] = z[..., self.shared.dim:]
        return a

    def encode(self, a, c):
        if self.chunk != 1:
            actions = a.reshape(*a.shape[:-1], self.chunk, self.act_dim)
            shared = actions[..., self.shared_indices].flatten(-2)
            direct = actions[..., self.direct_indices].flatten(-2)
            return torch.cat([self.shared.encode(shared, c), direct], -1)
        return torch.cat([self.shared.encode(a[..., self.shared_indices], c), a[..., self.direct_indices]], -1)


def fit_pca(A, k):
    mean = A.mean(0)
    U, S, Vt = np.linalg.svd(A - mean, full_matrices=False)
    W = Vt[:k].T
    scale = (A - mean) @ W
    return LinearRep(mean, W, scale.std(0) + 1e-6, "pca")


def dct_basis(n):
    """Orthonormal DCT-II basis along the actuator axis; column j = frequency j."""
    return dct(np.eye(n), norm="ortho", axis=0).T


def fit_dct(A, k):
    """Data-independent basis: keep the k lowest-frequency DCT-II components across the actuator index.
    Only the mean/scale (whitening) uses data."""
    mean = A.mean(0)
    W = dct_basis(A.shape[1])[:, :k]
    scale = (A - mean) @ W
    return LinearRep(mean, W, scale.std(0) + 1e-6, "dct")


def rep_payload(rep):
    if isinstance(rep, FullChunkRep):
        payload = dict(kind="full_chunk", act_dim=rep.act_dim, chunk=rep.chunk)
    elif isinstance(rep, HybridRep):
        payload = dict(kind="hybrid", shared=rep_payload(rep.shared), act_dim=rep.act_dim,
                       shared_indices=rep.shared_indices)
    elif isinstance(rep, VAERep):
        v = rep.vae
        kind = "sae" if isinstance(v, SAE) else "vq" if isinstance(v, VQ) else "vae"
        payload = dict(kind=kind, cond_mode=rep.cond_mode, chunk=rep.chunk, state=v.state_dict(),
                       args=dict(act_dim=v.act_dim, cond_dim=v.cond_dim, z_dim=v.z_dim,
                                 hidden=v.enc[0].out_features, layers=sum(isinstance(m, nn.Linear) for m in v.enc) - 1))
        if kind == "vq":
            payload["args"]["K"], payload["snap"] = v.K, v.snap
    elif isinstance(rep, LinearRep):
        payload = dict(kind=rep.kind, cond_mode="none", mean=rep.mean, W=rep.W, scale=rep.scale)
    else:
        payload = dict(kind="full", cond_mode="none", act_dim=rep.act_dim)
    payload["meta"] = getattr(rep, "meta", {})
    return payload


def save_rep(rep, path, **meta):
    payload = rep_payload(rep)
    payload["meta"] = meta
    torch.save(payload, path)


def load_rep(path, act_dim=None):
    if path in (None, "", "full"):
        return IdentityRep(act_dim)
    p = torch.load(path, map_location="cpu", weights_only=False)
    rep = load_payload(p)
    if act_dim is not None and rep.act_dim != act_dim:
        raise ValueError(f"Representation has {rep.act_dim} actions; target has {act_dim}")
    return rep


def load_payload(p):
    if p["kind"] == "full_chunk":
        rep = FullChunkRep(p["act_dim"], p["chunk"])
    elif p["kind"] == "hybrid":
        rep = HybridRep(load_payload(p["shared"]), p["act_dim"], p["shared_indices"])
    elif p["kind"] in ("vae", "sae", "vq"):
        v = {"sae": SAE, "vq": VQ, "vae": CVAE}[p["kind"]](**p["args"])
        v.load_state_dict(p["state"])
        if p["kind"] == "vq":
            v.snap = p["snap"]
        rep = VAERep(v, p["cond_mode"], p.get("chunk", 1))
    elif p["kind"] in ("pca", "dct"):
        rep = LinearRep(p["mean"], p["W"], p["scale"], p["kind"])
    else:
        rep = IdentityRep(p["act_dim"])
    rep.meta = p.get("meta", {})
    return rep.eval()
