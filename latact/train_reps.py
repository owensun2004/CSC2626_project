"""Fit action representations on demos and evaluate on held-out demo episodes.

  PCA / DCT : for k in dims
  cVAE      : for cond in conds, k in dims, beta in betas   (loss = ||a - f(c,z)||^2 + beta * KL, proposal Eq. 6)

Held-out metrics (val = 5 whole held-out episodes):
  recon_mse     : mean per-dim squared error of a vs decode(encode(a))
  r2            : 1 - recon_mse / per-dim action variance
  prior_bestN   : for each val state, sample N z ~ N(0,I) (what a fresh PPO policy explores), decode, take the
                  closest to the demo action -> mean per-dim sq. error. Low = the demo action is reachable
                  by unit-Gaussian exploration in this latent space.
  active_units  : (VAE) # latent dims with mean KL > 0.01
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch

from latact.action_reps import CVAE, VAERep, fit_dct, fit_pca, save_rep
from latact.demos import load_demos


@torch.no_grad()
def evaluate(rep, a, c, n_prior=256, device="cpu"):
    a = torch.as_tensor(a, device=device)
    c = torch.as_tensor(c, device=device)
    rec = rep.decode(rep.encode(a, c), c)
    mse = ((rec - a) ** 2).mean().item()
    var = a.var(0).mean().item()
    best = []
    for i in range(0, len(a), 512):
        ai, ci = a[i : i + 512], c[i : i + 512]
        z = torch.randn(n_prior, len(ai), rep.dim, device=device)
        dec = rep.decode(z.reshape(-1, rep.dim), ci.repeat(n_prior, 1)).reshape(n_prior, len(ai), -1).clamp(-1, 1)
        best.append(((dec - ai) ** 2).mean(-1).min(0).values)
    return dict(recon_mse=mse, r2=1 - mse / var, prior_bestN=torch.cat(best).mean().item())


def train_vae(tr, va, z_dim, beta, cond_mode, steps, device, seed=0, hidden=256, layers=3, bs=256, lr=1e-3):
    torch.manual_seed(seed)
    A, C = (torch.as_tensor(x, device=device) for x in (tr["a"], tr["cond"]))
    Av, Cv = (torch.as_tensor(x, device=device) for x in (va["a"], va["cond"]))
    vae = CVAE(A.shape[1], C.shape[1], z_dim, hidden, layers).to(device)
    vae.set_cond_stats(C)
    opt = torch.optim.AdamW(vae.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    best, best_state = 1e9, None
    for it in range(steps):
        idx = torch.randint(0, len(A), (bs,), device=device)
        rec, mu, logvar = vae(A[idx], C[idx])
        recon = ((rec - A[idx]) ** 2).sum(-1).mean()
        kl = (0.5 * (mu**2 + logvar.exp() - 1 - logvar)).sum(-1).mean()
        loss = recon + beta * kl
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 250 == 0 or it == steps - 1:
            with torch.no_grad():
                vae.eval()
                rec, mu, logvar = vae(Av, Cv)
                vl = ((rec - Av) ** 2).sum(-1).mean() + beta * (0.5 * (mu**2 + logvar.exp() - 1 - logvar)).sum(-1).mean()
                vae.train()
            if vl.item() < best:  # early stopping on held-out ELBO
                best, best_state = vl.item(), {k: v.clone() for k, v in vae.state_dict().items()}
    vae.load_state_dict(best_state)
    vae.eval()
    with torch.no_grad():
        mu, logvar = vae.encode(Av, Cv)
        kl_dim = (0.5 * (mu**2 + logvar.exp() - 1 - logvar)).mean(0)
    return VAERep(vae, cond_mode), dict(val_kl=kl_dim.sum().item(), active_units=int((kl_dim > 0.01).sum().item()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--demos", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dims", default="2,4,6,8,12,16")
    p.add_argument("--conds", default="none,hand,proprio,std,priv_approx,priv")
    p.add_argument("--betas", default="0.001,0.01,0.1")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--linear", action="store_true", help="also fit PCA/DCT")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dims = [int(x) for x in a.dims.split(",")]
    rows = []
    if a.linear:
        d = load_demos(a.demos, "none")
        for k, (name, fit) in itertools.product(dims, [("pca", fit_pca), ("dct", fit_dct)]):
            rep = fit(d["train"]["a"], k)
            m = evaluate(rep, d["val"]["a"], d["val"]["cond"])
            save_rep(rep, f"{a.out}/{name}_k{k}.pt", **m)
            rows.append(dict(kind=name, cond="none", dim=k, beta=None, **m))
            print(rows[-1], flush=True)
    for cond in [c for c in a.conds.split(",") if c]:
        d = load_demos(a.demos, cond)
        for k, beta in itertools.product(dims, [float(b) for b in a.betas.split(",")]):
            t0 = time.time()
            rep, extra = train_vae(d["train"], d["val"], k, beta, cond, a.steps, a.device)
            m = evaluate(rep, d["val"]["a"], d["val"]["cond"], device=a.device)
            rep = rep.cpu()
            save_rep(rep, f"{a.out}/vae_{cond}_z{k}_b{beta:g}.pt", **m, **extra)
            rows.append(dict(kind="vae", cond=cond, dim=k, beta=beta, **m, **extra, secs=time.time() - t0))
            print(rows[-1], flush=True)
    tag = "linear_" if a.linear and not a.conds else ""
    with open(f"{a.out}/metrics_{tag}{a.conds.replace(',', '-') or 'linear'}.json", "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
