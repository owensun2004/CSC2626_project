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

from latact.action_reps import CVAE, SAE, VQ, VAERep, fit_dct, fit_pca, save_rep
from latact.demos import load_demos


def chunkify(split, H):
    """a_t -> [a_t, ..., a_{t+H-1}] (flattened, time order) within each episode; past the episode end the last
    action is repeated. cond stays the state at t (what the decoder sees when the policy picks z)."""
    if H == 1:
        return split
    a, ep = split["a"], split["episode"]
    idx = np.arange(len(a))
    last = np.zeros(len(a), int)
    for e in np.unique(ep):
        m = np.where(ep == e)[0]
        last[m] = m.max()
    win = np.minimum(idx[:, None] + np.arange(H)[None], last[:, None])
    return {**split, "a": a[win].reshape(len(a), -1)}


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


def train_vae(tr, va, z_dim, beta, cond_mode, steps, device, seed=0, hidden=256, layers=3, bs=256, lr=1e-3, chunk=1):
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
    return VAERep(vae, cond_mode, chunk), dict(val_kl=kl_dim.sum().item(), active_units=int((kl_dim > 0.01).sum().item()))


def train_sae(tr, va, z_dim, lam, cond_mode, steps, device, seed=0, hidden=256, layers=3, bs=256, lr=1e-3, chunk=1):
    """loss = ||a - dec(h, c)||^2 + lam * ||h||_1, h = ReLU(enc(a, c)). The decoder's input weights for h are kept at unit
    column norm (standard SAE trick), so the L1 term cannot be undone by shrinking h and rescaling the decoder."""
    torch.manual_seed(seed)
    A, C = (torch.as_tensor(x, device=device) for x in (tr["a"], tr["cond"]))
    Av, Cv = (torch.as_tensor(x, device=device) for x in (va["a"], va["cond"]))
    m = SAE(A.shape[1], C.shape[1], z_dim, hidden, layers).to(device)
    m.set_cond_stats(C)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    W = m.dec[0].weight  # (hidden, z_dim + cond_dim); first z_dim columns read h

    def renorm():
        with torch.no_grad():
            W[:, :z_dim] /= W[:, :z_dim].norm(dim=0, keepdim=True).clamp_min(1e-8)

    renorm()
    best, best_state = 1e9, None
    for it in range(steps):
        idx = torch.randint(0, len(A), (bs,), device=device)
        rec, h = m(A[idx], C[idx])
        loss = ((rec - A[idx]) ** 2).sum(-1).mean() + lam * h.sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        renorm()
        if it % 250 == 0 or it == steps - 1:
            with torch.no_grad():
                m.eval()
                rec, h = m(Av, Cv)
                vl = ((rec - Av) ** 2).sum(-1).mean() + lam * h.sum(-1).mean()
                m.train()
            if vl.item() < best:
                best, best_state = vl.item(), {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():  # whiten codes with training-set statistics (PPO explores z ~ N(0, I))
        h = m.code(A, C)
        m.z_mean.copy_(h.mean(0))
        m.z_std.copy_(h.std(0).clamp_min(1e-3))
        hv = m.code(Av, Cv)
        frac_zero = (hv <= 0).float().mean().item()
        alive = int(((hv > 0).float().mean(0) > 0.01).sum().item())
    return VAERep(m, cond_mode, chunk), dict(frac_zero=frac_zero, active_units=alive)


def train_vq(tr, va, z_dim, beta, cond_mode, steps, device, seed=0, hidden=256, layers=3, bs=256, lr=1e-3, chunk=1, K=512):
    """VQ-VAE: loss = ||a - dec(q, c)||^2 + ||sg(e) - q||^2 + beta * ||e - sg(q)||^2 (straight-through gradient to the
    encoder). Codebook initialised from encoder outputs; codes unused for 250 steps are reset to random batch encodings."""
    torch.manual_seed(seed)
    A, C = (torch.as_tensor(x, device=device) for x in (tr["a"], tr["cond"]))
    Av, Cv = (torch.as_tensor(x, device=device) for x in (va["a"], va["cond"]))
    m = VQ(A.shape[1], C.shape[1], z_dim, hidden, layers, K).to(device)
    m.set_cond_stats(C)
    with torch.no_grad():
        j0 = torch.randint(0, len(A), (K,), device=device)
        m.codebook.copy_(m.code(A[j0], C[j0]))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    use = torch.zeros(K, device=device)
    best, best_state = 1e9, None
    for it in range(steps):
        idx = torch.randint(0, len(A), (bs,), device=device)
        rec, e, q, i = m(A[idx], C[idx])
        loss = ((rec - A[idx]) ** 2).sum(-1).mean() + ((e.detach() - q) ** 2).sum(-1).mean() + beta * ((e - q.detach()) ** 2).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        use += torch.bincount(i, minlength=K)
        if (it + 1) % 250 == 0 and it < steps * 0.8:
            with torch.no_grad():
                dead = (use == 0).nonzero()[:, 0]
                if len(dead):
                    j = torch.randint(0, len(A), (len(dead),), device=device)
                    m.codebook[dead] = m.code(A[j], C[j]) + 0.01 * torch.randn(len(dead), z_dim, device=device)
            use.zero_()
        if it % 250 == 0 or it == steps - 1:
            with torch.no_grad():
                m.eval()
                vl = ((m(Av, Cv)[0] - Av) ** 2).sum(-1).mean()
                m.train()
            if vl.item() < best:
                best, best_state = vl.item(), {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    m.eval()
    with torch.no_grad():  # whiten with the training-set quantized codes (PPO explores z ~ N(0, I))
        q, i = m.quantize(m.code(A, C))
        m.z_mean.copy_(q.mean(0))
        m.z_std.copy_(q.std(0).clamp_min(1e-3))
        n = torch.bincount(i, minlength=K).float()
        pr = n / n.sum()
        perplexity = torch.exp(-(pr[pr > 0] * pr[pr > 0].log()).sum()).item()
    return VAERep(m, cond_mode, chunk), dict(codes_used=int((n > 0).sum().item()), perplexity=perplexity)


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
    p.add_argument("--chunk", type=int, default=1, help="actions decoded per z (VAE only)")
    p.add_argument("--model", default="vae", choices=["vae", "sae", "vq"],
                   help="sae: --betas are the L1 sparsity weights; vq: --betas are the commitment weights")
    p.add_argument("--codebook", type=int, default=512, help="VQ codebook size K")
    p.add_argument("--hidden", type=int, default=256, help="VAE encoder/decoder MLP width")
    p.add_argument("--layers", type=int, default=3, help="VAE encoder/decoder hidden layers")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dims = [int(x) for x in a.dims.split(",")]
    rows = []
    # non-default VAE settings go into file names, so the original grid (H1, 256 wide, 3 layers) is never overwritten
    sfx = (f"_H{a.chunk}" if a.chunk != 1 else "") + (f"_w{a.hidden}" if a.hidden != 256 else "") + \
          (f"_L{a.layers}" if a.layers != 3 else "") + (f"_K{a.codebook}" if a.model == "vq" else "")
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
        d = {k: chunkify(v, a.chunk) for k, v in d.items()}
        for k, beta in itertools.product(dims, [float(b) for b in a.betas.split(",")]):
            t0 = time.time()
            fit = {"sae": train_sae, "vae": train_vae, "vq": train_vq}[a.model]
            kw = dict(K=a.codebook) if a.model == "vq" else {}
            rep, extra = fit(d["train"], d["val"], k, beta, cond, a.steps, a.device, hidden=a.hidden, layers=a.layers,
                             chunk=a.chunk, **kw)
            m = evaluate(rep, d["val"]["a"], d["val"]["cond"], device=a.device)
            if a.model == "vq":  # continuous variant: same weights, z decoded without snapping to the codebook
                rep.vae.snap = False
                extra["prior_bestN_cont"] = evaluate(rep, d["val"]["a"], d["val"]["cond"], device=a.device)["prior_bestN"]
                save_rep(rep.cpu(), f"{a.out}/{a.model}_{cond}_z{k}_b{beta:g}{sfx}_cont.pt", **m, **extra)
                rep.vae.snap = True
            rep = rep.cpu()
            save_rep(rep, f"{a.out}/{a.model}_{cond}_z{k}_b{beta:g}{sfx}.pt", **m, **extra)
            rows.append(dict(kind=a.model, cond=cond, dim=k, beta=beta, chunk=a.chunk, hidden=a.hidden, layers=a.layers, **m,
                             **extra, secs=time.time() - t0))
            print(rows[-1], flush=True)
    tag = "linear_" if a.linear and not a.conds else ""
    with open(f"{a.out}/metrics_{tag}{a.conds.replace(',', '-') or 'linear'}{sfx}{'_' + a.model if a.model != 'vae' else ''}.json", "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
