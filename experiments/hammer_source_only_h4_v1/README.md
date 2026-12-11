# Hammer source-only transfer, H=4

Three independent unconditional shared-24 VAE-8 priors, trained on Pen, Relocate,
or Door. Freeze each encoder/decoder and train fresh Hammer PPO with three seeds:
**three source priors and nine PPO runs**. No BC, target demonstration fitting,
or target demonstration checkpoint selection. PPO receives standard Hammer state.

Every final prior is fitted on all 25 demonstrations of its one source task.
First, the standard Owen best-validation trainer runs 20,000 updates on the
source-only seed-0 20/5 whole-trajectory split. Its best validation ELBO update
selects the training duration. A fresh network with the same initialization seed
is then fitted to all 25 source demos for that many updates, using the original
20,000-update cosine LR schedule. The final refit checkpoint is frozen; it has
no held-out validation score. Source selection and all-demo refit weights,
learning traces, and provenance are saved separately. These are six offline
training phases, producing three deployed source priors.

Both phases use every source action window, with no 4,000/1,000 source-center
subsampling. Windows use the same four-step within-episode final-action padding
as the transfer VAE pipeline. This differs from the VAE-free distance calculation,
which drops incomplete end windows. Shared actuators are matched by name and keep
their existing common normalized control ranges. No Hammer demonstration arrays
are loaded by preparation, source selection, or refitting.

VAE: z=8, no conditioning, hidden 256×3, beta .001 on summed 96-coordinate
reconstruction loss, batch 256, AdamW LR .001, weight decay .0001, representation
seed 0. Source selection uses the shared trainer unchanged; the explicit
`fixed_final` mode supports the final all-demo refit without fake validation data.
Default trainer behavior retains the original training trajectory (covered by tests).

Hammer policy output: eight latents plus four independent commands for each of
its two additional arm actuators, for 16 outputs. The decoder is frozen. Initial
latent sigma is 1; direct-arm sigma is .2; both are learned by PPO. Use the same
50M physical-step H4 PPO protocol: 4,096 environments × eight decisions × four
physical steps, 381 updates, 49,938,432 actual physical steps, no BC, LR .0003,
evaluation approximately every 1M physical steps plus initial evaluation.

Nine PPO jobs are assigned exclusively to Fir. The local GPU's existing jobs
continue unchanged. A separate isolated Fir workspace uses the checked physics
source hashes, cached Warp kernels, and a smoke-gated MIG worker array with up to
three concurrent workers. Exclusive claims and durable Slurm receipts avoid
repeat launches. Source fits run on three local CPU workers and are mirrored
before dependency DONE markers.

Run `python -m latact.hammer_source_only summarize` for per-seed success/AUC,
learning curves and status. `logs/hammer-source-only-launch.json` records processes,
source snapshot and Slurm IDs. The monitor mirrors results and audits the frozen
source weights, source-only duration selection, all-demo refit, and finite outputs
before writing `runs_gpu/hammer_source_only_h4_v1/monitor/STOP_CHECKINS`.
