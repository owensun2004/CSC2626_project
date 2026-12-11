# Hammer source-only transfer — actual best-validation checkpoints

This replaces `hammer_source_only_h4_v1`, which used an incorrect all-demo refit
for the intended standard VAE recipe. Its completed and interrupted PPO runs are
preserved under their original paths and excluded from this experiment.

For each of Pen, Relocate, and Door, use the actual saved checkpoint with the
lowest source-validation ELBO from 20,000 VAE updates on the standard seed-0
20-training/5-validation whole-trajectory split. Freeze those weights directly.
**No training after checkpoint selection and no all-demo refit.** The three correct
source-selection checkpoints had already been saved before the incorrect refit;
they are reused byte-for-byte and independently checked against their validation
traces and reconstruction errors. No VAE fitting needs repeating.

Nine fresh Hammer PPO runs (three seeds for each of three sources) use the new
representations. No Hammer demonstrations or BC are used. VAE-8 is unconditional,
H=4, with 24 shared hand/wrist actuators matched by name. The two remaining Hammer
arm actuators are controlled directly by PPO at each of the four substeps.

VAE fitting: hidden 256×3, beta .001, batch 256, AdamW LR .001, weight decay .0001,
20k-update cosine schedule, minimum validation ELBO checkpoint. Chunks use the
existing within-trajectory final-action padding. All source-training windows are
used. Source validation never uses Hammer data.

PPO and exploration settings are identical to the superseded batch: 50M requested
physical steps (49,938,432 actual), 4,096 environments × eight H4 decisions,
hidden 512/256/128, LR .0003, four epochs, 32 minibatches, standard observations,
latent initial sigma 1 and direct-arm sigma .2, learned scales, deterministic
evaluation approximately every 1M physical steps. Only the deployed VAE checkpoint
and output paths change. Training starts from fresh policy weights.

All nine runs belong to the local GPU, with two workers and exclusive claims.
`scripts/monitor_hammer_source_bestval.py` summarizes progress and verifies frozen
weights and actual best-validation selection before final completion.
`logs/hammer-source-bestval-launch.json` records source hashes and process IDs.
