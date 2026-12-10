# H=4 native-action VAE ablation

Door and Hammer: unconditional latent-8 VAE decodes all four native action vectors (26 and 28 actuators). PPO emits only eight latent coordinates; no direct arm outputs, no BC. Policy observations remain standard state.

72 PPO runs: two tasks × scratch/pretrained × 0/2/4/8/16/20 training demos × three seeds. The controls are the 72 completed matching runs in `transfer_h4_all_v1`. Pen already uses a fully decoded action space and needs no duplicate runs. Relocate is outside this Door/Hammer ablation.

Target data use the exact original whole-episode subsets and row indices. Positive budgets have five additional validation demos. Frozen zero-demo models receive no target training or checkpoint selection. Positive-budget VAEs use the shared Owen trainer: 20,000 AdamW updates, width 256, three layers, batch 256, LR .001, weight decay .0001, cosine schedule, beta .001, best validation ELBO checkpoint. Native reconstruction sums over every native actuator and every substep. Chunk padding repeats each episode's final action.

Cross-task source fitting uses the same 4,000 train/1,000 validation centers, balanced across the other three tasks, excluding the target. Each source window is formed before center sampling. Native actuator names define correspondence. Equal control ranges preserve commands exactly; differing ranges convert normalized source commands through physical control units and clip to the target range. Missing actuators use zero input values and are excluded from reconstruction loss and diagnostic MSE. No observation/state/task/mask conditioning is passed into the VAE. Every target actuator has source supervision from at least one task. `source_coverage.json` records coverage and clipping at sampled centers; the complete mapped windows and masks are in the hashed source NPZ files. Sources are fitted separately for the two target native interfaces, seed 0, and then fine-tuned separately per target budget/seed.

PPO matches the existing H4 schedule: 4,096 environments × eight decisions × four physical steps, 381 updates (49,938,432 physical steps), LR .0003, four epochs, 32 minibatches, latent initial sigma 1 (learned log standard deviation), evaluation every approximately one million physical steps plus initial evaluation. The direct-arm sigma setting disappears because there are no direct outputs. Physics, rewards, standard observations and evaluation procedure are unchanged. No target PPO result selects a representation.

Primary outputs are learning curves, normalized success AUC, time to first/sustained 90% success, and final success. The scratch comparison avoids changes in source arm supervision. Pretrained comparisons change both decoder interface and source arm supervision; they cannot alone attribute a result to decoder coordination. Compression, PPO output dimension, and induced exploration also change together. Treat this as an action-interface ablation, not proof that one isolated mechanism causes the original failures. A successful target-only native VAE does not guarantee source transfer succeeds.

Run `python -m latact.transfer_h4_native summarize` to regenerate paired tables and learning curves. The launch record is `logs/transfer-h4-native-launch.json`. Each PPO job has one site owner and an exclusive claim; completed shared-arm controls are never relaunched.

## December 9 migration to Killarney L40S

After collecting all 33 completed PPO results and their full model artifacts,
39 unstarted jobs were reassigned from Fir to Killarney (`aip-florian7`). The
training configuration, original simulator/PPO/decoder source, checkpoint bytes,
seeds and physical-step budgets are unchanged. Python 3.11.16 and the package
versions match Fir exactly. The worker runner adds only the Killarney site name.

Killarney smoke job 8661265 tests both native decoders at the production 4,096-env
batch, with two PPO updates per task. Array 8661314 runs up to eight L40S workers
only after that smoke passes. Fir arrays 9337357/9337358 are held as backups;
`scripts/retire_fir_after_killarney_smoke.py` retires their pending allocations
after successful L40S validation. Ownership and held queues prevent duplicates.
The corrected nine-run Hammer source-only batch remains on the local GPU.

Migration details: `migrations/killarney_v1.json` and
`logs/transfer-h4-native-launch.json`. The result bridge now collects Killarney
outputs and retains all previously completed Fir/local results.
