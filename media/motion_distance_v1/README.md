# Directed action coverage (H=4)

| Source → target | Pen | Relocate | Door | Hammer |
|---|---:|---:|---:|---:|
| Pen | 0.08987 ± 0.00021 | 0.52498 ± 0.00055 | 0.56913 ± 0.00069 | 0.50801 ± 0.00378 |
| Relocate | 0.59119 ± 0.00122 | 0.01519 ± 0.00007 | 0.07256 ± 0.00085 | 0.14995 ± 0.00190 |
| Door | 0.61251 ± 0.00112 | 0.06853 ± 0.00044 | 0.01853 ± 0.00006 | 0.08205 ± 0.00038 |
| Hammer | 0.57515 ± 0.00406 | 0.06671 ± 0.00078 | 0.04168 ± 0.00028 | 0.01809 ± 0.00005 |

Lower is better. Mean ± sample SD over 10 source-reference subsamples, 3,000 reference chunks per source, 5 held-out query trajectories per target. Rows are sources; columns are targets. Each trajectory has equal weight. Shared normalized actuator commands are preserved; no VAE or per-task standardization. Only complete, consecutive windows are used. Diagonal entries compare disjoint trajectories.

This is a proposed predictor of transfer, not a validated task-similarity measure. The SD measures reference-subsampling variability, not uncertainty over trajectory splits. The default held-out trajectories were also used as validation data in prior VAE experiments.
