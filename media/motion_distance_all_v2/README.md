# Directed action coverage (H=4)

| Source → target | Pen | Relocate | Door | Hammer |
|---|---:|---:|---:|---:|
| Pen | 0 | 0.51152 ± 0.00091 | 0.56120 ± 0.00223 | 0.50507 ± 0.00304 |
| Relocate | 0.58426 ± 0.00079 | 0 | 0.07205 ± 0.00183 | 0.15297 ± 0.00103 |
| Door | 0.57863 ± 0.00213 | 0.06414 ± 0.00022 | 0 | 0.08121 ± 0.00035 |
| Hammer | 0.57039 ± 0.00281 | 0.06765 ± 0.00059 | 0.04452 ± 0.00025 | 0 |

Lower is better. Mean ± sample SD over 10 source-reference subsamples, 3,000 reference chunks per source, all 25 source and target trajectories; diagonal fixed to zero by convention. Rows are sources; columns are targets. Each trajectory has equal weight. Shared normalized actuator commands are preserved; no VAE or per-task standardization. Only complete, consecutive windows are used.

This is a proposed predictor of transfer, not a validated task-similarity measure. The SD measures reference-subsampling variability, not uncertainty over trajectory selection.
