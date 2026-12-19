# Configuration audit

The model uses the revised server implementation. All presets use seeds 42, 43, 2022, 2023 and 2024. Reports use unrounded percentages and sample SD. Raw metrics.json uses fractions.

| Protocol | T × C | Patch / stride | Architecture evidence |
|---|---|---|---|
| ADFTD | 256 × 19 | 32 / 16 | Sensitivity reference, 533,577 parameters |
| APAVA | 256 × 16 | 32 / 16 | Sensitivity reference, 533,448 parameters |
| PTB-XL | 250 × 12 | 32 / 16 | Sensitivity reference, 533,835 parameters |
| PTB | 300 × 15 | 32 / 16 | Timing shape only, provisional training settings |
| ADFTD-dependent | 256 × 19 | 32 / 16 | Provisional, supply original window assignments |
| FLAAP | 100 × 6 | 32 / 16 | Provisional including patch geometry |
| UCI-HAR | 128 × 9 | 32 / 16 | Provisional including patch geometry |

For the first three datasets the recorded main points fix width 128, two Transformer layers, Top-k 8, patch length 32, stride 16 and adaptive orders 2–4. These override the generic six-layer launcher and the APAVA width default of 256. The full model uses three bands. Fixed fourth-order band-count experiments are separate.

Server implementation settings include eight temporal heads, a single cross-band attention map, a unit self-loop and zero encoder dropout. The trainer uses Adam, zero weight decay, gradient norm limit 4, batch size 64 and validation macro-F1 with validation loss as a tiebreaker. Per-dataset augmentation, learning rate, epoch limit and patience follow server defaults. These defaults still need comparison with the archived main-run manifests. APAVA augmentation dropout is separate from encoder dropout.

The seven JSON files are runnable reference configurations. The checker validates settings and parameter counts. Exact training histories, all original split assignments and complete benchmark retraining have not been verified. Custom runs use their own resolved configuration.
