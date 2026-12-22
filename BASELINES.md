# Classification benchmark settings

[Benchmark results](README.md) · [SFI-Net configuration notes](CONFIGS.md) · [Data preparation](DATA.md)

The benchmark compares SFI-Net with 19 external models across seven protocols. The original SFI-Net is a separate version comparison. The tables distinguish task scripts, classification adaptations and upstream reference values. They do not include the separate module replacement experiments.

## Training and evaluation

| External baseline setting | Value |
|---|---|
| Initial learning rate | 0.0001 |
| Maximum epochs | 100 |
| Early stopping patience | 10 epochs |
| Training seeds | 42, 43, 2022, 2023, 2024 |
| Aggregation | Mean and sample standard deviation across five runs, rounded after aggregation |

Each comparison uses the same split and evaluation metrics within a protocol. For the Medformer classification scripts, training uses Adam and cross-entropy. Validation F1 controls early stopping. The classification loader retains the last incomplete test batch. The split seed and the five training seeds serve different purposes.

## Batch sizes by protocol

The following reference batch sizes are from the original [Medformer classification scripts](https://github.com/DL4mHealth/Medformer/tree/446275f27b713a9f09917a6ba0bc51a18e921597/scripts/classification).

| Protocol | Medformer framework batch | Medformer patch lengths (× multiplicity) |
|---|---:|---|
| ADFTD-independent | 128 | 2, 4, 8×2, 16×4, 32×8 |
| APAVA | 32 | 2×3, 4×3, 16×4, 32×5 |
| PTB | 128 | 2, 4, 8×2, 16×3, 32×5 |
| PTB-XL | 256 | 2, 4, 8×2, 16×4, 32×8 |
| ADFTD-dependent | 128 | 2, 4, 8 |
| FLAAP | 32 | 2, 4, 8 |
| UCI-HAR | 32 | 4×2, 8×2 |

The 41 task commands cover all seven models below for the five medical protocols and Transformer, Crossformer and Medformer for FLAAP and UCI-HAR. Patch lists apply only to Medformer. These are reference settings. All models in our server main experiments use batch size 32, up to 100 epochs and patience 10.

## Medformer classification framework

The [Medformer paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/3fe2a777282299ecb4f9e7ebb531f0ab-Abstract-Conference.html) and its classification scripts provide task-specific configurations. All 41 commands set six encoder layers, model width 128 and feed-forward width 256. Launcher defaults are eight heads and dropout 0.1 where used.

| Backbone | Classification settings |
|---|---|
| Transformer | Joint channel embedding at each time step |
| Autoformer | Series decomposition |
| FEDformer | Frequency-domain processing |
| PatchTST | Patch length 16, stride 8, channel-wise encoding and flattened classification head |
| iTransformer | Variable tokens and classification projection |
| Crossformer | Cross-dimension interaction with the task-specific classification configuration |
| Medformer | Multiscale patches as listed above, task-specific augmentation and stochastic weight averaging |

## TFB backbones

[TFB](https://www.vldb.org/pvldb/vol17/p2363-hu.pdf) publishes [model implementations and reference settings](https://github.com/decisionintelligence/TFB/tree/889459188ec89c9cb3c7e5ec40f30b8c0c5c2529/ts_benchmark/baselines). The table combines six classification adapters with the [reference settings for DLinear and TimesNet](https://github.com/decisionintelligence/TFB/blob/889459188ec89c9cb3c7e5ec40f30b8c0c5c2529/ts_benchmark/baselines/time_series_library/adapters_for_transformers.py).

| Backbone | Structural parameters | Classification or reference details |
|---|---|---|
| PhaseFormer | Period 24, latent width 32, phase encoder width 64, 8 heads, 2 layers, 1 router | Mean over channels and phases followed by a linear head |
| DUET | Width 512, FFN 2048, 2 layers, 8 heads, 4 experts, top 1 | Moving average 25, dropout 0.2 |
| TimeFilter | Width 512, FFN 1024, 3 layers, 4 heads, dropout 0.3 | Patch length 16, pad to a multiple of 16 |
| ModernTCN | Four stages of width 256, large kernels 31/29/27/13, small kernels 5 | Patch length 16, stride 8, dropout 0.1 |
| HDMixer | Width 16, FFN 32, 1 layer, 4 heads | Patch length and stride 8, deformation range 0.25, dropout 0.8 |
| TSMixer | Width 512, 2 layers, dropout 0.1 | Classification interface |
| DLinear | Moving average 25, shared projections | Reference defaults |
| TimesNet | Top-k 5, 2 layers, width 512, FFN 2048, 6 kernels, dropout 0.1 | Forecasting reference defaults |

## Original papers and released models

| Backbone | Source | Settings |
|---|---|---|
| LIRGNN | [Paper](https://doi.org/10.1016/j.patcog.2026.113662) and [author implementation](https://github.com/matianbang/LIRGNN) | Four GIN layers, hidden_channels 4, graph embedding 64. The multichannel adapter resamples each channel to 60 points, builds a natural visibility graph and averages channel logits. |
| MOMENT | [Paper](https://arxiv.org/abs/2402.03885) and [MOMENT-1-small](https://huggingface.co/AutonLab/MOMENT-1-small/blob/main/config.json) | Context 512, patch and stride 8, 8 layers, 6 heads, width 512, FFN 1024, dropout 0.1 |
| TSPulse | [Paper](https://arxiv.org/abs/2505.13033) and [Granite TSPulse-R1](https://huggingface.co/ibm-granite/granite-timeseries-tspulse-r1/blob/main/config.json) | Context 512, patch and stride 8, 8 backbone layers, base width 24, dropout 0.2 |

### CD-STIN reproduction

Implementation: [models/cdstin.py](models/cdstin.py). This is our classification adaptation of CD-STIN.

We implemented CD-STIN from Figures 2–4 of [Dong et al. (2025)](https://doi.org/10.1016/j.cmpb.2025.108982). The authors' code was unavailable to us at the time. These settings describe our implementation.

| Component | Setting |
|---|---|
| Temporal convolutions | Kernels 7/3/3/3 and output channels 64/80/80/80 |
| Dynamic graph | Per-sample Spearman correlations, top 8 neighbors capped at the channel count minus one |
| Interaction | Two CSIA blocks, width 80, eight heads, dropout 0.1 |
| Readout | Temporal mean pooling, classification token, multi-head attention, layer normalization and a linear classifier |
| Training | Validation macro-F1 for early stopping. The APAVA and ADFTD training script defaults to batch size 32. |

## SFI-Net architecture reference

For ADFTD-independent, APAVA and PTB-XL, the reference uses patch length 32, stride 16, width 128, two encoder layers, top-k 8, adaptive orders 2–4 and three bands. The SFI-Net main-experiment trainer uses Adam, batch size 32, gradient norm limit 4 and validation macro-F1 with validation loss to break ties. See [the model settings](CONFIGS.md) for other protocols.
