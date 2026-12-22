![SFI-Net · Spatiotemporal Flexible Interaction Network](docs/assets/cover.svg)

**[Spectral playground](#spectral-playground)**　 · 　[Run locally](#quick-start)　 · 　[Use the block](#sfi-block)　 · 　[Private data](#private-data)　 · 　[Experiments](#experiments)

SFI-Net classifies multichannel time series by learning which channel patches belong together in each window. It filters their features on the resulting graph, then lets low, middle and high bands exchange information before a node gate combines them.

### Why SFI-Net?

Which other channels and time patches help interpret a short EEG segment? The answer can change between windows, even when the electrodes stay in place. SFI-Net uses the graph of each window to select neighbors and to define graph frequencies.

| Stage | What happens in a window |
| --- | --- |
| Sparse graph | Each channel patch selects neighbors by cosine similarity. |
| Adaptive filtering | One router mixes orders 2, 3 and 4 across three complementary graph filters. |
| Cross-band interaction | Each node reads across its three bands before gated fusion. |

The [standalone PyTorch block](sfinet/block.py) combines all three stages. For the earlier shared-basis model, see the [original release](ORIGINAL.md) and its `run_ours.py` entry point.

### Spectral playground

[![Interactive graph, frequency response and operator checks](docs/assets/playground.png)](docs/index.html)

Open **docs/index.html** in a browser after downloading the repository. On GitHub the HTML link opens the source. No server or patient records are required.

**Try it** · Select two nodes, edit their similarity, then shift the order weights toward four. Watch the middle response at λ = 1 and compare the three matrices. The first uses a fixed reference graph. The other two compute the same sample filter by different algorithms.

### Architecture

![Model architecture](docs/assets/architecture.png)

A shared temporal encoder produces one vector per channel patch. Each window receives its own graph, and each graph receives a mixture of polynomial orders. The three bands share these order weights. Cross-band attention acts separately at each node.

### Quick start

Run from the repository root with Python 3.10+ and a compatible PyTorch build.

```bash
python -m pip install -r requirements.txt
python examples/synthetic.py
python run.py --config local/synthetic/config.json --check
python run.py --config local/synthetic/config.json --device cpu
```

The first command after installation creates a small example once. Training writes weights, normalization statistics, resolved settings and test metrics to a timestamped folder under `local/`. The two-epoch synthetic run checks the pipeline only.

### SFI block

One PyTorch module accepts **[batch, nodes, features]** or **[batch, channels, patches, features]** and returns the same shape. Insert it after encoding and before pooling. Train its weights with your backbone.

```python
import torch
from sfinet import SFIBlock

block = SFIBlock(d_model=128)
x = torch.randn(2, 16, 15, 128)
y, details = block(x, return_details=True)
print(y.shape, details["order_weights"].shape)
```

The [block](sfinet/block.py) also runs as a standalone PyTorch file. Diagnostics include adjacency, Laplacian, band outputs, order weights, cross-band attention and node gates. Nodes flatten in channel-major order. Dense similarity matrices scale quadratically with node count.

### Private data

**Bring your own medical data** · Train and evaluate on your own infrastructure.

Use local arrays and provide the study split as subject IDs or, with --split-unit sample, zero-based sample indices. The training program performs no uploads. Keep identifiers, source arrays, outputs and checkpoints in controlled storage outside your public repository.

| File | Required contents |
| --- | --- |
| X.npy | Real finite windows [samples, time, channels] |
| y.npy | Integer class indices starting at zero, one per window |
| subject_ids.npy | One pseudonymous integer or Unicode ID per window |
| splits.json | Disjoint train, val and test lists of subject IDs or sample indices |
| config.json | [Configuration example](examples/hospital.json) with dimensions matching X |

```bash
python run.py --config /private/study/config.json --check
python run.py --config /private/study/config.json --out /private/study/runs
```

The default custom pipeline standardizes each channel using training windows only. It reports class counts and flags constant channels. Each split needs every class for the reported AUROC. For subject-independent evaluation, keep all windows from one patient together. Sample-level splits can share participants across sets. The model supports single-label classification. See [Data preparation](DATA.md) for split examples and benchmark layouts.

### Experiments

![SFI-Net and the strongest model in each of five baseline families across seven protocols](docs/assets/results.png)

SFI-Net achieved the highest five-seed mean in **18 of 21** comparisons across six datasets and seven evaluation protocols.

| Metric | Highest mean | APAVA · SFI-Net | APAVA · strongest baseline |
| --- | ---: | ---: | --- |
| Accuracy | 7 / 7 | **86.76%** | 78.74% · Medformer |
| Macro-F1 | 7 / 7 | **86.55%** | 76.31% · Medformer |
| AUROC | 4 / 7 | **98.24%** | 87.80% · TSMixer |

For each metric and protocol, we selected the highest unrounded five-seed mean in each family from 19 baselines. The five families are attention, graph neural networks, linear and MLP models, CNNs and foundation models. The annotations compare SFI-Net with the strongest baseline across families. Each panel uses its own nonzero vertical scale. ADFTD has separate subject-independent and subject-dependent protocols.

Medformer led on AUROC for subject-dependent ADFTD, iTransformer for FLAAP and TimesNet for UCI-HAR.

```bash
python verify_configs.py
python -m unittest discover -s tests
python run.py --dataset APAVA --data datasets/APAVA --check
python run.py --dataset APAVA --data datasets/APAVA
```

[Baseline hyperparameters and batch sizes](BASELINES.md) cover all 19 comparison models, including the CD-STIN reproduction.

[Configuration notes](CONFIGS.md) distinguish checked architecture settings from provisional presets. The graph, filter and fusion are shared between the plugin and the classifier.

### Data and acknowledgements

We thank Wang et al. for [Medformer](https://proceedings.nips.cc/paper_files/paper/2024/hash/3fe2a777282299ecb4f9e7ebb531f0ab-Abstract-Conference.html), NeurIPS 2024. Follow the [Medformer dataset instructions](https://github.com/DL4mHealth/Medformer) for APAVA, ADFTD, PTB, PTB-XL, FLAAP and UCI-HAR. Cite the original datasets and follow their access terms. This repository contains no patient records.
