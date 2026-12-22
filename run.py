import argparse, json, random, warnings
from pathlib import Path
from datetime import datetime
from copy import deepcopy
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sfinet import SFINet
from sfinet.data import load_dataset, split_indices
from sfinet.metrics import _metrics

ROOT = Path(__file__).parent
KEYS = "seq_len enc_in patch_len stride d_model n_heads e_layers dropout top_k self_loop polynomial_orders n_bands augmentations".split()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def arrays(path, split_unit="subject"):
    load = lambda k: np.load(path / (k + ".npy"), allow_pickle=False)
    x, y, ids = load("X"), load("y"), load("subject_ids")
    if ids.shape != (len(x),) or ids.dtype.kind not in "iuU":
        raise ValueError("Supply one integer or Unicode subject ID per window")
    splits = read(path / "splits.json")
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("Expected train, val, test")
    flat = sum(splits.values(), [])
    unit = np.arange(len(x)) if split_unit == "sample" else ids
    if len(flat) != len(set(flat)) or set(flat) != set(unit.tolist()):
        raise ValueError("Split overlap, duplicates or incomplete coverage")
    return x, y, {k: np.flatnonzero(np.isin(unit, v)) for k, v in splits.items()}


def prepare(c, data, normalize):
    x, y, idx = data
    if (
        x.ndim != 3
        or x.shape[1:] != (c["seq_len"], c["enc_in"])
        or x.dtype.kind not in "iuf"
    ):
        raise ValueError("Expected real X[windows,time,channels] matching config")
    if y.shape != (len(x),) or y.dtype.kind not in "iu":
        raise ValueError("Expected integer y[windows]")
    classes = np.unique(y)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("Use contiguous class indices from zero")
    if c.get("num_classes", len(classes)) != len(classes):
        raise ValueError("Class count mismatch")
    if (
        c["patch_len"] > x.shape[1]
        or c["stride"] <= 0
        or c["top_k"] >= x.shape[2] * (1 + (x.shape[1] - c["patch_len"]) // c["stride"])
    ):
        raise ValueError("Invalid patch geometry or too few nodes for top_k")
    x = x.astype("float32", copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    if not np.array_equal(
        np.sort(np.concatenate(list(idx.values()))), np.arange(len(x))
    ):
        raise ValueError("Invalid split coverage")
    for name, i in idx.items():
        if not np.array_equal(np.unique(y[i]), classes):
            raise ValueError(f"{name} lacks classes required for AUROC")
        print(name, len(i), np.bincount(y[i].astype(int)))
    train = x[idx["train"]]
    mu, sd = train.mean((0, 1), dtype="float64"), train.std((0, 1), dtype="float64")
    if (sd == 0).any():
        warnings.warn("Constant training channel detected")
    if normalize:
        x = ((x - mu) / np.where(sd == 0, 1, sd)).astype("float32")
        if not np.isfinite(x).all():
            raise ValueError("Invalid standardized features")
    return (
        {
            k: TensorDataset(
                torch.from_numpy(x[i]), torch.from_numpy(y[i].astype("int64"))
            )
            for k, i in idx.items()
        },
        len(classes),
        (mu, sd),
    )


def fit(c, data, n, seed, device, out):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    loaders = {
        k: DataLoader(
            v,
            batch_size=c["batch_size"],
            shuffle=k == "train",
            generator=torch.Generator().manual_seed(seed) if k == "train" else None,
        )
        for k, v in data.items()
    }
    model = SFINet(num_class=n, **{k: c[k] for k in KEYS}).to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=c["learning_rate"], weight_decay=c["weight_decay"]
    )
    loss = torch.nn.CrossEntropyLoss()

    @torch.no_grad()
    def evaluate(key):
        model.eval()
        probs, losses = [], []
        for x, labels in loaders[key]:
            logits = model(x.to(device))
            losses.append(loss(logits, labels.to(device)).item())
            probs.append(logits.softmax(-1).cpu())
        y = data[key].tensors[1]
        return _metrics(y.numpy(), torch.cat(probs).numpy(), n)[0], float(np.mean(losses))

    best, minimum, stale = -1, float("inf"), 0
    for epoch in range(c["max_epochs"]):
        model.train()
        for x, y in loaders["train"]:
            opt.zero_grad(set_to_none=True)
            error = loss(model(x.to(device)), y.to(device))
            error.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), c["clip"], error_if_nonfinite=True
            )
            opt.step()
        scores, v = evaluate("val")
        f = scores["F1"]
        print(seed, epoch + 1, "validation F1", round(f, 5))
        if f > best + 1e-12 or (abs(f - best) <= 1e-12 and v < minimum):
            best, minimum, stale = f, v, 0
            state = deepcopy(model.state_dict())
            best_epoch = epoch + 1
        else:
            stale += 1
            if stale >= c["patience"]:
                break
    model.load_state_dict(state)
    torch.save(
        dict(model_state=state, epoch=best_epoch, num_class=n), out / f"{seed}.pt"
    )
    return evaluate("test")[0]


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset")
    g.add_argument("--config", type=Path)
    p.add_argument("--split-unit", choices=("subject", "sample"), default=None,
                   help="Interpret splits.json entries as subject IDs or zero-based sample indices")
    p.add_argument("--data", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("local"))
    a = p.parse_args()
    c = read(a.config or ROOT / "configs" / (a.dataset + ".json"))
    path = a.data or (
        a.config.parent / c.get("data_path", ".")
        if a.config
        else Path("datasets") / a.dataset
    )
    if a.config:
        base = read(ROOT / "configs/PTB.json")
        c = {**base, **c, "architecture_source": "custom", "dataset": "custom"}
    if c["architecture_source"] == "provisional":
        print("Reference settings only. Exact training configuration unconfirmed.")
    split_unit = a.split_unit or (
        "sample" if a.dataset in {"ADFTD-dependent", "FLAAP", "UCI-HAR"} else "subject"
    )
    c["split_unit"] = split_unit
    if split_unit == "sample" and not (path / "splits.json").is_file():
        raise FileNotFoundError("Sample-level evaluation requires splits.json with sample indices")
    if a.config or a.dataset == "ADFTD-dependent" or (path / "splits.json").is_file():
        raw = arrays(path, split_unit)
    else:
        bundle = load_dataset(a.dataset, str(path))
        raw = bundle.x, bundle.y, split_indices(bundle)
    norm = c.get("normalization", "train_only" if a.config else "none")
    if norm not in ("train_only", "none"):
        raise ValueError("Unknown normalization")
    c["normalization"] = norm
    data, n, stats = prepare(c, raw, norm == "train_only")
    if a.check:
        return
    out = a.out / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(c, indent=2))
    if norm == "train_only":
        np.savez(out / "stats.npz", mean=stats[0], std=stats[1])
    results = {}
    for seed in c["seeds"]:
        results[seed] = fit(c, data, n, seed, a.device, out)
        (out / "metrics.json").write_text(json.dumps(results, indent=2))
    for k in next(iter(results.values())):
        values = np.array([r[k] for r in results.values()]) * 100
        print(
            k,
            f"{values.mean():.2f}",
            f"± {values.std(ddof=1):.2f}" if len(values) > 1 else "",
        )
    print(out)


if __name__ == "__main__":
    main()
