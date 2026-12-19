from pathlib import Path
import numpy as np
import json

root = Path("local/synthetic")
root.mkdir(parents=True, exist_ok=False)
r = np.random.default_rng(42)
ids = np.repeat(np.arange(12), 4)
y = ids % 2
x = r.normal(size=(48, 96, 4))
x[:, :, 0] += np.sin(np.arange(96)[None, :] * (1 + y[:, None]) * 0.21)
for name, a in [("X", x), ("y", y), ("subject_ids", ids)]:
    np.save(root / (name + ".npy"), a)
(root / "splits.json").write_text(
    json.dumps(dict(train=list(range(8)), val=[8, 9], test=[10, 11]))
)
(root / "config.json").write_text(
    json.dumps(
        dict(
            seq_len=96,
            enc_in=4,
            num_classes=2,
            seeds=[42],
            max_epochs=2,
            d_model=32,
            batch_size=8,
        ),
        indent=2,
    )
)
