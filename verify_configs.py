from pathlib import Path
import json
from run import KEYS
from sfinet import SFINet
from torch import set_num_threads

set_num_threads(2)
checks = {"APAVA": (2, 533448), "ADFTD": (3, 533577), "PTB-XL": (5, 533835)}
files = list(Path("configs").glob("*.json"))
assert {p.stem for p in files} == set(checks) | {
    "ADFTD-dependent",
    "PTB",
    "FLAAP",
    "UCI-HAR",
}
for p in files:
    c = json.loads(p.read_text())
    assert c["dataset"] == p.stem
    assert c["seeds"] == [42, 43, 2022, 2023, 2024]
    assert c["architecture_source"] == (
        "sensitivity" if p.stem in checks else "provisional"
    )
    assert [
        c[k]
        for k in "patch_len stride top_k d_model e_layers n_heads dropout n_bands self_loop polynomial_orders".split()
    ] == [32, 16, 8, 128, 2, 8, 0, 3, 1, [2, 3, 4]]
    assert c["weight_decay"] == 0 and c["clip"] == 4
    assert c["batch_size"] == 32
    assert c["learning_rate"] == 1e-4 and c["max_epochs"] == 100 and c["patience"] == 10
    if p.stem in checks:
        k, count = checks[p.stem]
        net = SFINet(num_class=k, **{key: c[key] for key in KEYS})
        assert sum(x.numel() for x in net.parameters()) == count
    print(p.stem, c["architecture_source"])
