import unittest
import numpy as np
import torch
from sfinet import SFIBlock, SFINet
from run import arrays, prepare
from pathlib import Path
import tempfile, json


class Checks(unittest.TestCase):
    def test_block(self):
        torch.manual_seed(43)
        model = SFIBlock(16).double()
        x = torch.randn(2, 4, 5, 16, dtype=torch.double, requires_grad=True)
        y, d = model(x, True)
        self.assertEqual(y.shape, x.shape)
        torch.testing.assert_close(y.flatten(1, 2), model(x.flatten(1, 2)))
        torch.testing.assert_close(d["bands"].sum(1), x.flatten(1, 2))
        torch.testing.assert_close(
            d["gate"].sum(-1), torch.ones_like(d["gate"][..., 0])
        )
        lam, u = torch.linalg.eigh(d["laplacian"])
        t = lam / 2
        low, high = [
            sum(d["order_weights"][:, i, None] * z ** (i + 2) for i in range(3))
            for z in [1 - t, t]
        ]
        for i, g in enumerate([low, 1 - low - high, high]):
            torch.testing.assert_close(
                d["bands"][:, i],
                (u * g[:, None, :]) @ u.mT @ x.flatten(1, 2),
                atol=1e-6,
                rtol=1e-6,
            )
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_shared_implementation(self):
        net = SFINet(96, 4, 2, d_model=32).eval()
        block = SFIBlock(32)
        block.load_state_dict({k: net.state_dict()[k] for k in block.state_dict()})
        x = torch.randn(2, 96, 4)
        z, _ = net.encode_nodes(x)
        torch.testing.assert_close(net(x), net.classifier(block(z).mean(1)))

    def test_subjects(self):
        Path("local").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir="local") as folder:
            p = Path(folder)
            for name, value in [
                ("X", np.arange(6 * 32 * 10).reshape(6, 32, 10)),
                ("y", np.arange(6) % 2),
                ("subject_ids", np.arange(6)),
            ]:
                np.save(p / (name + ".npy"), value)

            def write(test):
                (p / "splits.json").write_text(
                    json.dumps(dict(train=[0, 1], val=[2, 3], test=test))
                )

            write([1, 5])
            with self.assertRaises(ValueError):
                arrays(p)
            write([4, 5])
            cfg = dict(seq_len=32, enc_in=10, patch_len=32, stride=16, top_k=8)
            data, classes, stats = prepare(cfg, arrays(p), True)
            self.assertAlmostEqual(float(data["train"].tensors[0].mean()), 0, places=5)
            self.assertGreater(float(data["test"].tensors[0].mean()), 1)
