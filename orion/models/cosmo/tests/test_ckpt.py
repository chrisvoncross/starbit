import tempfile
from pathlib import Path

import torch

import orion.models.cosmo.run.ckpt as ckpt
from orion.models.cosmo.net.net import Net


def test_checkpoint_writes_step_latest_and_restores_the_full_state():
    with tempfile.TemporaryDirectory() as folder:
        keep = Path(folder)
        old = ckpt.KEEP
        ckpt.KEEP = keep
        try:
            net = Net()
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
            ckpt.save(3, ckpt.pack(3, net, opt, {187: {"names": ["deal"]}}, 100, epoch=1, best=1.5, wait=0, seen={187: 4}, lanes={187: {"seen": 4}}))
            assert (keep / "step_3" / "train.pt").is_file()
            assert (keep / "step_3" / ".done").is_file()
            assert (keep / "latest").exists()
            payload = ckpt.load_latest()
            assert payload["step"] == 3
            again = Net()
            opt2 = torch.optim.AdamW(again.parameters(), lr=1e-3)
            step, kept = ckpt.restore(payload, again, opt2)
            assert step == 3 and kept == {187: {"names": ["deal"]}}
            assert payload["epoch"] == 1 and payload["best"] == 1.5 and payload["wait"] == 0
            assert payload["seen"] == {187: 4}
            assert payload["lanes"] == {187: {"seen": 4}}
            assert "scaler" not in payload
            assert all(tensor.device.type == "cpu" for tensor in payload["net"].values())
        finally:
            ckpt.KEEP = old
