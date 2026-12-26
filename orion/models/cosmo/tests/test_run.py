from orion.models.cosmo.run.live import live
from orion.models.cosmo.run.ckpt import KEEP


def test_live_refuses_without_base():
    if (KEEP / "base.pt").is_file():
        return
    try:
        live()
    except FileNotFoundError as err:
        assert "base" in str(err)
    else:
        raise AssertionError("live started without base")
