from orion.orchestration.run import MEASURED_MS, OrderError, run


def test_a_stream_without_a_measured_bound_does_not_start():
    try:
        list(run(187, streams=("missing",), root="file:///no-such-farm", limit=1))
    except OrderError as error:
        assert "missing" in str(error)
    else:
        raise AssertionError("missing started")


def test_the_measured_bounds_stay():
    assert MEASURED_MS["depth"] == 5_974
    assert MEASURED_MS["deal"] == 0
    assert set(MEASURED_MS) >= {"contract", "kline", "depth_top", "depth_step"}


def test_the_default_window_is_the_live_farm():
    from orion.orchestration.run import read, run as walk_run
    import inspect

    assert inspect.signature(walk_run).parameters["window"].default is None
    assert inspect.signature(read).parameters["window"].default is None


def test_run_and_see_share_the_leaf_map():
    from orion.models.cosmo.path import LEAF
    from orion.orchestration import run as run_mod
    from orion.orchestration import see as see_mod

    assert not hasattr(run_mod, "_LEAF")
    assert not hasattr(see_mod, "_LEAF")
    assert LEAF["fair_price"] == "fair"
