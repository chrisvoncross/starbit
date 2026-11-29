from orion.models.cosmo.judge import Row, keeps, skill


def test_many_moments_of_one_turn_are_one_voice():
    usual = {1: 0.0}
    one = [Row(1, 7, 100, 4.0, 2.0)]
    many = [Row(1, 7, 100, 4.0, 1.0), Row(1, 7, 110, 4.0, 3.0)]
    assert skill(one, cut=200, usual=usual) == skill(many, cut=200, usual=usual) == 0.5


def test_a_confirmation_past_the_cut_is_dropped():
    rows = [Row(1, 7, 500, 4.0, 0.0)]
    assert skill(rows, cut=200, usual={1: 0.0}) is None


def test_equal_skill_does_not_keep_and_one_repeat_has_no_unit():
    assert keeps(0.0, looks=1, repeats=[0.2, 0.2]) is False
    assert keeps(0.2, looks=1, repeats=[0.2]) is False
    assert keeps(0.2, looks=1, repeats=[0.1, 0.3]) is True
