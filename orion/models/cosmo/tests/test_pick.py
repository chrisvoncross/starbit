from orion.models.cosmo.grammar import vocab
from orion.models.cosmo.hound.pick import pick


def _score(killed_name, killed_logit, legal_logit):
    names = vocab()

    def score(_prefix):
        logits = [0.0] * len(names)
        logits[names.index("deal")] = legal_logit
        logits[names.index(killed_name)] = killed_logit
        return logits

    return score


def test_a_higher_killed_logit_sets_ask_and_a_tie_keeps_the_sentence():
    asked = pick(_score("above", 5.0, 1.0), beam=2)
    assert asked.ask
    assert asked.gap == 4.0
    assert asked.term is not None
    assert asked.killed == "above"
    kept = pick(_score("above", 1.0, 1.0), beam=2)
    assert not kept.ask
    assert kept.killed is None
    blocked = pick(_score("above", 0.0, 3.0), dead={"deal"}, beam=4)
    assert blocked.term is None or render_deal(blocked) != "deal"


def render_deal(choice):
    from orion.models.cosmo.grammar import order, render
    return render(order(choice.term))
