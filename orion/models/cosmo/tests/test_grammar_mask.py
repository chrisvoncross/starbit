from orion.models.cosmo.grammar import (
    ASK,
    admit,
    allows,
    atoms,
    depth,
    depth_one,
    forget,
    from_tokens,
    mask_bits,
    order,
    parse,
    render,
    tokens,
    vocab,
)
from orion.models.cosmo.interpret import Message, interpret


def test_depth_zero_is_a_leaf_or_the_book_and_a_clock_does_not_add_a_level():
    assert len(atoms()) == 19
    assert depth(parse("deal")) == 0
    assert depth(parse("size(deal)")) == 0
    assert depth(parse("book")) == 0
    assert depth(parse("sum(deal,time(book))")) == 1
    assert depth(parse("sum(size(deal),time(book))")) == 1
    assert depth(parse("sum(deal,time(plus(deal,deal)))")) > 1
    assert depth(parse("plus(deal,book)")) == 1
    assert all(depth(sentence) == 1 for sentence in depth_one())


def test_plus_has_one_order_and_the_mask_has_no_ask():
    assert render(order(parse("plus(deal,book)"))) == render(order(parse("plus(book,deal)")))
    names = vocab()
    assert ASK not in names
    table = mask_bits()
    assert table[0][0][names.index("deal")]
    assert table[0][0][names.index("size")]
    assert not table[0][0][names.index("plus")]
    assert table[0][1][names.index("plus")]
    assert render(from_tokens(tokens(parse("distance(book,deal)")))) == "distance(book,deal)"
    assert render(from_tokens(tokens(parse("size(deal)")))) == "size(deal)"
    assert render(from_tokens(tokens(parse("log(deal)")))) == "log(deal)"
    assert render(from_tokens(tokens(parse("first(deal,time(book))")))) == "first(deal,time(book))"
    assert depth(parse("first(deal,time(book))")) == 1
    assert depth(parse("log(deal)")) == 1
    assert depth(parse("root(deal)")) == 1
    assert depth(parse("factor(deal,0.5)")) == 1
    assert render(from_tokens(tokens(parse("factor(deal,0.5)")))) == "factor(deal,0.5)"
    assert render(from_tokens(tokens(parse("shift(root(deal),2)")))) == "shift(root(deal),2)"
    assert allows("expr1", "root")
    assert allows("expr1", "hold")
    assert allows("expr1", "latch")
    assert not allows("expr1", "factor")
    assert not allows("expr1", "shift")
    assert not allows("expr1", "recur")
    assert not allows("expr1", "step")
    assert render(from_tokens(tokens(parse("hold(deal,below)")))) == "hold(deal,below)"
    assert render(from_tokens(tokens(parse("latch(deal,turn)")))) == "latch(deal,turn)"
    assert render(from_tokens(tokens(parse("step(not(deal),turn,1,1,3)")))) == "step(not(deal),turn,1,1,3)"


def test_an_abbreviation_is_the_sentence_that_already_ran():
    admit("near", parse("distance(book,deal)"))
    rows = [
        Message(7, "depth", 100, 10.0, "bid", 1.0),
        Message(7, "depth", 100, 12.0, "ask", 1.0),
        Message(7, "deal", 140, 7.0),
    ]
    try:
        assert interpret(parse("near"), rows, 200) == interpret(parse("distance(book,deal)"), rows, 200)
    finally:
        forget()
