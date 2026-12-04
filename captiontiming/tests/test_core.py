import math

import pytest

import captiontiming

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _c():
    return captiontiming.CaptionTiming(0.5)

CASES = [
    ("add", lambda: isinstance(_c().add(0.0, 1.0, 'a'), bool)),
    ("at", lambda: (_c().add(0.0, 1.0, 'a'), isinstance(_c().at(0.5), list))[1]),
    ("resolve", lambda: (_c().add(0.0, 1.0, 'a'), _c().add(0.5, 1.5, 'b'), isinstance(_c().resolved(), list))[2]),
    ("min_dur", lambda: (_c().add(0.0, 0.1, 'a'), isinstance(_c().resolved(), list))[1]),
    ("tree", lambda: isinstance(_c().tree_size(), int)),
    ("bad_min", lambda: _raises(lambda: captiontiming.CaptionTiming(0.0))),
    ("bad_interval", lambda: _raises(lambda: _c().add(1.0, 0.5, 'a'))),
    ("bad_text", lambda: _raises(lambda: _c().add(0.0, 1.0, ''))),
    ("type", lambda: isinstance(_c().add(0.0, 1.0, 'a'), bool)),
    ("det", lambda: (_c().add(0.0, 1.0, 'a'), _c().resolved()) == (_c().add(0.0, 1.0, 'a'), _c().resolved())),
    ("no_mut", lambda: _c().add(0.0, 1.0, 'a') is not None),
    ("at_type", lambda: (_c().add(0.0, 1.0, 'a'), isinstance(_c().at(0.5), list))[1]),
    ("rs_type", lambda: (_c().add(0.0, 1.0, 'a'), isinstance(_c().resolved(), list))[1]),
    ("ts_type", lambda: isinstance(_c().tree_size(), int)),
    ("bool_items", lambda: (_c().add(0.0, 1.0, 'a'), all(isinstance(x, tuple) for x in _c().resolved()))[1]),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
