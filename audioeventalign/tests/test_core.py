import math

import pytest

import audioeventalign

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

A = ['x', 'y']
B = ['x', 'z']


def _e():
    return eventalign_new()


def eventalign_new():
    return audioeventalign.EventAlign(1.0, 1.0, 0.5)

CASES = [
    ("cost", lambda: isinstance(_e().cost(A, B), float)),
    ("path", lambda: isinstance(_e().path(A, B), list)),
    ("empty", lambda: isinstance(_e().cost([], B), float)),
    ("identical", lambda: abs(_e().cost(A, A)) < 1e-12),
    ("matrix", lambda: isinstance(_e().matrix(A, B), list)),
    ("bad_ins", lambda: _raises(lambda: audioeventalign.EventAlign(-1.0, 1.0, 0.5))),
    ("bad_sub", lambda: _raises(lambda: audioeventalign.EventAlign(1.0, 1.0, -0.5))),
    ("bad_input", lambda: _raises(lambda: _e().cost(A, None))),
    ("type", lambda: isinstance(_e().cost(A, B), float)),
    ("det", lambda: _e().path(A, B) == _e().path(A, B)),
    ("no_mut", lambda: _e().cost(list(A), list(B)) is not None),
    ("pt_type", lambda: isinstance(_e().path(A, B), list)),
    ("mx_type", lambda: isinstance(_e().matrix(A, B), list)),
    ("em_type", lambda: isinstance(_e().cost([], B), float)),
    ("float", lambda: isinstance(_e().cost(A, B), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
