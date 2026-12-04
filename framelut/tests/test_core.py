import math

import pytest

import framelut

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

S = [0.0, 0.5, 1.0]
K = [0, 1, 0]
D = [0.0, 0.5, 0.5, 1.0]


def _f():
    return framelut.FrameLut(2)

CASES = [
    ("build", lambda: isinstance(_f().build(S, K), bool)),
    ("find", lambda: (_f().build(S, K), isinstance(_f().find(0.6), int))[1]),
    ("single", lambda: (_f().build([1.0], [0]), _f().find(1.0) == 0 and _f().rfind(1.0) == 0)[1]),
    ("empty", lambda: _f().find(0.0) == -1),
    ("clamp_end", lambda: (_f().build(S, K), _f().find(99.0), _f().clamped())[2] is True),
    ("clamp_start", lambda: (_f().build(S, K), _f().find(-1.0) == 0)[1]),
    ("dup_first", lambda: (_f().build(D, [0, 0, 0, 0]), _f().find(0.5) == 1)[1]),
    ("dup_last", lambda: (_f().build(D, [0, 0, 0, 0]), _f().rfind(0.5) == 2)[1]),
    ("keyframe", lambda: (_f().build(S, [0, 0, 1]), _f().keyframe(2) == 2)[1]),
    ("keyframe_none", lambda: (_f().build(S, [0, 0, 0]), _f().keyframe(1) == -1)[1]),
    ("range", lambda: (_f().build(S, K), _f().range_frames(0.4, 1.0) == [1, 2])[1]),
    ("incremental", lambda: (_f().build(S, K), _f().insert(0.75, 0), _f().count() == 4)[2]),
    ("bad_nan", lambda: _raises(lambda: _f().insert(float('nan'), 0))),
    ("bad_table", lambda: _raises(lambda: _f().build([], []))),
    ("det", lambda: (_f().build(S, K), _f().find(0.6), _f().range_frames(0.0, 1.0)) == (_f().build(S, K), _f().find(0.6), _f().range_frames(0.0, 1.0))),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
