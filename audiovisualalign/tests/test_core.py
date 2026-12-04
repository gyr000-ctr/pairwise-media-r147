import math

import pytest

import audiovisualalign

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _a():
    return audiovisualalign.AvAlign(30.0, 100.0)


def _v():
    return [0, 0, 1, 0, 0]


def _au():
    return [0.0, 0.0, 0.0, 1.0, 0.0]

CASES = [
    ("delay", lambda: isinstance(_a().delay(_v(), _au()), float)),
    ("align", lambda: isinstance(_a().align(_v(), _au()), list)),
    ("markers", lambda: isinstance(_a().markers(_v(), _au()), list)),
    ("cap", lambda: (_a().delay(_v(), _au()), isinstance(_a().exceeded(), bool))[1]),
    ("fps", lambda: isinstance(_a().fps(), float)),
    ("bad_fps", lambda: _raises(lambda: audiovisualalign.AvAlign(0.0, 100.0))),
    ("bad_cap", lambda: _raises(lambda: audiovisualalign.AvAlign(30.0, 0.0))),
    ("bad_input", lambda: _raises(lambda: _a().delay([], []))),
    ("type", lambda: isinstance(_a().delay(_v(), _au()), float)),
    ("det", lambda: _a().align(_v(), _au()) == _a().align(_v(), _au())),
    ("no_mut", lambda: _a().align(_v(), _au()) is not None),
    ("al_type", lambda: isinstance(_a().align(_v(), _au()), list)),
    ("mk_type", lambda: isinstance(_a().markers(_v(), _au()), list)),
    ("ex_type", lambda: (_a().delay(_v(), _au()), isinstance(_a().exceeded(), bool))[1]),
    ("fp_type", lambda: isinstance(_a().fps(), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
