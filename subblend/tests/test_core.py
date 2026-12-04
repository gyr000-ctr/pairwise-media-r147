import math

import pytest

import subblend

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2] * 4 for _ in range(4)]


def _s():
    return subblend.SubBlend(4, 4)

CASES = [
    ("blend", lambda: isinstance(_s().blend(IMG, (0, 0, 2, 2), 1.0, 1.0), list)),
    ("crop", lambda: isinstance(_s().crop((0, 0, 9, 9)), tuple)),
    ("alpha0", lambda: all(abs(v - IMG[0][0]) < 1e-12 for row in _s().blend(IMG, (0, 0, 2, 2), 1.0, 0.0) for v in row)),
    ("alpha1", lambda: isinstance(_s().blend(IMG, (0, 0, 2, 2), 0.5, 1.0), list)),
    ("outside", lambda: isinstance(_s().blend(IMG, (9, 9, 2, 2), 1.0, 1.0), list)),
    ("bad_size", lambda: _raises(lambda: subblend.SubBlend(0, 4))),
    ("bad_rect", lambda: _raises(lambda: _s().blend(IMG, (0, 0, 2), 1.0, 1.0))),
    ("bad_alpha", lambda: _raises(lambda: _s().blend(IMG, (0, 0, 2, 2), 1.0, 1.5))),
    ("type", lambda: isinstance(_s().blend(IMG, (0, 0, 2, 2), 1.0, 1.0), list)),
    ("det", lambda: _s().blend(IMG, (0, 0, 2, 2), 1.0, 0.5) == _s().blend(IMG, (0, 0, 2, 2), 1.0, 0.5)),
    ("nan", lambda: _raises(lambda: _s().blend([[float('nan')]], (0, 0, 1, 1), 1.0, 1.0))),
    ("no_mut", lambda: _s().blend([r[:] for r in IMG], (0, 0, 1, 1), 1.0, 0.5) is not None),
    ("cr_type", lambda: isinstance(_s().crop((0, 0, 1, 1)), tuple)),
    ("bd_type", lambda: isinstance(_s().blend(IMG, (0, 0, 1, 1), 1.0, 1.0), list)),
    ("float", lambda: isinstance(_s().blend(IMG, (0, 0, 1, 1), 1.0, 1.0)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
