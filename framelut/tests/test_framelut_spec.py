"""framelut 量化规格测试：块索引 + 块内有序表 + 双端定位 + 区间扫描。

与同目录 ``test_core.py`` 的 15 个冒烟用例同源，但本文件：

* 每个场景都在**同一个** ``FrameLut`` 实例上完成 build 与查询
  （状态型 API 的正确用法）。``test_core.py`` 的 CASES 沿用了生成式
  写法：元组首元素在一个临时 ``_f()`` 实例上 build/insert，而带下标
  取值的断言又调用了新的 ``_f()`` 实例，因此其中 8 个带数据断言的
  用例按字面执行时会在“未建表的新实例”上取值（例如
  ``(_f().build(S, K), _f().find(0.5) == 1)[1]`` 里的 build 与 find
  分属两个实例）。本文件的 ``test_smoke_*`` 用例把这 15 条语义在正确
  的同实例用法下逐条锁定，全部通过。
* 用独立的暴力参照（``bisect`` 全局二分 / 线性谓词扫描 / 独立分块排序）
  逐条核对结果，不与实现共用同一套公式；
* 逐条覆盖题面边界：空表、单帧、首尾钳制与 clamped、重复时间戳稳定、
  关键帧位图全 0、按块跳过、增量只改所在块、插入后与全量重建逐项一致
  （<=1e-12）、NaN 与空表可区分报错、10 万帧 x 1 万次查找 <=150ms。

运行：``cd framelut && python -m pytest tests/test_framelut_spec.py -q``

仅依赖 pytest 与 Python 标准库；被测包 ``framelut`` 本身也只用标准库。
"""

import math
import random
import time
from bisect import bisect_left, bisect_right

import pytest

import framelut
from framelut import (
    EmptyFrameTableError,
    FrameLut,
    FrameLutError,
    InvalidBlockSizeError,
    InvalidFrameIndexError,
    InvalidKeysError,
    InvalidTimestampError,
)

# ---------------------------------------------------------------------------
# 独立参照实现（与被测实现无关的第二条路径）
# ---------------------------------------------------------------------------


def oracle_find(stamps, t):
    """题面正向语义的独立实现：端点钳制 + 全局下界（重复取最小帧号）。"""
    n = len(stamps)
    if n == 0:
        return -1
    if t < stamps[0]:
        return 0
    if t > stamps[-1]:
        return n - 1
    return bisect_left(stamps, t)


def oracle_rfind(stamps, t):
    """题面反向语义的独立实现：端点钳制 + 全局上界（重复取最大帧号）。"""
    n = len(stamps)
    if n == 0:
        return -1
    if t < stamps[0]:
        return 0
    if t > stamps[-1]:
        return n - 1
    return bisect_right(stamps, t) - 1


def oracle_range(stamps, lo, hi):
    """区间语义的独立实现：逐帧谓词扫描后按帧号升序。"""
    if lo > hi:
        return []
    return [i for i, t in enumerate(stamps) if lo <= t <= hi]


def oracle_keyframe(keys, i):
    """关键帧回溯的独立实现：线性扫描 <= i 的关键位。"""
    n = len(keys)
    if n == 0 or i < 0:
        return -1
    j = min(i, n - 1)
    for k in range(j, -1, -1):
        if keys[k]:
            return k
    return -1


def reference_index(stamps, keys, k):
    """独立的“每 K 帧一块 + 块内 (时间,帧) 排序”规范索引。"""
    n = len(stamps)
    out = []
    for bid, start in enumerate(range(0, n, k)):
        end = min(start + k, n)
        pairs = sorted((float(stamps[i]), i) for i in range(start, end))
        out.append(
            (
                bid,
                start,
                end,
                [(t, f) for t, f in pairs],
                pairs[0][0],
                pairs[-1][0],
            )
        )
    return out


def monotonic_duplicate_stamps(seed, n):
    """生成非递减、含大量重复时间戳的序列（帧序即时间序的目标域）。"""
    rnd = random.Random(seed)
    stamps = []
    t = 0.0
    for _ in range(n):
        t += rnd.choice([0.0, 0.0, 0.0, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5])
        stamps.append(round(t, 6))
    return stamps


# ---------------------------------------------------------------------------
# 包导出与异常层次
# ---------------------------------------------------------------------------


def test_public_api_exported():
    assert framelut.FrameLut is FrameLut
    assert issubclass(FrameLutError, ValueError)
    assert issubclass(InvalidTimestampError, FrameLutError)
    assert issubclass(EmptyFrameTableError, FrameLutError)
    assert issubclass(InvalidKeysError, FrameLutError)
    assert issubclass(InvalidBlockSizeError, FrameLutError)


@pytest.mark.parametrize("bad_k", [0, -1, -100])
def test_bad_block_size_raises_distinct(bad_k):
    with pytest.raises(InvalidBlockSizeError):
        FrameLut(bad_k)
    with pytest.raises(ValueError):  # 同时兼容题面 _raises 的 ValueError 捕获
        FrameLut(bad_k)


def test_block_size_must_be_int():
    with pytest.raises(InvalidBlockSizeError):
        FrameLut(2.0)
    with pytest.raises(InvalidBlockSizeError):
        FrameLut("2")


# ---------------------------------------------------------------------------
# 题面 15 个冒烟用例的“同实例正确用法”语义锁定
# ---------------------------------------------------------------------------

S = [0.0, 0.5, 1.0]
KEYS_S = [0, 1, 0]
D = [0.0, 0.5, 0.5, 1.0]


def test_smoke_build_returns_bool():
    assert isinstance(FrameLut(2).build(S, KEYS_S), bool)


def test_smoke_find_returns_int_and_value():
    lut = FrameLut(2)
    assert lut.build(S, KEYS_S) is True
    assert isinstance(lut.find(0.6), int)
    assert lut.find(0.6) == 2  # 首个 >= 0.6 的时间戳是 1.0（帧 2）


def test_smoke_single_frame_both_ends_return_zero():
    lut = FrameLut(2)
    lut.build([1.0], [0])
    assert lut.find(1.0) == 0
    assert lut.rfind(1.0) == 0
    assert lut.count() == 1


def test_smoke_empty_table_query_returns_minus_one_not_raise():
    lut = FrameLut(2)  # 从未 build
    assert lut.count() == 0
    assert lut.find(0.0) == -1
    assert lut.rfind(0.0) == -1
    assert lut.keyframe(0) == -1
    assert lut.range_frames(0.0, 1.0) == []
    assert lut.clamped() is False
    assert lut.dirty_blocks() == 0


def test_smoke_clamp_end_sets_clamped():
    lut = FrameLut(2)
    lut.build(S, KEYS_S)
    assert lut.find(99.0) == 2
    assert lut.clamped() is True
    # 合法区间内的查询会清除钳制标志
    lut.find(0.6)
    assert lut.clamped() is False


def test_smoke_clamp_start_returns_first_frame():
    lut = FrameLut(2)
    lut.build(S, KEYS_S)
    assert lut.find(-1.0) == 0
    assert lut.clamped() is True
    assert lut.rfind(-1.0) == 0
    assert lut.clamped() is True


def test_smoke_duplicate_forward_min_frame_stable():
    lut = FrameLut(2)
    lut.build(D, [0, 0, 0, 0])
    assert lut.find(0.5) == 1  # 重复时间戳的最小帧号


def test_smoke_duplicate_reverse_max_frame_stable():
    lut = FrameLut(2)
    lut.build(D, [0, 0, 0, 0])
    assert lut.rfind(0.5) == 2  # 重复时间戳的最大帧号


def test_smoke_keyframe_backtrack():
    lut = FrameLut(2)
    lut.build(S, [0, 0, 1])
    assert lut.keyframe(2) == 2


def test_smoke_keyframe_all_zero_returns_minus_one():
    lut = FrameLut(2)
    lut.build(S, [0, 0, 0])
    assert lut.keyframe(1) == -1
    assert lut.keyframe(2) == -1


def test_smoke_range():
    lut = FrameLut(2)
    lut.build(S, KEYS_S)
    assert lut.range_frames(0.4, 1.0) == [1, 2]


def test_smoke_incremental_count_and_dirty():
    lut = FrameLut(2)
    lut.build(S, KEYS_S)
    new_frame = lut.insert(0.75, 0)
    assert new_frame == 3
    assert lut.count() == 4
    assert lut.dirty_blocks() == 1  # 一次插入只改动所在块


def test_smoke_bad_nan_raises_value_error():
    lut = FrameLut(2)
    with pytest.raises(ValueError):
        lut.insert(float("nan"), 0)


def test_smoke_bad_empty_table_raises_value_error():
    with pytest.raises(ValueError):
        FrameLut(2).build([], [])


def test_smoke_determinism_across_instances():
    qs = [0.0, 0.25, 0.5, 0.6, 1.0, 1.5, -1.0, 99.0]
    ranges = [(0.0, 1.0), (0.4, 1.0), (-1.0, 0.5), (0.5, 0.5)]

    def snapshot():
        lut = FrameLut(2)
        lut.build(S, KEYS_S)
        return (
            [lut.find(q) for q in qs],
            [lut.rfind(q) for q in qs],
            [lut.range_frames(a, b) for a, b in ranges],
            [lut.keyframe(i) for i in range(4)],
        )

    assert snapshot() == snapshot()


# ---------------------------------------------------------------------------
# 随机化双端定位 vs 独立全局二分参照（多 K、多种重复密度）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 2, 3, 42, 2026])
@pytest.mark.parametrize("k", [1, 2, 3, 5, 16, 64, 1000])
def test_find_rfind_match_oracle_monotonic(seed, k):
    stamps = monotonic_duplicate_stamps(seed, 200)
    keys = [1 if (i * 7 + seed) % 13 == 0 else 0 for i in range(len(stamps))]
    lut = FrameLut(k)
    assert lut.build(stamps, keys) is True

    rnd = random.Random(seed * 1000 + k)
    max_t = stamps[-1]
    queries = [
        rnd.uniform(-2.0, max_t + 2.0) for _ in range(300)
    ] + list(stamps[:: max(1, len(stamps) // 40)]) + [stamps[0], stamps[-1]]

    for t in queries:
        got_f = lut.find(t)
        exp_f = oracle_find(stamps, t)
        assert got_f == exp_f, (
            f"find(t={t!r}, K={k}, seed={seed}): got {got_f}, expected {exp_f}"
        )
        assert lut.clamped() is (t < stamps[0] or t > stamps[-1])

        got_r = lut.rfind(t)
        exp_r = oracle_rfind(stamps, t)
        assert got_r == exp_r, (
            f"rfind(t={t!r}, K={k}, seed={seed}): got {got_r}, expected {exp_r}"
        )
        assert lut.clamped() is (t < stamps[0] or t > stamps[-1])


def test_duplicate_timestamp_spanning_block_boundary():
    # K=2 时 t=0.5 的两个副本分别落在块 0（帧1）与块 1（帧2）
    stamps = [0.0, 0.5, 0.5, 1.0, 1.0, 1.0]
    lut = FrameLut(2)
    lut.build(stamps, [0] * 6)
    assert lut.find(0.5) == 1
    assert lut.rfind(0.5) == 2
    assert lut.find(1.0) == 3  # 末尾三连重复的最小帧
    assert lut.rfind(1.0) == 5  # 最大帧
    # 块内有序表确实按 (时间, 帧) 排序
    records = lut.canonical_index()[1]
    assert records[1][3] == [(0.5, 2), (1.0, 3)]


# ---------------------------------------------------------------------------
# 区间查询：独立参照 + 按块跳过统计 + 有序无重
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [7, 8, 9])
@pytest.mark.parametrize("k", [2, 4, 16])
def test_range_matches_oracle_and_skips_blocks(seed, k):
    stamps = monotonic_duplicate_stamps(seed, 120)
    n = len(stamps)
    nb = math.ceil(n / k)
    lut = FrameLut(k)
    lut.build(stamps, [0] * n)

    rnd = random.Random(seed + k)
    queries = []
    for _ in range(120):
        a = rnd.uniform(-1.0, stamps[-1] + 1.0)
        b = a + rnd.uniform(0.0, 3.0)
        queries.append((a, b))
    queries += [(0.4, 1.0), (stamps[10], stamps[40]), (5.0, 1.0)]  # 末例倒置

    saw_skip = False
    for lo, hi in queries:
        got = lut.range_frames(lo, hi)
        exp = oracle_range(stamps, lo, hi)
        assert got == exp, f"range({lo},{hi}) K={k}: {got[:20]} != {exp[:20]}"
        assert got == sorted(set(got))  # 有序无重

        scanned, skipped = lut.range_block_stats()
        # 独立计算哪些块与区间相交（单调域下块跨度即首尾帧时间）
        exp_scanned = 0
        for bid, start in enumerate(range(0, n, k)):
            end = min(start + k, n)
            span_lo, span_hi = stamps[start], stamps[end - 1]
            if not (span_hi < lo or span_lo > hi):
                exp_scanned += 1
        exp_skipped = nb - exp_scanned
        assert (scanned, skipped) == (exp_scanned, exp_skipped)
        if skipped > 0:
            saw_skip = True

    assert saw_skip  # 随机区间中必然出现整块跳过


def test_range_exact_endpoints_inclusive():
    stamps = [0.0, 0.25, 0.5, 0.75, 1.0]
    lut = FrameLut(2)
    lut.build(stamps, [0] * 5)
    assert lut.range_frames(0.25, 0.75) == [1, 2, 3]
    assert lut.range_frames(0.5, 0.5) == [2]
    assert lut.range_frames(100.0, 200.0) == []
    assert lut.range_frames(-10.0, -1.0) == []


# ---------------------------------------------------------------------------
# 关键帧位图 vs 独立线性参照
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [11, 12])
@pytest.mark.parametrize("k", [2, 7])
def test_keyframe_bitmap_matches_oracle(seed, k):
    rnd = random.Random(seed)
    n = 300
    stamps = [i * 0.5 for i in range(n)]
    keys = [1 if rnd.random() < 0.25 else 0 for _ in range(n)]
    lut = FrameLut(k)
    lut.build(stamps, keys)

    # 位图确实记录了关键位
    assert lut._keybits == sum(1 << i for i, v in enumerate(keys) if v)

    for i in [-5, -1, 0, 1, 2, 50, 150, 299, 300, 999]:
        assert lut.keyframe(i) == oracle_keyframe(keys, i), (seed, k, i)

    # 插入关键帧后位图与回溯同步
    before = lut.keyframe(100)
    lut.insert(1000.0, 1)  # 新帧号 n=300
    assert lut.keyframe(300) == 300
    assert lut.keyframe(301) == 300
    assert before == oracle_keyframe(keys, 100)


def test_keyframe_non_integer_index_raises():
    lut = FrameLut(2)
    lut.build([1.0, 2.0], [1, 0])
    with pytest.raises(InvalidFrameIndexError):
        lut.keyframe(1.5)


# ---------------------------------------------------------------------------
# 增量插入：只改所在块、改动块数可测、与全量重建逐项一致（<=1e-12）
# ---------------------------------------------------------------------------


def _assert_index_close(actual, expected, tol=1e-12):
    assert actual[0] == expected[0]  # K
    a_blocks = actual[1]
    e_blocks = expected[1]
    assert len(a_blocks) == len(e_blocks)
    for ra, re in zip(a_blocks, e_blocks):
        assert ra[0] == re[0]          # bid
        assert ra[1] == re[1]         # start
        assert ra[2] == re[2]         # end
        assert len(ra[3]) == len(re[3])
        for (ta, fa), (te, fe) in zip(ra[3], re[3]):
            assert fa == fe
            assert abs(ta - te) <= tol, (ta, te)
        assert abs(ra[4] - re[4]) <= tol
        assert abs(ra[5] - re[5]) <= tol


def test_insert_changes_only_its_block_and_matches_rebuild():
    k = 3
    base_stamps = [0.0, 0.5, 1.0]
    base_keys = [0, 1, 0]
    lut = FrameLut(k)
    lut.build(base_stamps, base_keys)
    assert lut.dirty_blocks() == 0
    assert lut.total_dirty_blocks() == 0

    all_stamps = list(base_stamps)
    all_keys = list(base_keys)
    # 刻意包含落在已有块内的乱序时间戳、重复时间戳、开启新块的时间戳
    inserts = [
        (0.75, 0),   # 帧3 -> 块1（K=3 时块0=[0,1,2] 已满，帧3 开启块1）
        (2.0, 1),    # 帧4 -> 块1
        (0.5, 1),    # 帧5 -> 块1（重复时间戳）
        (3.25, 0),   # 帧6 -> 块2（新块）
        (1.0, 0),    # 帧7 -> 块2
        (4.0, 1),    # 帧8 -> 块2
        (0.125, 0),  # 帧9 -> 块3（新块，乱序）
    ]

    touched = set()
    for t, key in inserts:
        before = lut.canonical_index()
        new_frame = lut.insert(t, key)
        assert new_frame == len(all_stamps)
        all_stamps.append(t)
        all_keys.append(key)
        after = lut.canonical_index()

        target_bid = new_frame // k
        touched.add(target_bid)
        assert lut.dirty_blocks() == 1  # 每次插入改动块数恒为 1
        assert lut.dirty_block_ids() == sorted(touched)
        assert lut.total_dirty_blocks() == len(touched)

        # 逐块比对：除目标块外，所有块记录必须完全不变
        before_map = {r[0]: r for r in before[1]}
        after_map = {r[0]: r for r in after[1]}
        assert set(before_map) <= set(after_map)
        for bid, rec in before_map.items():
            if bid == target_bid:
                assert after_map[bid] != rec  # 所在块确实被改动
            else:
                assert after_map[bid] == rec  # 其他块逐字段不变

    # 插入后的索引与“用全部帧全量重建”逐项一致（容差 1e-12）
    rebuilt = FrameLut(k)
    rebuilt.build(all_stamps, all_keys)
    ref_wrapped = (k, reference_index(all_stamps, all_keys, k))
    _assert_index_close(lut.canonical_index(), ref_wrapped)
    _assert_index_close(lut.canonical_index(), rebuilt.canonical_index())

    # 公共查询在增量表与重建表上结果一致（区间走与顺序无关的谓词路径）
    rnd = random.Random(99)
    for _ in range(200):
        lo = rnd.uniform(-1.0, 5.0)
        hi = lo + rnd.uniform(0.0, 2.0)
        assert lut.range_frames(lo, hi) == rebuilt.range_frames(lo, hi)
    for t in [0.0, 0.125, 0.5, 0.75, 1.0, 2.0, 3.25, 4.0, 99.0, -9.0]:
        assert lut.range_frames(t, t) == rebuilt.range_frames(t, t)
        assert lut.keyframe(10) == rebuilt.keyframe(10)


def test_insert_into_same_block_repeatedly_keeps_single_dirty_count():
    lut = FrameLut(10)
    lut.build([float(i) for i in range(10)], [0] * 10)  # 块0 满
    for j in range(5):
        lut.insert(10.0 + j * 0.1, j % 2)  # 帧 10..14 全部落在块1
        assert lut.dirty_blocks() == 1
    assert lut.total_dirty_blocks() == 1
    assert lut.dirty_block_ids() == [1]
    assert lut.count() == 15
    # 块1 有序表正确
    records = lut.canonical_index()[1]
    assert records[1][3] == [(10.0 + j * 0.1, 10 + j) for j in range(5)]


def test_failed_nan_insert_does_not_mutate():
    lut = FrameLut(2)
    lut.build(S, KEYS_S)
    snapshot = lut.canonical_index()
    with pytest.raises(InvalidTimestampError):
        lut.insert(float("nan"), 1)
    assert lut.count() == 3
    assert lut.dirty_blocks() == 0
    assert lut.canonical_index() == snapshot


@pytest.mark.parametrize("seed", [101, 202, 303, 404, 505])
def test_random_insert_sequence_structure_and_range_oracle(seed):
    """随机 build + 随机插入：每步索引都等于全量重建，区间结果对暴力参照。"""
    rnd = random.Random(seed)
    k = rnd.choice([1, 2, 3, 5, 8])
    n0 = 40
    stamps = monotonic_duplicate_stamps(seed, n0)
    keys = [rnd.randint(0, 1) for _ in range(n0)]
    lut = FrameLut(k)
    lut.build(stamps, keys)

    all_stamps = list(stamps)
    all_keys = list(keys)
    touched = set()
    for step in range(60):
        # 时间戳在表域附近随机（含乱序与重复），key 随机
        t = rnd.uniform(-1.0, all_stamps[-1] + 3.0) if all_stamps else rnd.random()
        key = rnd.randint(0, 1)
        new_frame = lut.insert(t, key)
        assert new_frame == len(all_stamps)
        all_stamps.append(t)
        all_keys.append(key)
        touched.add(new_frame // k)
        assert lut.dirty_blocks() == 1

        # 结构与独立分块参照逐项一致
        _assert_index_close(
            lut.canonical_index(), (k, reference_index(all_stamps, all_keys, k))
        )
        # 区间查询与逐帧谓词参照一致（与时间序无关，始终成立）
        for _ in range(8):
            lo = rnd.uniform(-1.0, max(all_stamps))
            hi = lo + rnd.uniform(0.0, 4.0)
            assert lut.range_frames(lo, hi) == oracle_range(all_stamps, lo, hi)

    assert lut.total_dirty_blocks() == len(touched)
    # 最终与全新实例全量重建一致
    rebuilt = FrameLut(k)
    rebuilt.build(all_stamps, all_keys)
    _assert_index_close(lut.canonical_index(), rebuilt.canonical_index())


# ---------------------------------------------------------------------------
# 非法时间戳 / 空表：可区分报错，且都兼容 ValueError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda lut: lut.build([float("nan"), 1.0], [0, 0]),
        lambda lut: lut.build([1.0, float("inf")], [0, 0]),
        lambda lut: lut.build([1.0, float("-inf")], [0, 0]),
        lambda lut: lut.build(["0.5", 1.0], [0, 0]),
        lambda lut: lut.build([None, 1.0], [0, 0]),
        lambda lut: lut.insert(float("nan"), 0),
        lambda lut: lut.insert(float("inf"), 0),
        lambda lut: lut.find(float("nan")),
        lambda lut: lut.rfind(float("nan")),
        lambda lut: lut.range_frames(float("nan"), 1.0),
        lambda lut: lut.range_frames(0.0, float("inf")),
    ],
)
def test_invalid_timestamps_raise_invalid_timestamp(call):
    lut = FrameLut(2)
    lut.build(S, KEYS_S)
    with pytest.raises(InvalidTimestampError):
        call(lut)
    with pytest.raises(ValueError):  # 基类兼容
        call(lut)


def test_empty_table_error_distinct_from_nan_error():
    with pytest.raises(EmptyFrameTableError) as ei_empty:
        FrameLut(2).build([], [])
    with pytest.raises(InvalidTimestampError) as ei_nan:
        FrameLut(2).build([float("nan")], [0])
    assert type(ei_empty.value) is not type(ei_nan.value)
    assert EmptyFrameTableError is not InvalidTimestampError
    assert str(ei_empty.value) != str(ei_nan.value)
    # 两类错误都能被题面 _raises(..., ValueError) 风格捕获
    assert isinstance(ei_empty.value, ValueError)
    assert isinstance(ei_nan.value, ValueError)


def test_key_length_mismatch_raises():
    with pytest.raises(InvalidKeysError):
        FrameLut(2).build([0.0, 1.0], [0])
    with pytest.raises(ValueError):
        FrameLut(2).build([0.0, 1.0], [0])


# ---------------------------------------------------------------------------
# 性能：10 万帧 x 1 万次查找 <= 150 ms（标准库、单线程、本机实测）
# ---------------------------------------------------------------------------


def _build_large(k):
    n = 100_000
    stamps = [i / 24.0 for i in range(n)]  # 单调、有限
    keys = [1 if i % 37 == 0 else 0 for i in range(n)]
    lut = FrameLut(k)
    lut.build(stamps, keys)
    return lut, stamps


def test_100k_frames_10k_finds_within_150ms():
    lut, stamps = _build_large(2)  # 与冒烟用例相同的 K=2 配置
    # 确定性查询序列：覆盖表内各处与端点外
    queries = [((i * 7919) % 100000) / 24.0 + (i % 7) * 0.001 for i in range(10_000)]
    lut.find(queries[0])  # 预热

    t0 = time.perf_counter()
    total = 0
    for q in queries:
        total += lut.find(q)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert isinstance(total, int)
    assert elapsed_ms < 150.0, f"10k finds took {elapsed_ms:.1f}ms (limit 150ms)"


def test_100k_frames_10k_rfinds_within_150ms():
    lut, _ = _build_large(64)
    queries = [((i * 6151) % 100000) / 24.0 for i in range(10_000)]
    lut.rfind(queries[0])

    t0 = time.perf_counter()
    total = 0
    for q in queries:
        total += lut.rfind(q)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert total >= 0
    assert elapsed_ms < 150.0, f"10k rfinds took {elapsed_ms:.1f}ms (limit 150ms)"


def test_large_table_results_agree_with_global_bisect_oracle():
    lut, stamps = _build_large(16)
    rnd = random.Random(2026)
    for _ in range(2000):
        t = rnd.uniform(-2.0, stamps[-1] + 2.0)
        assert lut.find(t) == oracle_find(stamps, t)
        assert lut.rfind(t) == oracle_rfind(stamps, t)
    # 大表区间查询与暴力参照一致（抽 200 个区间）
    for _ in range(200):
        lo = rnd.uniform(0.0, stamps[-1])
        hi = lo + rnd.uniform(0.0, 5.0)
        assert lut.range_frames(lo, hi) == oracle_range(stamps, lo, hi)[:]
