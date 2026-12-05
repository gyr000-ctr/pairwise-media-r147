"""帧查找表（块索引 + 块内有序表 + 双端定位 + 区间扫描）。

设计要点
--------
* 帧按写入顺序编号（``build`` 的下标即帧号，``insert`` 追加为新帧）。
* 每 ``block``(=K) 帧划分为一个块：块 ``b`` 覆盖帧号区间
  ``[b*K, min((b+1)*K, n))``。
* 每个块同时维护：
  - 块索引记录（块号、帧区间、块内时间戳最小/最大值）；
  - 块内有序表 ``(时间戳, 帧号)`` 按 ``(时间戳, 帧号)`` 升序排列，
    重复时间戳天然按帧序稳定。
* ``find`` 为正向（时间序下界）定位，返回首个 ``时间戳 >= t`` 的帧号；
  ``rfind`` 为反向（时间序上界）定位，返回末个 ``时间戳 <= t`` 的帧号。
  重复时间戳分别取最小/最大帧号。
* ``range_frames`` 先用块索引的时间跨度跳过整块，再在重叠块内二分扫描，
  最后返回有序、无重的帧号列表。
* ``keyframe`` 用整数位图维护关键帧，回溯时用位掩码取 ``<= i`` 的最高位。
* 增量 ``insert`` 只追加一帧并只重建该帧所在块的索引记录与有序表，
  其余块逐字节不变；``dirty_blocks`` 报告最近一次插入改动的块数（恒为 1）。

仅使用 Python 标准库。
"""

import math
from bisect import bisect_left, bisect_right

__all__ = [
    "FrameLut",
    "FrameLutError",
    "InvalidTimestampError",
    "EmptyFrameTableError",
    "InvalidKeysError",
    "InvalidBlockSizeError",
    "InvalidFrameIndexError",
]


class FrameLutError(ValueError):
    """framelut 所有可预期异常的共同基类（同时兼容 ``ValueError`` 捕获）。"""


class InvalidTimestampError(FrameLutError):
    """时间戳非法：非数值、NaN 或无穷大。"""


class EmptyFrameTableError(FrameLutError):
    """帧表为空时执行建表等需要至少一帧的操作。"""


class InvalidKeysError(FrameLutError):
    """关键帧位图（keys）与时间戳序列长度不一致。"""


class InvalidBlockSizeError(FrameLutError):
    """块大小 K 不是正整数。"""


class InvalidFrameIndexError(FrameLutError):
    """关键帧回溯的帧号不是整数或越界。"""


def _finite_float(t, what="时间戳"):
    """把时间戳校验并转换为有限 float；非法时抛 InvalidTimestampError。"""
    if isinstance(t, bool):
        t = int(t)
    if not isinstance(t, (int, float)):
        raise InvalidTimestampError(
            "非法%s：必须是数值，收到 %r（%s）" % (what, t, type(t).__name__)
        )
    f = float(t)
    if not math.isfinite(f):
        raise InvalidTimestampError(
            "非法%s：必须是有限实数，收到 %r" % (what, t)
        )
    return f


class _Block:
    """一个块的索引记录 + 块内有序表。

    ``times`` / ``frames`` 是有序表的并行数组：``times`` 非递减，
    同一时间戳对应的 ``frames`` 按帧号升序。
    """

    __slots__ = ("bid", "start", "end", "times", "frames", "lo", "hi")

    def __init__(self, bid, start, end, pairs):
        self.bid = bid
        self.start = start
        self.end = end
        pairs.sort()  # 按 (时间戳, 帧号)；重复时间戳按帧序稳定
        self.times = [p[0] for p in pairs]
        self.frames = [p[1] for p in pairs]
        self.lo = self.times[0]
        self.hi = self.times[-1]


class FrameLut:
    """帧查找表。

    Parameters
    ----------
    block:
        块大小 K，每 K 帧一个块，必须是正整数。
    """

    def __init__(self, block):
        if isinstance(block, bool) or not isinstance(block, int) or block < 1:
            raise InvalidBlockSizeError(
                "块大小 block 必须是正整数，收到 %r" % (block,)
            )
        self._k = block
        # 帧序主数组：frame i -> (timestamp, key)
        self._stamps = []
        self._keys = []
        self._keybits = 0
        # 块索引（按块号排列）与每块的块内有序表
        self._blocks = []
        # 块索引的边界数组（与 _blocks 同序），用于 O(log 块数) 定位块
        self._block_hi = []
        self._block_lo = []
        # 相邻块是否按时间严格分序：前一块最大时间 <= 后一块最小时间。
        # 满足时双端定位可直接在块索引上二分；否则退化为逐块剪枝扫描。
        self._time_ordered = True
        # 最近一次查询是否发生端点钳制
        self._clamped = False
        # 增量插入的改动块计数
        self._last_dirty = 0
        self._dirty_set = set()
        self._insert_count = 0
        # 最近一次区间查询的块跳过统计
        self._range_scanned = 0
        self._range_skipped = 0

    # ------------------------------------------------------------------
    # 建表 / 状态
    # ------------------------------------------------------------------

    def build(self, stamps, keys):
        """用等长的时间戳序列与关键帧序列建表；成功返回 ``True``。"""
        try:
            stamp_list = list(stamps)
        except TypeError as exc:
            raise FrameLutError("stamps 必须是可迭代的时间戳序列") from exc
        try:
            key_list = list(keys)
        except TypeError as exc:
            raise InvalidKeysError("keys 必须是可迭代的关键帧序列") from exc

        if len(stamp_list) == 0:
            raise EmptyFrameTableError(
                "空帧表：build 的 stamps 至少需要 1 个时间戳"
            )
        if len(key_list) != len(stamp_list):
            raise InvalidKeysError(
                "keys 长度 %d 与 stamps 长度 %d 不一致"
                % (len(key_list), len(stamp_list))
            )

        ts = [_finite_float(t) for t in stamp_list]
        ks = [1 if k else 0 for k in key_list]

        self._stamps = ts
        self._keys = ks
        self._keybits = 0
        for i, k in enumerate(ks):
            if k:
                self._keybits |= 1 << i

        self._blocks = []
        self._block_hi = []
        self._block_lo = []
        self._rebuild_blocks()

        self._clamped = False
        self._last_dirty = 0
        self._dirty_set = set()
        self._insert_count = 0
        self._range_scanned = 0
        self._range_skipped = 0
        return True

    def _rebuild_blocks(self):
        """按帧区间重新划分所有块并构建块内有序表（全量重建路径）。"""
        k = self._k
        n = len(self._stamps)
        blocks = []
        hi_idx = []
        lo_idx = []
        for bid, start in enumerate(range(0, n, k)):
            end = min(start + k, n)
            pairs = [(self._stamps[i], i) for i in range(start, end)]
            block = _Block(bid, start, end, pairs)
            blocks.append(block)
            hi_idx.append(block.hi)
            lo_idx.append(block.lo)
        self._blocks = blocks
        self._block_hi = hi_idx
        self._block_lo = lo_idx
        self._time_ordered = all(
            blocks[i].hi <= blocks[i + 1].lo for i in range(len(blocks) - 1)
        )

    # ------------------------------------------------------------------
    # 基础查询
    # ------------------------------------------------------------------

    def count(self):
        """返回当前帧数。"""
        return len(self._stamps)

    def clamped(self):
        """最近一次 find/rfind 是否把查询时间戳钳制到了首/末帧。"""
        return self._clamped

    def dirty_blocks(self):
        """最近一次 ``insert`` 改动的块数。

        每次增量插入只追加一帧、只重建所在块，因此插入后恒为 1；
        ``build`` 之后、任何插入之前为 0。累计被改动过的不同块数见
        :meth:`total_dirty_blocks`。
        """
        return self._last_dirty

    def total_dirty_blocks(self):
        """自最近一次 ``build`` 以来被增量插入改动过的不同块数（累计）。"""
        return len(self._dirty_set)

    def dirty_block_ids(self):
        """自最近一次 ``build`` 以来被改动过的块号列表（升序）。"""
        return sorted(self._dirty_set)

    def range_block_stats(self):
        """返回最近一次 :meth:`range_frames` 的 ``(扫描块数, 跳过块数)``。"""
        return self._range_scanned, self._range_skipped

    # ------------------------------------------------------------------
    # 双端定位
    # ------------------------------------------------------------------

    def find(self, t):
        """正向查找：返回时间序上首个 ``时间戳 >= t`` 的最小帧号。

        * 空表返回 ``-1``（不抛错）；
        * ``t`` 小于首帧时间戳时钳制到首帧（返回 0）；
        * ``t`` 大于末帧时间戳时钳制到末帧并置 ``clamped()`` 为真；
        * 重复时间戳返回其中最小帧号（块内按帧序稳定）。
        """
        return self._locate(t, forward=True)

    def rfind(self, t):
        """反向查找：返回时间序上末个 ``时间戳 <= t`` 的最大帧号。

        边界钳制规则与 :meth:`find` 相同；重复时间戳返回最大帧号。
        """
        return self._locate(t, forward=False)

    def _locate(self, t, forward):
        tt = _finite_float(t)
        n = len(self._stamps)
        if n == 0:
            return -1

        first_t = self._stamps[0]
        last_t = self._stamps[-1]
        if tt < first_t:
            self._clamped = True
            return 0
        if tt > last_t:
            self._clamped = True
            return n - 1
        self._clamped = False

        blocks = self._blocks
        if forward:
            return self._forward_lower_bound(tt, blocks)
        return self._reverse_upper_bound(tt, blocks)

    def _forward_lower_bound(self, t, blocks):
        """首个 (时间, 帧) >= (t, -inf) 的有序表条目对应帧号。"""
        # 快路径：相邻块按时间分序时，块索引上界非递减，
        # 直接二分定位第一个 hi >= t 的块，再在块内二分。
        if self._time_ordered:
            bid = bisect_left(self._block_hi, t)
            if bid < len(blocks):
                b = blocks[bid]
                if b.hi >= t:
                    pos = bisect_left(b.times, t)
                    if pos < len(b.frames):
                        return b.frames[pos]
        # 慢路径：索引因乱序插入而不再单调时，逐块用跨度剪枝并取时间序最优。
        best = None  # ((time, frame), frame)
        for b in blocks:
            if b.hi < t:
                continue  # 整块时间戳都小于 t，跳过
            pos = bisect_left(b.times, t)
            if pos < len(b.times):
                cand_key = (b.times[pos], b.frames[pos])
                if best is None or cand_key < best[0]:
                    best = (cand_key, b.frames[pos])
        if best is not None:
            return best[1]
        # 理论不可达（端点钳制已覆盖），保留确定性兜底
        return len(self._stamps) - 1

    def _reverse_upper_bound(self, t, blocks):
        """末个 (时间, 帧) <= (t, +inf) 的有序表条目对应帧号。"""
        if self._time_ordered:
            bid = bisect_right(self._block_lo, t) - 1
            if bid >= 0:
                b = blocks[bid]
                if b.lo <= t:
                    pos = bisect_right(b.times, t) - 1
                    if pos >= 0:
                        return b.frames[pos]
        best = None  # ((time, frame), frame) 取最大
        for b in reversed(blocks):
            if b.lo > t:
                continue  # 整块时间戳都大于 t，跳过
            pos = bisect_right(b.times, t) - 1
            if pos >= 0:
                cand_key = (b.times[pos], b.frames[pos])
                if best is None or cand_key > best[0]:
                    best = (cand_key, b.frames[pos])
        if best is not None:
            return best[1]
        return 0

    # ------------------------------------------------------------------
    # 关键帧回溯（位图）
    # ------------------------------------------------------------------

    def keyframe(self, i):
        """从帧号 ``i`` 回溯到 ``<= i`` 的最近关键帧，返回其帧号。

        关键帧位图全 0（或 ``i`` 之前没有关键帧）时返回 ``-1``；
        空表返回 ``-1``。``i`` 超过末帧时钳制到末帧。
        """
        n = len(self._stamps)
        if n == 0:
            return -1
        if isinstance(i, bool):
            i = int(i)
        if not isinstance(i, int):
            raise InvalidFrameIndexError(
                "关键帧回溯的帧号 i 必须是整数，收到 %r" % (i,)
            )
        if i < 0:
            return -1
        if i >= n:
            i = n - 1
        # 只保留第 0..i 位
        prefix = self._keybits & ((1 << (i + 1)) - 1)
        if prefix == 0:
            return -1
        return prefix.bit_length() - 1

    # ------------------------------------------------------------------
    # 区间查询（按块跳过）
    # ------------------------------------------------------------------

    def range_frames(self, lo, hi):
        """返回时间戳落在闭区间 ``[lo, hi]`` 内的有序、无重帧号列表。

        先用块索引的 ``[lo, hi]`` 时间跨度跳过完全不重叠的整块，
        再对重叠块的块内有序表二分扫描；结果按帧号升序去重。
        空表返回 ``[]``；``lo > hi`` 视为空区间返回 ``[]``。
        """
        lo_t = _finite_float(lo, "区间下界")
        hi_t = _finite_float(hi, "区间上界")
        if lo_t > hi_t:
            self._range_scanned = 0
            self._range_skipped = len(self._blocks)
            return []

        blocks = self._blocks
        result = []
        scanned = 0
        skipped = 0
        for b in blocks:
            # 块时间跨度与查询区间不相交 -> 整块跳过
            if b.hi < lo_t or b.lo > hi_t:
                skipped += 1
                continue
            scanned += 1
            left = bisect_left(b.times, lo_t)
            right = bisect_right(b.times, hi_t)
            result.extend(b.frames[left:right])

        self._range_scanned = scanned
        self._range_skipped = skipped
        # 块按帧区间排列、块内重复时间戳按帧序排列；这里再按帧号排序去重，
        # 作为“有序无重”契约的最终保证（也兼容乱序插入后的块表）。
        return sorted(set(result))

    # ------------------------------------------------------------------
    # 增量插入（只改所在块）
    # ------------------------------------------------------------------

    def insert(self, t, key):
        """追加一帧 ``(t, key)``，返回新帧号。

        新帧始终追加到帧序末尾，其所在块为 ``新帧号 // K``；
        只重建该块的索引记录与块内有序表，其他块保持不变。
        时间戳非法（NaN/无穷/非数值）时抛 :class:`InvalidTimestampError`，
        且不修改表状态。
        """
        tt = _finite_float(t)
        k_flag = 1 if key else 0

        n = len(self._stamps)
        new_frame = n
        bid = new_frame // self._k

        # 先更新帧序主数组与位图
        self._stamps.append(tt)
        self._keys.append(k_flag)
        if k_flag:
            self._keybits |= 1 << new_frame

        if bid >= len(self._blocks):
            # 新帧恰好开启一个新块（n 原为 K 的整数倍）
            block = _Block(bid, new_frame, new_frame + 1, [(tt, new_frame)])
            self._blocks.append(block)
            self._block_hi.append(block.hi)
            self._block_lo.append(block.lo)
        else:
            # 落入已有的最后一个块：扩展帧区间并重建该块的有序表
            b = self._blocks[bid]
            b.end = new_frame + 1
            pairs = [(self._stamps[i], i) for i in range(b.start, b.end)]
            rebuilt = _Block(bid, b.start, b.end, pairs)
            # 就地替换内容，保持块对象/索引位置稳定
            b.times = rebuilt.times
            b.frames = rebuilt.frames
            b.lo = rebuilt.lo
            b.hi = rebuilt.hi
            self._block_hi[bid] = b.hi
            self._block_lo[bid] = b.lo

        self._last_dirty = 1
        self._dirty_set.add(bid)
        self._insert_count += 1
        # 插入只改动最后一个块的索引记录，相邻块时间分序至多在末对处变化；
        # 若此前已不分序则保持慢路径标志（正确性由逐块剪枝扫描保证）。
        if len(self._blocks) >= 2:
            self._time_ordered = (
                self._time_ordered
                and self._blocks[-2].hi <= self._blocks[-1].lo
            )
        # 插入后上一次查询的钳制状态不再代表新表
        self._clamped = False
        return new_frame

    # ------------------------------------------------------------------
    # 一致性自检辅助（供测试/调试使用，不属于题面 API）
    # ------------------------------------------------------------------

    def canonical_index(self):
        """返回与全量重建逐项可比的规范索引快照。

        结构为 ``(K, [(bid, start, end, [(t, frame), ...有序表...]), ...])``，
        时间戳以 float 原值保留，便于 ``<=1e-12`` 逐项比对。
        """
        return (
            self._k,
            [
                (
                    b.bid,
                    b.start,
                    b.end,
                    list(zip(b.times, b.frames)),
                    b.lo,
                    b.hi,
                )
                for b in self._blocks
            ],
        )
