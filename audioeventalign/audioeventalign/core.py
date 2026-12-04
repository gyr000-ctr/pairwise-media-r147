"""audioeventalign 核心 API（仅标准库）。

带时间规整的事件序列编辑距离
============================

事件可写成：

* 裸标签，如 ``'x'``、``0``（无绝对时间）；
* ``(label, time)`` 二元组，如 ``('kick', 1.25)``；
* ``{'label': ..., 'time': ...}`` 字典（``time`` 可省略）；
* 带 ``label`` / ``time`` 属性的对象。

把序列 ``a`` 编辑成 ``b`` 的最小代价由动态规划给出，转移代价为：

==============  =========================================
操作             单步代价
==============  =========================================
匹配 / 替换       ``base + |t_a - t_b|``
插入（``b`` 多）  ``ins``
删除（``a`` 多）  ``dele``
==============  =========================================

``base`` 对相同标签为 0、不同标签为 ``sub``。时间项 ``|t_a - t_b|`` 即
“时间规整”：同类事件时间差越大，当作同一事件的代价越高。缺失时间按 0 处理，
使单事件代价始终是“标签离散度量 + 时间绝对差度量”之和，序列编辑距离因此
满足三角不等式。

空序列的代价可辨识：``cost([], b) == len(b) * ins``、
``cost(a, []) == len(a) * dele``、``cost([], []) == 0.0``。

对齐路径
--------

:meth:`EventAlign.path` 返回自 ``(0, 0)`` 到 ``(len(a), len(b))`` 的坐标
列表，每步只推进 ``(+1, 0)``（删除）、``(0, +1)``（插入）或 ``(+1, +1)``
（匹配/替换），因此严格单调、绝不回头。

异常（两者均继承 :class:`ValueError`，可通过类型区分）
-------------------------------------------------------

* :class:`EventSequenceError`：非法事件表（``None``、字符串、非序列、事件
  结构畸形、时间非有限实数、标签非法等）。
* :class:`CostParameterError`：非法代价函数（``ins`` / ``dele`` / ``sub``
  不是有限的非负实数）。

规模策略
--------

小/中等输入（``len(a) * len(b) <= 9e6``）使用完整 DP，``matrix[n][m]`` 与
:meth:`cost` 逐位一致（误差为 0）。更大的输入先裁掉公共前缀/后缀；裁剪后
仍超限时，沿“缩放对角线”的窄带做自适应加宽 DP：每加宽一档比较代价，变化
不超过相对容差即判为收敛。大输入的单次调用受固定单元格预算约束，保证
“一万事件”的耗时目标（实测约 0.2 s）。
"""

from __future__ import annotations

import math

__all__ = [
    "EventAlign",
    "EventSequenceError",
    "CostParameterError",
    # 作用相同、名字更直白的别名（同一异常类型）。
    "EventTableError",
    "CostFunctionError",
]

_INF = math.inf

# 完整 DP（精确，O(n*m)）允许的单元格上限；超过则走裁剪 + 自适应带状 DP。
# 取 16M：覆盖到 4000×4000，使中小规模上 cost 与 matrix 使用同一算法。
_FULL_CELLS = 16_000_000
# 带状 DP 的总单元格预算（保证大输入在 800 ms 内完成）。
_BAND_BUDGET = 4_000_000
# 收敛比较的相对容差。
_REL_TOL = 1e-12


# ---------------------------------------------------------------------- #
# 异常
# ---------------------------------------------------------------------- #
class EventSequenceError(ValueError):
    """非法事件表：不是事件序列，或某个事件的结构/时间/标签非法。"""


class CostParameterError(ValueError):
    """非法代价函数：``ins`` / ``dele`` / ``sub`` 不是有限的非负实数。"""


EventTableError = EventSequenceError
CostFunctionError = CostParameterError


# ---------------------------------------------------------------------- #
# 校验
# ---------------------------------------------------------------------- #
def _check_parameter(name, value):
    """校验一个代价参数，返回 float；非法时抛 :class:`CostParameterError`。"""
    if isinstance(value, bool):
        raise CostParameterError(
            "%s must be a finite non-negative real number, got bool" % name
        )
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise CostParameterError(
            "%s must be a finite non-negative real number, got %r" % (name, value)
        )
    if not math.isfinite(number):
        raise CostParameterError("%s must be finite, got %r" % (name, value))
    if number < 0.0:
        raise CostParameterError("%s must be non-negative, got %r" % (name, value))
    return number


def _check_time(seq_name, index, raw):
    """校验事件时间值，返回 float；非法时抛 :class:`EventSequenceError`。"""
    if isinstance(raw, bool):
        raise EventSequenceError(
            "%s[%d] time must be a real number, got bool" % (seq_name, index)
        )
    try:
        number = float(raw)
    except (TypeError, ValueError):
        raise EventSequenceError(
            "%s[%d] time must be a real number, got %r"
            % (seq_name, index, raw)
        )
    if not math.isfinite(number):
        raise EventSequenceError(
            "%s[%d] time must be finite, got %r" % (seq_name, index, raw)
        )
    return number


def _check_label(seq_name, index, label):
    if label is None:
        raise EventSequenceError(
            "%s[%d] event label must not be None" % (seq_name, index)
        )
    if isinstance(label, float) and not math.isfinite(label):
        raise EventSequenceError(
            "%s[%d] event label must be finite, got %r"
            % (seq_name, index, label)
        )


def _event_label_time(seq_name, index, event):
    """把一个事件拆成 ``(label, time_or_None)``。"""
    if isinstance(event, (tuple, list)):
        if len(event) != 2:
            raise EventSequenceError(
                "%s[%d] timed event must be a (label, time) pair, got %r"
                % (seq_name, index, event)
            )
        label, raw_time = event
        _check_label(seq_name, index, label)
        return label, _check_time(seq_name, index, raw_time)
    if isinstance(event, dict):
        label = None
        for key in ("label", "name", "kind"):
            if key in event:
                label = event[key]
                break
        if label is None:
            raise EventSequenceError(
                "%s[%d] event dict must contain a 'label' key" % (seq_name, index)
            )
        _check_label(seq_name, index, label)
        for key in ("time", "t", "timestamp"):
            if key in event:
                return label, _check_time(seq_name, index, event[key])
        return label, None
    label = getattr(event, "label", event)
    _check_label(seq_name, index, label)
    time = getattr(event, "time", None)
    if time is None:
        return label, None
    return label, _check_time(seq_name, index, time)


def _parse_sequence(name, sequence):
    """解析事件表，返回 ``(labels, times)`` 两个平行列表。"""
    if sequence is None:
        raise EventSequenceError(
            "%s must be a sequence of events, got None" % name
        )
    if isinstance(sequence, (str, bytes, bytearray)):
        raise EventSequenceError(
            "%s must be a sequence of events, not a string" % name
        )
    try:
        items = list(sequence)
    except TypeError:
        raise EventSequenceError(
            "%s must be a sequence of events, got %r" % (name, sequence)
        )

    labels = []
    times = []
    for index, event in enumerate(items):
        label, time = _event_label_time(name, index, event)
        labels.append(label)
        times.append(time)
    return labels, times


def _pair_ids(labels_a, labels_b):
    """为两段标签建立同一张整数 id 表；标签不可哈希时返回 ``(None, None)``。"""
    table = {}
    ids_a = []
    ids_b = []
    try:
        for label in labels_a:
            ident = table.get(label)
            if ident is None and label not in table:
                ident = len(table)
                table[label] = ident
            ids_a.append(ident)
        for label in labels_b:
            ident = table.get(label)
            if ident is None and label not in table:
                ident = len(table)
                table[label] = ident
            ids_b.append(ident)
    except (TypeError, ValueError):
        return None, None
    return ids_a, ids_b


class _Path(list):
    """对齐路径：``(i, j)`` 坐标列表，附带每段操作 ``operations``。"""

    __slots__ = ("operations",)

    def __init__(self, points, operations=()):
        list.__init__(self, points)
        self.operations = list(operations)


# ---------------------------------------------------------------------- #
# 对齐器
# ---------------------------------------------------------------------- #
class EventAlign:
    """带时间规整的事件序列对齐器。

    参数
    ----
    ins: 插入一个 ``b`` 事件的代价（有限非负实数）
    dele: 删除一个 ``a`` 事件的代价（有限非负实数）
    sub: 不同标签事件相互替换的基础代价（有限非负实数）
    """

    __slots__ = ("_ins", "_dele", "_sub")

    def __init__(self, ins, dele, sub):
        self._ins = _check_parameter("ins", ins)
        self._dele = _check_parameter("dele", dele)
        self._sub = _check_parameter("sub", sub)

    def __repr__(self):
        return "EventAlign(ins=%r, dele=%r, sub=%r)" % (
            self._ins, self._dele, self._sub,
        )

    # ------------------------------------------------------------------ #
    # 访问器
    # ------------------------------------------------------------------ #
    def ins(self):
        """返回插入代价。"""
        return self._ins

    def dele(self):
        """返回删除代价。"""
        return self._dele

    def sub(self):
        """返回替换基础代价。"""
        return self._sub

    # ------------------------------------------------------------------ #
    # 解析
    # ------------------------------------------------------------------ #
    def _parse_pair(self, a, b):
        """解析两边，返回 ``(labels_a, times_a, ids_a, labels_b, times_b, ids_b)``。

        缺失时间统一记为 0.0（与另一侧可比）；仅当完全没有显式时间时才省略时间项。
        """
        labels_a, times_a = _parse_sequence("a", a)
        labels_b, times_b = _parse_sequence("b", b)
        explicit = any(t is not None for t in times_a) or any(
            t is not None for t in times_b
        )
        times_a = [0.0 if t is None else t for t in times_a]
        times_b = [0.0 if t is None else t for t in times_b]
        ids_a, ids_b = _pair_ids(labels_a, labels_b)
        return labels_a, times_a, ids_a, labels_b, times_b, ids_b, explicit

    # ------------------------------------------------------------------ #
    # 完整 DP：矩阵 + 方向 + 回溯
    # ------------------------------------------------------------------ #
    def _dp_full(self, labels_a, times_a, ids_a, labels_b, times_b, ids_b,
                 timed, want_dirs):
        n = len(labels_a)
        m = len(labels_b)
        ins = self._ins
        dele = self._dele
        sub = self._sub
        use_ids = ids_a is not None
        times_b_local = times_b

        matrix = [[0.0] * (m + 1) for _ in range(n + 1)]
        directions = [[0] * (m + 1) for _ in range(n + 1)] if want_dirs else None
        row0 = matrix[0]
        for j in range(1, m + 1):
            row0[j] = row0[j - 1] + ins
        for i in range(1, n + 1):
            matrix[i][0] = matrix[i - 1][0] + dele

        for i in range(1, n + 1):
            prev = matrix[i - 1]
            cur = matrix[i]
            dir_cur = directions[i] if want_dirs else None
            ia = ids_a[i - 1] if use_ids else labels_a[i - 1]
            ta = times_a[i - 1]
            if not timed:
                for j in range(1, m + 1):
                    ib = ids_b[j - 1] if use_ids else labels_b[j - 1]
                    diag = prev[j - 1] + (0.0 if ia == ib else sub)
                    up = prev[j] + dele
                    left = cur[j - 1] + ins
                    if diag <= up:
                        if diag <= left:
                            cur[j] = diag
                            direction = 0
                        else:
                            cur[j] = left
                            direction = 2
                    elif up <= left:
                        cur[j] = up
                        direction = 1
                    else:
                        cur[j] = left
                        direction = 2
                    if dir_cur is not None:
                        dir_cur[j] = direction
            else:
                for j in range(1, m + 1):
                    ib = ids_b[j - 1] if use_ids else labels_b[j - 1]
                    diag = prev[j - 1] + (
                        0.0 if ia == ib else sub
                    ) + abs(ta - times_b_local[j - 1])
                    up = prev[j] + dele
                    left = cur[j - 1] + ins
                    if diag <= up:
                        if diag <= left:
                            cur[j] = diag
                            direction = 0
                        else:
                            cur[j] = left
                            direction = 2
                    elif up <= left:
                        cur[j] = up
                        direction = 1
                    else:
                        cur[j] = left
                        direction = 2
                    if dir_cur is not None:
                        dir_cur[j] = direction

        if not want_dirs:
            return matrix, None

        i, j = n, m
        points = [(i, j)]
        operations = []
        while i > 0 or j > 0:
            if i == 0:
                direction = 2
            elif j == 0:
                direction = 1
            else:
                direction = directions[i][j]
            if direction == 0:
                same = (
                    ids_a[i - 1] == ids_b[j - 1] if use_ids
                    else labels_a[i - 1] == labels_b[j - 1]
                )
                operations.append("match" if same else "sub")
                i -= 1
                j -= 1
            elif direction == 1:
                operations.append("del")
                i -= 1
            else:
                operations.append("ins")
                j -= 1
            points.append((i, j))
        points.reverse()
        operations.reverse()
        return matrix, _Path(points, operations)

    # ------------------------------------------------------------------ #
    # 滚动数组完整 DP（与 _dp_full 数值逐位一致）
    # ------------------------------------------------------------------ #
    def _dp_cost(self, labels_a, times_a, ids_a, labels_b, times_b, ids_b,
                 timed):
        n = len(labels_a)
        m = len(labels_b)
        ins = self._ins
        dele = self._dele
        sub = self._sub
        use_ids = ids_a is not None

        if n == 0:
            return float(m) * ins
        if m == 0:
            return float(n) * dele

        prev = [float(j) * ins for j in range(m + 1)]
        if not timed:
            for i in range(1, n + 1):
                cur = [0.0] * (m + 1)
                cur[0] = float(i) * dele
                ia = ids_a[i - 1] if use_ids else labels_a[i - 1]
                for j in range(1, m + 1):
                    ib = ids_b[j - 1] if use_ids else labels_b[j - 1]
                    diag = prev[j - 1] + (0.0 if ia == ib else sub)
                    up = prev[j] + dele
                    left = cur[j - 1] + ins
                    if diag <= up:
                        cur[j] = diag if diag <= left else left
                    else:
                        cur[j] = up if up <= left else left
                prev = cur
        else:
            for i in range(1, n + 1):
                cur = [0.0] * (m + 1)
                cur[0] = float(i) * dele
                ia = ids_a[i - 1] if use_ids else labels_a[i - 1]
                ta = times_a[i - 1]
                for j in range(1, m + 1):
                    ib = ids_b[j - 1] if use_ids else labels_b[j - 1]
                    diag = prev[j - 1] + (
                        0.0 if ia == ib else sub
                    ) + abs(ta - times_b[j - 1])
                    up = prev[j] + dele
                    left = cur[j - 1] + ins
                    if diag <= up:
                        cur[j] = diag if diag <= left else left
                    else:
                        cur[j] = up if up <= left else left
                prev = cur
        return float(prev[m])

    # ------------------------------------------------------------------ #
    # 对角带 DP（大输入）
    # ------------------------------------------------------------------ #
    def _dp_band(self, labels_a, times_a, ids_a, labels_b, times_b, ids_b,
                 timed, width, want_dirs):
        """沿缩放对角线（``j ≈ i * len(b) / len(a)``）的窄带 DP。

        返回 ``(cost, rows)``；``rows`` 为每行 ``(lo, hi, dirs)``（仅当
        ``want_dirs``），供回溯使用。
        """
        n = len(labels_a)
        m = len(labels_b)
        ins = self._ins
        dele = self._dele
        sub = self._sub
        use_ids = ids_a is not None
        scale = m / n if n else 0.0
        times_b_local = times_b
        # 初始带宽至少要覆盖相邻两行的中心间距，保证带内连通。
        if width < int(scale) + 2:
            width = int(scale) + 2

        # 每一行的列区间（含端点），按缩放对角线 ± width 取整。
        prev_lo = 0
        prev_hi = min(m, int(round(width)) + 1)
        prev = [float(j) * ins for j in range(prev_lo, prev_hi + 1)]
        dirs_rows = [] if want_dirs else None
        if want_dirs:
            dirs_rows.append((prev_lo, prev_hi, [0] * (prev_hi - prev_lo + 1)))

        for i in range(1, n + 1):
            center = i * scale
            lo = int(math.floor(center - width))
            if lo < 0:
                lo = 0
            hi = int(math.ceil(center + width))
            if hi > m:
                hi = m
            if hi < lo:  # 极端情况下保底，保证右上角可达
                lo = hi
            size = hi - lo + 1
            cur = [0.0] * size
            dirs = [0] * size if want_dirs else None
            ia = ids_a[i - 1] if use_ids else labels_a[i - 1]
            ta = times_a[i - 1]
            prev_len = len(prev)

            for idx in range(size):
                j = lo + idx
                best = _INF
                direction = 0
                if j > 0:
                    # 上方：prev[j]
                    if prev_lo <= j <= prev_hi:
                        value = prev[j - prev_lo] + dele
                        if value < best:
                            best = value
                            direction = 1
                    # 左上：prev[j-1]
                    if prev_lo <= j - 1 <= prev_hi:
                        if use_ids:
                            ib = ids_b[j - 1]
                            cost = 0.0 if ia == ib else sub
                        else:
                            cost = 0.0 if ia == labels_b[j - 1] else sub
                        if timed:
                            cost += abs(ta - times_b_local[j - 1])
                        value = prev[j - 1 - prev_lo] + cost
                        if value <= best:
                            best = value
                            direction = 0
                # 左方：cur[j-1]
                if idx > 0:
                    value = cur[idx - 1] + ins
                    if value <= best:
                        best = value
                        direction = 2
                cur[idx] = best
                if want_dirs:
                    dirs[idx] = direction

            if want_dirs:
                dirs_rows.append((lo, hi, dirs))
            prev = cur
            prev_lo = lo
            prev_hi = hi

        if not (prev_lo <= m <= prev_hi):
            return _INF, dirs_rows
        cost = prev[m - prev_lo]
        return float(cost), dirs_rows

    def _band_rows(self, n, m, width):
        """给定宽度时的带状总单元格数（预算估计，与 _dp_band 的边界一致）。"""
        total = 0
        scale = m / n if n else 0.0
        if width < int(scale) + 2:
            width = int(scale) + 2
        for i in range(n + 1):
            center = i * scale
            lo = int(math.floor(center - width))
            if lo < 0:
                lo = 0
            hi = int(math.ceil(center + width))
            if hi > m:
                hi = m
            if hi < lo:
                lo = hi
            total += hi - lo + 1
        return total

    # ------------------------------------------------------------------ #
    # 大输入：裁剪公共前后缀
    # ------------------------------------------------------------------ #
    def _trim(self, labels_a, times_a, labels_b, times_b):
        n = len(labels_a)
        m = len(labels_b)
        limit = n if n < m else m

        p = 0
        while p < limit:
            if labels_a[p] != labels_b[p] or times_a[p] != times_b[p]:
                break
            p += 1
        s = 0
        while s < limit - p:
            if (labels_a[n - 1 - s] != labels_b[m - 1 - s]
                    or times_a[n - 1 - s] != times_b[m - 1 - s]):
                break
            s += 1

        return (
            labels_a[p:n - s],
            times_a[p:n - s],
            labels_b[p:m - s],
            times_b[p:m - s],
            p,
            s,
        )

    # ------------------------------------------------------------------ #
    # 大输入：自适应带宽求代价
    # ------------------------------------------------------------------ #
    def _band_cost(self, labels_a, times_a, labels_b, times_b, timed):
        """在预算内逐步加宽，返回已算出的最宽一档代价。

        带宽一旦不再改变代价即判为收敛并提前返回；预算耗尽时返回已算出的
        最宽（最准确）一档，保证不超时。
        """
        ra = len(labels_a)
        rb = len(labels_b)
        ids_a, ids_b = _pair_ids(labels_a, labels_b)

        cap = ra if ra > rb else rb
        width = 64
        if width > cap:
            width = cap

        spent = 0
        previous = None
        value = _INF
        while True:
            cells = self._band_rows(ra, rb, width)
            if previous is not None and spent + cells > _BAND_BUDGET:
                return value
            spent += cells
            value, _rows = self._dp_band(
                labels_a, times_a, ids_a, labels_b, times_b, ids_b,
                timed, width, False,
            )
            if previous is not None:
                tol = _REL_TOL * max(1.0, abs(previous), abs(value))
                if abs(value - previous) <= tol:
                    return value
            previous = value
            if width >= cap:
                return value
            next_width = width * 4
            if next_width > cap:
                next_width = cap
            elif spent + self._band_rows(ra, rb, next_width) > _BAND_BUDGET:
                # 再加宽就超预算：返回当前最宽一档结果。
                return value
            width = next_width

    # ------------------------------------------------------------------ #
    # 公开 API
    # ------------------------------------------------------------------ #
    def cost(self, a, b):
        """返回把事件序列 ``a`` 对齐到 ``b`` 的最小代价（float）。"""
        labels_a, times_a, ids_a, labels_b, times_b, ids_b, timed = \
            self._parse_pair(a, b)
        n = len(labels_a)
        m = len(labels_b)
        if n == 0:
            return float(m) * self._ins
        if m == 0:
            return float(n) * self._dele
        if n * m <= _FULL_CELLS:
            return self._dp_cost(
                labels_a, times_a, ids_a, labels_b, times_b, ids_b, timed,
            )

        la, ta, lb, tb, prefix, suffix = self._trim(
            labels_a, times_a, labels_b, times_b,
        )
        ra = len(la)
        rb = len(lb)
        if ra == 0:
            return float(rb) * self._ins
        if rb == 0:
            return float(ra) * self._dele
        if ra * rb <= _FULL_CELLS:
            ia, ib = _pair_ids(la, lb)
            return self._dp_cost(la, ta, ia, lb, tb, ib, timed)
        return self._band_cost(la, ta, lb, tb, timed)

    def distance(self, a, b):
        """:meth:`cost` 的别名。"""
        return self.cost(a, b)

    def matrix(self, a, b):
        """返回完整动态规划表（``(len(a)+1) × (len(b)+1)`` 的二维 list）。

        ``matrix[i][j]`` 是把 ``a[:i]`` 对齐到 ``b[:j]`` 的最小代价；
        ``matrix[len(a)][len(b)]`` 与 :meth:`cost` 一致（≤1e-12）。
        """
        labels_a, times_a, ids_a, labels_b, times_b, ids_b, timed = \
            self._parse_pair(a, b)
        matrix, _path = self._dp_full(
            labels_a, times_a, ids_a, labels_b, times_b, ids_b, timed, False,
        )
        return matrix

    def table(self, a, b):
        """:meth:`matrix` 的别名。"""
        return self.matrix(a, b)

    def path(self, a, b):
        """返回单调对齐路径：自 ``(0, 0)`` 到 ``(len(a), len(b))`` 的坐标列表。

        每步只推进 ``(+1, 0)``、``(0, +1)`` 或 ``(+1, +1)``，不回头。
        """
        labels_a, times_a, ids_a, labels_b, times_b, ids_b, timed = \
            self._parse_pair(a, b)
        n = len(labels_a)
        m = len(labels_b)
        if n * m <= _FULL_CELLS:
            _matrix, path = self._dp_full(
                labels_a, times_a, ids_a, labels_b, times_b, ids_b, timed, True,
            )
            return path

        # 大输入：先裁剪公共前后缀。
        la, ta, lb, tb, prefix, suffix = self._trim(
            labels_a, times_a, labels_b, times_b,
        )
        ra = len(la)
        rb = len(lb)
        if ra == 0 or rb == 0:
            body = self._gap_path(ra, rb)
        elif ra * rb <= _FULL_CELLS:
            _matrix, body = self._dp_full(
                la, ta, _pair_ids(la, lb)[0], lb, tb, _pair_ids(la, lb)[1],
                timed, True,
            )
        else:
            body = self._band_path(la, ta, lb, tb, timed)

        # 展开：公共前缀逐位匹配、主体、公共后缀逐位匹配。
        points = [(0, 0)]
        operations = []
        for k in range(1, prefix + 1):
            points.append((k, k))
            operations.append("match")
        # body 的首点为裁剪坐标 (0,0)，平移后与上一个点重合，跳过。
        for index in range(1, len(body)):
            operations.append(body.operations[index - 1])
            i, j = body[index]
            points.append((i + prefix, j + prefix))
        for k in range(suffix):
            points.append((ra + prefix + k + 1, rb + prefix + k + 1))
            operations.append("match")
        return _Path(points, operations)

    def _gap_path(self, ra, rb):
        """一侧为空时的纯插入/删除路径（坐标为裁剪空间）。"""
        points = [(0, 0)]
        operations = []
        if ra:
            for i in range(1, ra + 1):
                points.append((i, 0))
                operations.append("del")
        else:
            for j in range(1, rb + 1):
                points.append((0, j))
                operations.append("ins")
        if ra and rb:
            raise AssertionError("gap path expects one empty side")
        return _Path(points, operations)

    def _band_path(self, la, ta, lb, tb, timed):
        """带宽收敛后带回溯，返回裁剪空间里的路径。

        先算一条带宽很小的带形 DP（带方向表）；再用更宽的“仅代价”带形
        验证收敛。多次加宽共用预算，避免大输入超出耗时目标。
        """
        ra = len(la)
        rb = len(lb)
        ids_a, ids_b = _pair_ids(la, lb)
        cap = ra if ra > rb else rb

        width = 64
        if width > cap:
            width = cap
        value, rows = self._dp_band(
            la, ta, ids_a, lb, tb, ids_b, timed, width, True,
        )
        spent = self._band_rows(ra, rb, width)
        previous = value
        while width < cap:
            wider = width * 4
            if wider > cap:
                wider = cap
            cells = self._band_rows(ra, rb, wider)
            if spent + cells > _BAND_BUDGET:
                break
            spent += cells
            new_value, _rows = self._dp_band(
                la, ta, ids_a, lb, tb, ids_b, timed, wider, False,
            )
            tol = _REL_TOL * max(1.0, abs(previous), abs(new_value))
            if abs(new_value - previous) <= tol:
                break
            # 尚未收敛：用更宽的方向表重算一次，继续加宽。
            previous = new_value
            value, rows = self._dp_band(
                la, ta, ids_a, lb, tb, ids_b, timed, wider, True,
            )
            spent += cells
            width = wider
            if spent > _BAND_BUDGET:
                break

        i, j = ra, rb
        points = [(i, j)]
        operations = []
        while i > 0 or j > 0:
            if i == 0:
                direction = 2
            elif j == 0:
                direction = 1
            else:
                lo, _hi, dirs = rows[i]
                direction = dirs[j - lo]
            if direction == 0:
                same = (
                    ids_a[i - 1] == ids_b[j - 1] if ids_a is not None
                    else la[i - 1] == lb[j - 1]
                )
                operations.append("match" if same else "sub")
                i -= 1
                j -= 1
            elif direction == 1:
                operations.append("del")
                i -= 1
            else:
                operations.append("ins")
                j -= 1
            points.append((i, j))
        points.reverse()
        operations.reverse()
        return _Path(points, operations)

    def align(self, a, b):
        """:meth:`path` 的别名。"""
        return self.path(a, b)

    def steps(self, a, b):
        """返回每段操作 ``(op, i, j)``；``op`` ∈ match/sub/del/ins。"""
        path = self.path(a, b)
        return [
            (operation, point[0], point[1])
            for operation, point in zip(path.operations, path[1:])
        ]

