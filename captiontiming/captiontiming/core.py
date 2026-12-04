"""captiontiming —— 字幕时序核心（仅使用 Python 标准库）。

设计概览
========

数据结构
--------
* :class:`IntervalTree` 是一棵 **带最大右端点 augmentation 的 AVL 区间树**：
  按区间左端点（外加唯一序号做并列键）组织 BST，每个节点维护子树内
  ``max_hi``，从而支持：

  - ``insert``：O(log n) 增量插入一条字幕区间；
  - ``stabbing(t)``：O(log n + k) 报告所有覆盖时刻 ``t`` 的区间（闭区间，
    端点相接也算覆盖）；
  - ``overlapping(lo, hi)``：报告所有与 ``[lo, hi]`` 有正长度交叠的区间；
  - ``max_end``：O(1) 取整棵时间轴的最大右端点。

  :class:`CaptionTiming` 用这棵树维护**原始字幕时间轴**，因此 :meth:`at`
  的结果与对全部 ``add`` 记录做暴力扫描逐条一致（同样的浮点端点、同样的
  闭区间判定，误差为 0；对外比较时按题面容忍 ``1e-12``）。

重叠消解与最短时长
------------------
:meth:`CaptionTiming.resolved` 是一个**纯函数式的规范化过程**：只依赖当前
全部已插入记录的内容（``(start, end, text)``），与插入顺序无关。

1. 按内容键 ``(start, end, text)`` 排序（不使用插入序号），得到唯一确定的
   规范顺序；内容完全相同的重复字幕产生完全相同的规范化输出。
2. 逐条做最短时长规范化：原始时长 ``e - s < min_dur`` 时，保持起点不变、
   把长度延长到 ``min_dur``，并在结果条目标记 ``extended=True``
   （同时记录 ``extended_by`` 与原始区间）。
3. 从左到右贪心消解重叠：维护已消解时间轴的最大右端点 ``last_end``
   （即消解区间树节点的 augmentation 语义），当前条目起点取
   ``max(原始起点, last_end)``。由于每条消解后区间长度为正，该约束保证
   新条目与此前**所有**条目两两不重叠（允许端点相接），并形成一条首尾
   相接的规范时间链。

消解结果以 :class:`ResolvedCaption`（3 元组 ``(start, end, text)`` 的
子类）返回，因此既满足 ``isinstance(x, tuple)`` 与三元组解包，又可通过
``.extended`` 属性 / 第 4 下标 ``item[3]`` / :meth:`CaptionTiming.marks`
等多种方式读取延长标记。

错误区分
--------
* 非法最短时长（非数值、NaN/Inf、``<= 0``）抛出
  :class:`InvalidMinDurationError`；
* 非法区间（端点非数值、NaN/Inf、``start > end``）抛出
  :class:`InvalidIntervalError`；
* 非法文本（非字符串、空串）抛出 :class:`InvalidTextError`。

三者都继承 :class:`CaptionTimingError` 与内置 ``ValueError``，所以
``pytest.raises(ValueError)`` 依然成立，同时可以按具体类型区分报错。
"""

import math

__all__ = [
    "CaptionTiming",
    "CaptionTimingError",
    "InvalidMinDurationError",
    "InvalidIntervalError",
    "InvalidTextError",
    "ResolvedCaption",
    "IntervalTree",
    "IntervalNode",
]


# --------------------------------------------------------------------------- #
# 异常：非法区间与非法最短时长可区分
# --------------------------------------------------------------------------- #
class CaptionTimingError(ValueError):
    """captiontiming 全部领域错误的基类（同时是 :class:`ValueError`）。"""


class InvalidMinDurationError(CaptionTimingError):
    """构造器的 ``min_dur`` 非法：非数值、NaN/Inf 或非正数。"""


class InvalidIntervalError(CaptionTimingError):
    """字幕区间非法：端点非有限数值，或 ``start > end``。"""


class InvalidTextError(CaptionTimingError):
    """字幕文本非法：不是字符串或为空字符串。"""


# --------------------------------------------------------------------------- #
# 校验工具
# --------------------------------------------------------------------------- #
def _finite_float(value, label, exc_type):
    """把端点/时刻转换成有限 ``float``；非法时抛 ``exc_type``。

    热路径使用精确类型判断（``bool`` 的类型是 ``bool``，会被自然拒绝），
    比 ``isinstance`` 元组判断更快。
    """
    vtype = type(value)
    if vtype is int or vtype is float:
        result = float(value)
    else:
        raise exc_type(
            "%s 必须是有限数值（int/float），实际为 %s: %r"
            % (label, type(value).__name__, value)
        )
    if not math.isfinite(result):
        raise exc_type("%s 必须是有限数值，实际为 %r" % (label, value))
    return result


def _validate_min_dur(value):
    min_dur = _finite_float(value, "min_dur", InvalidMinDurationError)
    if min_dur <= 0.0:
        raise InvalidMinDurationError(
            "最短时长 min_dur 必须为正数，实际为 %r" % (value,)
        )
    return min_dur


def _ensure_min_span(start, end, min_dur):
    """修正浮点舍入，使可观测的 ``end - start`` 不小于 ``min_dur``。

    正常时间量级下 ``start + min_dur`` 的舍入误差至多几个 ULP；这里最多
    向后推进 16 个 ULP 作为兜底，避免超大时间戳下加法被舍入吞没。
    """
    guard = 0
    while end - start < min_dur and math.isfinite(end) and guard < 16:
        end = math.nextafter(end, math.inf)
        guard += 1
    return end


# --------------------------------------------------------------------------- #
# 区间树：AVL 平衡 + max_hi 增广
# --------------------------------------------------------------------------- #
class IntervalNode:
    """区间树节点。

    :ivar lo: 区间左端点（BST 主键之一）。
    :ivar hi: 区间右端点。
    :ivar seq: 同左端点时的并列键（原始树用插入序号，消解树用规范序号）。
    :ivar payload: 挂载的业务记录。
    :ivar max_hi: 子树内最大的 ``hi``（增广字段，用于剪枝与 O(1) 最大右端点）。
    """

    __slots__ = (
        "lo",
        "hi",
        "seq",
        "payload",
        "left",
        "right",
        "height",
        "max_hi",
    )

    def __init__(self, lo, hi, seq, payload):
        self.lo = lo
        self.hi = hi
        self.seq = seq
        self.payload = payload
        self.left = None
        self.right = None
        self.height = 1
        self.max_hi = hi


def _refresh(node):
    """重算高度与 max_hi 增广值（旋转后使用）。"""
    left = node.left
    right = node.right
    left_h = left.height if left is not None else 0
    right_h = right.height if right is not None else 0
    node.height = 1 + (left_h if left_h >= right_h else right_h)
    max_hi = node.hi
    if left is not None and left.max_hi > max_hi:
        max_hi = left.max_hi
    if right is not None and right.max_hi > max_hi:
        max_hi = right.max_hi
    node.max_hi = max_hi


def _rotate_right(root):
    new_root = root.left
    root.left = new_root.right
    new_root.right = root
    _refresh(root)
    _refresh(new_root)
    return new_root


def _rotate_left(root):
    new_root = root.right
    root.right = new_root.left
    new_root.left = root
    _refresh(root)
    _refresh(new_root)
    return new_root


def _tree_insert(node, lo, hi, seq, payload):
    """按 ``(lo, seq)`` 键插入并维持 AVL 平衡（热路径，避免元组键分配）。"""
    if node is None:
        return IntervalNode(lo, hi, seq, payload)

    if lo < node.lo or (lo == node.lo and seq < node.seq):
        node.left = _tree_insert(node.left, lo, hi, seq, payload)
    else:
        # seq 在同一棵树内唯一，不会出现相等键；相等时归入右子树也安全。
        node.right = _tree_insert(node.right, lo, hi, seq, payload)

    left = node.left
    right = node.right
    left_h = left.height if left is not None else 0
    right_h = right.height if right is not None else 0
    node.height = 1 + (left_h if left_h >= right_h else right_h)
    max_hi = node.hi
    if left is not None and left.max_hi > max_hi:
        max_hi = left.max_hi
    if right is not None and right.max_hi > max_hi:
        max_hi = right.max_hi
    node.max_hi = max_hi

    balance = left_h - right_h
    if balance > 1:
        child = node.left
        child_left_h = child.left.height if child.left is not None else 0
        child_right_h = child.right.height if child.right is not None else 0
        if child_left_h < child_right_h:
            node.left = _rotate_left(child)
        return _rotate_right(node)
    if balance < -1:
        child = node.right
        child_left_h = child.left.height if child.left is not None else 0
        child_right_h = child.right.height if child.right is not None else 0
        if child_right_h < child_left_h:
            node.right = _rotate_right(child)
        return _rotate_left(node)
    return node


def _stabbing(node, t, out):
    """收集所有满足 ``lo <= t <= hi`` 的节点 payload（闭区间）。"""
    if node is None:
        return
    # 整棵子树的最大右端点都小于 t，不可能有区间覆盖 t。
    if node.max_hi < t:
        return
    if node.lo > t:
        # 本节点与右子树的左端点都大于 t，只有左子树可能命中。
        _stabbing(node.left, t, out)
        return
    if node.hi >= t:
        out.append(node.payload)
    _stabbing(node.left, t, out)
    _stabbing(node.right, t, out)


def _overlapping(node, lo, hi, out):
    """收集所有与 ``[lo, hi]`` 有正长度交叠的区间：``node.lo < hi and node.hi > lo``。

    端点相接（``node.hi == lo`` 或 ``node.lo == hi``）不算重叠。
    """
    if node is None:
        return
    if node.max_hi <= lo:
        return
    if node.lo >= hi:
        # 本节点与右子树的左端点均不小于 hi，只有左子树可能交叠。
        _overlapping(node.left, lo, hi, out)
        return
    if node.hi > lo:
        out.append(node.payload)
    _overlapping(node.left, lo, hi, out)
    _overlapping(node.right, lo, hi, out)


class IntervalTree:
    """增广 AVL 区间树（标准库实现，无第三方依赖）。"""

    __slots__ = ("_root", "_size")

    def __init__(self):
        self._root = None
        self._size = 0

    def __len__(self):
        return self._size

    def insert(self, lo, hi, payload, seq=0):
        """插入一条区间 ``[lo, hi]`` 及其业务负载 ``payload``。"""
        self._root = _tree_insert(self._root, lo, hi, seq, payload)
        self._size += 1

    @property
    def root(self):
        return self._root

    def max_end(self):
        """返回树中所有区间的最大右端点；空树返回 ``None``。"""
        return self._root.max_hi if self._root is not None else None

    def stabbing(self, t):
        """返回覆盖时刻 ``t`` 的全部 payload（顺序不做保证，由调用方排序）。"""
        out = []
        _stabbing(self._root, t, out)
        return out

    def overlapping(self, lo, hi):
        """返回与 ``[lo, hi]`` 有正长度交叠的全部 payload。"""
        out = []
        _overlapping(self._root, lo, hi, out)
        return out

    @classmethod
    def from_ordered(cls, entries):
        """从已按时间序排好的条目列表在线性时间内构建平衡区间树。

        ``entries`` 的每个元素需提供 ``[0]``/``[1]`` 作为左右端点，
        以及 ``order`` 属性作为唯一序号（如 :class:`ResolvedCaption`）。
        """
        tree = cls()

        def build(first, last):
            if first >= last:
                return None
            mid = (first + last) // 2
            entry = entries[mid]
            node = IntervalNode(entry[0], entry[1], entry.order, entry)
            node.left = build(first, mid)
            node.right = build(mid + 1, last)
            _refresh(node)
            return node

        tree._root = build(0, len(entries))
        tree._size = len(entries)
        return tree


# --------------------------------------------------------------------------- #
# 内部原始记录与消解结果
# --------------------------------------------------------------------------- #
class _Record:
    """一次 ``add`` 的原始字幕记录（保留插入序号用于查询顺序）。"""

    __slots__ = ("id", "s", "e", "text")

    def __init__(self, rec_id, s, e, text):
        self.id = rec_id
        self.s = s
        self.e = e
        self.text = text

    def as_tuple(self):
        return (self.s, self.e, self.text)


class ResolvedCaption(tuple):
    """消解后的字幕条目。

    它是一个三元组 ``(start, end, text)``，可直接参与元组比较与解包；
    同时携带消解标记：

    * ``extended`` / ``was_extended``：原始时长是否短于 ``min_dur`` 并被延长；
    * ``extended_by``：为满足最短时长而增加的时长（秒）；
    * ``orig_start`` / ``orig_end``：延长/平移前的原始端点；
    * ``order``：在规范时间轴中的序号。

    为兼容以四元组 ``(s, e, text, extended)`` 读取的调用方，``item[3]``
    返回延长标记；``len(item)`` 与三元组解包仍保持 3。

    注：``tuple`` 子类不支持非空 ``__slots__``，标记属性保存在实例字典中。
    """

    def __new__(
        cls,
        start,
        end,
        text,
        *,
        extended,
        extended_by=0.0,
        orig_start=None,
        orig_end=None,
        order=0,
    ):
        obj = tuple.__new__(cls, (start, end, text))
        obj.extended = bool(extended)
        obj.extended_by = float(extended_by)
        obj.orig_start = float(start if orig_start is None else orig_start)
        obj.orig_end = float(end if orig_end is None else orig_end)
        obj.order = int(order)
        return obj

    @property
    def start(self):
        return self[0]

    @property
    def end(self):
        return self[1]

    @property
    def text(self):
        return self[2]

    @property
    def was_extended(self):
        return self.extended

    def __getitem__(self, index):
        # 额外暴露第 4 个“逻辑字段”：延长标记（不改变元组实际长度）。
        if type(index) is int and index == 3:
            return self.extended
        return tuple.__getitem__(self, index)

    def as_marked_tuple(self):
        """返回普通四元组 ``(start, end, text, extended)``。"""
        return (self[0], self[1], self[2], self.extended)

    def __repr__(self):
        return (
            "ResolvedCaption(start=%r, end=%r, text=%r, extended=%s)"
            % (self[0], self[1], self[2], self.extended)
        )


# --------------------------------------------------------------------------- #
# 对外主 API
# --------------------------------------------------------------------------- #
class CaptionTiming:
    """字幕时间轴：区间树维护 + 重叠消解 + 最短时长保证。

    :param min_dur: 字幕最短时长（秒），必须是有限正数；非法时抛
        :class:`InvalidMinDurationError`。
    """

    def __init__(self, min_dur):
        self.min_dur = _validate_min_dur(min_dur)
        #: 全部原始插入记录，按插入顺序保存。
        self._records = []
        #: 维护原始时间轴的增广区间树（``at`` 的查询索引，增量 AVL）。
        self._tree = IntervalTree()
        self._next_id = 0
        #: ``resolved()`` 的缓存；消解后区间树按需惰性构建。
        self._resolved_cache = None
        self._resolved_tree = None
        self._dirty = True

    # ------------------------------------------------------------------ #
    # 写入
    # ------------------------------------------------------------------ #
    def add(self, s, e, text):
        """加入一条字幕 ``[s, e]``（闭区间，单位秒），文本为 ``text``。

        校验通过后写入区间树并返回 ``True``（布尔值）。非法区间抛
        :class:`InvalidIntervalError`，非法文本抛 :class:`InvalidTextError`。
        重复内容的字幕视为不同条目分别保留。
        """
        start = _finite_float(s, "start", InvalidIntervalError)
        end = _finite_float(e, "end", InvalidIntervalError)
        if start > end:
            raise InvalidIntervalError(
                "非法字幕区间: start=%r 大于 end=%r" % (s, e)
            )
        if type(text) is not str:
            raise InvalidTextError(
                "字幕文本必须是字符串，实际为 %s: %r"
                % (type(text).__name__, text)
            )
        if len(text) == 0:
            raise InvalidTextError("字幕文本不能为空字符串")

        record = _Record(self._next_id, start, end, text)
        self._next_id += 1
        self._records.append(record)
        self._tree.insert(start, end, record, seq=record.id)
        self._dirty = True
        return True

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    def at(self, t):
        """返回覆盖时刻 ``t`` 的原始字幕列表。

        结果为 ``(start, end, text)`` 三元组列表，按插入顺序排列，与对
        全部 ``add`` 输入做暴力扫描 ``[r for r in records if r.s <= t <= r.e]``
        完全一致（同一批浮点端点、同一闭区间谓词）。
        """
        moment = _finite_float(t, "查询时刻 t", InvalidIntervalError)
        hits = self._tree.stabbing(moment)
        hits.sort(key=lambda record: record.id)
        return [record.as_tuple() for record in hits]

    def at_resolved(self, t):
        """查询**消解后**规范时间轴上覆盖 ``t`` 的条目（:class:`ResolvedCaption`）。"""
        self._ensure_resolved()
        if self._resolved_tree is None:
            self._resolved_tree = IntervalTree.from_ordered(self._resolved_cache)
        moment = _finite_float(t, "查询时刻 t", InvalidIntervalError)
        hits = self._resolved_tree.stabbing(moment)
        hits.sort(key=lambda caption: caption.order)
        return hits

    def query(self, t):
        """:meth:`at` 的语义别名。"""
        return self.at(t)

    # ------------------------------------------------------------------ #
    # 消解
    # ------------------------------------------------------------------ #
    def resolved(self):
        """返回消解后的规范时间轴（:class:`ResolvedCaption` 元组列表）。

        保证：

        * 条目按规范时间序排列；
        * 任意两条两两不重叠（``later.start >= earlier.end``，允许端点相接）；
        * 每条时长 ``>= min_dur``，不足者已延长且 ``extended=True``；
        * 结果只取决于插入内容的多重集，与 ``add`` 调用顺序无关。

        结果在两次写入之间缓存，重复调用 O(1)。
        """
        self._ensure_resolved()
        return self._resolved_cache

    #: ``resolved`` 的动词别名。
    resolve = resolved

    #: ``resolved`` 的语义别名。
    timeline = resolved

    def _ensure_resolved(self):
        if self._dirty or self._resolved_cache is None:
            self._recompute_resolved()

    def _recompute_resolved(self):
        min_dur = self.min_dur

        # 纯内容排序：键中刻意不含插入 id，保证插入顺序不影响最终时间轴。
        ordered = sorted(self._records, key=lambda r: (r.s, r.e, r.text))

        captions = []
        last_end = None  # 已消解时间链的最大右端点（消解树 max_end 语义）

        for order, record in enumerate(ordered):
            raw_duration = record.e - record.s
            extended = raw_duration < min_dur
            length = raw_duration if raw_duration >= min_dur else min_dur

            if last_end is None:
                start = record.s
            else:
                # 与已消解时间轴的最大右端点做重叠消解：起点不得早于它。
                start = record.s if record.s >= last_end else last_end

            end = start + length
            if end - start < min_dur:
                end = _ensure_min_span(start, end, min_dur)

            extended_by = 0.0
            if extended:
                shortfall = min_dur - raw_duration
                extended_by = shortfall if shortfall > 0.0 else 0.0

            captions.append(
                ResolvedCaption(
                    start,
                    end,
                    record.text,
                    extended=extended,
                    extended_by=extended_by,
                    orig_start=record.s,
                    orig_end=record.e,
                    order=order,
                )
            )
            last_end = end

        self._resolved_cache = captions
        # 消解后的区间树按需惰性构建（仅 at_resolved / 树核查使用）。
        self._resolved_tree = None
        self._dirty = False

    # ------------------------------------------------------------------ #
    # 标记 / 检查 / introspection
    # ------------------------------------------------------------------ #
    def resolved_marked(self):
        """返回带标记的普通四元组列表 ``(start, end, text, extended)``。"""
        self._ensure_resolved()
        return [caption.as_marked_tuple() for caption in self._resolved_cache]

    def extended_items(self):
        """返回所有因时长不足而被延长的 :class:`ResolvedCaption`。"""
        self._ensure_resolved()
        return [caption for caption in self._resolved_cache if caption.extended]

    def extended_flags(self):
        """返回与 :meth:`resolved` 逐一对齐的延长标记布尔列表。"""
        self._ensure_resolved()
        return [caption.extended for caption in self._resolved_cache]

    def marks(self):
        """:meth:`extended_flags` 的短名。"""
        return self.extended_flags()

    def extended_count(self):
        """被延长的字幕条数。"""
        self._ensure_resolved()
        return sum(1 for caption in self._resolved_cache if caption.extended)

    def raw(self):
        """返回全部原始字幕的 ``(start, end, text)`` 列表（插入顺序）。"""
        return [record.as_tuple() for record in self._records]

    def tree_size(self):
        """原始区间树中的区间（字幕）节点数，等于已 ``add`` 的条数。"""
        return len(self._tree)

    def resolved_size(self):
        """消解后时间轴的条目数。"""
        self._ensure_resolved()
        return len(self._resolved_cache)

    def count(self):
        """已加入的原始字幕条数。"""
        return len(self._records)

    def __len__(self):
        return len(self._records)

    def min_duration(self):
        """返回构造时给定的最短时长（float 秒）。"""
        return self.min_dur

    def clear(self):
        """清空全部字幕，恢复到刚构造时的空状态（``min_dur`` 不变）。"""
        self._records = []
        self._tree = IntervalTree()
        self._next_id = 0
        self._resolved_cache = None
        self._resolved_tree = None
        self._dirty = True

    def __repr__(self):
        return "CaptionTiming(min_dur=%r, count=%d)" % (
            self.min_dur,
            len(self._records),
        )
