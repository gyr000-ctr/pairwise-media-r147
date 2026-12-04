"""音画对齐核心 API（仅标准库）。

视觉流 ``video`` 与音频流 ``audio`` 共用同一时间栅格：第 ``i`` 个采样的
时间为 ``i / fps`` 秒。非零元素即标记（视觉闪光 / 音频脉冲）。

- :meth:`AvAlign.delay`  分别检测视觉与音频标记，配对后求解相对延迟（毫秒）。
- :meth:`AvAlign.align`  按整数采样偏移平移音频，使对齐后标记时间差精确为 0。
- :meth:`AvAlign.markers` 返回检测到的标记配对。

延迟超过构造时给定的上限会拒绝并抛出 :class:`CapError`，异常与
:meth:`AvAlign.exceeded` 均携带/暴露实测延迟值。非法标记（无标记、数量
不匹配等）抛出与上限错误可区分的 :class:`MarkerError`。
"""

__all__ = ["AvAlign", "MarkerError", "CapError"]


class MarkerError(ValueError):
    """非法视觉/音频标记（无标记、数量不匹配、含 NaN 等）。"""


class CapError(ValueError):
    """实测延迟超过允许上限。"""

    def __init__(self, message, measured, cap):
        super().__init__(message)
        #: 实测延迟（毫秒）
        self.measured = measured
        #: 被违反的上限（毫秒）
        self.cap = cap


class AvAlign:
    def __init__(self, fps, cap):
        """音画对齐器。

        :param fps: 帧率（帧/秒），必须为正数。
        :param cap: 允许的相对延迟上限（毫秒），必须为正数。
        """
        if not isinstance(fps, (int, float)) or isinstance(fps, bool):
            raise ValueError("fps 必须为数值")
        if not isinstance(cap, (int, float)) or isinstance(cap, bool):
            raise ValueError("cap 必须为数值")
        if fps != fps or fps <= 0:
            raise ValueError("fps 必须为正数")
        if cap != cap or cap <= 0:
            raise ValueError("cap 必须为正数")
        self._fps = float(fps)
        self._cap = float(cap)
        self._exceeded = False
        self._measured = None

    # ------------------------------------------------------------------ #
    # 访问器
    # ------------------------------------------------------------------ #
    def fps(self):
        """返回帧率（帧/秒）。"""
        return self._fps

    def cap(self):
        """返回延迟上限（毫秒）。"""
        return self._cap

    def exceeded(self):
        """最近一次计算的实测延迟是否超过上限。"""
        return self._exceeded

    def measured(self):
        """最近一次计算得到的实测延迟（毫秒），尚未计算时为 ``None``。"""
        return self._measured

    # ------------------------------------------------------------------ #
    # 内部：标记检测（视觉、音频分别检测）
    # ------------------------------------------------------------------ #
    @staticmethod
    def _detect(stream, kind):
        if not isinstance(stream, (list, tuple)):
            raise ValueError("%s 流必须为列表" % kind)
        markers = []
        append = markers.append
        for i, value in enumerate(stream):
            # bool 是 int 子类，True/False 作为标记标志语义明确，予以接受
            if not isinstance(value, (int, float)):
                raise MarkerError("%s 标记必须为数值（位置 %d）" % (kind, i))
            # NaN 不允许作为标记值
            if value != value:
                raise MarkerError("%s 标记含 NaN（位置 %d）" % (kind, i))
            if value != 0:
                append(i)
        return markers

    def _pairs(self, video, audio):
        visual = self._detect(video, "视觉")
        audible = self._detect(audio, "音频")
        if not visual:
            raise MarkerError("视觉流中未检测到标记")
        if not audible:
            raise MarkerError("音频流中未检测到标记")
        if len(visual) != len(audible):
            raise MarkerError(
                "标记数量不匹配：视觉 %d 个，音频 %d 个"
                % (len(visual), len(audible))
            )
        return list(zip(visual, audible))

    # ------------------------------------------------------------------ #
    # 延迟求解
    # ------------------------------------------------------------------ #
    def _compute(self, video, audio):
        pairs = self._pairs(video, audio)
        # 纯整数累加，最后只做一次浮点除法 => 与解析式误差为 0
        total = 0
        for vi, ai in pairs:
            total += ai - vi
        mean_offset = total / len(pairs)
        delay_ms = mean_offset * (1000.0 / self._fps)
        self._measured = delay_ms
        self._exceeded = abs(delay_ms) > self._cap
        return delay_ms, pairs, mean_offset

    def delay(self, video, audio):
        """返回音频相对视觉的延迟（毫秒）。

        解析式：``mean(audio_idx - video_idx) / fps * 1000``。
        计算结果同时记录在 :meth:`measured`，是否超上限见 :meth:`exceeded`。
        """
        delay_ms, _, _ = self._compute(video, audio)
        return delay_ms

    def markers(self, video, audio):
        """返回标记配对列表 ``[(视觉索引, 音频索引), ...]``。"""
        return self._pairs(video, audio)

    def align(self, video, audio):
        """返回平移后的音频流（新列表，不修改入参）。

        平移量为配对标记平均偏移的最近整数采样数，使对齐后标记时间差
        精确为 0（常偏移场景下严格为 0，无浮点参与）。超过延迟上限时
        抛出 :class:`CapError` 并携带实测值。
        """
        delay_ms, pairs, mean_offset = self._compute(video, audio)
        if self._exceeded:
            raise CapError(
                "实测延迟 %.9g ms 超过上限 %.9g ms" % (delay_ms, self._cap),
                delay_ms,
                self._cap,
            )
        # 最近整数偏移：偏移恒定时即该恒定值，标记时间差严格为 0
        shift = int(round(mean_offset))
        n = len(audio)
        if shift == 0:
            return [float(x) for x in audio]
        shifted = [0.0] * n
        if shift > 0:
            # 音频滞后（标记索引更大）：向左平移 shift 个采样，右端补零，
            # 使音频标记 ai 落到 ai - shift（恒定偏移下即视觉标记位置）
            shifted[: n - shift] = [float(x) for x in audio[shift:]]
        else:
            # 音频超前：向右平移 -shift 个采样，左端补零
            k = -shift
            shifted[k:] = [float(x) for x in audio[: n - k]]
        return shifted
