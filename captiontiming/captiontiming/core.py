"""captiontiming 核心 API（初始未实现，仅标准库）。"""


class CaptionTiming:
    def __init__(self, min_dur):
        """构造"""
        raise NotImplementedError

    def add(self, s, e, text):
        """加字幕"""
        raise NotImplementedError

    def at(self, t):
        """查询"""
        raise NotImplementedError
