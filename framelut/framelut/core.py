"""framelut 核心 API（初始未实现，仅标准库）。"""


class FrameLut:
    def __init__(self, block):
        """构造"""
        raise NotImplementedError

    def build(self, stamps, keys):
        """建表"""
        raise NotImplementedError

    def find(self, t):
        """正向查找"""
        raise NotImplementedError

    def rfind(self, t):
        """反向查找"""
        raise NotImplementedError

    def keyframe(self, i):
        """关键帧回溯"""
        raise NotImplementedError

    def range_frames(self, lo, hi):
        """区间查询"""
        raise NotImplementedError

    def insert(self, t, key):
        """增量插入"""
        raise NotImplementedError

    def clamped(self):
        """是否钳制"""
        raise NotImplementedError

    def count(self):
        """帧数"""
        raise NotImplementedError

    def dirty_blocks(self):
        """改动块数"""
        raise NotImplementedError
