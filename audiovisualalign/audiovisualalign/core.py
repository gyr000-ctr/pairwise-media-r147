"""audiovisualalign 核心 API（初始未实现，仅标准库）。"""


class AvAlign:
    def __init__(self, fps, cap):
        """构造"""
        raise NotImplementedError

    def delay(self, video, audio):
        """延迟"""
        raise NotImplementedError

    def align(self, video, audio):
        """对齐"""
        raise NotImplementedError
