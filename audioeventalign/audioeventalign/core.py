"""audioeventalign 核心 API（初始未实现，仅标准库）。"""


class EventAlign:
    def __init__(self, ins, dele, sub):
        """构造"""
        raise NotImplementedError

    def cost(self, a, b):
        """代价"""
        raise NotImplementedError

    def path(self, a, b):
        """对齐路径"""
        raise NotImplementedError
