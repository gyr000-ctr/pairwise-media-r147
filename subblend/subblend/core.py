"""subblend 核心 API（初始未实现，仅标准库）。"""


class SubBlend:
    def __init__(self, w, h):
        """构造"""
        raise NotImplementedError

    def blend(self, frame, rect, color, alpha):
        """混合"""
        raise NotImplementedError

    def crop(self, rect):
        """裁剪"""
        raise NotImplementedError
