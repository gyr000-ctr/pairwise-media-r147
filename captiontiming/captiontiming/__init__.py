"""captiontiming 包：字幕时序（区间树 + 重叠消解 + 最短时长）。"""

from .core import (
    CaptionTiming,
    CaptionTimingError,
    InvalidIntervalError,
    InvalidMinDurationError,
    InvalidTextError,
    IntervalTree,
    ResolvedCaption,
)

__all__ = [
    "CaptionTiming",
    "CaptionTimingError",
    "InvalidMinDurationError",
    "InvalidIntervalError",
    "InvalidTextError",
    "ResolvedCaption",
    "IntervalTree",
]
