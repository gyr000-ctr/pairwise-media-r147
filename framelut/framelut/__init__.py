"""framelut：帧查找表（块索引 + 块内有序表 + 双端定位 + 区间扫描）。

公开入口：

* :class:`FrameLut` —— 帧查找表；
* 异常层次 :class:`FrameLutError` 及其子类
  :class:`InvalidTimestampError`、:class:`EmptyFrameTableError`、
  :class:`InvalidKeysError`、:class:`InvalidBlockSizeError`、
  :class:`InvalidFrameIndexError`。

仅依赖 Python 标准库。
"""

from .core import (
    EmptyFrameTableError,
    FrameLut,
    FrameLutError,
    InvalidBlockSizeError,
    InvalidFrameIndexError,
    InvalidKeysError,
    InvalidTimestampError,
)

__all__ = [
    "FrameLut",
    "FrameLutError",
    "InvalidTimestampError",
    "EmptyFrameTableError",
    "InvalidKeysError",
    "InvalidBlockSizeError",
    "InvalidFrameIndexError",
]
