"""subblend 核心 API（仅标准库）。

合成模型
--------
- 画面为 H 行 W 列像素网格，像素为有限实数（灰度）或等长实数序列（RGB/RGBA）。
- 每个层级按 **premultiplied alpha** 的 over 算子，自低 z 向高 z 逐层合成。
  对不透明底（alpha_d = 1）：

      co = (as * Cs) + (1 - as) * cd

  即“预乘源色 + 剩余比例的目标色”，与逐层解析式逐像素一致。
- 所有写入矩形先与画面求交做边界裁剪，画面外部分被丢弃，绝不环绕。
- 描边/阴影按半径做盒状扩张，并从其覆盖区中剔除填充矩形，
  因此填充区逐像素保持“无描边/阴影”时的结果不变。

公开入口
--------
- ``SubBlend(w, h)``：指定画面尺寸。
- ``blend(frame, rect, color, alpha, *, z=0, stroke=None, shadow=None)``：
  单层混合（冒烟测试使用的基础签名），返回全新画面，不修改入参。
- ``composite(frame, layers)``（别名 ``compose`` / ``blend_layers``）：
  多层按 z 序合成；layer 可为 :class:`Layer`、dict 或 tuple。
- ``add_layer(...)`` + ``render(frame)``：有状态的多层用法。
- ``crop(rect)``：矩形与画面求交，返回裁剪后的 ``(x, y, w, h)`` 元组。

异常
----
- :class:`RectError`：非法矩形（不是 4 元素序列、含非整数/非有限值、宽高非正）。
- :class:`ZOrderError`：非法 z 序（z 非 int，或同批层级 z 重复）。
两者均为 ``ValueError`` 子类，既可区分又能被 ``except ValueError`` 捕获。
"""

import math
from numbers import Real

__all__ = ["SubBlend", "Layer", "RectError", "ZOrderError"]


class RectError(ValueError):
    """非法矩形：长度/类型/数值/宽高不合法。"""


class ZOrderError(ValueError):
    """非法 z 序：z 不是整数，或同一批层级中 z 重复。"""


def _is_real(v):
    """像素/参数可用的有限数值类型（排除 bool）。"""
    return isinstance(v, Real) and not isinstance(v, bool)


def _validate_rect(rect):
    """校验 ``(x, y, w, h)`` 像素矩形，返回整数四元组，否则抛 :class:`RectError`。"""
    if not isinstance(rect, (tuple, list)) or len(rect) != 4:
        raise RectError("rect must be a 4-element sequence (x, y, w, h): %r" % (rect,))
    x, y, w, h = rect
    for name, v in (("x", x), ("y", y), ("w", w), ("h", h)):
        if not isinstance(v, int) or isinstance(v, bool):
            raise RectError("rect.%s must be int, got %r" % (name, v))
    if w <= 0 or h <= 0:
        raise RectError("rect width/height must be positive, got w=%r h=%r" % (w, h))
    return x, y, w, h


def _check_alpha(a):
    if not _is_real(a) or not math.isfinite(a) or not (0.0 <= float(a) <= 1.0):
        raise ValueError("alpha must be a finite real number in [0, 1], got %r" % (a,))
    return float(a)


def _check_radius(r):
    if not isinstance(r, int) or isinstance(r, bool) or r < 0:
        raise ValueError("radius must be a non-negative int, got %r" % (r,))
    return r


def _check_offset(v, name):
    if not isinstance(v, int) or isinstance(v, bool):
        raise ValueError("%s must be int, got %r" % (name, v))
    return v


def _check_color(color, channels):
    """channels=0 表示灰度标量；否则为多通道序列。"""
    if channels == 0:
        if not _is_real(color) or not math.isfinite(color):
            raise ValueError("color must be a finite real number, got %r" % (color,))
        return float(color)
    if not isinstance(color, (tuple, list)) or len(color) != channels:
        raise ValueError("color must be a sequence of %d channels, got %r" % (channels, color))
    out = []
    for c in color:
        if not _is_real(c) or not math.isfinite(c):
            raise ValueError("color channel must be finite real, got %r" % (c,))
        out.append(float(c))
    return tuple(out)


class Layer:
    """一个字幕层级。

    参数
    ----
    rect: ``(x, y, w, h)`` 填充矩形（允许部分或全部在画面外，合成时裁剪）。
    color: 灰度实数或通道元组。
    alpha: ``[0, 1]`` 内的实数。
    z: 整数层级，越小越靠下；``None`` 表示按传入顺序自动分配。
    stroke: ``(color, radius)`` / ``(color, alpha, radius)`` 或等价 dict。
    shadow: ``(color, radius, dx, dy)`` / ``(color, alpha, radius, dx, dy)`` 或等价 dict。
    """

    def __init__(self, rect, color, alpha, z=None, *, stroke=None, shadow=None):
        self.rect = rect
        self.color = color
        self.alpha = alpha
        self.z = z
        self.stroke = stroke
        self.shadow = shadow


class SubBlend:
    def __init__(self, w, h):
        if not isinstance(w, int) or isinstance(w, bool) or not isinstance(h, int) \
                or isinstance(h, bool) or w <= 0 or h <= 0:
            raise ValueError("canvas width/height must be positive ints, got %r x %r" % (w, h))
        self.w = w
        self.h = h
        self._pending = []

    # ------------------------------------------------------------------ #
    # 基础校验与裁剪
    # ------------------------------------------------------------------ #
    def crop(self, rect):
        """将矩形与画面求交，返回裁剪后的 ``(x, y, w, h)`` 元组。

        完全在画面外时返回宽高为 0 的结果；非法矩形抛 :class:`RectError`。
        """
        x, y, w, h = _validate_rect(rect)
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(self.w, x + w)
        y1 = min(self.h, y + h)
        cw = x1 - x0
        ch = y1 - y0
        if cw < 0:
            cw = 0
        if ch < 0:
            ch = 0
        return (x0, y0, cw, ch)

    def _clip_box(self, x, y, w, h):
        """矩形与画面求交，返回半开区间 ``(x0, y0, x1, y1)``，无交集返回 ``None``。"""
        x0 = x if x > 0 else 0
        y0 = y if y > 0 else 0
        x1 = x + w
        y1 = y + h
        if x1 > self.w:
            x1 = self.w
        if y1 > self.h:
            y1 = self.h
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1, y1

    def _prepare(self, frame):
        """校验输入画面并复制为纯 float 的新画面，返回 ``(out, channels)``。

        channels=0 为灰度标量，否则为通道数。输入不被修改，NaN/Inf 抛 ValueError。
        """
        if not isinstance(frame, list) or len(frame) != self.h:
            raise ValueError("frame must be a list of %d rows, got %r" % (self.h, type(frame)))
        if self.h == 0 or self.w == 0:
            return [], 0
        first = frame[0]
        if not isinstance(first, list) or len(first) != self.w:
            raise ValueError("frame row 0 must be a list of %d pixels" % self.w)
        sample = first[0]
        scalar = _is_real(sample)
        out = []
        if scalar:
            for row in frame:
                if not isinstance(row, list) or len(row) != self.w:
                    raise ValueError("frame rows must all have width %d" % self.w)
                new_row = []
                for v in row:
                    if not _is_real(v) or not math.isfinite(v):
                        raise ValueError("frame pixel must be a finite real number, got %r" % (v,))
                    new_row.append(float(v))
                out.append(new_row)
            return out, 0
        # 多通道路径
        if not isinstance(sample, (tuple, list)) or len(sample) == 0:
            raise ValueError("frame pixels must be scalars or equal-length sequences")
        channels = len(sample)
        for row in frame:
            if not isinstance(row, list) or len(row) != self.w:
                raise ValueError("frame rows must all have width %d" % self.w)
            new_row = []
            for px in row:
                if not isinstance(px, (tuple, list)) or len(px) != channels:
                    raise ValueError("frame pixels must all have %d channels" % channels)
                new_px = []
                for v in px:
                    if not _is_real(v) or not math.isfinite(v):
                        raise ValueError("frame channel must be a finite real number, got %r" % (v,))
                    new_px.append(float(v))
                new_row.append(tuple(new_px))
            out.append(new_row)
        return out, channels

    # ------------------------------------------------------------------ #
    # 层级归一化
    # ------------------------------------------------------------------ #
    @staticmethod
    def _as_layer(spec):
        if isinstance(spec, Layer):
            return spec
        if isinstance(spec, dict):
            try:
                return Layer(
                    spec["rect"], spec["color"], spec["alpha"],
                    z=spec.get("z"),
                    stroke=spec.get("stroke"),
                    shadow=spec.get("shadow"),
                )
            except KeyError as exc:
                raise ValueError("layer dict missing required key %s" % exc) from None
        if isinstance(spec, (tuple, list)):
            if len(spec) == 3:
                rect, color, alpha = spec
                return Layer(rect, color, alpha)
            if len(spec) == 4:
                # 同时接受 (rect, color, alpha, z) 与 (z, rect, color, alpha)
                if isinstance(spec[0], int) and not isinstance(spec[0], bool) \
                        and isinstance(spec[1], (tuple, list)):
                    z, rect, color, alpha = spec
                else:
                    rect, color, alpha, z = spec
                return Layer(rect, color, alpha, z=z)
        raise ValueError("unsupported layer spec: %r" % (spec,))

    @staticmethod
    def _norm_stroke(spec, channels):
        if spec is None:
            return None
        if isinstance(spec, dict):
            color = spec["color"]
            radius = spec["radius"]
            alpha = spec.get("alpha", 1.0)
        elif isinstance(spec, (tuple, list)):
            if len(spec) == 2:
                color, radius = spec
                alpha = 1.0
            elif len(spec) == 3:
                color, alpha, radius = spec
            else:
                raise ValueError("stroke spec must be (color, radius) or (color, alpha, radius)")
        else:
            raise ValueError("unsupported stroke spec: %r" % (spec,))
        return (_check_color(color, channels), _check_alpha(alpha), _check_radius(radius))

    @staticmethod
    def _norm_shadow(spec, channels):
        if spec is None:
            return None
        if isinstance(spec, dict):
            color = spec["color"]
            radius = spec["radius"]
            dx = spec.get("dx", 0)
            dy = spec.get("dy", 0)
            alpha = spec.get("alpha", 1.0)
        elif isinstance(spec, (tuple, list)):
            if len(spec) == 4:
                color, radius, dx, dy = spec
                alpha = 1.0
            elif len(spec) == 5:
                color, alpha, radius, dx, dy = spec
            else:
                raise ValueError("shadow spec must be (color, radius, dx, dy) "
                                 "or (color, alpha, radius, dx, dy)")
        else:
            raise ValueError("unsupported shadow spec: %r" % (spec,))
        return (_check_color(color, channels), _check_alpha(alpha),
                _check_radius(radius), _check_offset(dx, "dx"), _check_offset(dy, "dy"))

    def _normalize_layers(self, layers, channels):
        if not isinstance(layers, (tuple, list)):
            raise ValueError("layers must be a list/tuple of layer specs")
        used = set()
        auto = 0
        normalized = []
        for spec in layers:
            layer = self._as_layer(spec)
            z = layer.z
            if z is None:
                while auto in used:
                    auto += 1
                z = auto
            else:
                if not isinstance(z, int) or isinstance(z, bool):
                    raise ZOrderError("layer z must be int, got %r" % (z,))
            if z in used:
                raise ZOrderError("duplicate layer z order: %r" % (z,))
            used.add(z)
            normalized.append((
                z,
                _validate_rect(layer.rect),
                _check_color(layer.color, channels),
                _check_alpha(layer.alpha),
                self._norm_stroke(layer.stroke, channels),
                self._norm_shadow(layer.shadow, channels),
            ))
        normalized.sort(key=lambda item: item[0])
        return normalized

    # ------------------------------------------------------------------ #
    # 像素内核（premultiplied over + 裁剪 + 填充区剔除）
    # ------------------------------------------------------------------ #
    @staticmethod
    def _apply_scalar(frame, box, color, alpha, skip):
        """在 ``box=(x0,y0,x1,y1)`` 上做 over；``skip`` 盒内像素保持不变。"""
        x0, y0, x1, y1 = box
        if alpha == 0.0:
            return
        if alpha == 1.0:
            c = color
            for y in range(y0, y1):
                row = frame[y]
                if skip is not None and skip[1] <= y < skip[3]:
                    sx0, _, sx1, _ = skip
                    for x in range(x0, min(x1, sx0)):
                        row[x] = c
                    for x in range(max(x0, sx1), x1):
                        row[x] = c
                else:
                    for x in range(x0, x1):
                        row[x] = c
            return
        premult = alpha * color          # 预乘源色 as * Cs
        one_minus = 1.0 - alpha
        for y in range(y0, y1):
            row = frame[y]
            if skip is not None and skip[1] <= y < skip[3]:
                sx0, _, sx1, _ = skip
                segments = ((x0, min(x1, sx0)), (max(x0, sx1), x1))
            else:
                segments = ((x0, x1),)
            for seg_x0, seg_x1 in segments:
                for x in range(seg_x0, seg_x1):
                    row[x] = premult + one_minus * row[x]

    @staticmethod
    def _apply_rgb(frame, box, color, alpha, skip):
        x0, y0, x1, y1 = box
        if alpha == 0.0:
            return
        if alpha == 1.0:
            c = tuple(color)
            for y in range(y0, y1):
                row = frame[y]
                if skip is not None and skip[1] <= y < skip[3]:
                    sx0, _, sx1, _ = skip
                    for x in range(x0, min(x1, sx0)):
                        row[x] = c
                    for x in range(max(x0, sx1), x1):
                        row[x] = c
                else:
                    for x in range(x0, x1):
                        row[x] = c
            return
        premult = tuple(alpha * c for c in color)
        one_minus = 1.0 - alpha
        for y in range(y0, y1):
            row = frame[y]
            if skip is not None and skip[1] <= y < skip[3]:
                sx0, _, sx1, _ = skip
                segments = ((x0, min(x1, sx0)), (max(x0, sx1), x1))
            else:
                segments = ((x0, x1),)
            for seg_x0, seg_x1 in segments:
                for x in range(seg_x0, seg_x1):
                    old = row[x]
                    row[x] = tuple(premult[k] + one_minus * old[k] for k in range(len(old)))

    def _paint_layer(self, frame, rect, color, alpha, stroke, shadow, channels):
        x, y, w, h = rect
        fill_box = self._clip_box(x, y, w, h)
        apply_kernel = self._apply_rgb if channels else self._apply_scalar

        # 1) 阴影：按半径扩张后按 (dx, dy) 偏移，剔除填充区
        if shadow is not None:
            sh_color, sh_alpha, sh_r, dx, dy = shadow
            sh_box = self._clip_box(x - sh_r + dx, y - sh_r + dy,
                                    w + 2 * sh_r, h + 2 * sh_r)
            if sh_box is not None:
                apply_kernel(frame, sh_box, sh_color, sh_alpha, fill_box)

        # 2) 描边：按半径扩张，剔除填充区
        if stroke is not None:
            st_color, st_alpha, st_r = stroke
            st_box = self._clip_box(x - st_r, y - st_r, w + 2 * st_r, h + 2 * st_r)
            if st_box is not None:
                apply_kernel(frame, st_box, st_color, st_alpha, fill_box)

        # 3) 填充：最上层，只写填充矩形自身
        if fill_box is not None and alpha != 0.0:
            apply_kernel(frame, fill_box, color, alpha, None)

    # ------------------------------------------------------------------ #
    # 公开合成入口
    # ------------------------------------------------------------------ #
    def blend(self, frame, rect, color, alpha, *, z=0, stroke=None, shadow=None):
        """单层混合，返回新画面（输入不被修改）。

        可选关键字 ``z`` / ``stroke`` / ``shadow`` 用于带装饰的单层合成；
        多层场景请用 :meth:`composite`。
        """
        return self.composite(
            frame,
            [Layer(rect, color, alpha, z=z, stroke=stroke, shadow=shadow)],
        )

    def composite(self, frame, layers):
        """按 z 序（小 z 在下，大 z 在上）逐层预乘 alpha 合成，返回新画面。"""
        out, channels = self._prepare(frame)
        normalized = self._normalize_layers(layers, channels)
        for _z, rect, color, layer_alpha, stroke, shadow in normalized:
            self._paint_layer(frame=out, rect=rect, color=color, alpha=layer_alpha,
                              stroke=stroke, shadow=shadow, channels=channels)
        return out

    # 语义别名，便于不同调用习惯
    compose = composite
    blend_layers = composite

    def add_layer(self, *args, **kwargs):
        """缓存层级，供后续 :meth:`render` 统一合成。"""
        if len(args) == 1 and not kwargs:
            arg = args[0]
            self._pending.append(arg if isinstance(arg, Layer) else self._as_layer(arg))
        else:
            self._pending.append(Layer(*args, **kwargs))
        return self

    def render(self, frame, layers=None):
        """合成缓存层级（或显式传入的 layers）。"""
        if layers is None:
            layers = self._pending
        return self.composite(frame, layers)

    def reset(self):
        """清空 :meth:`add_layer` 缓存的层级。"""
        self._pending = []
        return self
