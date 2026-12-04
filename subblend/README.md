# subblend

## 题面（可直接粘贴）

字幕混合（多层 z 序 + 预乘 alpha + 描边阴影）。约束：必须按 z 序逐层合成预乘 alpha 并做边界裁剪，合成结果与逐层解析式 ≤1e-9；超出画面的部分必须被裁剪而非环绕（可测）；描边与阴影必须按偏移半径扩展且不改变填充区（逐像素可测）；alpha 为 0 时输出等于原图（≤1e-12）；alpha 为 1 时输出等于顶层色（≤1e-12）；1 万像素 × 8 层不超过 600 ms；非法矩形与非法 z 序可区分报错。 工作目录为仓库内的 subblend/。 验收：cd subblend && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd subblend && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
