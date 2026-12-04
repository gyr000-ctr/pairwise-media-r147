# audioeventalign

## 题面（可直接粘贴）

事件对齐（事件序列匹配 + 编辑距离 + 时间规整）。约束：必须用带时间规整的编辑距离对齐两段事件序列，对齐代价与动态规划全表 ≤1e-12；代价必须满足三角不等式（逐组可测）；空序列必须给出可辨识的代价（可测）；对齐路径必须单调且不回头（逐段可测）；1 万事件不超过 800 ms；非法事件表与非法代价函数可区分报错。 工作目录为仓库内的 audioeventalign/。 验收：cd audioeventalign && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audioeventalign && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
