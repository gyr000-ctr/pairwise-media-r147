# audiovisualalign

## 题面（可直接粘贴）

音画对齐（视觉标记检测 + 音频标记检测 + 延迟求解）。约束：必须分别检测视觉与音频标记并求相对延迟，延迟与解析式 ≤1e-9；对齐后标记时间差必须为 0（≤1e-9）；延迟超过上限必须拒绝并报出实测值（可测）；相同输入必须给出相同延迟（确定性）；100 万样本不超过 900 ms；非法标记数与非法上限可区分报错。 工作目录为仓库内的 audiovisualalign/。 验收：cd audiovisualalign && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd audiovisualalign && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
