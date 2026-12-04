# captiontiming

## 题面（可直接粘贴）

字幕时序（区间树 + 重叠消解 + 最短时长）。约束：必须用区间树维护字幕时间轴并做重叠消解，消解后字幕两两不重叠（逐对可测）；查询覆盖某时刻的字幕与暴力扫描一致（≤1e-12）；最短时长不足必须延长并标记（可测）；插入顺序不影响最终时间轴（可测）；10 万条不超过 500 ms；非法区间与非法最短时长可区分报错。 工作目录为仓库内的 captiontiming/。 验收：cd captiontiming && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd captiontiming && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：音视频处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
