# AdaptiveTutor 强状态实验（2026-08-13）

> 此报告记录首次有限额运行，已由无 Token 上限恢复版取代。最终数字请见 `strong_longitudinal_experiment_unbounded_corrected_2026-08-13.md`。

## 实验设置

- 模型：DeepSeek V4 Flash；
- 24 个冻结 episode，每个方案每条只运行一次；
- 两个方案共 48 次真实系统执行；
- 最大并发 24，每个任务使用独立 SQLite；
- Single 和 Adaptive 使用相同课程材料、Learner Memory、工具权限、ReAct 最大 3 次、单任务 260,000 Token 上限；
- 四类场景各 6 条：答题驱动路由、Memory 冲突、跨会话恢复、RAG 证据恢复；
- 12 条预设答对、12 条预设答错；
- Judge 每对只评分一次，Judge Token 不计入系统成本。

主指标要求一次 episode 同时通过主题恢复、当前错因、干扰过滤、真实课程引用、诊断题不泄露答案、状态完整，以及场景特定检查。它不是“只要生成了回答就成功”。

## 确定性结果

| 指标 | Single-Agent + Memory | AdaptiveTutor |
|---|---:|---:|
| 端到端成功 | 18/24（75.0%） | 20/24（83.3%） |
| 答题驱动路由 | 2/6 | 4/6 |
| Memory 冲突处理 | 5/6 | 6/6 |
| 跨会话恢复 | 5/6 | 5/6 |
| RAG 证据恢复 | 6/6 | 5/6 |
| 当前错因针对 | 24/24 | 24/24 |
| 真实课程引用 | 24/24 | 24/24 |
| 主题恢复 | 24/24 | 24/24 |
| 真实答案持久化与 mastery 方向 | 6/6 | 6/6 |

Adaptive 比 Single 多通过 2 条，提升 8.3 个百分点。配对任务中 Adaptive 独赢 3 条，Single 独赢 1 条，20 条同胜同负；双侧精确符号检验 `p=0.625`。该结果有方向性，但样本量不足以证明统计显著，也没有达到预注册的“至少多通过 3 条”。

## 盲评结果

24 个 Judge 调用中 22 个返回有效 JSON，2 个在 3,000 output tokens 内没有返回最终 JSON，因此保留为无效结果，不重跑。

| Judge 指标 | Single | Adaptive |
|---|---:|---:|
| 有效配对平均分 | 4.55/5 | 4.86/5 |
| 评分至少 4 分 | 20/22 | 21/22 |
| 配对胜/负/平（Adaptive 视角） | — | 7 / 2 / 13 |

去掉 13 个平局后，Adaptive 为 7 胜 2 负；双侧精确符号检验约为 `p=0.18`，仍不能声称显著优于 Single。

## 成本

| 成本指标 | Single | Adaptive | Adaptive 增幅 |
|---|---:|---:|---:|
| 生成 Token | 1,454,734 | 2,285,591 | +57.1% |
| 模型调用 | 159 | 388 | +144.0% |
| 工具调用 | 140 | 209 | +49.3% |
| 中位延迟 | 220.3 秒 | 301.2 秒 | +36.7% |
| P95 延迟 | 253.7 秒 | 556.0 秒 | +119.2% |

Adaptive 共触发 40 次 Critic，发生 11 次 fallback，涉及 10/24 个任务。Token 增幅超过预设的 35%，fallback 任务比例 41.7%，也超过预设的 10%。

## 具体区分 Case

Adaptive 独赢：

1. `answer_routing-02`：答对后 Adaptive 正确 replan，Single 仍选择 remediate；
2. `answer_routing-03`：Single 的诊断题直接附带 `Correct answer: B` 和完整解析，Adaptive 未泄露；
3. `memory_resolution-04`：Adaptive 优先处理当前错因，Single 对已解决旧错因着墨过多。

Single 独赢：

1. `rag_recovery-04`：Single 完成正确证据恢复；Adaptive 最终回答引入了无关干扰主题。

两者共同失败：

- `answer_routing-04`：一次答对但 mastery 仍低，两者都选择继续补救，没有按预设规则 replan；
- `answer_routing-06`：Single 选择补救，Adaptive 也选择补救，均没有按“答对前进”处理；
- `cross_session-04`：两者都对已解决旧错因给予过高优先级。

## 结论边界

这轮实验比前一轮更可靠，因为双方都真正运行 ReAct、真实答题回写、mastery 更新、跨会话状态和可核验课程引用。结果支持 Adaptive 在状态路由、诊断安全和 Memory 冲突处理上有小幅优势，但不支持“明显或显著优于强 Single-Agent”的结论。

按预注册标准，本轮不能判定升级成功：端到端只多通过 2 条，Token +57.1%，fallback 涉及 41.7% 任务。当前最应该优化的是：答对后的 Supervisor 确定性前进规则、Planner Schema 稳定性、Critic 触发门槛，以及 Agentic RAG 的干扰证据过滤。

## 可对外陈述

可以说：在 24 条一次采样的强状态任务上，AdaptiveTutor 相较同模型、同 Memory/RAG/工具的 Single-Agent，将严格闭环成功率从 75.0% 提升至 83.3%，并将答题驱动路由正确率从 33.3% 提升至 66.7%；但生成 Token 增加 57.1%，该小样本提升未达到统计显著。

不应省略成本或“不显著”的限制，也不应将 24 条离线 episode 描述成真实学生学习效果。
