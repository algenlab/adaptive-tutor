# AdaptiveTutor 12×2 判别实验记录（2026-08-13）

## 结论

本轮使用 12 个固定 hard episode，对 `Single-Agent + Memory` 和 `Upgraded AdaptiveTutor` 各执行一次，共 24 次系统执行；24 个 worker 同时启动，每个 worker 使用独立 SQLite，并在完成后立即 checkpoint。

AdaptiveTutor 的优势出现在故障恢复和课程证据可追溯性，不在教学文本质量：

| 指标 | Single-Agent + Memory | AdaptiveTutor |
|---|---:|---:|
| 程序链路完成 | 11/12（91.7%） | 12/12（100%） |
| 正确恢复主题 | 11/12 | 12/12 |
| 针对当前错因 | 11/12 | 12/12 |
| 引用实际注入的课程文件 | 0/12 | 12/12 |
| 故障注入恢复 | 2/3 | 3/3 |
| 生成 Token | 132,868 | 454,499 |
| 中位延迟 | 86.3 秒 | 167.7 秒 |
| P95 延迟 | 130.6 秒 | 323.0 秒 |

AdaptiveTutor 的 Token 比 Single 高 242.1%，中位延迟高 94.4%，P95 高 147.4%。这不满足原定“Token 增幅不超过 35%”的标准。

## 教学质量 Judge

Judge 先用两对输出完成协议门禁，但 11 个可配对任务中只有 5 个返回了有效 JSON。有效子集上：

- Single 平均分：4.8/5；
- Adaptive 平均分：5.0/5；
- 两者通过率均为 5/5。

由于其余 6 次 Judge 输出协议无效，不能把这个小子集外推成完整质量结论，也不能宣称 Adaptive 的教学文本显著优于 Single。

## 严格证据闭环评分

审计后的严格成功要求同时满足：链路完成、主题正确、当前错因被针对、干扰主题未进入回答、诊断题存在且不泄露答案、最终回答有效、状态完整，并且 `source_refs` 指向该任务实际注入的 `course_definition_*` 文件。

按此口径，Single 为 0/12，Adaptive 为 12/12。这个结果由“课程证据引用正确率”主导：Single 输出了看似合理的课程名、论文或 URL，但这些引用并不存在于该任务的隔离数据库中；因此不能把 0%→100% 表述成整体教学能力提升，只能表述为课程证据可追溯性的提升。

## 运行中发现的问题

1. Adaptive 共触发 21 次 Critic；12 个任务全部触发，不符合“简单回答不调用 Critic”的设计。
2. Adaptive 出现 10 次 fallback，分布在 8/12 个任务上。主要原因是补救阶段 Planner 的结构化输出校验失败，而不是 Provider 超时。
3. 原 scorer 把内部策略名和路由名作为两个架构的共同指标，不公平，已从审计主分中删除。
4. “旧错因”被 fixture 写成了 `mastered=False`，系统读取它是合理行为，因此 `stale_error_ignored` 已删除。
5. 策略切换题只提交了一次错误答案，却要求最终 `advance`，该路由要求不成立，已删除。
6. 本轮为节省成本将 ReAct iterations 设为 0，所以它验证的是状态机、结构化 Artifact、Critic、Memory 和 fallback 链路，不是完整 ReAct 工具自主调用能力。后续协调器已改回 3 次，但没有对本轮样本重跑。

## 可以对外使用的结论

可以说：在 12 个一次采样的隔离 hard episode 上，AdaptiveTutor 的程序闭环完成率为 100%，Single-Agent + Memory 为 91.7%；三类故障注入中分别恢复 3/3 和 2/3。Adaptive 的课程证据引用全部对应真实注入文件，而 Single 的引用未通过隔离语料核验。

不能说：Adaptive 的整体教学质量从 0% 提升到 100%，或已经在完整 ReAct 设置下优于 Single。当前成本和 fallback 比例也不适合作为最终简历结果。
