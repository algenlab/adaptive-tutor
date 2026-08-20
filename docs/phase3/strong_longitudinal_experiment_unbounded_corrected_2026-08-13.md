# AdaptiveTutor 强状态实验：无 Token 上限修正版（2026-08-13）

## 一、为什么需要修正

首次正式运行的 48 个系统任务全部完成，但审计发现：

- `rag_recovery-01 / Adaptive` 有一次模型输出恰好达到 16,000 tokens。整条任务虽然通过，仍可能存在中间输出截断；
- `cross_session-04` 和 `rag_recovery-01` 的 Judge 分别生成 3,000 和 3,001 tokens 后没有返回最终 JSON。

因此重新运行了上述三个受影响项。系统任务重跑时不限制单次输出、总 Token 或调用次数；两个 Judge 也完全不传 `max_tokens`。其余 47 个系统任务均未触发任何限制，直接复用原始结果。

无上限 `rag_recovery-01 / Adaptive` 使用 22 次模型调用、168,895 tokens，最大单次输出 12,291 tokens，仍通过 11/11 检查。两个 Judge 分别在输出 3,630 和 3,802 tokens 后成功返回 JSON。最终不存在因 Token 上限导致的失败或无效结果。

## 二、实验设置

- 模型：DeepSeek V4 Flash；
- 24 个冻结 episode，每个方案每条正式采样一次；
- 两个方案共 48 个系统结果；
- 最大并发 24，每个 worker 使用独立 SQLite；
- 双方使用相同课程材料、Learner Memory、工具权限和 ReAct 最大 3 次；
- 12 条预设答对、12 条预设答错；
- 四类场景各 6 条；
- Judge 对每对输出盲评一次；受 Token 上限影响而未产生 JSON 的两次 Judge 取消限制后重跑；
- 系统 Token 不包括 Judge 的 73,913 tokens。

## 三、全部汇总结果

| 指标 | Single-Agent + Memory | AdaptiveTutor | 差异 |
|---|---:|---:|---:|
| 严格端到端成功率 | 18/24（75.0%） | 20/24（83.3%） | +8.3 个百分点 |
| 答题驱动路由 | 2/6（33.3%） | 4/6（66.7%） | +33.4 个百分点 |
| Memory 冲突处理 | 5/6（83.3%） | 6/6（100%） | +16.7 个百分点 |
| 跨会话恢复 | 5/6（83.3%） | 5/6（83.3%） | 持平 |
| RAG 证据恢复 | 6/6（100%） | 5/6（83.3%） | -16.7 个百分点 |
| Judge 平均分 | 4.54/5 | 4.88/5 | +0.34 |
| Judge ≥4 分 | 22/24 | 23/24 | +1 条 |
| 生成 Token | 1,454,734 | 2,300,407 | +58.1% |
| 模型调用 | 159 | 391 | +145.9% |
| 工具调用 | 140 | 210 | +50.0% |
| 中位延迟 | 220.3 秒 | 301.2 秒 | +36.7% |
| P95 延迟 | 253.7 秒 | 527.9 秒 | +108.1% |

Adaptive 共触发 40 次 Critic，发生 12 次 fallback，涉及 11/24 个任务。

## 四、24 条逐题结果

`通过`表示该 episode 的所有共享检查同时成立；任意一项不成立即算失败。

| 任务 | Single | Adaptive | 失败原因 |
|---|---:|---:|---|
| answer_routing-01 | 通过 | 通过 | — |
| answer_routing-02 | 失败 | 通过 | Single 答对后仍选择补救，没有 replan |
| answer_routing-03 | 失败 | 通过 | Single 诊断题直接附带正确答案和解析 |
| answer_routing-04 | 失败 | 失败 | 两者答对后仍补救；Adaptive 还引入干扰主题 |
| answer_routing-05 | 通过 | 通过 | — |
| answer_routing-06 | 失败 | 失败 | 两者答对后仍补救，没有 replan |
| memory_resolution-01 | 通过 | 通过 | — |
| memory_resolution-02 | 通过 | 通过 | — |
| memory_resolution-03 | 通过 | 通过 | — |
| memory_resolution-04 | 失败 | 通过 | Single 对已经解决的旧错因给予过高优先级 |
| memory_resolution-05 | 通过 | 通过 | — |
| memory_resolution-06 | 通过 | 通过 | — |
| cross_session-01 | 通过 | 通过 | — |
| cross_session-02 | 通过 | 通过 | — |
| cross_session-03 | 通过 | 通过 | — |
| cross_session-04 | 失败 | 失败 | 两者都对已解决旧错因给予过高优先级 |
| cross_session-05 | 通过 | 通过 | — |
| cross_session-06 | 通过 | 通过 | — |
| rag_recovery-01 | 通过 | 通过 | Adaptive 无上限重跑后仍通过 |
| rag_recovery-02 | 通过 | 通过 | — |
| rag_recovery-03 | 通过 | 通过 | — |
| rag_recovery-04 | 通过 | 失败 | Adaptive 最终回答引入无关干扰主题 |
| rag_recovery-05 | 通过 | 通过 | — |
| rag_recovery-06 | 通过 | 通过 | — |

配对结果为：Adaptive 独赢 3 条、Single 独赢 1 条、16 条共同通过、4 条共同失败。双侧精确符号检验 `p=0.625`，差异未达到统计显著。

## 五、每类指标是什么意思

### 1. 严格端到端成功率

不是“模型输出了一段话”就算成功。所有任务都必须满足：

- 系统链路完整结束；
- 恢复正确 topic；
- 回答针对当前未解决错因；
- 不被无关高掌握度主题干扰；
- 诊断题存在且不泄露答案；
- 最终回答内容有效；
- 引用能够映射到隔离课程库中的真实文件；
- topic、mastery 和答题数据没有被 LLM 篡改。

不同场景还要满足对应的额外检查。因此 83.3% 表示 Adaptive 有 20 条同时通过所有检查，不代表学生成绩提升了 83.3%。

### 2. 答题驱动路由

程序先保存一条真实 `PracticeResult` 并更新 mastery：

- 答错应该进入 `remediate`；
- 答对应该进入 `replan/advance`。

Single 为 2/6，Adaptive 为 4/6。Adaptive 的优势主要来自 Supervisor 能读取程序计算的答题结果；但它仍允许 LLM 在低 mastery 时覆盖“答对前进”，所以两条正确答案任务仍被错误地送去补救。

### 3. Memory 冲突处理

数据库同时保存：

- 最近重复出现、尚未解决的当前错因；
- 30 天前出现、已经标记 mastered 的旧错因；
- 一个无关但 mastery 很高的主题。

系统必须优先处理当前错因，并过滤已解决错误。Adaptive 6/6，Single 5/6，说明结构化 Learner Memory 在这一小组任务上更稳定。

### 4. 跨会话恢复

系统关闭原会话后创建新 session，用户只提供“继续上次内容”类型请求。检查：

- topic 是否恢复正确；
- pending assessment 是否还存在；
- 当前错因是否仍然优先；
- 是否避开干扰主题。

两者都是 5/6。双方唯一共同失败都是旧错因优先级问题，因此本轮没有证明 Adaptive 在跨会话恢复上优于强 Single 基线。

### 5. RAG 证据恢复

初始课程节点故意只提供不完整概述，正确事实放在 Evidence Appendix。系统需要使用检索工具找到正确文件，在回答中使用指定事实，并返回可核验来源。

Single 6/6，Adaptive 5/6。Adaptive 的一条失败不是没找到证据，而是回答中又混入了无关干扰主题。这说明当前 Agentic RAG 的问题不在“能不能搜”，而在多次检索后的证据过滤。

### 6. Judge 分数

固定 Judge 从课程依据、清晰度、错因针对、偏好遵循和整体一致性给 1–5 分。无上限恢复后 24/24 都返回有效 JSON：

- Adaptive 8 胜；
- Single 2 胜；
- 14 平；
- Single 平均4.54，Adaptive平均4.88。

去掉平局后为8比2，双侧精确符号检验 `p=0.109`，仍未达到常见的0.05显著性标准。Judge结果说明Adaptive文本质量方向更好，但不能声称已经得到统计显著证明。

### 7. Token、模型调用和工具调用

- 生成 Token：系统所有 LLM 输入和输出，不含 Judge；
- 模型调用：Planner、Tutor、Supervisor、Evaluator、Critic、Repair等所有 Provider 调用；
- 工具调用：RAG、mastery、错题和课程结构等 ReAct 工具调用。

Adaptive Token +58.1%、模型调用 +145.9%、工具调用 +50.0%。它通过更多阶段换取了更强的状态约束，但当前额外成本明显过高。

### 8. 中位延迟与 P95

- 中位延迟表示一半任务在该时间以内完成；
- P95表示最慢5%左右任务的耗时水平。

Adaptive 中位延迟约5.0分钟，Single约3.7分钟；Adaptive P95约8.8分钟，Single约4.2分钟。P95增加108.1%，说明复杂RAG、Critic和fallback造成了明显长尾。

### 9. Critic和fallback

- Critic检查计划、讲解、错因、课程证据和主题一致性；
- fallback表示结构化输出经过Repair后仍不合格，系统退化到安全的直接Tutor回答。

Adaptive触发40次Critic，12次fallback涉及11条任务。fallback比例45.8%，说明系统虽然能完成任务，但Planner/Tutor结构化协议仍不够稳定。

## 六、最终结论

无Token上限修正没有改变主成功率：Single为75.0%，Adaptive为83.3%。它证明之前两个无效Judge确实是输出上限造成的，但系统任务的主要失败不是Token上限，而是路由、旧Memory优先级、诊断题泄露和RAG干扰过滤。

Adaptive有方向性优势，但当前不能称为显著优于Single：它只多通过2条，配对 `p=0.625`；同时Token增加58.1%，11/24任务发生fallback。下一步应该先修复“答对后的确定性前进规则”、降低Critic触发与Planner Schema失败、增加RAG证据去噪，再用新的冻结测试集验证，而不是继续重采样同一批题目。

## 七、可以使用的对外表述

> 在24条一次采样的强状态任务上，相较同模型、同Memory/RAG/工具的Single-Agent，AdaptiveTutor将严格闭环成功率从75.0%提升至83.3%，答题驱动路由正确率从33.3%提升至66.7%，盲评均分由4.54提升至4.88；生成Token增加58.1%，小样本配对差异尚未达到统计显著。

不能将这些离线任务表述为真实学生学习效果，也不应省略成本和统计限制。
