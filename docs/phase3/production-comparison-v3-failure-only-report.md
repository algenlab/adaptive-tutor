# AdaptiveTutor v3：仅重跑上一轮失败项

## 执行边界

本轮没有重跑上一轮成功任务。v2 的 25 条成功 variant 原样保留，只重新执行 15 条失败 variant（Single-Agent 10 条、AdaptiveTutor 5 条）。为验证“是否只是预算过低”，本轮提高了所有限制：

- Single：最多 24 次调用、120,000 Token、单次输出 4,000 Token；
- Adaptive：最多 36 次调用、250,000 Token、单次输出 4,000 Token；
- 单任务超时 1,200 秒；全局系统预算 5,000,000 Token。

## 结果

| 方案 | 20 个 case 程序闭环成功 | 系统 Token |
|---|---:|---:|
| Single-Agent + Memory | 18/20（90%） | 757,877 |
| Upgraded AdaptiveTutor | 20/20（100%） | 1,171,182 |

本轮重跑的 15 条失败项中，13 条恢复成功：

- Adaptive 原先 5 条失败全部恢复；说明其中的诊断题 JSON 失败和调用上限问题，确实主要由输出/流程预算不足诱发；
- Single 原先 10 条失败中 8 条恢复，仍有 2 条最终回答为空。

## 仍未解决的 Single 失败

1. `exam_learning_loop-04`：`final_output_valid=false`、`followup_output_valid=false`；topic、诊断题和决策均正常。
2. `recurring_misconception-05`：首轮 `final_output_valid=true`，但后续教学回答 `followup_output_valid=false`。

这两条不再是总 Token 或调用次数上限导致的失败。它们说明 Single-Agent 的剩余问题是 ReAct 流式回答的最终文本提取/空响应处理，而不是 Memory、topic ID 或诊断题生成。

## 预算影响

本轮 40 条合并结果的系统 Token 为 1,929,059。由于只重跑失败项，不能把它和一次性 40 条全新采样的平均成本直接比较；它用于验证失败修复，不是新的独立统计样本。

盲评仍不报告：DeepSeek Judge 未稳定返回有效结构化评分，v3 沿用“不插补质量分”的规则。

证据边界：这些是受控离线编排任务，结果说明编排链路可靠性，不代表真实学生学习提升。
