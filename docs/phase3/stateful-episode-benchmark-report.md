# AdaptiveTutor V3：多轮有状态 Episode 实验报告

实验日期：2026-08-12  
Provider / model：DeepSeek / `deepseek-v4-flash`  
原始结果：[adaptive_tutor_v3_episode_full.json](C:/lkp/AdaptiveTutor/OpenTutor/.data/evaluations/adaptive_tutor_v3_episode_full.json)

这是一轮实验，不是两轮重复实验。每个 episode 做 3 次重复，是为了降低一次随机生成对结论的影响；共 `80 episodes × 3 repeats × 5 variants = 1,200` 个真实 API job。并发 32，批次 64，provider 超时/失败为 0。

## Episode 定义

80 个 episode 来自 4 类状态相关场景，每类 20 条：

- recurring misconception：重复错误后继续复习；
- preference adaptation：带已确认的学习偏好继续学习；
- cross-session resume：新会话只说“继续上次没有掌握的部分”；
- mastery-aware next step：根据预设答题结果决定补救或前进。

每个 episode 包含初始目标、教学/诊断、程序预设的答题结果和新会话恢复。掌握度更新、错误类型、是否持久化和闭环判定由程序检查，不由模型自报。

## 对照组

| variant | Memory | Skills | 路由 |
| --- | --- | --- | --- |
| Single-Agent Memory | 有 | 有 | 单次完整回答 |
| Fixed Multi-Agent Memory | 有 | 有 | 固定 Planner/Tutor/Evaluator 能力集合 |
| Adaptive Router Memory | 有 | 有 | 根据 episode 要求选择角色 |
| Adaptive Router - Memory | 无 | 有 | Adaptive Router |
| Adaptive Router - Skills | 有 | 无 | Adaptive Router |

所有 variant 使用同一模型、同一课程 scope card、同一预设答题结果和相同 JSON 输出上限。

## 最终结果

| variant | Episode 成功率 | 成功数 | 实际总 Token | 平均 Token/episode | P50 / P95 延迟 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-Agent Memory | 93.75% | 225/240 | 440,510 | 1,835.46 | 15,691 / 35,959 ms |
| Fixed Multi-Agent Memory | 93.75% | 225/240 | 520,936 | 2,170.57 | 19,106 / 37,775 ms |
| Adaptive Router Memory | 89.58% | 215/240 | 565,583 | 2,356.60 | 21,362 / 41,564 ms |
| Adaptive Router - Memory | 0.00% | 0/240 | 543,437 | 2,264.32 | 20,913 / 40,562 ms |
| Adaptive Router - Skills | 93.75% | 225/240 | 545,801 | 2,274.17 | 20,718 / 37,639 ms |

Token 增幅：

- Adaptive Router Memory vs Single-Agent Memory：`+28.39%`；
- Adaptive Router Memory vs Fixed Multi-Agent Memory：`+8.57%`；
- Adaptive Router Memory vs Adaptive Router - Memory：`+4.08%`；
- Adaptive Router Memory vs Adaptive Router - Skills：`+3.62%`。

## 四类场景拆分

| 场景 | Single-Agent | Fixed Multi-Agent | Adaptive Memory | No Memory | No Skills |
| --- | ---: | ---: | ---: | ---: | ---: |
| recurring misconception | 96.67% | 93.33% | 90.00% | 0% | 96.67% |
| preference adaptation | 96.67% | 95.00% | 96.67% | 0% | 95.00% |
| cross-session resume | 91.67% | 91.67% | 86.67% | 0% | 91.67% |
| mastery-aware next step | 90.00% | 95.00% | 85.00% | 0% | 91.67% |

## 预注册标准的判定

本次没有达到“Adaptive 比同 Memory 的 Single-Agent 提升至少 5 个百分点”，反而低 4.17 个百分点；也没有满足“非劣 2 个百分点以内”。按 episode 聚类 bootstrap 的 95% 区间，Adaptive - Single 的成功率差为 `-4.17pp [-9.17pp, +0.42pp]`，区间跨过 0。

Memory 消融差异明显：Adaptive Memory - No Memory 为 `+89.58pp [85.42pp, 93.33pp]`。不过 No Memory 的失败是预期的，因为闭环成功标准要求恢复历史主题、错误证据并持久化状态；这不能解释成学生学习提升。

Skills 消融没有显示收益：Adaptive Memory - No Skills 为 `-4.17pp [-9.58pp, +1.25pp]`。这说明在当前四类 episode 和当前 Prompt 下，Skills 没有被证明是独立贡献因素，不能在简历里声称“Skills 提升了成功率”。

## 失败原因

Adaptive Router Memory 的 25 个失败主要来自：

- `topic_recovered`：15 次，模型在恢复响应中没有按检查器要求复述完整主题；
- `json_parse`：10 次，结构化输出未完整闭合。

这说明当前 Router 版本的主要问题是输出协议和恢复表达，不是 Memory 没有保存。下一步如果要优化，优先加确定性 topic ID、JSON schema 重试和最终响应整合器，而不是继续增加 Agent 数量。

## 面试可用表述

> 我构建了 80 个四类多轮学习 episode，每条重复运行 3 次，比较了强 Single-Agent、固定多智能体、Adaptive Router，以及 Memory/Skills 消融。Adaptive Memory 的闭环成功率是 89.6%，同 Memory 的 Single-Agent 是 93.8%，所以我不会声称多智能体已经超过单 Agent；但去掉 Memory 后是 0%，说明跨会话状态是闭环成立的必要条件。当前主要瓶颈是 Router 的结构化输出和主题恢复，Token 相比 Single-Agent 高 28.4%，因此后续重点是整合和成本控制。

## 限制

- episode 和答题结果是受控 fixture，不是真实学生日志；没有前测/后测学习增益。
- 本次主指标是程序确定性闭环检查，不是教学内容的人类盲评质量分。
- 生成与结构化输出使用同一 DeepSeek 模型，未宣称独立 judge 结论。
- 每个 variant 用一次结构化 LLM 调用模拟一条 episode 的响应引擎；它不是生产环境 Planner/Tutor/Evaluator 每个角色分别调用的成本复现。
