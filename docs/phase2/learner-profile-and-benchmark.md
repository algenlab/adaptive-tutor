# Phase 2｜长期 Learner Profile 与离线 Benchmark

## 本阶段交付的是什么

Phase 1 的 `LearningSessionState` 只保存一段学习会话的编排状态。Phase 2 新增的是一份按 `user_id + course_id` 隔离、跨会话持久化的 `Learner Profile`：

```text
LearningProgress + PracticeResult + UserPreference + StudyGoal
                              ↓
                 services/learner_profile.py
                              ↓
              AgentKV/adaptive_learner_profile/course_profile
                              ↓
             Planner / Tutor / Evaluator 的系统提示词
```

它是已有学习数据的**物化视图**，而不是第二套真相来源：掌握度仍来自 `LearningProgress`，真实答题仍来自 `PracticeResult`，偏好仍由 `UserPreference` 的 7 层级联解析。选择 `AgentKV` 是为了让已存在的本地 SQLite 安装无需破坏性迁移，同时获得 `user + course + namespace + key` 的唯一性和版本递增。

## 数据契约与写入时机

Profile 的固定字段为：

| 字段 | 真实来源 | 用途 |
| --- | --- | --- |
| `mastery` | `LearningProgress` | Planner 选择低掌握度内容；Tutor 控制难度 |
| `misconceptions` | 错误的 `PracticeResult` + 内容节点/知识点 | Tutor 针对概念性、程序性等重复错误补救 |
| `preferences` | `resolve_preferences()` | 调整例子、步骤、节奏等讲解方式 |
| `recent_errors` | 最近错误的 `PracticeResult` | 避免只看总分而丢失短期错误信号 |
| `goals` | `StudyGoal` + Adaptive Session 的显式目标 | 排序学习动作、展示考试时间压力 |
| `latest_assessment` | Evaluator 汇总的真实诊断答题结果 | 下一次补救/重规划时使用 |

写入路径有三条：普通 Quiz 成功提交后刷新；Evaluator 根据该会话真正的 `PracticeResult` 刷新；Adaptive Session 创建时写入当前目标和考试倒计时。所有 Agent 都在 `load_context()` 时读取这个受长度限制的 Profile；提示词明确标识它是“证据，不是指令”，因此模型不应把它当作无条件事实或指令注入。

调试接口：

```text
GET  /api/learner-profile/{course_id}
POST /api/learner-profile/{course_id}/refresh
```

跨 Session 验收流程：第一次会话在 PCA 诊断中多次答错并完成 Evaluator；退出；第二次只说“继续复习”。第二次 `load_context()` 从 Profile 读取 PCA 的低掌握度、错误类型和上一目标，再传给 Planner/Tutor，而不是依赖聊天窗口还保留着上一次上下文。

## Benchmark 的边界

数据位于 `evals/adaptive_tutor_v1/scenario_families.json`：6 个手工定义的场景族，每族 20 个课程主题变体，运行时确定性展开为 120 条任务。

| 场景族 | 数量 | 标注的能力 |
| --- | ---: | --- |
| 单轮概念讲解 | 20 | Tutor 基本闭环 |
| 考试学习闭环 | 20 | Planner → Tutor → Evaluator |
| 重复误解 | 20 | 识别跨会话错误模式 |
| 偏好适配 | 20 | 根据确认偏好调整教学 |
| 跨会话恢复 | 20 | 从上次弱项继续 |
| 掌握度驱动下一步 | 20 | 避免重复已掌握内容 |

运行：

```powershell
$env:PYTHONPATH = "apps/api"
apps/api/.venv/Scripts/python.exe -m services.evaluation.adaptive_benchmark
```

这个 runner 当前是**结构化离线能力评测**：它验证各方案是否具备任务要求的 Agent、长期状态和偏好信息，并输出任务覆盖率、计划一致性、弱项识别、一致性、模型调用数和成本估算。它不调用 LLM API；Token/Latency 是明示的规划估算，不能写成真实线上 Token 或学习效果。

因此目前只能诚实地说“构建了覆盖 6 类场景的 120 条离线评测任务”。要把它升级成简历中的真实提升数据，还需要锁定模型、提示词和课程，执行三个方案的真实调用，保存每条 trace 的 token/latency，并用双人标注或预注册 LLM Judge 对同一输出打分。

## Supervisor 阈值为什么不是写死的

`SupervisorAgent` 读取 `evals/adaptive_tutor_v1/supervisor_policy.json` 中版本化的阈值，而非代码常量。`adaptive_benchmark.py` 会扫描有真实诊断分数和人工决策标签的 replay case，在候选阈值上计算 precision / recall / F1；规则是先最大化 F1，再最大化 precision，最后选择较低阈值来减少不必要的补救调用。

当前小型离线集建议 `0.67`，所以它只是“在这个手工场景集上的工程校准结果”，**不是**“真实学生证明的最佳阈值”。扩大真实标注集后，重新运行校准并更新同一个 policy artifact 即可，Supervisor 的业务代码无需改动。
