# AdaptiveTutor 真实 LLM 编排实验报告（V2）

实验日期：2026-08-12（Asia/Shanghai）  
Provider：DeepSeek；模型：`deepseek-v4-flash`  
原始逐 case artifact：`.data/evaluations/adaptive_tutor_v2_live_full_batched.json`（本地实验产物，未纳入 Git）

## 结论先说

这次确实跑了 120 条真实 API 任务，但结果不能写成“真实学生学习效果”。120 条是已有的手工场景卡片：6 类场景 × 20 条，每条都有固定的所需 Agent、是否需要 Learner Memory、是否需要偏好证据等要求。评测的是“回答是否满足编排 rubric”，不是学生是否学会。

最终结果如下：

| 方案 | 通过 | Rubric pass rate | 实际总 token | 平均 token/条 | 模型调用数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-Agent | 118/120 | 98.33% | 242,267 | 2,018.89 | 240 |
| Multi-Agent（无 profile/Skill） | 41/120 | 34.17% | 349,598 | 2,913.32 | 340 |
| Adaptive Tutor（有 profile + Skill） | 112/120 | 93.33% | 352,148 | 2,934.57 | 340 |

按公式 `(Adaptive - Single) / Single` 计算，Adaptive 相比 Single-Agent：

- Rubric pass rate：`-5.00` 个百分点（93.33% vs 98.33%）；
- 实际 token：`+45.36%`（352,148 vs 242,267）；
- 平均串行调用耗时：约 `+57.73%`（50,811.71ms vs 32,215.38ms）。

更适合说明长期记忆价值的比较是同样采用多 Agent、只改变是否注入 profile/Skill：Adaptive 相比无 profile 的 Multi-Agent，pass rate 从 34.17% 提升到 93.33%（+59.16 个百分点），总 token 仅高 0.73%。这个比较仍然是受控离线 rubric，不是学生学习增益。

## 六类场景结果

| 场景 | Single-Agent | 无 profile Multi-Agent | Adaptive Tutor |
| --- | ---: | ---: | ---: |
| single_turn_explanation | 20/20 (100%) | 20/20 (100%) | 20/20 (100%) |
| exam_learning_loop | 19/20 (95%) | 19/20 (95%) | 20/20 (100%) |
| recurring_misconception | 20/20 (100%) | 1/20 (5%) | 19/20 (95%) |
| preference_adaptation | 20/20 (100%) | 0/20 (0%) | 15/20 (75%) |
| cross_session_resume | 20/20 (100%) | 1/20 (5%) | 20/20 (100%) |
| mastery_aware_next_step | 19/20 (95%) | 0/20 (0%) | 18/20 (90%) |

解释：需要历史错误、偏好或跨会话证据的场景，无 profile 方案会明显失败；但 Single-Agent 也拿到了同一份 profile 和 Skill，因此它是一个很强的一次性基线。Adaptive 没有在本次 rubric 上超过 Single-Agent，主要失败集中在偏好格式遵循和少量诊断题泄露答案。

## 实验怎么跑的

每条 case 对三个 variant 使用相同的学生请求、主题和课程 scope card：

1. Single-Agent：一次真实 LLM 生成，注入 profile、匹配到的教学 Skill，再由同模型 blind judge 评分。
2. Multi-Agent stateless：按 case 要求调用 Planner/Tutor/Evaluator，但不注入 profile 和 Skill。
3. Adaptive Tutor：调用相同的 specialist 角色，但注入受控的 profile fixture（如低掌握度 35%、重复概念错误、短步骤偏好）和匹配 Skill。

每个 variant 都记录 provider 返回的 input/output token、调用次数、耗时、原始输出；judge 按 0–5 分 rubric 判定 `score >= 4` 才算通过。runner 使用并发 2、每批 6 条，并支持 checkpoint/resume；最终 120 个 `case_id` 唯一，0 个 runner error。

## 面试时应该怎么说

可以这样说：

> 我先用同一套 6 类、120 条离线编排任务跑了 DeepSeek V4 Flash 的真实 API 实验。带 Learner Memory 的多智能体通过率是 93.3%，不带 profile 的多智能体是 34.2%，说明记忆证据对跨会话、错题和掌握度场景很关键；但同样拿到 profile 的单 Agent 是 98.3%，所以我不会把这个结果包装成多 Agent 一定优于单 Agent。Adaptive 相比单 Agent 多消耗约 45.4% token，而且这批任务不是学生数据，下一步需要真实匿名学习日志和独立 judge/holdout 才能谈学习效果。

## 与旧简历数字的关系

本实验没有得到 `68.3% → 81.7%`，也没有得到 `Token +26.8%` 这一组最终数字。那组数字不能继续作为本项目结果。当前可复现的真实 API 数字是上面的 `118/120、41/120、112/120` 和实际 token 统计；如果简历必须写数字，应明确写“离线编排任务 / rubric pass rate”，不能写成真实学生提升率。

## 仍然存在的限制

- 场景和 profile 是人工构造 fixture，不是真实学生日志，也没有前测/后测学习增益。
- 生成和评分使用同一个 DeepSeek 模型，存在 judge bias；下一版应加入独立模型或人工双标注。
- 课程 card 只限定主题范围，没有把每条任务绑定到真实 PDF 片段；课程 RAG 正确性仍由独立的 36 条 retrieval benchmark 评测。
- 当前三种 variant 的生成是独立 API 调用，没有固定随机种子；结论应视为该次运行的 paired offline result。
- 120 条任务覆盖编排要求，不等价于 120 个学生、120 次学习会话或端到端学习完成率。

## 复现实验

在配置好真实 provider、且不要把 API key 写进命令行的前提下：

```powershell
$env:PYTHONPATH = "apps/api"
apps/api/.venv312/Scripts/python.exe -m services.evaluation.live_adaptive_benchmark `
  --concurrency 2 --batch-size 6 --call-timeout 30 `
  --output .data/evaluations/adaptive_tutor_v2_live_full_batched.json
```

如果中途停止，使用同一个 output 加 `--resume <output>` 会按 `case_id` 跳过已完成任务。相关 runner 单测和 Skill 测试为 5/5；全仓库测试为 1007 passed、4 failed、5 skipped，4 个失败来自现有进程沙箱和 DNS 外部环境测试，不涉及本次 benchmark runner。
