"use client";

import { useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  ArrowRight,
  BookOpen,
  Brain,
  Check,
  CircleDot,
  Database,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  Target,
} from "lucide-react";

type StageKey = "supervisor" | "planner" | "tutor" | "critic" | "quiz" | "evaluator" | "memory";

type DemoStage = {
  key: StageKey;
  label: string;
  title: string;
  description: string;
  icon: typeof Brain;
  agent: string;
  accent: string;
};

const FLOW_STAGES: DemoStage[] = [
  {
    key: "supervisor",
    label: "Supervisor",
    title: "识别目标并决定下一步",
    description: "读取学习目标、已有掌握度和历史错因，只在合法动作中选择路径。",
    icon: Brain,
    agent: "Hybrid Supervisor",
    accent: "bg-violet-100 text-violet-700 dark:bg-violet-950/40 dark:text-violet-300",
  },
  {
    key: "planner",
    label: "Planner",
    title: "生成可执行学习计划",
    description: "把“理解 PCA”拆成目标、检查点和课程证据引用。",
    icon: Target,
    agent: "Planner · ReAct",
    accent: "bg-blue-100 text-blue-700 dark:bg-blue-950/40 dark:text-blue-300",
  },
  {
    key: "tutor",
    label: "Tutor + RAG",
    title: "基于课程证据进行讲解",
    description: "检索课程片段，结合学习偏好选择 worked example 策略。",
    icon: BookOpen,
    agent: "Tutor · Agentic RAG",
    accent: "bg-emerald-100 text-emerald-700 dark:bg-emerald-950/40 dark:text-emerald-300",
  },
  {
    key: "critic",
    label: "Critic",
    title: "检查讲解是否真的对题",
    description: "验证主题、课程证据、历史错因和偏好是否覆盖，必要时只修订一次。",
    icon: ShieldCheck,
    agent: "Critic · Verifier",
    accent: "bg-amber-100 text-amber-700 dark:bg-amber-950/40 dark:text-amber-300",
  },
  {
    key: "quiz",
    label: "Diagnostic Quiz",
    title: "用真实答题结果做判断",
    description: "不是让模型猜掌握度，而是等待学生提交诊断题答案。",
    icon: CircleDot,
    agent: "Quiz · PracticeResult",
    accent: "bg-pink-100 text-pink-700 dark:bg-pink-950/40 dark:text-pink-300",
  },
  {
    key: "evaluator",
    label: "Evaluator",
    title: "更新 mastery 并决定补救",
    description: "程序先计算对错和掌握度变化，LLM 再分析错因并推荐教学策略。",
    icon: Check,
    agent: "Evaluator · Misconception Analysis",
    accent: "bg-cyan-100 text-cyan-700 dark:bg-cyan-950/40 dark:text-cyan-300",
  },
  {
    key: "memory",
    label: "Learner Memory",
    title: "把结果带到下一次会话",
    description: "持久化主题、mastery、错因和有效策略，让下一次“继续学习”有上下文。",
    icon: Database,
    agent: "Learner Memory · Blackboard",
    accent: "bg-indigo-100 text-indigo-700 dark:bg-indigo-950/40 dark:text-indigo-300",
  },
];

const ARTIFACTS: Record<StageKey, { label: string; value: string }[]> = {
  supervisor: [
    { label: "输入", value: "目标：理解 PCA 投影，并准备考试" },
    { label: "状态", value: "mastery = 0.35 · 历史错因 = conceptual" },
    { label: "决策", value: "允许动作中选择 Planner → Tutor → Quiz" },
  ],
  planner: [
    { label: "focus_topic_id", value: "linear-algebra / pca-projection" },
    { label: "objectives", value: "理解最大方差方向；区分投影与特征选择" },
    { label: "checkpoint", value: "能解释为什么选择最大方差方向" },
  ],
  tutor: [
    { label: "课程证据", value: "Lecture_03/PCA §2：中心化、协方差矩阵、投影方向" },
    { label: "Skill", value: "worked_example + analogy（二维点云例子）" },
    { label: "讲解", value: "先把点云平移到原点，再寻找能保留最多方差的投影方向。" },
  ],
  critic: [
    { label: "主题一致", value: "通过 · topic_id 与 Planner 一致" },
    { label: "证据覆盖", value: "通过 · 引用了课程片段 Lecture_03/PCA" },
    { label: "修订", value: "通过 · 补充“投影不是删除特征”的对比例子" },
  ],
  quiz: [
    { label: "诊断题", value: "PCA 为什么通常要先对特征做中心化？" },
    { label: "预设答案", value: "B · 让协方差反映相对均值的变化" },
    { label: "护栏", value: "答案提交前不更新 mastery，也不触发补救" },
  ],
  evaluator: [
    { label: "PracticeResult", value: "1 / 1 正确 · accuracy = 1.00" },
    { label: "mastery", value: "0.35 → 0.67 · 仍低于前进阈值 0.75" },
    { label: "下一步", value: "保留主题，安排一次 worked example 补救" },
  ],
  memory: [
    { label: "结构化事实", value: "topic=pca-projection · mastery=0.67 · error=conceptual" },
    { label: "策略效果", value: "worked_example：本轮有效 · accuracy_before=0.35" },
    { label: "下次恢复", value: "继续 PCA 投影；优先使用二维几何例子" },
  ],
};

function StatusIcon({ status, icon: Icon }: { status: "done" | "active" | "pending"; icon: typeof Brain }) {
  if (status === "done") return <Check className="size-4 text-success" />;
  if (status === "active") return <Icon className="size-4 animate-pulse text-brand" />;
  return <CircleDot className="size-4 text-muted-foreground" />;
}

export default function AdaptiveTutorDemoPage() {
  const [activeStep, setActiveStep] = useState(-1);
  const [running, setRunning] = useState(false);
  const [selectedAnswer, setSelectedAnswer] = useState("B");

  useEffect(() => {
    if (!running) return undefined;
    const timer = window.setInterval(() => {
      setActiveStep((current) => {
        if (current >= FLOW_STAGES.length - 1) {
          setRunning(false);
          return current;
        }
        return current + 1;
      });
    }, 1250);
    return () => window.clearInterval(timer);
  }, [running]);

  const currentStage = activeStep >= 0 ? FLOW_STAGES[activeStep] : null;
  const completed = activeStep >= FLOW_STAGES.length - 1;
  const eventLog = useMemo(
    () => FLOW_STAGES.filter((_, index) => index <= activeStep).map((stage) => `${stage.label}：${stage.title}`),
    [activeStep],
  );

  const startDemo = () => {
    setActiveStep(0);
    setRunning(true);
  };

  const resetDemo = () => {
    setActiveStep(-1);
    setRunning(false);
    setSelectedAnswer("B");
  };

  return (
    <main className="min-h-screen bg-background">
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-8 px-4 py-8 sm:px-6 lg:px-10 lg:py-12">
        <header className="flex flex-col gap-5 sm:flex-row sm:items-start sm:justify-between">
          <div className="max-w-4xl">
            <div className="mb-4 flex items-center gap-2 text-sm text-muted-foreground">
              <Link href="/" className="transition-colors hover:text-foreground">OpenTutor</Link>
              <span>/</span>
              <span>AdaptiveTutor Demo</span>
            </div>
            <div className="flex items-center gap-3">
              <div className="flex size-12 items-center justify-center rounded-2xl bg-brand text-brand-foreground shadow-sm">
                <Sparkles className="size-6" />
              </div>
              <div>
                <p className="text-sm font-medium uppercase tracking-[0.16em] text-brand">AdaptiveTutor</p>
                <h1 className="text-3xl font-semibold tracking-tight text-foreground sm:text-4xl">多个专职 Agent 协同完成学习闭环</h1>
              </div>
            </div>
            <p className="mt-4 max-w-3xl text-sm leading-7 text-muted-foreground sm:text-base">
              AdaptiveTutor 不是一个 Agent 从头写到尾，而是让 Supervisor、Planner、Tutor、Critic、Evaluator 和 Learner Memory 分工协作：目标由 Planner 拆解，课程证据由 Tutor 检索，讲解由 Critic 把关，掌握度由真实答题结果更新，最后把状态交给下一次会话继续使用。
            </p>
          </div>
          <div className="flex shrink-0 gap-2">
            <button type="button" className="inline-flex h-10 items-center gap-2 rounded-full border border-border bg-background px-4 text-sm font-medium transition hover:bg-muted/40" onClick={resetDemo}>
              <RotateCcw className="size-4" />
              重置
            </button>
            <Link href="/" className="inline-flex h-10 items-center gap-2 rounded-full px-4 text-sm font-medium text-muted-foreground transition hover:bg-muted/40 hover:text-foreground">
              返回 OpenTutor <ArrowRight className="size-4" />
            </Link>
          </div>
        </header>

        <section className="rounded-3xl border border-border/70 bg-card p-6 shadow-sm sm:p-8">
          <div className="flex flex-col gap-5 sm:flex-row sm:items-end sm:justify-between">
            <div>
              <p className="text-sm font-medium text-brand">先看懂多 Agent 分工，再开始演示</p>
              <h2 className="mt-1 text-2xl font-semibold tracking-tight">为什么要拆成多个 Agent？</h2>
              <p className="mt-3 max-w-3xl text-sm leading-6 text-muted-foreground">
                学习任务同时包含规划、检索、教学、反思、测评和状态更新。把它们拆成专职 Agent，可以让每一步都有明确输入、输出和校验点；下面的固定 PCA 案例会把这套协作过程逐阶段展开。
              </p>
            </div>
            <button type="button" className="inline-flex h-11 shrink-0 items-center justify-center gap-2 rounded-full bg-brand px-6 text-sm font-semibold text-brand-foreground shadow-sm transition hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-60" onClick={startDemo} disabled={running}>
              <Play className="size-4 fill-current" />
              {running ? "演示进行中…" : completed ? "重新演示" : "开始演示"}
            </button>
          </div>
          <div className="mt-7 grid gap-3 md:grid-cols-3">
            <div className="rounded-2xl border border-violet-200/70 bg-violet-50/60 p-4 dark:border-violet-900/60 dark:bg-violet-950/20">
              <p className="text-sm font-semibold text-violet-700 dark:text-violet-300">1 · 分工</p>
              <p className="mt-2 text-sm leading-6 text-muted-foreground">Supervisor 负责调度，Planner 负责目标拆解，Tutor 负责课程讲解，Critic 负责审查，Evaluator 负责答题分析。</p>
            </div>
            <div className="rounded-2xl border border-blue-200/70 bg-blue-50/60 p-4 dark:border-blue-900/60 dark:bg-blue-950/20">
              <p className="text-sm font-semibold text-blue-700 dark:text-blue-300">2 · 交接</p>
              <p className="mt-2 text-sm leading-6 text-muted-foreground">Agent 不互相复制整段回答，而是通过共享 Blackboard 传递 topic、evidence、strategy 和 assessment Artifact。</p>
            </div>
            <div className="rounded-2xl border border-emerald-200/70 bg-emerald-50/60 p-4 dark:border-emerald-900/60 dark:bg-emerald-950/20">
              <p className="text-sm font-semibold text-emerald-700 dark:text-emerald-300">3 · 闭环</p>
              <p className="mt-2 text-sm leading-6 text-muted-foreground">只有真实答题结果才能改变 mastery；更新后的错因和有效策略会进入 Learner Memory。</p>
            </div>
          </div>
          <div className="mt-8 overflow-x-auto pb-2">
            <div className="flex min-w-[900px] items-start gap-2">
              {FLOW_STAGES.map((stage, index) => {
                const status = index < activeStep ? "done" : index === activeStep ? "active" : "pending";
                const Icon = stage.icon;
                return (
                  <div key={stage.key} className="flex min-w-[116px] flex-1 items-center gap-2">
                    <div className={`flex min-h-[94px] w-full flex-col justify-between rounded-2xl border p-3 transition ${status === "active" ? "border-brand bg-brand-muted shadow-sm" : status === "done" ? "border-success/30 bg-success-muted" : "border-border/60 bg-background"}`}>
                      <div className="flex items-center gap-2">
                        <StatusIcon status={status} icon={Icon} />
                        <span className="text-xs font-semibold">{stage.label}</span>
                      </div>
                      <p className="text-[11px] leading-4 text-muted-foreground">{stage.description}</p>
                    </div>
                    {index < FLOW_STAGES.length - 1 && <ArrowRight className="mt-10 size-4 shrink-0 text-muted-foreground" />}
                  </div>
                );
              })}
            </div>
          </div>
          <p className="mt-2 text-xs text-muted-foreground">流程图：Supervisor 负责调度，专业 Agent 通过共享 Blackboard 交换结构化 Artifact。</p>
        </section>

        <section className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
          <div className="space-y-6">
            <section className="rounded-3xl border border-border/70 bg-card p-6 shadow-sm sm:p-8">
              {currentStage ? (
                <>
                  <div className="flex flex-wrap items-start justify-between gap-4">
                    <div className="flex items-start gap-3">
                      <div className={`flex size-11 items-center justify-center rounded-2xl ${currentStage.accent}`}>
                        <currentStage.icon className="size-5" />
                      </div>
                      <div>
                        <p className="text-sm font-medium text-brand">正在运行 · {currentStage.agent}</p>
                        <h2 className="mt-1 text-2xl font-semibold">{currentStage.title}</h2>
                      </div>
                    </div>
                    <span className="rounded-full border border-border px-3 py-1 text-xs text-muted-foreground">阶段 {activeStep + 1} / {FLOW_STAGES.length}</span>
                  </div>
                  <p className="mt-4 text-sm leading-6 text-muted-foreground">{currentStage.description}</p>
                  <div className="mt-6 grid gap-3">
                    {ARTIFACTS[currentStage.key].map((artifact) => (
                      <div key={artifact.label} className="grid gap-1 rounded-2xl border border-border/60 bg-background px-4 py-3 sm:grid-cols-[150px_minmax(0,1fr)] sm:items-start">
                        <span className="text-xs font-semibold uppercase tracking-[0.08em] text-muted-foreground">{artifact.label}</span>
                        <span className="text-sm leading-6 text-foreground">{artifact.value}</span>
                      </div>
                    ))}
                  </div>
                  {currentStage.key === "quiz" && (
                    <div className="mt-6 rounded-2xl border border-brand/20 bg-brand-muted p-4">
                      <p className="text-sm font-medium">选择一个预设答案，观察 Evaluator 如何读取结果：</p>
                      <div className="mt-3 flex flex-wrap gap-2">
                        {["A：让所有特征变成 0", "B：让协方差反映相对均值的变化", "C：删除方差最小的特征"].map((option) => {
                          const key = option.slice(0, 1);
                          return (
                            <button key={key} type="button" onClick={() => setSelectedAnswer(key)} className={`rounded-xl border px-3 py-2 text-left text-xs transition ${selectedAnswer === key ? "border-brand bg-background font-medium text-foreground" : "border-border/60 bg-background/60 text-muted-foreground hover:border-brand/50"}`}>
                              {option}
                            </button>
                          );
                        })}
                      </div>
                      <p className="mt-3 text-xs text-muted-foreground">当前答案：{selectedAnswer} · 演示脚本将 B 视为正确答案。</p>
                    </div>
                  )}
                </>
              ) : (
                <div className="flex min-h-[280px] flex-col items-center justify-center text-center">
                  <div className="flex size-14 items-center justify-center rounded-2xl bg-brand-muted text-brand"><Sparkles className="size-7" /></div>
                  <h2 className="mt-5 text-2xl font-semibold">点击“开始演示”查看完整链路</h2>
                  <p className="mt-3 max-w-xl text-sm leading-6 text-muted-foreground">你会看到每个 Agent 在什么时候被调用、产出什么信息，以及这些信息如何影响下一步学习决策。</p>
                </div>
              )}
            </section>

            {completed && (
              <section className="rounded-3xl border border-success/30 bg-success-muted p-6 shadow-sm sm:p-8">
                <div className="flex items-start gap-3">
                  <div className="rounded-full bg-success p-2 text-success-foreground"><Check className="size-5" /></div>
                  <div>
                    <h2 className="text-xl font-semibold">一次完整的 AdaptiveTutor 闭环完成</h2>
                    <p className="mt-2 text-sm leading-6 text-muted-foreground">系统没有把 mastery 当作模型的一句判断，而是把答题结果、错因分析和有效策略一起写回 Learner Memory，供下一次会话恢复。</p>
                  </div>
                </div>
              </section>
            )}
          </div>

          <aside className="space-y-6">
            <section className="rounded-3xl border border-border/70 bg-card p-5 shadow-sm">
              <div className="flex items-center justify-between gap-3">
                <h2 className="font-semibold">演示轨迹</h2>
                <span className="rounded-full border border-border px-2.5 py-1 text-[11px] text-muted-foreground">固定脚本</span>
              </div>
              {eventLog.length === 0 ? (
                <p className="mt-4 text-sm leading-6 text-muted-foreground">还没有开始。点击上方按钮后，这里会按时间顺序记录每个阶段。</p>
              ) : (
                <ol className="mt-4 space-y-3">
                  {eventLog.map((event, index) => (
                    <li key={event} className="relative border-l border-border/70 pl-4">
                      <span className={`absolute -left-1.5 top-1 size-2.5 rounded-full ${index === activeStep ? "bg-brand" : "bg-success"}`} />
                      <p className="text-xs leading-5 text-foreground">{event}</p>
                    </li>
                  ))}
                </ol>
              )}
            </section>
            <section className="rounded-3xl border border-border/70 bg-secondary/60 p-5">
              <h2 className="font-semibold">多 Agent 的价值</h2>
              <ul className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
                <li>• Supervisor 把复杂学习任务拆成受控的候选动作，而不是让一个模型自由发挥。</li>
                <li>• Planner、Tutor、Critic、Evaluator 各自维护清晰边界，方便追踪和定位问题。</li>
                <li>• Blackboard 让每个 Agent 看到同一份状态，Learner Memory 负责跨会话延续。</li>
              </ul>
            </section>
          </aside>
        </section>
      </div>
    </main>
  );
}
