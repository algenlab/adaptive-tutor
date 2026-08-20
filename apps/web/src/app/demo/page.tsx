"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { ArrowRight, BookOpen, Check, CircleDot, Loader2, RotateCcw, Sparkles } from "lucide-react";
import { toast } from "sonner";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { getDemoCourse, type DemoCourseResponse } from "@/lib/api/onboarding";
import {
  advanceAdaptiveSession,
  startAdaptiveSession,
  type AdaptiveQuestion,
  type AdaptiveSession,
} from "@/lib/api/adaptive";
import { submitAnswer, type AnswerResult } from "@/lib/api/practice";

const STAGES = [
  { key: "planned", label: "Planner", description: "拆解目标与诊断点" },
  { key: "taught", label: "Tutor + RAG", description: "基于课程证据讲解" },
  { key: "awaiting_assessment", label: "Quiz", description: "等待真实答题结果" },
  { key: "evaluated", label: "Evaluator", description: "更新掌握度并决定下一步" },
] as const;

function stageIndex(status: string): number {
  if (status === "new") return -1;
  if (status === "planned") return 0;
  if (status === "taught") return 1;
  if (status === "awaiting_assessment") return 2;
  if (["evaluated", "remediated", "replanned", "completed"].includes(status)) return 3;
  return 0;
}

function errorMessage(error: unknown): string {
  if (error instanceof Error && error.message) return error.message;
  return "请求失败，请检查 API 服务和 LLM 配置。";
}

function answerOption(question: AdaptiveQuestion, key: string): string {
  return question.options?.[key] ? `${key}. ${question.options[key]}` : key;
}

function traceLabel(agent?: string): string {
  const labels: Record<string, string> = {
    supervisor: "Supervisor",
    planner: "Planner",
    tutor: "Tutor",
    critic: "Critic",
    evaluator: "Evaluator",
    system: "System",
  };
  return labels[agent || ""] || agent || "Agent";
}

function ArtifactText({ content }: { content: string }) {
  return <div className="whitespace-pre-wrap text-sm leading-6 text-foreground">{content}</div>;
}

export default function AdaptiveTutorDemoPage() {
  const [course, setCourse] = useState<DemoCourseResponse | null>(null);
  const [session, setSession] = useState<AdaptiveSession | null>(null);
  const [goal, setGoal] = useState("理解 Python 函数和控制流，并通过诊断题检查掌握情况");
  const [daysUntilExam, setDaysUntilExam] = useState("7");
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [results, setResults] = useState<Record<string, AnswerResult>>({});
  const [loadingCourse, setLoadingCourse] = useState(true);
  const [starting, setStarting] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const questions = session?.questions ?? [];
  const currentStage = stageIndex(session?.status || "new");
  const allAnswered = questions.length > 0 && questions.every((question) => answers[question.id]);
  const trace = useMemo(() => (session?.trace ?? []).slice(-8).reverse(), [session?.trace]);

  const loadCourse = useCallback(async () => {
    setLoadingCourse(true);
    setError(null);
    try {
      setCourse(await getDemoCourse());
    } catch (loadError) {
      setError(errorMessage(loadError));
    } finally {
      setLoadingCourse(false);
    }
  }, []);

  useEffect(() => {
    void loadCourse();
  }, [loadCourse]);

  const handleStart = async () => {
    if (!course || !goal.trim()) return;
    setStarting(true);
    setError(null);
    setResults({});
    setAnswers({});
    try {
      const nextSession = await startAdaptiveSession({
        course_id: course.id,
        goal: goal.trim(),
        days_until_exam: daysUntilExam ? Number(daysUntilExam) : undefined,
        learning_mode: "exam_prep",
      });
      setSession(nextSession);
    } catch (startError) {
      setError(errorMessage(startError));
    } finally {
      setStarting(false);
    }
  };

  const handleSubmitAnswers = async () => {
    if (!session || !course || !allAnswered || submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      const submitted: Record<string, AnswerResult> = {};
      for (const question of questions) {
        submitted[question.id] = await submitAnswer(question.id, answers[question.id]);
      }
      setResults(submitted);
      const nextSession = await advanceAdaptiveSession(session.session_id, course.id);
      setSession(nextSession);
      toast.success(nextSession.status === "completed" ? "本轮学习已完成" : "Evaluator 已根据答题结果更新下一步");
    } catch (submitError) {
      setError(errorMessage(submitError));
    } finally {
      setSubmitting(false);
    }
  };

  const handleReset = async () => {
    setSession(null);
    setAnswers({});
    setResults({});
    setError(null);
    await loadCourse();
  };

  return (
    <main className="min-h-screen bg-background">
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-8 px-4 py-8 sm:px-6 lg:px-10 lg:py-12">
        <header className="flex flex-col gap-5 sm:flex-row sm:items-start sm:justify-between">
          <div className="max-w-3xl">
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
                <h1 className="text-3xl font-semibold tracking-tight text-foreground sm:text-4xl">一次体验完整的个性化学习闭环</h1>
              </div>
            </div>
            <p className="mt-4 max-w-2xl text-sm leading-6 text-muted-foreground sm:text-base">
              从学习目标出发，由 Supervisor 调度 Planner、Tutor、Critic 和 Evaluator；你提交真实答题结果后，系统才会更新掌握度并决定补救还是继续前进。
            </p>
          </div>
          <div className="flex shrink-0 gap-2">
            <Button type="button" variant="outline" onClick={() => void handleReset()} disabled={starting || submitting}>
              <RotateCcw className="size-4" />
              重置演示
            </Button>
            <Button asChild variant="ghost">
              <Link href="/setup">本地导入课程 <ArrowRight className="size-4" /></Link>
            </Button>
          </div>
        </header>

        {error && (
          <div className="rounded-2xl border border-destructive/20 bg-destructive/5 px-5 py-4 text-sm text-destructive" role="alert">
            {error}
          </div>
        )}

        <section className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
          <div className="space-y-6">
            {!session ? (
              <section className="rounded-3xl border border-border/70 bg-card p-6 shadow-sm sm:p-8">
                <div className="flex items-start gap-4">
                  <div className="rounded-2xl bg-brand-muted p-3 text-brand"><BookOpen className="size-5" /></div>
                  <div>
                    <p className="text-sm font-medium text-muted-foreground">预置课程</p>
                    <h2 className="mt-1 text-xl font-semibold text-foreground">{loadingCourse ? "正在准备示例课程…" : course?.name || "示例课程"}</h2>
                    <p className="mt-2 text-sm leading-6 text-muted-foreground">无需上传 PDF，先用内置课程体验真实的 Agent 编排、诊断题和学习状态更新。</p>
                  </div>
                </div>
                <div className="mt-8 grid gap-5 sm:grid-cols-[minmax(0,1fr)_180px]">
                  <label className="space-y-2">
                    <span className="text-sm font-medium">这次想达成什么目标？</span>
                    <textarea
                      value={goal}
                      onChange={(event) => setGoal(event.target.value)}
                      rows={4}
                      maxLength={2000}
                      className="w-full resize-none rounded-2xl border border-input bg-background px-4 py-3 text-sm leading-6 outline-none transition focus:border-ring focus:ring-2 focus:ring-ring/30"
                    />
                  </label>
                  <label className="space-y-2">
                    <span className="text-sm font-medium">距离考试（天）</span>
                    <input
                      value={daysUntilExam}
                      onChange={(event) => setDaysUntilExam(event.target.value.replace(/[^0-9]/g, ""))}
                      inputMode="numeric"
                      min={1}
                      max={365}
                      className="w-full rounded-2xl border border-input bg-background px-4 py-3 text-sm outline-none transition focus:border-ring focus:ring-2 focus:ring-ring/30"
                    />
                    <p className="text-xs leading-5 text-muted-foreground">会作为 Planner 的时间约束。</p>
                  </label>
                </div>
                <Button className="mt-6 h-11 rounded-full px-6" onClick={() => void handleStart()} disabled={loadingCourse || !course || !goal.trim() || starting}>
                  {starting ? <><Loader2 className="size-4 animate-spin" /> Agent 正在准备学习会话…</> : <>开始 Adaptive 学习 <ArrowRight className="size-4" /></>}
                </Button>
                {starting && <p className="mt-3 text-xs text-muted-foreground">首次运行会依次调用 Planner、Tutor、Critic 和测验生成，可能需要几十秒。</p>}
              </section>
            ) : (
              <>
                <section className="rounded-3xl border border-border/70 bg-card p-6 shadow-sm sm:p-8">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <p className="text-sm text-muted-foreground">当前主题</p>
                      <h2 className="mt-1 text-2xl font-semibold text-foreground">{session.current_topic || "正在解析课程主题"}</h2>
                    </div>
                    <Badge variant={session.status === "completed" ? "default" : "outline"}>{session.status}</Badge>
                  </div>
                  <div className="mt-7 grid gap-3 sm:grid-cols-4">
                    {STAGES.map((stage, index) => {
                      const done = currentStage > index || session.status === "completed";
                      const active = currentStage === index && session.status !== "completed";
                      return (
                        <div key={stage.key} className={`rounded-2xl border p-3 ${active ? "border-brand bg-brand-muted" : "border-border/60 bg-background"}`}>
                          <div className="flex items-center gap-2">
                            {done ? <Check className="size-4 text-success" /> : active ? <Loader2 className="size-4 animate-spin text-brand" /> : <CircleDot className="size-4 text-muted-foreground" />}
                            <span className="text-sm font-medium">{stage.label}</span>
                          </div>
                          <p className="mt-2 text-xs leading-5 text-muted-foreground">{stage.description}</p>
                        </div>
                      );
                    })}
                  </div>
                </section>

                {session.plan && (
                  <section className="rounded-3xl border border-border/70 bg-card p-6 shadow-sm sm:p-8">
                    <div className="mb-4 flex items-center justify-between gap-3">
                      <h2 className="text-lg font-semibold">Planner 学习计划</h2>
                      <Badge variant="outline">结构化 Artifact</Badge>
                    </div>
                    <ArtifactText content={session.plan} />
                  </section>
                )}

                {session.teaching && (
                  <section className="rounded-3xl border border-border/70 bg-card p-6 shadow-sm sm:p-8">
                    <div className="mb-4 flex items-center justify-between gap-3">
                      <h2 className="text-lg font-semibold">Tutor 课程讲解</h2>
                      <Badge variant="outline">RAG + Skills</Badge>
                    </div>
                    <ArtifactText content={session.teaching} />
                  </section>
                )}

                {questions.length > 0 && session.status !== "completed" && (
                  <section className="rounded-3xl border border-border/70 bg-card p-6 shadow-sm sm:p-8">
                    <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
                      <div>
                        <p className="text-sm text-muted-foreground">真实答题结果驱动下一步</p>
                        <h2 className="mt-1 text-xl font-semibold">诊断题</h2>
                      </div>
                      <Badge variant="outline">{Object.keys(answers).length}/{questions.length} 已选择</Badge>
                    </div>
                    <div className="space-y-6">
                      {questions.map((question, index) => (
                        <fieldset key={question.id} className="space-y-3 rounded-2xl border border-border/60 p-4 sm:p-5">
                          <legend className="px-1 text-sm font-medium leading-6">{index + 1}. {question.question}</legend>
                          <div className="grid gap-2 sm:grid-cols-2">
                            {Object.keys(question.options || {}).sort().map((key) => {
                              const selected = answers[question.id] === key;
                              const result = results[question.id];
                              const correct = result?.is_correct && selected;
                              const wrong = result && selected && !result.is_correct;
                              return (
                                <label key={key} className={`flex cursor-pointer items-start gap-3 rounded-xl border px-3 py-3 text-sm transition ${selected ? "border-brand bg-brand-muted" : "border-border/60 hover:border-border hover:bg-muted/20"} ${correct ? "border-success bg-success-muted" : ""} ${wrong ? "border-destructive bg-destructive/5" : ""}`}>
                                  <input
                                    type="radio"
                                    name={`question-${question.id}`}
                                    value={key}
                                    checked={selected}
                                    onChange={() => setAnswers((current) => ({ ...current, [question.id]: key }))}
                                    disabled={submitting || Boolean(results[question.id])}
                                    className="mt-0.5 accent-[var(--brand)]"
                                  />
                                  <span>{answerOption(question, key)}</span>
                                </label>
                              );
                            })}
                          </div>
                          {results[question.id]?.explanation && <p className="rounded-xl bg-muted/30 px-3 py-2 text-xs leading-5 text-muted-foreground">{results[question.id].explanation}</p>}
                        </fieldset>
                      ))}
                    </div>
                    <Button className="mt-6 h-11 rounded-full px-6" onClick={() => void handleSubmitAnswers()} disabled={!allAnswered || submitting}>
                      {submitting ? <><Loader2 className="size-4 animate-spin" /> Evaluator 分析中…</> : <>提交答题并继续 <ArrowRight className="size-4" /></>}
                    </Button>
                  </section>
                )}

                {session.status === "completed" && (
                  <section className="rounded-3xl border border-success/30 bg-success-muted p-6 shadow-sm sm:p-8">
                    <div className="flex items-start gap-3">
                      <div className="rounded-full bg-success p-2 text-success-foreground"><Check className="size-5" /></div>
                      <div>
                        <h2 className="text-xl font-semibold">本轮 Adaptive 学习已完成</h2>
                        <p className="mt-2 text-sm leading-6 text-muted-foreground">答题结果已经写入学习状态。点击“重置演示”可以重新体验一轮。</p>
                      </div>
                    </div>
                  </section>
                )}
              </>
            )}
          </div>

          <aside className="space-y-6">
            <section className="rounded-3xl border border-border/70 bg-card p-5 shadow-sm">
              <div className="flex items-center justify-between gap-3">
                <h2 className="font-semibold">运行轨迹</h2>
                <Badge variant="outline">共享 Blackboard</Badge>
              </div>
              {trace.length === 0 ? (
                <p className="mt-4 text-sm leading-6 text-muted-foreground">开始一次学习会话后，这里会显示各 Agent 的可验证事件。</p>
              ) : (
                <ol className="mt-4 space-y-3">
                  {trace.map((item, index) => (
                    <li key={`${String(item.at)}-${index}`} className="relative border-l border-border/70 pl-4">
                      <span className="absolute -left-1.5 top-1 size-2.5 rounded-full bg-brand" />
                      <p className="text-xs font-medium text-foreground">{traceLabel(item.agent)}</p>
                      <p className="mt-0.5 text-xs leading-5 text-muted-foreground">{String(item.event || "完成一步")}</p>
                    </li>
                  ))}
                </ol>
              )}
            </section>
            <section className="rounded-3xl border border-border/70 bg-secondary/60 p-5">
              <h2 className="font-semibold">这个 Demo 展示什么？</h2>
              <ul className="mt-4 space-y-3 text-sm leading-6 text-muted-foreground">
                <li>• Planner 输出学习目标、checkpoint 和课程证据。</li>
                <li>• Tutor 读取课程 RAG 和学习偏好生成讲解。</li>
                <li>• Critic 检查主题、证据和错因覆盖。</li>
                <li>• Evaluator 只根据真实答题结果更新 mastery。</li>
              </ul>
            </section>
          </aside>
        </section>
      </div>
    </main>
  );
}
