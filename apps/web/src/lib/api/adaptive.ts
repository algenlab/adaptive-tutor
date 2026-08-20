import { request } from "./client";

export interface AdaptiveQuestion {
  id: string;
  question_type: string;
  question: string;
  options: Record<string, string> | null;
  order_index: number;
  difficulty_layer?: number | null;
  problem_metadata?: Record<string, unknown> | null;
}

export interface AdaptiveTraceEntry {
  at?: number;
  agent?: string;
  event?: string;
  [key: string]: unknown;
}

export interface AdaptiveSession {
  session_id: string;
  status: string;
  current_topic?: string;
  plan?: string;
  teaching?: string;
  assessment?: Record<string, unknown> | null;
  assessment_problem_ids?: string[];
  questions?: AdaptiveQuestion[];
  next_step?: string;
  trace?: AdaptiveTraceEntry[];
}

export interface StartAdaptiveSessionInput {
  course_id: string;
  goal: string;
  days_until_exam?: number;
  learning_mode?: "course_following" | "self_paced" | "exam_prep" | "maintenance";
}

/**
 * Adaptive setup can legitimately take a few minutes because Planner, Tutor,
 * Critic and quiz generation run through the real LLM chain. The normal API
 * client timeout is intentionally short for dashboard requests, so these
 * calls use a five-minute timeout without changing the default globally.
 */
const ADAPTIVE_TIMEOUT_MS = 5 * 60 * 1000;

export function startAdaptiveSession(body: StartAdaptiveSessionInput): Promise<AdaptiveSession> {
  return request<AdaptiveSession>("/adaptive-sessions/start", {
    method: "POST",
    body: JSON.stringify(body),
  }, ADAPTIVE_TIMEOUT_MS);
}

export function advanceAdaptiveSession(sessionId: string, courseId: string): Promise<AdaptiveSession> {
  return request<AdaptiveSession>(
    `/adaptive-sessions/${sessionId}/advance?course_id=${encodeURIComponent(courseId)}`,
    { method: "POST" },
    ADAPTIVE_TIMEOUT_MS,
  );
}

export function getAdaptiveSession(sessionId: string, courseId: string): Promise<AdaptiveSession> {
  return request<AdaptiveSession>(
    `/adaptive-sessions/${sessionId}?course_id=${encodeURIComponent(courseId)}`,
    undefined,
    ADAPTIVE_TIMEOUT_MS,
  );
}
