# AdaptiveTutor - Phase 0 architecture baseline

## Scope and baseline

- Base repository: OpenTutor upstream commit `5f1aefdf9a93cdb65645f3e474b2c90cc568971e` (2026-08-06 UTC).
- Phase 0 does not change OpenTutor application behavior. It establishes the runnable baseline, records the current architecture, and identifies the narrow Phase 1 extension points.
- The development database is local SQLite at `.data/opentutor-dev.db`; uploaded files are isolated under `.data/uploads/`.

## Runtime topology

```text
Browser
  |
  v
Next.js web (:3001)
  |  /api/* rewrite
  v
FastAPI API (:8000/api)
  |-------------------------------|
  v                               v
Content ingestion              Chat orchestration
  |                               |
  v                               v
SQLite course-content tree       intent router
  |                               |
  v                               v
Hybrid retrieval context        Tutor / Planner / Layout / Onboarding
                                  |
                                  v
                              LLM provider
```

## Current request paths

### Course RAG

1. `POST /api/content/upload` in `apps/api/routers/upload.py` creates an `IngestionJob`.
2. `apps/api/services/ingestion/pipeline.py` extracts the source, classifies it, and dispatches it.
3. Knowledge-bearing files are written to `CourseContentTree` by `apps/api/services/ingestion/dispatch.py`.
4. `apps/api/services/agent/context_builder.py` loads course context before a chat turn. The search layer is under `apps/api/services/search/` and combines keyword and vector retrieval when embeddings are available.

### Tutor, planner, and layout dispatch

```text
POST /api/chat/
  -> apps/api/routers/chat.py
  -> services.agent.orchestrator.orchestrate_stream(...)
  -> prepare_agent_turn(...)
       -> classify_intent(...)        [services/agent/router.py]
       -> load_context(...)           [services/agent/context_builder.py]
       -> get_agent(...)              [services/agent/registry.py]
  -> specialist agent stream
```

`apps/api/services/agent/registry.py` currently uses an intent-to-one-agent mapping:

| Intent | Current specialist |
| --- | --- |
| `LEARN`, `GENERAL` | `TutorAgent` |
| `PLAN` | `PlanAgent` |
| `LAYOUT` | `LayoutAgent` |
| `ONBOARDING` | `OnboardingAgent` |

The current orchestrator is a router and enrichment pipeline, not a learning-loop supervisor. It enriches `AgentContext` with course context, fatigue, cognitive load, block decisions, verifier/reflection data, then delegates a single specialist turn.

## Baseline persistence map

| Product state | SQLite model/table | Primary writer |
| --- | --- | --- |
| Course metadata | `Course` / `courses` | `routers/courses*.py` |
| Uploaded source and pipeline status | `IngestionJob` / `ingestion_jobs` | `routers/upload*.py`, ingestion pipeline |
| Parsed chunks and source content | `CourseContentTree` / `course_content_tree` | ingestion dispatch |
| Generated/extracted questions | `PracticeProblem` / `practice_problems` | quiz and auto-generation services |
| Quiz attempts and error category | `PracticeResult` / `practice_results` | `routers/quiz_submission.py` |
| Wrong-answer review state | `WrongAnswer` / `wrong_answers` | quiz submission |
| Mastery time series | `MasterySnapshot` / `mastery_snapshots` | progress tracker after quiz submission |
| Chat/session history | `ChatSession`, `ChatMessageLog` | chat router |
| Existing long-term memory | `ConversationMemory` / `conversation_memories` | memory-agent pipeline |
| Generated plan | `StudyPlan` / `study_plans` | `PlanAgent._save_plan()` |

## Phase 1 change boundary (not implemented in Phase 0)

The AdaptiveTutor MVP should extend, rather than replace, the baseline:

1. Add `SupervisorAgent` and a compact `LearningSessionState` next to `apps/api/services/agent/agents/` and `state.py`.
2. Change `registry.py` and `orchestrator.py` from one-shot intent delegation to the bounded `Planner -> Tutor -> Evaluator -> Supervisor` loop.
3. Reuse `CourseContentTree`, `PracticeResult`, `WrongAnswer`, and `MasterySnapshot`; do not rebuild the knowledge graph or quiz data model.
4. Add a structured learner-profile model/service on top of `ConversationMemory`, rather than treating raw conversation history as learner memory.
5. Add an `EvaluatorAgent` that consumes quiz evidence and writes structured mastery/misconception updates.
6. Add an explicit event trace with agent name, transition reason, latency, token use, retrieval references, and persistence result. This is the baseline for Phase 4 evaluation.

## Phase 0 acceptance status

- Repository, frontend, API, SQLite, upload, ingestion, and course-content tree are running locally.
- DeepSeek `deepseek-v4-flash` is configured only in the ignored local `.env`; the provider health check is ready.
- The full `Tutor -> Quiz -> Planner` path has completed with non-mock responses. A quiz submission produced a `MasterySnapshot`, and `PlanAgent` persisted a `StudyPlan`.
- The legacy planner tool named `create_study_plan` is currently a graceful no-op because its old workflow module was removed. The agent-level `PlanAgent._save_plan()` path is working; reconciling those two paths belongs in Phase 1.
