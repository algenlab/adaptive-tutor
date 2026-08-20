# Phase 1: Supervisor-driven adaptive learning loop

## Scope

Phase 1 turns the existing one-turn OpenTutor agents into an explicit,
bounded learning session.  The ordinary `/api/chat` path is deliberately not
changed: it keeps its original intent-to-agent behaviour.  AdaptiveTutor is
available through a separate API so that the new loop can be tested and
iterated without changing existing chat users.

## Runtime flow

```text
start session
  -> Supervisor: Planner
  -> Planner: creates and persists a study plan
  -> Supervisor: Tutor
  -> Tutor: grounded teaching for the selected weak topic
  -> Supervisor: Evaluator
  -> Evaluator: creates 1-3 learner-safe diagnostic questions
  -> wait for answers submitted through the existing quiz API
  -> Evaluator: reads persisted PracticeResult records
  -> Supervisor: remediate once if accuracy < 67%, otherwise re-plan
  -> Planner: persists a revised plan
  -> Supervisor: complete
```

The supervisor is intentionally deterministic in Phase 1.  Its decisions are
recorded with a reason in the session trace, which makes the routing testable
and avoids an unbounded LLM-controlled agent loop.  A low-scoring learner can
receive at most one remediation turn per session; the loop then produces a
revised plan and completes.

## Components

| Component | Responsibility | Persisted evidence |
| --- | --- | --- |
| `LearningSessionState` | Holds the goal, current topic, mastery snapshot, plan, teaching, assessment and trace. | `AgentKV` under `adaptive_learning_session`, scoped by user and course. |
| `SupervisorAgent` | Chooses the next specialist and records a human-readable reason. | Session trace. |
| Existing `PlanAgent` | Builds the initial or revised plan using retrieved course context. | Existing study-plan store plus session state. |
| Existing `TutorAgent` | Gives grounded, topic-focused instruction. | Session state and token trace. |
| `EvaluatorAgent` | Creates diagnostic questions and evaluates only real quiz submissions. | Existing `PracticeProblem`, `PracticeResult`, `WrongAnswer`, mastery records, plus session state. |

Topic selection starts with the learner's lowest-mastery content node when
history is available.  For a new learner it falls back to the first
non-informational course-content node, so a course must have uploaded and
parsed knowledge content before a session can start.

## API contract

Start a session:

```http
POST /api/adaptive-sessions/start
Content-Type: application/json

{
  "course_id": "<course UUID>",
  "goal": "Prepare me for the PCA and SVM exam",
  "days_until_exam": 7,
  "learning_mode": "exam_prep"
}
```

The response contains `plan`, `teaching`, a learner-safe `questions` array,
and a trace.  Correct answers are intentionally never returned.  Submit every
question through the existing `POST /api/quiz/submit`, then continue the
session:

```http
POST /api/adaptive-sessions/<session UUID>/advance?course_id=<course UUID>
```

Use `GET /api/adaptive-sessions/<session UUID>?course_id=<course UUID>` to
read the durable session state and trace at any time.

## Phase 1 boundary and next iteration

The endpoints run synchronously because they call the existing Planner and
Tutor directly.  This is appropriate for validating the multi-agent loop but
means a start or advance request can take as long as its LLM calls.  A future
UI/SSE progress view can consume the stored trace without changing the loop.
Long-term learner profile, dynamic teaching Skills, and benchmark construction
remain Phase 2-4 work.
