# Phase 1 local acceptance trace

Date: 2026-08-10  
Environment: local Windows API, local PCA/SVM course, configured DeepSeek LLM

## Session input

- Course: local PCA/SVM course (`ef3c9982-4f33-43af-9b5d-9b442b9b2253`)
- Goal: diagnose the weak area, teach the highest-priority topic, and prepare
  a focused plan for an exam in seven days.
- Learning mode: `exam_prep`
- Session: `d9b92446-8f24-4cdd-9bfe-64389d0ee207`

## Observed initial loop

`POST /api/adaptive-sessions/start` returned HTTP 201 and progressed through:

1. Supervisor selected Planner because this was a new goal.
2. Planner created an initial plan (5,005 tracked tokens).
3. Supervisor selected Tutor for the chosen course topic.
4. Tutor produced grounded teaching (10,605 tracked tokens).
5. Supervisor selected Evaluator, which produced three diagnostic questions.
6. The session stopped in `awaiting_assessment` state.

The request took about 162 seconds locally because planner and tutor each made
an LLM request.  This validates the real integration; it is not a synthetic
unit-test-only trace.

## Deliberate low-score branch

Three intentionally incorrect local test answers were submitted through the
existing quiz API.  The persisted evaluator result was:

```json
{
  "answered_count": 3,
  "correct_count": 0,
  "accuracy": 0.0,
  "error_categories": {"conceptual": 3}
}
```

`POST /advance` then recorded this sequence:

1. Evaluator read the three persisted quiz results and calculated 0% accuracy.
2. Supervisor chose remediation because accuracy was below 67%.
3. Tutor completed one remediation response.
4. Supervisor chose Planner to revise the study plan around the detected gap.
5. Planner completed the revised plan.
6. Supervisor marked the session `completed`.

The completed session retains a 5,916-character revised plan, a
3,735-character remediation response, the evaluation result, and a
15-event auditable trace.  This confirms the intended
`Supervisor -> Planner -> Tutor -> Evaluator -> update -> Supervisor` closed
loop, including its low-mastery corrective path.

## Automated checks

Focused regression tests ran with:

```powershell
.\apps\api\.venv312\Scripts\python.exe -m pytest -o addopts='' `
  tests/test_adaptive_learning_loop.py `
  tests/test_agent_state_machine.py `
  tests/test_agent_runtime_regressions.py
```

Result: **42 passed in 9.39 seconds**.
