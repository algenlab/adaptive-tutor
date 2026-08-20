# Phase 0 baseline trace

Date: 2026-08-09

## Environment

| Item | Result |
| --- | --- |
| Upstream repository | cloned at `5f1aefdf9a93cdb65645f3e474b2c90cc568971e` |
| Docker | not installed on this Windows machine |
| Python | Python 3.12.10 installed for the current user; backend virtual environment at `apps/api/.venv312` |
| Node.js | v24.14.0 |
| Database | SQLite, `.data/opentutor-dev.db` |
| API | `GET /api/health` returned `200` with schema `ready` |
| Web | `GET http://127.0.0.1:3001` returned `200` |
| LLM | DeepSeek API, model `deepseek-v4-flash`; provider health is `ready` (credential remains only in ignored `.env`) |

## Verified baseline flow

1. Created course `Phase 0 - Machine Learning Baseline`.
2. Uploaded the non-sensitive `pca-svm-lecture-notes.pdf` fixture.
3. Ingestion job `818fea10-cfb8-4ded-826e-ad396af78eb3` completed with:
   - classification: `lecture_slides`
   - `nodes_created: 2`
   - dispatch target: `content_tree`
   - embedding status: `skipped` because no healthy local model is available
4. `GET /api/courses/{course_id}/content-tree` returned the PCA/SVM source node and extracted text.
5. `POST /api/chat/` with a PCA question completed through `TutorAgent` using real retrieved course context:
   - final event: `status: complete`, `agent: tutor`, `is_mock: false`
   - source provenance included `pca-svm-lecture-notes.pdf`
   - token usage: `5,150`
6. `POST /api/quiz/extract` generated and validated eight PCA/SVM questions. One multiple-choice answer was submitted successfully; it created one `PracticeResult` and one `MasterySnapshot` (mastery score `0.5427`).
7. `POST /api/chat/` with a seven-day PCA/SVM revision request completed through `PlanAgent`:
   - final event: `status: complete`, `agent: planner`, `is_mock: false`
   - the planner read mastery, progress, goals, assignments, and course outline, then generated a daily task and checkpoint for each of seven days
   - token usage: `10,628`
   - `GET /api/workflows/courses/{course_id}/study-plans` confirmed one persisted `StudyPlan`
8. Captured the course template-selection baseline at `screenshots/course-template-selection.png`.

## Classification note

The first fixture name, `machine-learning-pca-svm.pdf`, was classified as `other` and therefore sent only to cold-start layout configuration. The same content named `pca-svm-lecture-notes.pdf` was classified as knowledge content and populated `course_content_tree`.

This establishes a useful Phase 0 guardrail: the upload test must verify both job completion and a non-empty course-content tree; job status alone is not evidence that RAG material is available.

## Reproduction commands

From the repository root:

```powershell
# API (terminal 1)
$env:PYTHONUTF8 = '1'
.\apps\api\.venv312\Scripts\python.exe -m uvicorn main:app --app-dir apps/api --host 127.0.0.1 --port 8000

# Web (terminal 2)
Set-Location apps\web
npm run dev
```

Then open `http://127.0.0.1:3001`.

## Phase 0 result and local-development note

The baseline acceptance loop is complete: upload -> ingestion/RAG -> Tutor -> Quiz -> mastery update -> Planner -> persisted plan.

The planner's legacy `create_study_plan` tool currently reports that its old workflow module was removed. This did not prevent the current `PlanAgent` from generating and persisting the final plan via `PlanAgent._save_plan()`. Treat the tool's no-op path as an explicit Phase 1 cleanup item, not as a passed workflow implementation.

During command-line testing, a PowerShell streaming-client error disconnected an SSE request and left SQLite's single development connection inactive; restarting the local API restored it. Browser-path testing and production deployment should use Docker/PostgreSQL before concurrent or long-lived sessions are evaluated.
