"""EvaluatorAgent -- generate diagnostic evidence and summarize real quiz results."""

from __future__ import annotations

import os
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from services.agent.base import BaseAgent
from services.agent.adaptive_contracts import MisconceptionAnalysis, parse_structured_output
from services.agent.state import AgentContext, LearningLoopStatus, LearningSessionState


class EvaluatorAgent(BaseAgent):
    """Reuse the existing practice pipeline instead of inventing another grader."""

    name = "evaluator"
    profile = "You evaluate evidence from adaptive-learning diagnostic questions."

    async def analyze_misconception(
        self,
        state: LearningSessionState,
        evaluation: dict,
        db: AsyncSession,
    ) -> dict:
        """Use the LLM only to explain wrong answers; scores remain deterministic."""
        if not evaluation.get("error_categories"):
            return {}
        prompt = (
            "Analyze why the learner likely missed this diagnostic. Return JSON only with "
            "error_type, misconception, recommended_remediation. Do not change the score.\n"
            f"Topic: {state.current_topic}\n"
            f"Observed deterministic evaluation: {evaluation}\n"
            f"Recent error evidence: {state.recent_errors[:3]}"
        )
        try:
            client = self.get_llm_client()
            kwargs = {"response_format": {"type": "json_object"}}
            if os.getenv("ADAPTIVE_EXPERIMENT_NO_TOKEN_LIMIT", "").lower() not in {"1", "true", "yes"}:
                kwargs["max_tokens"] = 500
            raw, _usage = await client.chat(self.profile, prompt, **kwargs)
            parsed, _errors = parse_structured_output(raw, MisconceptionAnalysis)
            if parsed is not None:
                result = parsed.model_dump(mode="json")
                result["_usage"] = _usage or {}
                return result
        except (ConnectionError, TimeoutError, RuntimeError, ValueError, TypeError):
            pass
        category = next(iter((evaluation.get("error_categories") or {}).keys()), "unclassified")
        return {
            "error_type": category,
            "misconception": "需要结合错题证据进一步确认的概念或步骤问题",
            "recommended_remediation": "使用当前主题的一个反例或分步例题重新讲解",
        }

    async def create_assessment(
        self,
        state: LearningSessionState,
        db: AsyncSession,
        *,
        question_count: int = 3,
    ) -> list:
        """Generate and persist a small diagnostic set tied to the selected content node."""
        from models.content import CourseContentTree
        from models.practice import PracticeProblem
        from services.parser.quiz import extract_questions

        if state.current_topic_id is None:
            raise ValueError("A content node is required to create a diagnostic assessment")

        result = await db.execute(
            select(CourseContentTree).where(CourseContentTree.id == state.current_topic_id)
        )
        node = result.scalar_one_or_none()
        if node is None or not node.content:
            raise ValueError("The selected learning topic has no assessable course content")

        experiment_count = os.getenv("ADAPTIVE_EXPERIMENT_QUESTION_COUNT")
        if experiment_count is not None:
            try:
                question_count = max(1, min(question_count, int(experiment_count)))
            except ValueError:
                pass
        outcome = await extract_questions(
            node.content,
            node.title or state.current_topic or "Current topic",
            state.course_id,
            state.current_topic_id,
            mode=state.learning_mode,
            difficulty="medium",
            desired_count=question_count,
        )
        if not outcome.problems:
            detail = "; ".join(outcome.warnings[:2]) or "Quiz generation returned no valid problems"
            raise ValueError(detail)

        max_order_result = await db.execute(
            select(func.max(PracticeProblem.order_index)).where(
                PracticeProblem.course_id == state.course_id,
                PracticeProblem.is_archived == False,  # noqa: E712
            )
        )
        next_order = (max_order_result.scalar() or 0) + 1
        problems = outcome.problems[:question_count]
        for index, problem in enumerate(problems, start=next_order):
            problem.order_index = index
            db.add(problem)
        await db.flush()

        state.assessment_problem_ids = [problem.id for problem in problems]
        state.status = LearningLoopStatus.AWAITING_ASSESSMENT
        state.record(
            self.name,
            "assessment_created",
            problem_ids=[str(problem.id) for problem in problems],
            validated_count=outcome.validated_count,
            warnings=outcome.warnings,
            input_tokens=outcome.input_tokens,
            output_tokens=outcome.output_tokens,
            tokens=outcome.input_tokens + outcome.output_tokens,
        )
        return problems

    async def evaluate(
        self,
        state: LearningSessionState,
        db: AsyncSession,
    ) -> dict:
        """Summarize answers already graded by the existing quiz-submission route."""
        from models.practice import PracticeResult

        if not state.assessment_problem_ids:
            raise ValueError("This session has no diagnostic questions to evaluate")

        result = await db.execute(
            select(PracticeResult)
            .where(
                PracticeResult.user_id == state.user_id,
                PracticeResult.problem_id.in_(state.assessment_problem_ids),
            )
            .order_by(PracticeResult.answered_at.asc())
        )
        answers = result.scalars().all()
        answered_problem_ids = {answer.problem_id for answer in answers}
        missing = [
            str(problem_id)
            for problem_id in state.assessment_problem_ids
            if problem_id not in answered_problem_ids
        ]
        if missing:
            raise ValueError(f"Awaiting answers for {len(missing)} diagnostic question(s)")

        correct_count = sum(1 for answer in answers if answer.is_correct)
        error_categories: dict[str, int] = {}
        for answer in answers:
            if answer.is_correct or not answer.error_category:
                continue
            error_categories[answer.error_category] = error_categories.get(answer.error_category, 0) + 1

        evaluation = {
            "answered_count": len(answers),
            "correct_count": correct_count,
            "accuracy": correct_count / len(answers) if answers else 0.0,
            "error_categories": error_categories,
            "topic": state.current_topic,
        }
        state.assessment_result = evaluation
        state.recent_errors = [
            {"category": category, "count": count, "topic": state.current_topic}
            for category, count in sorted(error_categories.items(), key=lambda item: item[1], reverse=True)
        ]
        state.recent_error = next(iter(error_categories), None)
        # The evaluator is the explicit Phase 2 writer.  Its snapshot is built
        # from real PracticeResult rows, so the next session does not rely on a
        # model remembering an earlier explanation.
        from services.learner_profile import refresh_learner_profile
        profile = await refresh_learner_profile(
            db,
            user_id=state.user_id,
            course_id=state.course_id,
            assessment=evaluation,
        )
        state.status = LearningLoopStatus.EVALUATED
        state.assessment_artifact = {"deterministic": evaluation}
        state.record(
            self.name,
            "assessment_evaluated",
            **evaluation,
            learner_profile_updated_at=profile.get("updated_at"),
        )
        return evaluation

    @staticmethod
    def format_evaluation(evaluation: dict) -> str:
        accuracy = float(evaluation.get("accuracy") or 0.0)
        categories = evaluation.get("error_categories") or {}
        category_text = ", ".join(f"{name}: {count}" for name, count in categories.items()) or "none"
        return (
            f"Diagnostic result for {evaluation.get('topic') or 'the current topic'}: "
            f"{evaluation.get('correct_count', 0)}/{evaluation.get('answered_count', 0)} correct "
            f"({accuracy:.0%}). Error categories: {category_text}."
        )

    async def execute(self, ctx: AgentContext, db: AsyncSession) -> AgentContext:
        raw_state = ctx.metadata.get("learning_session_state")
        if not isinstance(raw_state, dict):
            raise ValueError("learning_session_state is required for EvaluatorAgent")
        state = LearningSessionState.from_dict(raw_state)
        evaluation = await self.evaluate(state, db)
        ctx.metadata["learning_session_state"] = state.to_dict()
        ctx.metadata["evaluation"] = evaluation
        ctx.response = self.format_evaluation(evaluation)
        return ctx
