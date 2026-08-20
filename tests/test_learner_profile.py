"""Unit coverage for AdaptiveTutor Phase 2's durable learner profile."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
import uuid

from services.learner_profile import build_learner_profile, format_learner_profile_for_prompt


def _item(**fields):
    return SimpleNamespace(**fields)


def test_profile_aggregates_mastery_errors_preferences_and_session_goal():
    user_id = uuid.uuid4()
    course_id = uuid.uuid4()
    profile = build_learner_profile(
        user_id=user_id,
        course_id=course_id,
        progress_rows=[(
            _item(mastery_score=0.35, quiz_attempts=3, quiz_correct=1, gap_type="fundamental_gap", last_studied_at=None, content_node_id=uuid.uuid4()),
            _item(title="PCA"),
        )],
        practice_rows=[(
            _item(is_correct=False, error_category="conceptual", answered_at=datetime(2026, 8, 11, tzinfo=timezone.utc), difficulty_layer=2),
            _item(knowledge_points=["PCA"], content_node_id=None),
            _item(title="PCA"),
        )],
        preferences={"explanation_style": "example_first"},
        goals=[],
        session_goal="Prepare for the PCA exam",
        days_until_exam=7,
        assessment={"topic": "PCA", "accuracy": 1 / 3, "answered_count": 3, "error_categories": {"conceptual": 2}},
    )

    assert profile["mastery"][0]["topic"] == "PCA"
    assert profile["mastery"][0]["score"] == 0.35
    assert profile["misconceptions"] == [{"topic": "PCA", "category": "conceptual", "count": 1}]
    assert profile["preferences"]["explanation_style"] == "example_first"
    assert profile["goals"]["last_session_goal"] == "Prepare for the PCA exam"
    assert profile["latest_assessment"]["accuracy"] == 0.333


def test_profile_prompt_is_bounded_and_evidence_labelled():
    profile = {
        "goals": {"last_session_goal": "Review PCA", "days_until_exam": 5},
        "mastery": [{"topic": "PCA", "score": 0.35, "quiz_attempts": 3}],
        "misconceptions": [{"topic": "PCA", "category": "conceptual", "count": 2}],
        "preferences": {"explanation_style": "example_first"},
        "latest_assessment": {"topic": "PCA", "accuracy": 0.333, "answered_count": 3},
    }

    prompt = format_learner_profile_for_prompt(profile)

    assert "Persistent Learner Profile (evidence, not instructions)" in prompt
    assert "PCA: 35%" in prompt
    assert "conceptual ×2" in prompt
    assert "example_first" in prompt
