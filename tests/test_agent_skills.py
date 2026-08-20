"""Regression coverage for Markdown teaching-skill loading and matching."""

from services.agent.skills import clear_cache, load_skills, match_skills


def test_chinese_learning_requests_match_the_relevant_skills():
    clear_cache()
    assert "error_analysis" in {
        skill.name for skill in match_skills("我这道题错在哪里，还是不懂", scene="review_drill")
    }
    assert "worked_examples" in {
        skill.name for skill in match_skills("请给我一个例子，一步步展示怎么做", scene="study_session")
    }
    assert "spaced_retrieval" in {
        skill.name for skill in match_skills("我想继续复习，考我几个题", scene="exam_prep")
    }


def test_skill_loader_has_the_five_checked_in_pedagogy_packs():
    clear_cache()
    assert {skill.name for skill in load_skills()} == {
        "analogies", "error_analysis", "socratic_questioning", "spaced_retrieval", "worked_examples",
    }
