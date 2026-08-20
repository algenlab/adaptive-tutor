from services.evaluation.optimized_simple_benchmark import _check, load_tasks


def test_simple_experiment_has_stratified_40_tasks():
    tasks = load_tasks()
    assert len(tasks) == 40
    assert {task.family for task in tasks} == {
        "recurring_misconception",
        "preference_adaptation",
        "cross_session_resume",
        "mastery_aware_next_step",
    }
    assert all(sum(task.family == family for task in tasks) == 10 for family in {task.family for task in tasks})


def test_simple_experiment_closure_checks_are_deterministic():
    task = load_tasks()[0]
    payload = {
        "planner": {"focus_topic_id": task.topic_id},
        "tutor": {"topic_id": task.topic_id, "source_refs": ["course"], "answer_markdown": "解释"},
        "critic": {},
        "evaluator": {"questions": [{"question": "请解释这个概念", "type": "short_answer"}]},
        "next_action": task.expected_action,
        "mastery_after": task.mastery,
        "error_type_after": task.error_type,
        "route": ["planner", "tutor", "evaluator"],
        "tool_calls": [],
    }
    checked = _check(task, "optimized_adaptive", payload)
    assert checked["episode_success"]
