"""Contract tests for the reduced production comparison manifest."""

from collections import Counter

from services.evaluation.production_comparison import (
    ADAPTIVE_BUDGET,
    CARDS_PER_FAMILY,
    FAMILIES,
    GLOBAL_SYSTEM_TOKEN_BUDGET,
    SINGLE_BUDGET,
    SMOKE_TASK_ID,
    VARIANTS,
    _atomic_write,
    _is_terminal_provider_error,
    load_task_cards,
)
from services.llm.run_budget import LLMBudgetExceeded, RunBudget, budget_scope, get_active_budget


def test_production_comparison_uses_twenty_fixed_cards_once():
    cards = load_task_cards()

    assert CARDS_PER_FAMILY == 5
    assert len(cards) == 20
    assert Counter(card.family for card in cards) == {
        family: CARDS_PER_FAMILY for family in FAMILIES
    }
    assert len({card.task_id for card in cards}) == 20
    assert len(cards) * len(VARIANTS) == 40


def test_reduced_card_selection_is_the_first_five_of_prior_heldout_half():
    cards = load_task_cards()

    for family in FAMILIES:
        family_cards = [card for card in cards if card.family == family]
        assert [card.task_id for card in family_cards] == [
            f"{family}-{index:02d}" for index in range(1, 6)
        ]


def test_experiment_has_explicit_smoke_and_hard_budgets():
    assert SMOKE_TASK_ID in {card.task_id for card in load_task_cards()}
    assert SINGLE_BUDGET["max_total_tokens"] < ADAPTIVE_BUDGET["max_total_tokens"]
    assert GLOBAL_SYSTEM_TOKEN_BUDGET == 5_000_000
    assert SINGLE_BUDGET["max_calls"] > 0
    assert ADAPTIVE_BUDGET["max_calls"] > 0


def test_no_token_budget_mode_is_explicitly_recorded_by_runner_flag():
    # The CLI flag is intentionally opt-in; normal experiments retain limits.
    import inspect
    from services.evaluation.production_comparison import run_comparison

    assert "no_token_budget" in inspect.signature(run_comparison).parameters


def test_context_budget_blocks_a_call_before_it_can_exceed_limit():
    budget = RunBudget("test", max_calls=1, max_total_tokens=20, max_output_tokens_per_call=5)
    with budget_scope(budget):
        assert get_active_budget() is budget
        call, output_limit = budget.before_call("chat", "short", 10)
        assert output_limit == 5
        budget.after_call(call, {"input_tokens": 4, "output_tokens": 3})
        try:
            budget.before_call("chat", "again", 5)
        except LLMBudgetExceeded:
            pass
        else:
            raise AssertionError("second provider call should have been blocked")
    assert get_active_budget() is None


def test_checkpoint_write_is_replaceable_and_provider_402_is_terminal(tmp_path):
    output = tmp_path / "checkpoint.json"
    _atomic_write(output, {"status": "first"})
    _atomic_write(output, {"status": "second"})
    assert '"second"' in output.read_text(encoding="utf-8")
    assert not output.with_suffix(".json.tmp").exists()
    assert _is_terminal_provider_error(RuntimeError("402 Insufficient Balance"))
