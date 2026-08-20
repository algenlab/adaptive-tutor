# Production comparison recovery run

## Status

The recovery runner was executed against the fixed 40-card benchmark after increasing the per-card timeout to 900 seconds. It preserved the six AdaptiveTutor observations that had already succeeded, reran the 34 prior AdaptiveTutor timeouts once, and reran the 40 Single-Agent observations because the first artifact used an invalid topic-id check.

The run did **not** produce a reportable A/B result. DeepSeek returned HTTP 402 (`Insufficient Balance`) during the recovery, after which the provider circuit breaker rejected subsequent calls. The process stopped after writing the artifact. The 40 blind judge calls therefore have no valid scores, and the observed RuntimeError rows are provider exhaustion rather than model-quality failures.

Artifact: `.data/evaluations/adaptive_tutor_production_comparison_recovery_v7.json`

## Recorded execution facts

- Provider: `deepseek`, model: `deepseek-v4-flash`.
- Fixed cards: 40; variants: 2; final target: 80 task executions.
- Timeout retry budget: 900 seconds per eligible card.
- Successful observations reused: 6.
- Eligible reruns requested: 40 protocol-validation fixes and 34 prior timeouts.
- Blind judge calls requested: 40; valid judge scores recorded: 0.
- The artifact reports 15 completed Adaptive program runs before the balance failure and no valid complete comparison.

These counts are operational diagnostics only. They must not be presented as an accuracy, success-rate, or superiority claim.

## What is required to finish

1. Restore a funded/working LLM provider (or configure an explicitly approved alternative provider).
2. Keep the fixed card file and current code unchanged.
3. Resume from the artifact with a checkpoint-aware runner, reusing every completed valid observation and rerunning only provider-failed observations.
4. Under the reduced continuation scope below, run one blind judge call per
   final task pair and publish the final table only when all 20 judge rows are
   valid.

## Reduced continuation scope

After the failed 40-card attempt, the continuation scope was reduced before
any further provider call to 20 fixed cards: four scenario families with five
cards each.  The deterministic selection is cards 11-15 from each family's
original manifest and is not selected from the observed success/failure rows.
The final continuation therefore targets 40 system executions and 20 paired
blind-judge calls, each sampled once.  The failed 40-card artifacts remain
historical diagnostics and are not relabelled as results of the reduced run.
