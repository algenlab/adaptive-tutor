"""Versioned, benchmark-calibrated thresholds for the deterministic Supervisor."""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any


def _policy_path() -> Path:
    # apps/api/services/agent/supervisor_policy.py -> repository root
    return Path(__file__).resolve().parents[4] / "evals" / "adaptive_tutor_v1" / "supervisor_policy.json"


@lru_cache(maxsize=1)
def get_supervisor_policy() -> dict[str, Any]:
    """Load the checked-in calibration artifact; fail loudly if it is invalid."""
    path = _policy_path()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        threshold = float(payload["remediation_accuracy_threshold"])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Supervisor policy artifact is unavailable or invalid: {path}") from exc
    if not 0.0 < threshold <= 1.0:
        raise RuntimeError("Supervisor remediation_accuracy_threshold must be in (0, 1]")
    return payload


def remediation_accuracy_threshold() -> float:
    return float(get_supervisor_policy()["remediation_accuracy_threshold"])
