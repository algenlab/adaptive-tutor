"""Teaching skills system — auto-matched pedagogical strategies.

Skills are markdown files with YAML frontmatter in the skills/ directory.
They are matched to conversations based on keyword triggers and scene context,
then injected into agent system prompts.
"""

import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

SKILLS_DIR = Path(__file__).parent.parent.parent / "skills"


@dataclass
class Skill:
    """A teaching skill/strategy."""
    name: str
    triggers: list[str] = field(default_factory=list)
    scenes: list[str] = field(default_factory=list)
    priority: int = 5
    content: str = ""
    teaching_config: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def load_skills() -> list[Skill]:
    """Load all skills from the skills/ directory."""
    skills = []
    if not SKILLS_DIR.is_dir():
        logger.info("Skills directory not found: %s", SKILLS_DIR)
        return skills

    for path in sorted(SKILLS_DIR.glob("*.md")):
        try:
            text = path.read_text(encoding="utf-8")
            # Parse YAML frontmatter
            fm_match = re.match(r"^---\n(.*?)\n---\n(.*)", text, re.DOTALL)
            if not fm_match:
                logger.warning("Skill file %s has no frontmatter, skipping", path.name)
                continue

            meta = yaml.safe_load(fm_match.group(1))
            content = fm_match.group(2).strip()

            config = meta.get("teaching_config") or _default_teaching_config(meta.get("name", path.stem))
            skills.append(Skill(
                name=meta.get("name", path.stem),
                triggers=meta.get("triggers", []),
                scenes=meta.get("scenes", []),
                priority=meta.get("priority", 5),
                content=content,
                teaching_config=dict(config),
            ))
        except (OSError, UnicodeDecodeError, ValueError, KeyError) as e:
            logger.exception("Failed to load skill %s: %s", path.name, e)

    logger.info("Loaded %d teaching skills", len(skills))
    return skills


def match_skills(
    message: str,
    scene: str | None = None,
    limit: int = 2,
) -> list[Skill]:
    """Find matching skills for the current context.

    Matching criteria:
    1. Keyword triggers in the user message (case-insensitive)
    2. Scene compatibility

    Returns top skills sorted by (trigger matches * priority), limited.
    """
    all_skills = load_skills()
    if not all_skills:
        return []

    message_lower = message.lower()
    scored: list[tuple[float, Skill]] = []

    for skill in all_skills:
        # Count trigger matches
        trigger_hits = sum(1 for t in skill.triggers if t.lower() in message_lower)
        if trigger_hits == 0:
            continue

        # Scene bonus
        scene_match = 1.0
        if scene and skill.scenes:
            if scene in skill.scenes:
                scene_match = 1.5
            else:
                scene_match = 0.5  # Penalize but don't exclude

        score = trigger_hits * skill.priority * scene_match
        scored.append((score, skill))

    # Sort by score descending
    scored.sort(key=lambda x: x[0], reverse=True)
    return [skill for _, skill in scored[:limit]]


def clear_cache():
    """Clear the skills cache."""
    load_skills.cache_clear()


def _default_teaching_config(name: str) -> dict:
    """Map a skill to bounded, inspectable teaching controls."""
    normalized = (name or "").lower().replace("-", "_")
    config = {
        "teaching_style": "clear_explanation",
        "require_example": False,
        "max_steps": 3,
        "use_socratic_question": False,
        "require_error_reference": False,
    }
    if "worked" in normalized or "example" in normalized:
        config.update(teaching_style="numbered_steps", require_example=True)
    if "socratic" in normalized:
        config["use_socratic_question"] = True
    if "error" in normalized or "misconception" in normalized:
        config["require_error_reference"] = True
    return config


def merge_skill_configs(skills: list[Skill]) -> dict:
    """Merge matched skills into one bounded prompt configuration."""
    merged = _default_teaching_config("")
    for skill in skills:
        merged.update(skill.teaching_config or {})
    merged["max_steps"] = max(1, min(int(merged.get("max_steps", 3)), 5))
    return merged


def select_skills_for_state(
    *,
    mastery: float,
    error_type: str | None = None,
    cognitive_load: float | None = None,
    preference: str | None = None,
    phase: str = "teach",
    effective_strategies: list[str] | None = None,
) -> list[str]:
    """Choose bounded teaching strategies from learner state, not keywords alone."""
    error = (error_type or "").lower()
    if cognitive_load is not None and cognitive_load >= 0.75:
        chosen = ["direct_explanation"]
    elif any(token in error for token in ("concept", "misconception", "概念", "混淆")):
        chosen = ["analogy", "worked_example"]
    elif any(token in error for token in ("procedure", "step", "程序", "步骤")):
        chosen = ["step_by_step", "error_analysis"]
    elif mastery >= 0.67:
        chosen = ["socratic_questioning"]
    elif phase == "remediate":
        chosen = ["worked_example", "error_analysis"]
    else:
        chosen = ["direct_explanation"]
    if preference and "example" in preference.lower() and "worked_example" not in chosen:
        chosen.append("worked_example")
    effective = set(effective_strategies or [])
    if effective:
        chosen = sorted(chosen, key=lambda item: (item not in effective, item))
    return chosen[:3]


def strategy_outcome(*, strategy: str, accuracy_before: float, accuracy_after: float) -> dict:
    """Create the durable, auditable outcome record after real quiz results."""
    return {
        "strategy": strategy,
        "accuracy_before": round(float(accuracy_before), 4),
        "accuracy_after": round(float(accuracy_after), 4),
        "delta": round(float(accuracy_after) - float(accuracy_before), 4),
        "effective": float(accuracy_after) > float(accuracy_before),
    }
