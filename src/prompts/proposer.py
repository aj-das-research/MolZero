"""Proposer prompt templates for generating molecular optimization tasks."""

from __future__ import annotations

import json
import re

PROPOSER_SYSTEM = """You are a molecular optimization task designer. Generate a challenging but solvable molecular optimization task.

You must output a JSON object with these fields:
- target_name: protein target name (choose from: {available_targets})
- property_targets: dict mapping property names to [min, max] bounds
  Available properties: docking_score, qed, sa_score, toxicity, permeability
- scaffold_smiles: a starting scaffold SMILES (or null for unconstrained)
- difficulty_rationale: one sentence explaining why this task is challenging

Your task should be learnable: not trivially easy and not impossible.
Vary the targets and property combinations. Be creative with constraints.

Recent tasks you have generated (do NOT repeat these):
{recent_tasks}
"""

PROPOSER_USER = "Generate a new molecular optimization task."


def format_proposer_prompt(
    available_targets: list[str],
    recent_tasks: list[dict],
) -> tuple[str, str]:
    """Format the proposer system and user prompts.

    Args:
        available_targets: List of protein target names the proposer can choose from.
        recent_tasks: List of recently generated task dicts to avoid repetition.

    Returns:
        A (system_prompt, user_prompt) tuple with placeholders filled in.
    """
    targets_str = ", ".join(available_targets)

    if recent_tasks:
        recent_str = "\n".join(
            f"- {json.dumps(task, separators=(',', ':'))}" for task in recent_tasks
        )
    else:
        recent_str = "(none yet)"

    system = PROPOSER_SYSTEM.format(
        available_targets=targets_str,
        recent_tasks=recent_str,
    )
    return system, PROPOSER_USER


def parse_proposer_output(text: str) -> dict | None:
    """Extract a JSON task specification from the proposer's output.

    Handles multiple formats:
    - Raw JSON object
    - JSON inside ```json ... ``` code blocks
    - JSON inside ``` ... ``` code blocks
    - JSON embedded in surrounding prose

    Args:
        text: Raw text output from the proposer LLM.

    Returns:
        Parsed dict if valid JSON was found, otherwise None.
    """
    # Try extracting from fenced code blocks first (```json ... ``` or ``` ... ```)
    code_block_pattern = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL)
    match = code_block_pattern.search(text)
    if match:
        candidate = match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Try parsing the entire text as JSON
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Try to find a JSON object in the text by matching outermost braces
    brace_pattern = re.compile(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", re.DOTALL)
    match = brace_pattern.search(text)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None
