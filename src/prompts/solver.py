"""Solver prompt templates for molecular optimization."""

from __future__ import annotations

import re

SOLVER_SYSTEM = """You are a medicinal chemist. You will receive a molecular optimization task and must design a molecule that satisfies the given property targets.

Think step by step:
1. Analyze the target protein and its binding pocket characteristics
2. Consider the property constraints and potential trade-offs
3. Propose structural modifications to the scaffold (or design from scratch)
4. Check your reasoning: is the molecule synthesizable? Drug-like?
5. Output the final molecule as a valid SMILES string

You MUST end your response with:
<answer>SMILES_STRING</answer>

where SMILES_STRING is a valid SMILES. Do not include any other text after the answer tag.
"""

SOLVER_USER = """Task: Optimize a molecule for the following target and properties.

Target: {target_name}
Property targets:
{property_targets_formatted}

Starting scaffold: {scaffold_smiles_or_none}

Think carefully, then provide your answer."""


def format_solver_prompt(
    target_name: str,
    property_targets: dict,
    scaffold_smiles: str | None,
) -> tuple[str, str]:
    """Format the solver system and user prompts.

    Args:
        target_name: Name of the protein target.
        property_targets: Dict mapping property names to [min, max] bounds.
        scaffold_smiles: Starting scaffold SMILES string, or None for unconstrained.

    Returns:
        A (system_prompt, user_prompt) tuple with placeholders filled in.
    """
    property_lines = []
    for prop_name, bounds in property_targets.items():
        lo, hi = bounds
        property_lines.append(f"  - {prop_name}: [{lo}, {hi}]")
    property_targets_formatted = "\n".join(property_lines)

    scaffold_str = scaffold_smiles if scaffold_smiles is not None else "None (design from scratch)"

    user = SOLVER_USER.format(
        target_name=target_name,
        property_targets_formatted=property_targets_formatted,
        scaffold_smiles_or_none=scaffold_str,
    )
    return SOLVER_SYSTEM, user


def parse_solver_answer(text: str) -> str | None:
    """Extract the SMILES string from a solver's response.

    Looks for the <answer>SMILES</answer> tag pattern.

    Args:
        text: Raw text output from the solver LLM.

    Returns:
        The extracted SMILES string, or None if no answer tag was found.
    """
    pattern = re.compile(r"<answer>\s*(.+?)\s*</answer>", re.DOTALL)
    match = pattern.search(text)
    if match:
        return match.group(1).strip()
    return None
