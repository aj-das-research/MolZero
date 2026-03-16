"""Jinja2-based template rendering for proposer and solver prompts."""

from __future__ import annotations

import json

from jinja2 import Environment, BaseLoader

# ---------------------------------------------------------------------------
# Jinja2 templates
# ---------------------------------------------------------------------------

_PROPOSER_SYSTEM_TEMPLATE = """\
You are a molecular optimization task designer. Generate a challenging but solvable molecular optimization task.

You must output a JSON object with these fields:
- target_name: protein target name (choose from: {{ available_targets | join(', ') }})
- property_targets: dict mapping property names to [min, max] bounds
  Available properties: docking_score, qed, sa_score, toxicity, permeability
- scaffold_smiles: a starting scaffold SMILES (or null for unconstrained)
- difficulty_rationale: one sentence explaining why this task is challenging

Your task should be learnable: not trivially easy and not impossible.
Vary the targets and property combinations. Be creative with constraints.

Recent tasks you have generated (do NOT repeat these):
{% if recent_tasks %}
{% for task in recent_tasks %}
- {{ task | tojson }}
{% endfor %}
{% else %}
(none yet)
{% endif %}
"""

_PROPOSER_USER_TEMPLATE = "Generate a new molecular optimization task."

_SOLVER_SYSTEM_TEMPLATE = """\
You are a medicinal chemist. You will receive a molecular optimization task and must design a molecule that satisfies the given property targets.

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

_SOLVER_USER_TEMPLATE = """\
Task: Optimize a molecule for the following target and properties.

Target: {{ target_name }}
Property targets:
{% for prop, bounds in property_targets.items() %}
  - {{ prop }}: [{{ bounds[0] }}, {{ bounds[1] }}]
{% endfor %}

Starting scaffold: {{ scaffold_smiles if scaffold_smiles else "None (design from scratch)" }}

Think carefully, then provide your answer."""

# ---------------------------------------------------------------------------
# Template engine
# ---------------------------------------------------------------------------

_env = Environment(loader=BaseLoader(), keep_trailing_newline=True)

# Register a custom tojson filter that produces compact JSON
_env.filters["tojson"] = lambda obj: json.dumps(obj, separators=(",", ":"))

_proposer_system_tmpl = _env.from_string(_PROPOSER_SYSTEM_TEMPLATE)
_proposer_user_tmpl = _env.from_string(_PROPOSER_USER_TEMPLATE)
_solver_system_tmpl = _env.from_string(_SOLVER_SYSTEM_TEMPLATE)
_solver_user_tmpl = _env.from_string(_SOLVER_USER_TEMPLATE)


def render_proposer_prompt(
    available_targets: list[str],
    recent_tasks: list[dict],
) -> tuple[str, str]:
    """Render proposer prompts using Jinja2 templates.

    Args:
        available_targets: List of protein target names.
        recent_tasks: List of recently generated task dicts.

    Returns:
        A (system_prompt, user_prompt) tuple.
    """
    system = _proposer_system_tmpl.render(
        available_targets=available_targets,
        recent_tasks=recent_tasks,
    )
    user = _proposer_user_tmpl.render()
    return system, user


def render_solver_prompt(
    target_name: str,
    property_targets: dict,
    scaffold_smiles: str | None,
) -> tuple[str, str]:
    """Render solver prompts using Jinja2 templates.

    Args:
        target_name: Name of the protein target.
        property_targets: Dict mapping property names to [min, max] bounds.
        scaffold_smiles: Starting scaffold SMILES string, or None.

    Returns:
        A (system_prompt, user_prompt) tuple.
    """
    system = _solver_system_tmpl.render()
    user = _solver_user_tmpl.render(
        target_name=target_name,
        property_targets=property_targets,
        scaffold_smiles=scaffold_smiles,
    )
    return system, user
