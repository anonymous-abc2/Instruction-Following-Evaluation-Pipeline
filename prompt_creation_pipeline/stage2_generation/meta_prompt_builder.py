"""
Strategy-specific meta-prompt builder for the prompt generation pipeline.

Constructs the system and user prompts sent to Opus 4.6 for generating
each candidate evaluation prompt. Prompts are tailored per strategy
and built from GenerationSpec (not a fixed template).
"""

from stage1_specification.spec_decoder import GenerationSpec
from stage2_generation.strategies import Strategy
from config.human_exemplars import HumanExemplar


def _structural_purity_warning(structure: tuple[str, ...] | None) -> str:
    if not structure:
        return "Follow the structure specification exactly."
    labels = set(structure)
    if labels == {"simple"}:
        return (
            "Target structure is SIMPLE (eval-harness aligned: ≤2 total nodes).\n"
            "The core task instruction is node 1. You may add EXACTLY 1 more verifiable "
            "constraint (node 2). That's it — no tone, no style, no word limits, no "
            "additional format instructions.\n"
            "EMBED the format in the task (e.g., 'Create a JSON object about X' — the "
            "format is part of the task node, not a separate node).\n"
            "SELF-CHECK: decompose your prompt into atomic nodes. If you count more than "
            "2, you have failed. Remove extras until you have exactly 1 or 2 nodes."
        )
    if labels == {"parallel"}:
        return (
            "Target structure is PARALLEL. All constraints must be independent — "
            "no constraint should depend on or gate another. "
            "FORBIDDEN: 'first do X, then do Y' (that's chain). "
            "'If X then Y' (that's conditional)."
        )
    if labels == {"chain"}:
        return (
            "Target structure is CHAIN ONLY (not chain+parallel).\n"
            "EVERY constraint must be connected via a dependency edge. "
            "No constraint should be evaluable in isolation — each must depend on or "
            "be depended upon by another.\n"
            "COMMON MISTAKE: adding a standalone requirement like 'keep it under 200 words' "
            "or 'use formal tone' that has no dependency link to the chain. This creates "
            "a disconnected node and the prompt becomes chain+parallel. DO NOT DO THIS.\n"
            "SELF-CHECK: before finalizing, list every constraint and draw the dependency "
            "edges. If any constraint has zero edges, remove it or integrate it into the chain."
        )
    if labels == {"conditional"}:
        return (
            "Target structure is CONDITIONAL ONLY (not conditional+parallel).\n"
            "EVERY constraint must participate in the conditional logic — either as a gate "
            "(condition) or as something gated by a condition.\n"
            "COMMON MISTAKE: adding a standalone requirement like 'write exactly 5 sentences' "
            "that applies unconditionally. This creates a disconnected node and the prompt "
            "becomes conditional+parallel. DO NOT DO THIS.\n"
            "SELF-CHECK: before finalizing, confirm every constraint is either an if/unless "
            "condition or is activated/deactivated by one."
        )
    if "parallel" not in labels:
        non_par = "+".join(sorted(labels))
        return (
            f"Target structure is {non_par} (NO parallel component).\n"
            f"ALL constraints must be in ONE connected component. "
            f"FORBIDDEN: any standalone constraint disconnected from the "
            f"{non_par} edges — that would add an unwanted parallel axis."
        )
    return f"Target structure is {'+'.join(sorted(labels))}. Follow the purity rules exactly."


def build_generation_prompt(
    spec: GenerationSpec,
    strategy: Strategy,
    exemplars: list[HumanExemplar],
) -> tuple[str, str]:
    """
    Build (system_prompt, user_prompt) for a generation call.
    Returns the strategy-specific system prompt and a spec-driven user prompt.
    """
    system = strategy.system_prompt
    user = _build_user_prompt(spec, exemplars)
    return system, user


def _build_user_prompt(
    spec: GenerationSpec,
    exemplars: list[HumanExemplar],
) -> str:
    exemplar_text = _format_exemplars(exemplars)
    hints_text = ""
    if spec.correction_hints:
        hints_text = "\n## CORRECTION HINTS (from previous rejection)\n"
        for hint in spec.correction_hints:
            hints_text += f"- {hint}\n"

    interference = getattr(spec, "interference_level", ("compatible",))
    if isinstance(interference, str):
        interference = (interference,)
    if "contradictory" in interference:
        impossibility_rule = (
            "- You MUST create a prompt where at least two constraints are LOGICALLY "
            "IMPOSSIBLE to satisfy simultaneously. Embed a provable impossibility "
            "(arithmetic overflow, letter ban vs forced word, mutual exclusion). "
            "The prompt should LOOK like a natural task — the contradiction should "
            "be embedded within normal-sounding constraints, not flagged."
        )
        anti_impossible = ""
    else:
        impossibility_rule = ""
        anti_impossible = "- Do NOT create logically impossible prompts\n"

    return f"""\
Generate ONE evaluation prompt following this specification:

## SPECIFICATION
{spec.instruction_text}

## HUMAN-WRITTEN REFERENCE PROMPTS
Study these real prompts written by human experts. Match their natural phrasing, \
specificity, and constraint style — but do NOT copy them.

{exemplar_text}

## YOUR PROMPT MUST:
- Be about a DIFFERENT topic than the examples
- Use DIFFERENT specific constraint values (different numbers, keywords)
- Include EXACTLY {spec.constraint_count_target} verifiable constraint{'s' if spec.constraint_count_target != 1 else ''} beyond the core task{' — DO NOT EXCEED 1. The structure is "simple": the eval harness must decompose this into ≤2 total nodes (core task = 1 node + your 1 constraint = 2 nodes). Embed the output format into the task instruction, do NOT state it separately.' if 'simple' in (spec.constraint_structure or ()) else ''}
- Target the {spec.target_format} output format
- Be concise (under 150 words)
{impossibility_rule}
{hints_text}
## STRUCTURAL PURITY — CRITICAL
{_structural_purity_warning(spec.constraint_structure)}

## ANTI-PATTERNS TO AVOID
- Do NOT copy examples with minor word changes
- Do NOT use vague quantities ("a few", "several", "some")
{anti_impossible}\
- Do NOT use trivially easy constraints
- Do NOT include meta-instructions like "this tests your ability to..."
- Do NOT start with "Sure", "Here is", "Certainly", etc.

## OUTPUT
Write the evaluation prompt now. Output ONLY the prompt text.\
"""


def _format_exemplars(exemplars: list[HumanExemplar]) -> str:
    if not exemplars:
        return "(No human exemplars available for this specification.)"
    parts = []
    for i, ex in enumerate(exemplars, 1):
        preview = ex.prompt_text[:500]
        if len(ex.prompt_text) > 500:
            preview += "..."
        parts.append(f"Example {i}: \"{preview}\"")
    return "\n\n".join(parts)


def _amplification_structure_guard(spec: GenerationSpec) -> str:
    struct = set(spec.constraint_structure or ())
    if "simple" in struct:
        return (
            f'- CRITICAL: This prompt has "simple" structure (≤2 total nodes by eval harness). '
            f'Do NOT add ANY new constraints, tone/style modifiers, or format instructions. '
            f'Only tighten the existing 1 verifiable constraint. Total nodes must stay ≤2.'
        )
    if struct in ({"chain"}, {"conditional"}, {"chain", "conditional"}):
        label = "+".join(sorted(struct))
        return (
            f'- CRITICAL: This prompt targets "{label}" structure with NO parallel component. '
            f'Do NOT add any new standalone constraints (e.g., word limits, tone requirements) '
            f'that are disconnected from the existing {label} edges. You may ONLY tighten '
            f'existing constraints or add new ones that are linked into the {label} structure.'
        )
    return ""


def build_amplification_prompt(
    candidate_prompt: str,
    spec: GenerationSpec,
    mode: str,
) -> tuple[str, str]:
    """
    Build (system_prompt, user_prompt) for an amplification call.
    Mode is one of: tighten, restructure, contextualize, implicitify.
    """
    system = _AMPLIFICATION_SYSTEM_PROMPTS.get(mode, _AMPLIFICATION_SYSTEM_PROMPTS["tighten"])

    user = f"""\
## ORIGINAL PROMPT
{candidate_prompt}

## CURRENT SPEC
- Block: {spec.target_block}
- Subcategory: {spec.subcategory_description}
- Format: {spec.target_format}
- Target constraints: {spec.constraint_count_target}

## RULES
- The amplified prompt MUST still be satisfiable by a perfect instruction-follower
- Do NOT make it logically impossible
- Do NOT change the core topic or output format
- Do NOT exceed 180 words total
{_amplification_structure_guard(spec)}
- Output ONLY the amplified prompt text, nothing else.\
"""
    return system, user


_AMPLIFICATION_SYSTEM_PROMPTS = {
    "tighten": """\
You are an adversarial prompt editor. Your job is to TIGHTEN an evaluation prompt: \
add 1-2 new constraints, narrow numeric tolerances, or make existing constraints more \
precise. Preserve all original constraints — only add or tighten. Output ONLY the \
amplified prompt.""",

    "restructure": """\
You are a prompt restructuring specialist. Your job is to change the RHETORICAL FRAMING \
of an evaluation prompt while preserving all constraints. If it's imperative, make it \
conversational. If it's a list, embed constraints in prose. The semantic content and \
difficulty must remain the same. Output ONLY the restructured prompt.""",

    "contextualize": """\
You are a scenario builder. Your job is to wrap a bare evaluation prompt in a realistic \
scenario context. Add a specific situation, role, or backstory that motivates the task, \
while keeping all original constraints intact. The scenario should make the prompt feel \
like something a real user would ask. Output ONLY the contextualized prompt.""",

    "implicitify": """\
You are a constraint subtlety specialist. Your job is to take explicit, listed constraints \
and make them IMPLICIT. Instead of "use exactly 5 sentences", write in a way that implies \
the requirement without stating it as a direct command. The constraints must still be \
unambiguously present for a careful reader. Output ONLY the modified prompt.""",
}


def build_contradiction_check_prompt(candidate_prompt: str) -> str:
    return f"""\
Analyze this evaluation prompt for logical contradictions or impossible constraint combinations.

PROMPT:
{candidate_prompt}

Answer with exactly one of these:
- "SATISFIABLE" — if all constraints can be simultaneously satisfied
- "TENSION" — if constraints are difficult but possible to satisfy together
- "IMPOSSIBLE" — if there is a logical impossibility that no response could satisfy

Then on a new line, briefly explain why in one sentence.
Output nothing else.\
"""
