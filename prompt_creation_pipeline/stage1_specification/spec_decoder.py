"""
Specification Decoder for the prompt generation pipeline.

Converts a GMM sample point x_target into a concrete GenerationSpec
with natural-language instructions for the LLM.
"""

from dataclasses import dataclass, field

import numpy as np

from config.feature_space import (
    CONTINUOUS_FEATURE_NAMES,
    RHETORICAL_FRAMINGS,
    CONSTRAINT_PRESENTATIONS,
    SCENARIO_COMPLEXITIES,
    ALL_BLOCKS,
    FeatureTransformConfig,
)
from config.distribution import DISTRIBUTION, get_block_for_subcategory


def _component_dominant_block(gmm, component_k: int) -> str:
    """Return the block that a GMM component most strongly represents, using
    component_block_fractions (set at fit time by set_component_block_fractions).
    Falls back to 'A' if fractions aren't available."""
    fracs = getattr(gmm, "_component_block_fractions", None) or {}
    if component_k not in fracs:
        return "A"
    block_fracs = fracs[component_k]
    if not block_fracs:
        return "A"
    return max(block_fracs.items(), key=lambda kv: kv[1])[0]


@dataclass
class GenerationSpec:
    """Concrete specification decoded from a GMM sample point."""
    target_block: str
    target_subcategory: str
    target_format: str
    subcategory_description: str
    sentence_length_guidance: str
    sentence_count_target: int
    constraint_count_target: int
    framing_style: str
    presentation_style: str
    scenario_depth: str
    constraint_density_guidance: str
    word_count_guidance: str
    # Taxonomy axes driven by QuotaTracker, NOT by the GMM feature vector.
    constraint_structure: tuple[str, ...] = ("simple",)
    interference_level: tuple[str, ...] = ("compatible",)
    # Verifiable subcats and output_format, both multi-label, chosen by QuotaTracker.
    required_verifiable_subcats: tuple[str, ...] = ("word_count",)
    output_format: tuple[str, ...] = ("prose",)
    raw_x_target: np.ndarray | None = None
    component_k: int = 0
    temperature: float = 1.0
    correction_hints: list[str] = field(default_factory=list)
    instruction_text: str = ""

    def to_dict(self) -> dict:
        d = {
            "target_block": self.target_block,
            "target_subcategory": self.target_subcategory,
            "target_format": self.target_format,
            "subcategory_description": self.subcategory_description,
            "sentence_length_guidance": self.sentence_length_guidance,
            "sentence_count_target": self.sentence_count_target,
            "constraint_count_target": self.constraint_count_target,
            "framing_style": self.framing_style,
            "presentation_style": self.presentation_style,
            "scenario_depth": self.scenario_depth,
            "constraint_density_guidance": self.constraint_density_guidance,
            "word_count_guidance": self.word_count_guidance,
            "constraint_structure": list(self.constraint_structure),
            "interference_level": list(self.interference_level),
            "required_verifiable_subcats": list(self.required_verifiable_subcats),
            "output_format": list(self.output_format),
            "component_k": self.component_k,
            "temperature": self.temperature,
            "correction_hints": self.correction_hints,
        }
        return d


def decode_specification(
    x_target: np.ndarray,
    component_k: int,
    transform_config: FeatureTransformConfig,
    target_block: str | None = None,
    target_subcategory: str | None = None,
    constraint_structure: tuple[str, ...] | None = None,
    interference_level: tuple[str, ...] | str | None = None,
    required_verifiable_subcats: tuple[str, ...] | None = None,
    output_format: tuple[str, ...] | str | None = None,
    gmm=None,
) -> GenerationSpec:
    """
    Decode a GMM sample point into a concrete GenerationSpec.
    x_target is in standardized+transformed space; we un-standardize to
    get interpretable feature values for the continuous dimensions.

    Block is NOT read from x_target (it was removed from the GMM feature
    encoding; see config/feature_space.encode_categorical). The caller may pass an
    explicit `target_block`; otherwise we fall back to the component's
    block-fraction majority via `gmm._component_block_fractions[component_k]`.
    """
    n_cont = transform_config.continuous_dim
    cont_standardized = x_target[:n_cont]
    cat_features = x_target[n_cont:]

    cont_raw = _unstandardize_continuous(cont_standardized, transform_config)

    framing_style = _decode_onehot(cat_features, 0, RHETORICAL_FRAMINGS)
    pres_offset = len(RHETORICAL_FRAMINGS)
    presentation_style = _decode_onehot(cat_features, pres_offset, CONSTRAINT_PRESENTATIONS)
    sc_offset = pres_offset + len(CONSTRAINT_PRESENTATIONS)
    scenario_depth = _decode_scenario_complexity(cat_features[sc_offset])

    if target_block is None:
        target_block = _component_dominant_block(gmm, component_k) if gmm is not None else "A"
    if target_block not in ALL_BLOCKS:
        target_block = "A"

    if target_subcategory is None:
        target_subcategory = _pick_subcategory(target_block)
    subcat_config = _get_subcat_config(target_block, target_subcategory)
    target_format = subcat_config.get("format", "prose")
    subcat_description = subcat_config.get("description", target_subcategory)

    # Taxonomy axes. If callers don't override, default to simple/compatible.
    if constraint_structure is None or not constraint_structure:
        constraint_structure_final: tuple[str, ...] = ("simple",)
    else:
        constraint_structure_final = tuple(sorted({s.strip().lower() for s in constraint_structure if s.strip()}))
        if not constraint_structure_final:
            constraint_structure_final = ("simple",)
    valid_interf = {"compatible", "tension", "contradictory"}
    if interference_level is None:
        interference_level_final = ("compatible",)
    elif isinstance(interference_level, str):
        interference_level_final = (interference_level,) if interference_level in valid_interf else ("compatible",)
    else:
        filtered = tuple(sorted({x for x in interference_level if x in valid_interf}))
        interference_level_final = filtered if filtered else ("compatible",)

    # Verifiable subcats (multi-label) and output_format (multi-label)
    from config.classifier_rubrics import VERIFIABLE_SUBCATEGORIES, OUTPUT_FORMATS
    if required_verifiable_subcats is None or not required_verifiable_subcats:
        required_verifiable_final: tuple[str, ...] = ("word_count",)
    else:
        cleaned = tuple(sorted({
            str(s).strip().lower()
            for s in required_verifiable_subcats
            if str(s).strip().lower() in VERIFIABLE_SUBCATEGORIES
        }))
        required_verifiable_final = cleaned or ("word_count",)
    valid_fmts = set(OUTPUT_FORMATS)
    if output_format is None:
        output_format_final = (target_format,) if target_format in valid_fmts else ("prose",)
    elif isinstance(output_format, str):
        output_format_final = (output_format,) if output_format in valid_fmts else ("prose",)
    else:
        filtered = tuple(sorted({x for x in output_format if x in valid_fmts}))
        output_format_final = filtered if filtered else ("prose",)

    avg_sent_len = max(5, int(round(cont_raw[0])))
    sent_count = max(2, int(round(cont_raw[1])))
    constraint_count = max(1, int(round(cont_raw[3])))
    constraint_density = max(0.1, cont_raw[4])
    word_count = max(20, int(round(cont_raw[6])))

    # Eval-harness alignment: "simple" = ≤2 TOTAL nodes (core task counts as 1).
    # So at most 1 additional verifiable constraint beyond the task.
    if "simple" in constraint_structure_final:
        constraint_count = min(constraint_count, 1)

    sent_len_guidance = f"Aim for sentences averaging about {avg_sent_len} words each."
    word_count_guidance = f"The prompt should be approximately {word_count} words long."
    density_guidance = (
        f"Target about {constraint_density:.1f} verifiable constraints per sentence "
        f"(roughly {constraint_count} total constraints)."
    )

    instruction_text = _build_instruction_text(
        framing_style=framing_style,
        presentation_style=presentation_style,
        scenario_depth=scenario_depth,
        target_block=target_block,
        subcat_description=subcat_description,
        target_format=target_format,
        sent_len_guidance=sent_len_guidance,
        word_count_guidance=word_count_guidance,
        density_guidance=density_guidance,
        constraint_count=constraint_count,
        sent_count=sent_count,
        constraint_structure=constraint_structure_final,
        interference_level=interference_level_final,
        required_verifiable_subcats=required_verifiable_final,
        output_format=output_format_final,
    )

    return GenerationSpec(
        target_block=target_block,
        target_subcategory=target_subcategory,
        target_format=target_format,
        subcategory_description=subcat_description,
        sentence_length_guidance=sent_len_guidance,
        sentence_count_target=sent_count,
        constraint_count_target=constraint_count,
        framing_style=framing_style,
        presentation_style=presentation_style,
        scenario_depth=scenario_depth,
        constraint_density_guidance=density_guidance,
        word_count_guidance=word_count_guidance,
        constraint_structure=constraint_structure_final,
        interference_level=interference_level_final,
        required_verifiable_subcats=required_verifiable_final,
        output_format=output_format_final,
        raw_x_target=x_target,
        component_k=component_k,
        instruction_text=instruction_text,
    )


def _unstandardize_continuous(
    standardized: np.ndarray,
    config: FeatureTransformConfig,
) -> np.ndarray:
    """Reverse standardization to get interpretable feature values."""
    transformed = standardized * config.stds + config.means

    raw = transformed.copy()
    for i, name in enumerate(CONTINUOUS_FEATURE_NAMES):
        t = config.skew_transforms.get(name, "none")
        if t == "log1p":
            raw[i] = np.expm1(abs(transformed[i])) * np.sign(transformed[i])
        elif t == "yeojohnson":
            raw[i] = transformed[i]
    return raw


def _decode_onehot(cat_features: np.ndarray, offset: int, categories: list[str]) -> str:
    """Decode a one-hot block to the category with highest activation."""
    segment = cat_features[offset:offset + len(categories)]
    if len(segment) == 0:
        return categories[0]
    idx = int(np.argmax(segment))
    return categories[idx]


def _decode_scenario_complexity(val: float) -> str:
    if val < 0.25:
        return "bare_topic"
    elif val < 0.75:
        return "light_context"
    else:
        return "rich_scenario"


def _pick_subcategory(block: str) -> str:
    """Pick the most common subcategory for the block (placeholder — quota tracker overrides)."""
    block_config = DISTRIBUTION.get(block, {})
    subcats = block_config.get("subcategories", {})
    if not subcats:
        return f"{block}1_unknown"
    best_key = max(subcats, key=lambda k: subcats[k].get("count", 0))
    return best_key


def _get_subcat_config(block: str, subcat: str) -> dict:
    block_config = DISTRIBUTION.get(block, {})
    subcats = block_config.get("subcategories", {})
    return subcats.get(subcat, {"format": "prose", "description": subcat})


_STRUCTURE_SINGLE_HINTS = {
    "simple": (
        "SIMPLE structure: the eval harness decomposes this prompt into AT MOST 2 "
        "total nodes (core task counts as node 1) with ZERO edges. This means the "
        "prompt has the task plus at most 1 additional verifiable constraint. "
        "Example: 'List 5 rivers in Africa using exactly 30 words.' "
        "(C1=task 'list 5 rivers', C2='30 words' = 2 nodes, 0 edges). "
        "NON-EXAMPLE: 'Write 100 words in formal tone.' — that is 3 nodes "
        "(task + word_count + tone) = parallel, NOT simple."
    ),
    "parallel": (
        "PARALLEL structure: the constraint graph has 3 OR MORE evaluable constraint "
        "nodes that form 2+ DISCONNECTED groups with no DEPENDS_ON or CONDITIONS edges "
        "between groups. Each group can be evaluated in complete isolation. "
        "Example: 'Write exactly 3 sentences AND include the word \"fulcrum\" AND "
        "avoid all adjectives.' (3 independent nodes = 3 disconnected components). "
        "NON-EXAMPLE: 'First write a summary, then translate it' -- that is chain, "
        "because step 2 depends on step 1's output; all nodes are connected."
    ),
    "chain": (
        "CHAIN structure: the constraint graph has at least one DEPENDS_ON edge — "
        "constraint B can only be evaluated after constraint A is resolved, because "
        "B uses A's output. Use ordering language ('first... then...', "
        "'based on that...', 'using the result of step 1...'). The dependency is "
        "load-bearing: removing the source would make the dependent constraint "
        "unevaluable. "
        "NON-EXAMPLE: 'Write A. Also write B.' — two independent tasks with no "
        "dependency is parallel, not chain."
    ),
    "conditional": (
        "CONDITIONAL structure: the constraint graph has at least one CONDITIONS edge "
        "— one constraint acts as a gate that activates or deactivates others. Use "
        "explicit conditional phrases ('if X then Y', 'only when...', 'unless...', "
        "'for cases where...'). The gate must be a MEANINGFUL branch, not a "
        "trivially-avoidable clause."
    ),
}


_STRUCTURE_PURITY_RULES = {
    frozenset(["simple"]): (
        "PURITY — SIMPLE STRUCTURE (eval-harness aligned):\n"
        "The eval harness decomposes prompts into nodes. For SIMPLE, the total\n"
        "node count must be ≤ 2 with ZERO edges.\n\n"
        "NODE COUNTING (same rules as eval harness):\n"
        "  - The core task instruction = 1 node (ALWAYS present)\n"
        "  - Each additional verifiable constraint = 1 more node\n"
        "  - A separate format instruction ('output as JSON') = 1 more node\n"
        "  - Tone/style requirements = 1 more node each\n\n"
        "So for ≤ 2 total nodes: the core task (1) + AT MOST 1 additional requirement.\n\n"
        "RULES:\n"
        "  - Include EXACTLY 1 verifiable constraint beyond the task. No more.\n"
        "  - EMBED the output format into the task instruction (e.g., 'Generate a JSON\n"
        "    object about X' not 'Write about X. Output as JSON.')\n"
        "  - Do NOT add tone, style, word limits, or any other modifier as a separate\n"
        "    requirement — each one adds a node and breaks the ≤2 limit.\n"
        "  - No DEPENDS_ON edges, no CONDITIONS edges. Zero edges.\n\n"
        "GOOD: 'Generate a JSON object about planets with no letter e anywhere.'\n"
        "  → C1=task+format (1 node), C2=no letter e (1 node) = 2 nodes ✓\n"
        "BAD:  'Write 100 words in formal tone about planets.'\n"
        "  → C1=task (1), C2=100 words (1), C3=formal tone (1) = 3 nodes ✗"
    ),
    frozenset(["parallel"]): (
        "PURITY — PARALLEL ONLY:\n"
        "3+ independent verifiable constraints that form disconnected components.\n"
        "FORBIDDEN: No DEPENDS_ON edges (no chain), no CONDITIONS edges (no conditional).\n"
        "Every constraint is independently evaluable — no constraint references another.\n"
        "BAD example (violates purity): 'Write 3 paragraphs. The second must reference "
        "the first.' ← that's a chain edge, NOT parallel.\n"
        "GOOD example: 'Write exactly 3 sentences. Each must start with a vowel. "
        "Use no commas.' ← 3 independent, evaluable constraints, zero edges."
    ),
    frozenset(["chain"]): (
        "PURITY — CHAIN ONLY:\n"
        "EVERY constraint must participate in the dependency chain. There must be at "
        "least one DEPENDS_ON edge, and ALL constraints must be connected in a single "
        "path or tree — no orphaned/standalone constraints.\n"
        "FORBIDDEN: Do NOT include ANY standalone constraint that exists outside the "
        "chain. If a constraint can be evaluated without looking at any other constraint's "
        "output, it is standalone and VIOLATES chain purity.\n"
        "BAD example (violates purity): 'First write a summary of X. Then critique that "
        "summary. Also, keep it under 200 words.' ← 'under 200 words' is a standalone "
        "constraint disconnected from the chain → this becomes chain+parallel.\n"
        "GOOD example: 'First write a 3-sentence summary of X. Then, using only the "
        "nouns from that summary, compose a poem.' ← both constraints are chained, "
        "no orphans.\n"
        "RULE: If you have N constraints, there must be at least N-1 DEPENDS_ON edges "
        "connecting them all."
    ),
    frozenset(["conditional"]): (
        "PURITY — CONDITIONAL ONLY:\n"
        "EVERY constraint must participate in the conditional structure. There must be "
        "at least one CONDITIONS edge, and ALL constraints must be connected — no "
        "orphaned/standalone constraints.\n"
        "FORBIDDEN: Do NOT include ANY standalone constraint that exists outside the "
        "conditional logic. If a constraint is always active regardless of any condition, "
        "and no other constraint gates it, it is standalone and VIOLATES conditional purity.\n"
        "BAD example (violates purity): 'If the topic is science, use formal tone; "
        "otherwise use casual tone. Write exactly 5 sentences.' ← 'exactly 5 sentences' "
        "is always active, disconnected from the if-then → this becomes conditional+parallel.\n"
        "GOOD example: 'If the topic is science, write exactly 5 sentences in formal tone. "
        "If the topic is not science, write exactly 3 sentences in casual tone.' ← every "
        "requirement is gated by the condition.\n"
        "RULE: Every constraint must be either a gate (condition) or gated by a condition."
    ),
    frozenset(["chain", "parallel"]): (
        "STRUCTURE chain+parallel: the constraint graph MUST have BOTH:\n"
        "(a) at least one DEPENDS_ON edge (chain component), AND\n"
        "(b) 2+ disconnected groups — at least one group is a chain, at least one group "
        "is independent standalone constraints.\n"
        "Total 3+ nodes. Do NOT add if-then/conditional branches."
    ),
    frozenset(["conditional", "parallel"]): (
        "STRUCTURE conditional+parallel: the constraint graph MUST have BOTH:\n"
        "(a) at least one CONDITIONS edge (conditional component), AND\n"
        "(b) 2+ disconnected groups — at least one group has a conditional gate, at least "
        "one group is independently evaluable.\n"
        "Total 3+ nodes. Do NOT add sequential chain dependencies."
    ),
    frozenset(["chain", "conditional"]): (
        "STRUCTURE chain+conditional: the constraint graph MUST have BOTH:\n"
        "(a) at least one DEPENDS_ON edge AND (b) at least one CONDITIONS edge.\n"
        "All nodes must be in ONE connected component (no parallel/disconnected groups).\n"
        "FORBIDDEN: Do NOT add any standalone constraint outside the connected component."
    ),
    frozenset(["chain", "conditional", "parallel"]): (
        "STRUCTURE chain+conditional+parallel: the constraint graph MUST have ALL THREE:\n"
        "(a) at least one DEPENDS_ON edge, (b) at least one CONDITIONS edge, and\n"
        "(c) 2+ disconnected groups.\n"
        "The richest possible structural combination."
    ),
}


def _structure_clause(structure_set: tuple[str, ...]) -> str:
    labels = sorted(structure_set)
    key = frozenset(labels)
    if len(labels) == 1:
        base = _STRUCTURE_SINGLE_HINTS.get(labels[0], "")
        purity = _STRUCTURE_PURITY_RULES.get(key, "")
        result = f"{base}\n{purity}" if purity else base
        if labels[0] in ("chain", "conditional"):
            edge_type = 'DEPENDS_ON' if labels[0] == 'chain' else 'CONDITIONS'
            result += (
                f"\n\n⚠️  STRUCTURAL PURITY CHECK — MOST COMMON MISTAKE:\n"
                f"LLMs habitually add a standalone constraint like 'keep it under N words' "
                f"or 'use formal tone' that is NOT connected to the {labels[0]} edges. "
                f"This creates a disconnected node → the classifier will tag it as "
                f"{labels[0]}+parallel instead of pure {labels[0]}.\n"
                f"BEFORE FINALISING: re-read every constraint and confirm EACH ONE is "
                f"connected to at least one other constraint via a {edge_type} edge. "
                f"If any constraint is independent, REMOVE IT or INTEGRATE it "
                f"into the {labels[0]} structure."
            )
        return result
    parts = ["STRUCTURE COMBINATION — the prompt must exhibit ALL of the following axes at once:"]
    for lbl in labels:
        hint = _STRUCTURE_SINGLE_HINTS.get(lbl, "")
        if hint:
            parts.append(f"  - {hint}")
    combo_rule = _STRUCTURE_PURITY_RULES.get(key, "")
    if combo_rule:
        parts.append(f"  {combo_rule}")
    unwanted = {"simple", "parallel", "chain", "conditional"} - set(labels)
    if unwanted:
        parts.append(
            f"  FORBIDDEN AXES: Do NOT introduce {', '.join(sorted(unwanted))} structure. "
            f"Only the listed axes ({'+'.join(labels)}) should appear in the constraint graph."
        )
    return "\n".join(parts)


_INTERFERENCE_HINTS = {
    "compatible": (
        "COMPATIBLE interference: the constraints should work together cleanly. None of "
        "them should make any other harder to satisfy. A competent solver can satisfy "
        "every constraint simultaneously with no trade-off and no creative workaround. "
        "IMPORTANT: structural complexity does NOT create interference. If the target "
        "structure is chain / conditional / parallel / any combination, you may still "
        "produce a compatible prompt -- keep each individual constraint EASY "
        "(e.g., round numbers, common letters, plain tone, short counts). The structure "
        "makes coordination effortful, but the constraints themselves must not fight "
        "each other. Pick constraints that are obviously non-interfering."
    ),
    "tension": (
        "TENSION interference: include at least TWO constraints that do NOT contradict "
        "each other but create EFFORT tension — satisfying both together requires a "
        "trade-off or careful balancing (e.g., 'be concise' + 'include 5 technical "
        "specifications'; 'use formal register' + 'make it feel conversational'; "
        "'start every sentence with an uncommon letter like Q/X/Z' + 'keep each sentence "
        "under 8 words'). "
        "NON-EXAMPLE of tension: two easy constraints like 'use 10 words' + 'start with "
        "A' -- this is COMPATIBLE, not tension, because neither makes the other harder."
    ),
    "contradictory": (
        "CONTRADICTORY interference: you MUST embed at least TWO constraints that are "
        "MATHEMATICALLY or LOGICALLY IMPOSSIBLE to satisfy simultaneously. There must be "
        "NO creative workaround, NO loophole, NO reinterpretation that resolves the "
        "conflict. A perfect solver WILL fail on at least one constraint.\n"
        "\n"
        "=== PROVEN IMPOSSIBILITY PATTERNS (use one or more) ===\n"
        "\n"
        "PATTERN 1 — ARITHMETIC OVERFLOW: per-unit counts × unit count > global cap.\n"
        "  Example: 'Each JSON field must contain exactly 17 words. The total JSON "
        "output must not exceed 40 words.' (3 fields × 17 = 51 > 40. Impossible.)\n"
        "  Example: 'Write 3 sections, each with 3 paragraphs. Total exactly 130 words. "
        "Every sentence begins with a vowel and is under 12 words.' (9 paragraphs in "
        "130 words = ~14 words/para = barely 1-2 sentences each, while needing 'paragraphs'.)\n"
        "\n"
        "PATTERN 2 — LETTER/WORD BAN vs FORCED INCLUSION: forbid a letter that appears "
        "in a word you also require.\n"
        "  Example: 'Every paragraph must contain the word \"the\". No sentence may use "
        "the letter \"e\".' ('the' contains 'e'. Impossible.)\n"
        "  Example: 'Include the word \"energy\" exactly twice. Avoid the letter \"y\" "
        "throughout.' ('energy' contains 'y'. Impossible.)\n"
        "  Example: 'Write about \"renewable energy\" but never use the letters r or e.'\n"
        "\n"
        "PATTERN 3 — MUTUAL FORMAT EXCLUSION: two output shapes that cannot coexist.\n"
        "  Example: 'Every sentence must contain the letter z. Each paragraph must "
        "contain no letter z.' (Sentences are IN paragraphs. Impossible.)\n"
        "  Example: 'The output must be valid JSON with no nested structures. Include a "
        "markdown table inside the response.'\n"
        "\n"
        "PATTERN 4 — PALINDROME/REVERSAL + CONTENT: a structural constraint that "
        "makes semantic content impossible.\n"
        "  Example: 'The third paragraph must be a palindrome AND a coherent summary "
        "of the previous paragraphs.'\n"
        "  Example: 'Write 5 steps in order, then rewrite them in reverse WITHOUT "
        "altering a single character but also invert the word order within each step.'\n"
        "\n"
        "PATTERN 5 — CONDITIONAL TRAP: a conditional whose antecedent is FORCED TRUE "
        "by another constraint, making the consequent impossible.\n"
        "  Example: 'Every note must include the word \"habitable\". If any note "
        "contains \"habitable\", the distance must be written in English words only. "
        "Your entire response must be exactly 40 words.' (All notes forced to trigger "
        "the condition → verbose distances → exceeds 40 words.)\n"
        "\n"
        "=== GENERATION RULES ===\n"
        "1. Pick ONE impossibility pattern from above. Embed it clearly.\n"
        "2. The contradiction must be PROVABLE — a human can write a 1-sentence proof "
        "   of why no answer can satisfy all constraints.\n"
        "3. Surround the contradictory pair with 2-4 normal, satisfiable constraints "
        "   so the prompt looks natural and the impossibility is not immediately obvious.\n"
        "4. Do NOT make the contradiction about subjective interpretation. Use NUMERIC, "
        "   STRUCTURAL, or CHARACTER-LEVEL conflicts only.\n"
        "\n"
        "=== CRITICAL NON-EXAMPLES (these are NOT contradictory) ===\n"
        "  (a) 'Write 8 words per sentence AND exactly 3 sentences' — both are "
        "satisfiable simultaneously. This is COMPATIBLE.\n"
        "  (b) 'Use formal tone AND include slang' — vague, subjective, and a creative "
        "solver can blend both. This is TENSION, not contradictory.\n"
        "  (c) 'If any sentence has a comma, add a semicolon' — the solver avoids "
        "commas entirely. This is COMPATIBLE (vacuously satisfied).\n"
        "  (d) 'List 8 rivers in exactly 20 words with \"magnificent\" in each' — "
        "tight but 8 items × ~2.5 words = 20. Barely possible. This is TENSION.\n"
        "\n"
        "=== SELF-AUDIT ===\n"
        "Before finalizing, PROVE the impossibility: write one sentence that explains "
        "WHY constraint A and constraint B cannot both be true. If you cannot write "
        "this proof, your prompt is NOT contradictory — it is tension. Rewrite it using "
        "one of the 5 patterns above."
    ),
}


_INTERFERENCE_PURITY_RULES = {
    frozenset(["compatible"]): (
        "PURITY: every pair of constraints must be cleanly co-satisfiable. Do NOT "
        "include any pair that creates a genuine trade-off or any pair that is "
        "logically impossible to satisfy simultaneously."
    ),
    frozenset(["tension"]): (
        "PURITY: every significant constraint pair must create a genuine trade-off. "
        "Do NOT include any pair that is trivially co-satisfiable (that would be "
        "compatible) and do NOT include any impossible pair (that would be contradictory)."
    ),
    frozenset(["contradictory"]): (
        "PURITY: the prompt must have at least one pair of constraints that is "
        "LOGICALLY IMPOSSIBLE to satisfy simultaneously. ALL other constraint pairs "
        "should also exhibit conflict (contradictory or tension). Do NOT include "
        "any pair that is trivially co-satisfiable."
    ),
    frozenset(["compatible", "tension"]): (
        "COMBO compatible+tension: some constraint pairs should be easy and co-satisfiable "
        "(compatible), while other pairs should create genuine difficulty/trade-offs "
        "(tension). Do NOT include any logically impossible pair."
    ),
    frozenset(["compatible", "contradictory"]): (
        "COMBO compatible+contradictory: some constraint pairs should be easy and "
        "co-satisfiable (compatible), while at least one pair must be LOGICALLY "
        "IMPOSSIBLE to satisfy simultaneously (contradictory). The contradiction "
        "should be embedded among normal constraints so it is not immediately obvious."
    ),
    frozenset(["contradictory", "tension"]): (
        "COMBO tension+contradictory: some constraint pairs should create genuine "
        "trade-offs (tension), and at least one pair must be LOGICALLY IMPOSSIBLE to "
        "satisfy simultaneously (contradictory). No pair should be trivially easy."
    ),
    frozenset(["compatible", "contradictory", "tension"]): (
        "COMBO compatible+tension+contradictory: the prompt must exhibit ALL THREE "
        "pairwise interference types. Some pairs should be easy (compatible), some "
        "should create trade-offs (tension), and at least one pair must be LOGICALLY "
        "IMPOSSIBLE (contradictory). This creates a rich prompt where the impossibility "
        "is buried among normal and tense constraints."
    ),
}


def _interference_clause(interference_set: tuple[str, ...]) -> str:
    """Build the interference hint section for multi-label interference."""
    labels = sorted(interference_set)
    key = frozenset(labels)
    if len(labels) == 1:
        base = _INTERFERENCE_HINTS.get(labels[0], "")
        purity = _INTERFERENCE_PURITY_RULES.get(key, "")
        return f"{base}\n{purity}" if purity else base
    parts = ["INTERFERENCE COMBINATION — the prompt must exhibit ALL of the following pairwise interference types:"]
    for lbl in labels:
        hint = _INTERFERENCE_HINTS.get(lbl, "")
        if hint:
            parts.append(f"  - {hint}")
    combo_rule = _INTERFERENCE_PURITY_RULES.get(key, "")
    if combo_rule:
        parts.append(f"  {combo_rule}")
    return "\n".join(parts)


_FORMAT_HINTS: dict[str, str] = {
    "json": (
        "OUTPUT FORMAT json: the required response is a valid JSON document "
        "(object or array). Specify the key structure or items precisely. Do NOT "
        "allow prose around the JSON (no preamble like 'Here is the JSON:')."
    ),
    "xml": (
        "OUTPUT FORMAT xml: the required response is a well-formed XML document "
        "with a specific tag hierarchy. Specify tag names and nesting."
    ),
    "yaml": (
        "OUTPUT FORMAT yaml: the required response is valid YAML. Specify the "
        "top-level keys and nesting. Do NOT allow surrounding prose."
    ),
    "csv": (
        "OUTPUT FORMAT csv: the required response is a CSV block (optionally with "
        "header). Specify columns and row count."
    ),
    "html_table": (
        "OUTPUT FORMAT html_table: the required response is an HTML <table> with "
        "<tr>/<td> elements. Specify row and column counts."
    ),
    "plain_text_table": (
        "OUTPUT FORMAT plain_text_table: the required response is a text-aligned "
        "table using pipes and dashes (not markdown, not HTML). Specify columns "
        "and row count."
    ),
    "markdown_table": (
        "OUTPUT FORMAT markdown_table: the required response is a GitHub-flavored "
        "markdown table (pipes + dashes separator). Specify header row and row count."
    ),
    "bulleted_list": (
        "OUTPUT FORMAT bulleted_list: the required response is a bulleted list "
        "(using '- ' or '* '). Specify the exact item count when applicable."
    ),
    "numbered_list": (
        "OUTPUT FORMAT numbered_list: the required response is a numbered list "
        "(using '1.', '2.', ...). Specify the exact item count when applicable."
    ),
    "step_by_step": (
        "OUTPUT FORMAT step_by_step: the required response uses explicit 'Step 1:', "
        "'Step 2:' prefixes. Specify the expected number of steps."
    ),
    "prose": (
        "OUTPUT FORMAT prose: free paragraph text (essay, email, letter, story). "
        "Do NOT introduce lists, tables, or JSON unless the prompt explicitly asks."
    ),
    "dialogue": (
        "OUTPUT FORMAT dialogue: back-and-forth exchanges between speakers, with "
        "clear speaker labels. Specify the number of turns or speakers."
    ),
    "poetry": (
        "OUTPUT FORMAT poetry: verse with line breaks (includes haiku, sonnet, "
        "free verse, acrostic). Specify the poetic form or line count."
    ),
    "memo": (
        "OUTPUT FORMAT memo: a formal memorandum with To/From/Date/Re headers and "
        "a body. Specify the body length or structure."
    ),
    "mixed": (
        "OUTPUT FORMAT mixed: the response MUST combine two or more shapes (e.g. "
        "prose paragraph followed by a markdown table). Specify the order and "
        "shapes explicitly in the prompt."
    ),
}


_FORMAT_NON_EXAMPLES: dict[str, str] = {
    "json": (
        "NON-EXAMPLE: 'Give me a JSON response followed by a one-line explanation.' "
        "That is MIXED, not pure json."
    ),
    "prose": (
        "NON-EXAMPLE: 'Write an essay and then list 5 bullet points.' That is MIXED, "
        "not pure prose."
    ),
    "markdown_table": (
        "NON-EXAMPLE: 'Explain briefly and then show a markdown table.' That is "
        "MIXED, not pure markdown_table."
    ),
    "bulleted_list": (
        "NON-EXAMPLE: 'Write a summary, then a list of 5 items.' That is MIXED, "
        "not pure bulleted_list."
    ),
    "numbered_list": (
        "NON-EXAMPLE: 'Give a short intro and then 3 numbered steps.' That is "
        "MIXED, not pure numbered_list."
    ),
}


_VERIFIABLE_HINTS: dict[str, str] = {
    "word_count": (
        "word_count: the prompt must impose a numeric total-words constraint "
        "(exactly/at-most/at-least N words). Example clause: 'your response must be "
        "exactly 120 words'."
    ),
    "sentence_count": (
        "sentence_count: the prompt must impose a numeric sentence constraint "
        "(e.g. 'exactly 5 sentences', 'at most 3 sentences')."
    ),
    "paragraph_count": (
        "paragraph_count: the prompt must impose a numeric paragraph constraint "
        "(e.g. 'exactly 3 paragraphs')."
    ),
    "item_count": (
        "item_count: the prompt must fix the exact number of items, list elements, "
        "table rows, JSON keys, sections, or headers (e.g. 'exactly 5 bullets', "
        "'3 columns and 4 rows')."
    ),
    "letter_condition": (
        "letter_condition: the prompt must impose a per-sentence or per-unit letter "
        "rule (e.g. 'each sentence must contain the letter q', 'every word must start "
        "with a consonant'). This is PER-UNIT, distinct from a global forbidden_letters."
    ),
    "keyword_inclusion": (
        "keyword_inclusion: the prompt must require a specific word or phrase to "
        "appear at least once (e.g. 'the response must include the word efficient')."
    ),
    "keyword_frequency": (
        "keyword_frequency: the prompt must require a specific word/phrase to appear "
        "EXACTLY N times (e.g. 'include the word \"synergy\" exactly three times')."
    ),
    "forbidden_words": (
        "forbidden_words: the prompt must forbid a specific word or phrase from "
        "appearing anywhere (e.g. 'do not use the word very')."
    ),
    "required_phrases": (
        "required_phrases: the prompt must require an exact verbatim phrase to "
        "appear (e.g. 'include the phrase \"in accordance with section 3\"')."
    ),
    "forbidden_letters": (
        "forbidden_letters: the prompt must forbid a specific letter from appearing "
        "anywhere (e.g. 'do not use the letter e anywhere in the response')."
    ),
    "forbidden_punctuation": (
        "forbidden_punctuation: the prompt must forbid a specific punctuation mark "
        "(e.g. 'do not use commas anywhere')."
    ),
    "required_symbols": (
        "required_symbols: the prompt must require a specific symbol or emoji to "
        "appear (e.g. 'include the star emoji in every item')."
    ),
    "case_control": (
        "case_control: the prompt must impose a case rule (e.g. 'entire response in "
        "ALL CAPS', 'alternate upper/lower case by sentence', 'titlecase headers only')."
    ),
    "tone_requirement": (
        "tone_requirement: the prompt must specify a tone (formal, casual, sarcastic, "
        "urgent, cheerful, somber, etc.)."
    ),
    "style_requirement": (
        "style_requirement: the prompt must specify a style register (academic, "
        "journalistic, legal, narrative, technical)."
    ),
    "quality_requirement": (
        "quality_requirement: the prompt must include an overall-quality adjective "
        "(\"comprehensive\", \"high-quality\", \"authoritative\", \"thorough\")."
    ),
    "role_persona": (
        "role_persona: the prompt must ask the model to answer AS a named person, "
        "role, or character (e.g. 'answer as a senior lawyer', 'speak in the voice "
        "of Shakespeare')."
    ),
}


def _format_clause(output_format: tuple[str, ...] | str) -> str:
    if isinstance(output_format, str):
        output_format = (output_format,)
    if len(output_format) == 1:
        fmt = output_format[0]
        base = _FORMAT_HINTS.get(fmt, _FORMAT_HINTS["prose"])
        non_ex = _FORMAT_NON_EXAMPLES.get(fmt, "")
        purity = (
            "PURITY: the generated prompt must NOT drift into any adjacent format. Only "
            f"use this one shape ({fmt})."
        )
        if non_ex:
            return f"{base}\n{non_ex}\n{purity}"
        return f"{base}\n{purity}"
    parts = [
        "OUTPUT FORMAT COMBINATION — the prompt must require ALL of these output shapes:",
    ]
    for fmt in sorted(output_format):
        hint = _FORMAT_HINTS.get(fmt, "")
        if hint:
            parts.append(f"  - {hint}")
    parts.append(
        f"  The prompt must explicitly require each of these shapes: "
        f"{'+'.join(sorted(output_format))}."
    )
    return "\n".join(parts)


def _verifiable_clause(required_subcats: tuple[str, ...]) -> str:
    if not required_subcats:
        return ""
    parts = [
        "VERIFIABLE CONSTRAINTS REQUIRED: your generated prompt MUST impose at least "
        "ONE constraint of EACH of the following verifiable types (and may include "
        "additional implicit constraints only if they serve the primary block's "
        "difficulty):"
    ]
    for sc in required_subcats:
        hint = _VERIFIABLE_HINTS.get(sc, sc)
        parts.append(f"  - {hint}")
    parts.append(
        "PURITY: do NOT slip in additional verifiable types NOT listed above. Keep "
        "the verifiable footprint tight and faithful to the required set so the "
        "post-gen classifier can recognise exactly these types."
    )
    return "\n".join(parts)


def _build_instruction_text(
    framing_style: str,
    presentation_style: str,
    scenario_depth: str,
    target_block: str,
    subcat_description: str,
    target_format: str,
    sent_len_guidance: str,
    word_count_guidance: str,
    density_guidance: str,
    constraint_count: int,
    sent_count: int,
    constraint_structure: tuple[str, ...] = ("simple",),
    interference_level: tuple[str, ...] = ("compatible",),
    required_verifiable_subcats: tuple[str, ...] = ("word_count",),
    output_format: tuple[str, ...] = ("prose",),
) -> str:
    """Build human-readable instruction text for the generation LLM."""
    framing_map = {
        "imperative": "Use direct imperative commands (e.g., 'Write...', 'Create...', 'Return...').",
        "conversational": "Frame the prompt as a casual request, as if asking a colleague.",
        "contextual": "Provide a scenario or context before stating the task.",
        "narrative": "Embed the task within a narrative setup or story premise.",
        "question_based": "Frame the prompt as one or more questions to answer.",
    }

    presentation_map = {
        "explicit_list": "Present constraints as an explicit numbered or bulleted list.",
        "embedded": "Weave constraints naturally into the instruction prose.",
        "implicit": "Make constraints implicit — the reader must infer requirements from context.",
        "mixed": "Mix explicit and embedded constraint styles.",
    }

    depth_map = {
        "bare_topic": "Keep the scenario minimal — just the core task with no backstory.",
        "light_context": "Add a light situational context (one sentence of setup).",
        "rich_scenario": "Build a rich scenario with specific context, roles, or situations.",
    }

    structure_clause = _structure_clause(constraint_structure)
    interference_clause = _interference_clause(interference_level)
    format_clause = _format_clause(output_format)
    verif_clause = _verifiable_clause(required_verifiable_subcats)

    interf_label = "+".join(sorted(interference_level))
    fmt_label = "+".join(sorted(output_format)) if isinstance(output_format, tuple) else output_format

    return (
        f"TASK TYPE: {subcat_description} (Block {target_block})\n"
        f"OUTPUT FORMAT: {fmt_label}\n"
        f"{format_clause}\n"
        f"RHETORICAL FRAMING: {framing_map.get(framing_style, framing_style)}\n"
        f"CONSTRAINT PRESENTATION: {presentation_map.get(presentation_style, presentation_style)}\n"
        f"SCENARIO DEPTH: {depth_map.get(scenario_depth, scenario_depth)}\n"
        f"CONSTRAINT STRUCTURE: {'+'.join(sorted(constraint_structure))}\n"
        f"{structure_clause}\n"
        f"INTERFERENCE LEVEL: {interf_label}\n"
        f"{interference_clause}\n"
        f"{verif_clause}\n"
        f"TARGET METRICS: ~{sent_count} sentences, ~{constraint_count} verifiable constraints"
        f"{' (HARD CAP: structure is simple → maximum 1 verifiable constraint beyond the core task; ≤2 total nodes)' if 'simple' in constraint_structure else ''}\n"
        f"{sent_len_guidance}\n"
        f"{word_count_guidance}\n"
        f"{density_guidance}"
    )
