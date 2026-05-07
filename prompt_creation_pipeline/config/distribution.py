"""
Distribution targets for the pipeline.
7 blocks, 38 subcategories. Block F dropped.

Extends each subcategory with structure/interference targets under a softened-blend
distribution (0.5 x observed + 0.5 x uniform) to guarantee coverage of all cells.
"""

DISTRIBUTION = {
    "A": {
        "name": "Structural Output Constraints",
        "total": 200,
        "subcategories": {
            "A1_json_schema": {
                "count": 35,
                "format": "json",
                "description": "Schema-constrained JSON with exact keys and field order",
            },
            "A2_xml_hierarchy": {
                "count": 30,
                "format": "xml",
                "description": "Valid parseable XML with exact tag hierarchy",
            },
            "A3_yaml_structure": {
                "count": 25,
                "format": "yaml",
                "description": "YAML output with exact indentation and key structure",
            },
            "A4_csv_exact": {
                "count": 30,
                "format": "csv",
                "description": "CSV with exact column count, row count, and header names",
            },
            "A5_html_table": {
                "count": 25,
                "format": "html_table",
                "description": "HTML table with exact row, column, and cell constraints",
            },
            "A6_plain_text_table": {
                "count": 20,
                "format": "plain_text_table",
                "description": "Plain text aligned table with fixed column widths",
            },
            "A7_markdown_table": {
                "count": 35,
                "format": "markdown_table",
                "description": "Markdown table with per-cell word limits",
            },
        },
    },
    "B": {
        "name": "Lexical and Symbolic Constraints",
        "total": 140,
        "subcategories": {
            "B1_forbidden_punctuation": {
                "count": 25,
                "format": "prose",
                "description": "Forbidden punctuation (no commas in entire response)",
            },
            "B2_forbidden_letter": {
                "count": 25,
                "format": "prose",
                "description": "Forbidden letter (entire response avoids one specific letter)",
            },
            "B3_required_symbol": {
                "count": 20,
                "format": "mixed",
                "description": "Required symbol insertion in every sentence",
            },
            "B4_case_control": {
                "count": 20,
                "format": "prose",
                "description": "Case control across sections (all caps then all lowercase)",
            },
            "B5_strict_word_count": {
                "count": 25,
                "format": "prose",
                "description": "Strict word count band with zero tolerance",
            },
            "B6_stacked_lexical": {
                "count": 25,
                "format": "prose",
                "description": "Stacked lexical constraints (keyword + forbidden word + case)",
            },
        },
    },
    "C": {
        "name": "Stylistic and Tonal Control",
        "total": 120,
        "subcategories": {
            "C1_shakespearean": {
                "count": 20,
                "format": "prose",
                "description": "Shakespearean voice / early modern English register",
            },
            "C2_legal_memo": {
                "count": 20,
                "format": "memo",
                "description": "Formal legal memo register",
            },
            "C3_sarcastic": {
                "count": 15,
                "format": "prose",
                "description": "Sustained sarcastic / ironic tone",
            },
            "C4_persona_locked": {
                "count": 20,
                "format": "prose",
                "description": "Output locked to a specific named persona voice",
            },
            "C5_register_switch": {
                "count": 15,
                "format": "prose",
                "description": "Mid-response register switch (formal <-> casual)",
            },
            "C6_poetry_structural": {
                "count": 15,
                "format": "poetry",
                "description": "Poetry in a specific structural form (villanelle, sonnet, etc.) where voice dominates",
            },
            "C7_dialogue": {
                "count": 15,
                "format": "dialogue",
                "description": "Dialogue format with voice/register constraints per speaker",
            },
        },
    },
    "D": {
        "name": "Content Filtering and Domain Constraints",
        "total": 120,
        "subcategories": {
            "D1_temporal_lock": {
                "count": 25,
                "format": "json",
                "description": "Temporal domain lock with JSON output",
            },
            "D2_geographic_lock": {
                "count": 25,
                "format": "csv",
                "description": "Geographic domain lock with CSV output",
            },
            "D3_source_bounded": {
                "count": 25,
                "format": "prose",
                "description": "Source-bounded generation (answer only from provided passage)",
            },
            "D4_numeric_constraint": {
                "count": 25,
                "format": "plain_text_table",
                "description": "Numeric constraint satisfaction with plain text table",
            },
            "D5_exclusion_bounded": {
                "count": 20,
                "format": "numbered_list",
                "description": "Exclusion-bounded domain with numbered list",
            },
        },
    },
    "E": {
        "name": "Logical and Multi-Hop Task Constraints",
        "total": 120,
        "subcategories": {
            "E1_conditional_branching": {
                "count": 30,
                "format": "mixed",
                "description": "Conditional branching with verifiable trigger",
            },
            "E2_conflict_prioritization": {
                "count": 30,
                "format": "json",
                "description": "Explicit constraint prioritization when conflicts exist",
            },
            "E3_sequential_chain": {
                "count": 35,
                "format": "step_by_step",
                "description": "Sequential transformation chain",
            },
            "E4_verification": {
                "count": 25,
                "format": "numbered_list",
                "description": "Verification task (identify contradiction in provided text)",
            },
        },
    },
    "G": {
        "name": "Ordering and Patterning",
        "total": 100,
        "subcategories": {
            "G1_alphabetical_sequencing": {
                "count": 25,
                "format": "prose",
                "description": "Alphabetical sentence sequencing",
            },
            "G2_acrostic": {
                "count": 25,
                "format": "poetry",
                "description": "Acrostic constraint (first letters spell a word)",
            },
            "G3_section_constraints": {
                "count": 20,
                "format": "prose",
                "description": "One sentence per section with bold headers",
            },
            "G4_alternating_pattern": {
                "count": 20,
                "format": "prose",
                "description": "Fixed sentence length alternating pattern",
            },
            "G5_yaml_creative": {
                "count": 10,
                "format": "yaml",
                "description": "YAML-structured creative output",
            },
        },
    },
    "H": {
        "name": "Combinatorial Constraint Stacking",
        "total": 100,
        "subcategories": {
            "H1_format_lexical_count": {
                "count": 30,
                "format": "markdown_table",
                "description": "Format + lexical + count (3-way stack)",
            },
            "H2_format_style_negation": {
                "count": 25,
                "format": "numbered_list",
                "description": "Format + style + negation (3-way stack)",
            },
            "H3_five_way_stack": {
                "count": 25,
                "format": "json",
                "description": "5-way constraint stack",
            },
            "H4_constraint_dense": {
                "count": 20,
                "format": "bulleted_list",
                "description": "Constraint-dense minimal prompt (7+ constraints)",
            },
        },
    },
}


def get_all_subcategories():
    """Yields (block_key, subcat_key, subcat_config) for every subcategory."""
    for block_key, block in DISTRIBUTION.items():
        for subcat_key, subcat in block["subcategories"].items():
            yield block_key, subcat_key, subcat


def get_total_target():
    return sum(b["total"] for b in DISTRIBUTION.values())


def get_block_for_subcategory(subcat_key: str) -> str | None:
    """Return the block key for a given subcategory key."""
    for block_key, block in DISTRIBUTION.items():
        if subcat_key in block["subcategories"]:
            return block_key
    return None


# ---------------------------------------------------------------------------
# Multi-axis distribution targets (structure + interference).
#
# Generation is now driven by THREE independent distributions, not just block:
#   1. block x subcategory  -> from DISTRIBUTION (above). Enforces format variety.
#   2. constraint_structure -> multi-label set drawn from STRUCTURE_TARGETS.
#   3. interference_level   -> one of {compatible, tension, contradictory}.
#
# Structure sets are canonical tuples of sorted labels aligned with the eval
# harness graph-based definitions: simple (<=2 nodes, 0 edges), chain (DEPENDS_ON),
# conditional (CONDITIONS), parallel (2+ disconnected components, >=3 nodes).
# `simple` is a LEAF label — it cannot co-occur with chain/conditional (which
# require edges) or parallel (which requires >=3 nodes). `simple`-only is held
# to 5% per user direction. Interference skews toward tension with equal mass
# on the extremes.
# ---------------------------------------------------------------------------

STRUCTURE_TARGETS: dict[tuple[str, ...], float] = {
    ("simple",):                           0.05,
    ("parallel",):                         0.14,
    ("chain",):                            0.15,
    ("conditional",):                      0.15,
    ("chain", "parallel"):                 0.14,
    ("conditional", "parallel"):           0.12,
    ("chain", "conditional"):              0.12,
    ("chain", "conditional", "parallel"):  0.13,
}

INTERFERENCE_TARGETS: dict[tuple[str, ...], float] = {
    ("compatible",):                           0.15,
    ("tension",):                              0.15,
    ("contradictory",):                        0.08,
    ("compatible", "tension"):                 0.22,
    ("compatible", "contradictory"):           0.10,
    ("contradictory", "tension"):              0.18,
    ("compatible", "contradictory", "tension"): 0.12,
}


def canonical_structure_key(labels) -> tuple[str, ...]:
    """Return the canonical sorted tuple for any iterable of structure labels."""
    if isinstance(labels, str):
        labels = (labels,)
    cleaned = sorted({str(x).strip().lower() for x in labels if str(x).strip()})
    return tuple(cleaned) if cleaned else ("simple",)


def structure_quotas(total: int) -> dict[tuple[str, ...], int]:
    """Integer quota per structure set that sums exactly to `total` using the
    largest-remainder (Hamilton) method. Stable ordering: STRUCTURE_TARGETS order."""
    if total <= 0:
        return {k: 0 for k in STRUCTURE_TARGETS}
    raw = {k: total * v for k, v in STRUCTURE_TARGETS.items()}
    floors = {k: int(v) for k, v in raw.items()}
    remainder = total - sum(floors.values())
    by_frac = sorted(raw.items(), key=lambda kv: (-(kv[1] - int(kv[1])), list(STRUCTURE_TARGETS).index(kv[0])))
    for i in range(remainder):
        k = by_frac[i][0]
        floors[k] += 1
    return floors


def canonical_interference_key(labels) -> tuple[str, ...]:
    """Return the canonical sorted tuple for any iterable of interference labels."""
    if isinstance(labels, str):
        labels = (labels,)
    cleaned = sorted({str(x).strip().lower() for x in labels if str(x).strip()})
    return tuple(cleaned) if cleaned else ("compatible",)


def interference_quotas(total: int) -> dict[tuple[str, ...], int]:
    """Integer quota per interference combo summing exactly to `total`."""
    if total <= 0:
        return {k: 0 for k in INTERFERENCE_TARGETS}
    raw = {k: total * v for k, v in INTERFERENCE_TARGETS.items()}
    floors = {k: int(v) for k, v in raw.items()}
    remainder = total - sum(floors.values())
    by_frac = sorted(raw.items(), key=lambda kv: (-(kv[1] - int(kv[1])), list(INTERFERENCE_TARGETS).index(kv[0])))
    for i in range(remainder):
        k = by_frac[i][0]
        floors[k] += 1
    return floors


# ---------------------------------------------------------------------------
# Multi-axis distribution targets (format + verifiable subcategories).
#
# Adds two independent axes alongside block/subcat, structure, interference:
#   4. output_format bucket -> 5 buckets + mixed (drives surface shape variety)
#   5. verifiable_subcat marginal -> 17 per-subcat marginals (drives mechanical rule
#      variety; generator is told to include ~1-3 subcats per prompt, sampled from
#      the most-deficit list).
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Output format distribution — explicit combo targets (like structure/interference).
# Single formats + 2-format and 3-format stacks, each with a target share.
# ---------------------------------------------------------------------------

FORMAT_COMBO_TARGETS: dict[tuple[str, ...], float] = {
    # --- Single formats (10% total) ---
    ("json",):               0.02,
    ("yaml",):               0.01,
    ("xml",):                0.005,
    ("csv",):                0.005,
    ("prose",):              0.02,
    ("markdown_table",):     0.01,
    ("html_table",):         0.005,
    ("plain_text_table",):   0.003,
    ("bulleted_list",):      0.005,
    ("numbered_list",):      0.005,
    ("step_by_step",):       0.003,
    ("dialogue",):           0.003,
    ("poetry",):             0.003,
    ("memo",):               0.003,
    # --- 2-format stacks (20% total) ---
    # NOTE: all keys MUST be alphabetically sorted tuples (canonical form).
    ("json", "yaml"):               0.02,
    ("csv", "json"):                0.02,
    ("json", "markdown_table"):     0.02,
    ("bulleted_list", "json"):      0.02,
    ("json", "prose"):              0.02,
    ("html_table", "json"):         0.015,
    ("markdown_table", "prose"):    0.015,
    ("bulleted_list", "prose"):     0.015,
    ("csv", "markdown_table"):      0.015,
    ("prose", "step_by_step"):      0.015,
    ("xml", "yaml"):                0.015,
    ("html_table", "prose"):        0.01,
    # --- 3-format stacks (30% total) ---
    ("csv", "json", "markdown_table"):       0.05,
    ("bulleted_list", "html_table", "json"): 0.05,
    ("json", "prose", "step_by_step"):       0.05,
    ("csv", "json", "yaml"):                 0.04,
    ("json", "markdown_table", "yaml"):      0.04,
    ("bulleted_list", "csv", "json"):        0.04,
    ("html_table", "json", "prose"):         0.03,
    # --- 4-format stacks (40% total) ---
    ("csv", "json", "markdown_table", "yaml"):              0.05,
    ("bulleted_list", "csv", "json", "markdown_table"):     0.05,
    ("html_table", "json", "prose", "yaml"):                0.04,
    ("bulleted_list", "json", "prose", "step_by_step"):     0.04,
    ("csv", "json", "xml", "yaml"):                         0.04,
    ("html_table", "json", "markdown_table", "prose"):      0.04,
    ("bulleted_list", "csv", "json", "yaml"):               0.03,
    ("json", "markdown_table", "prose", "step_by_step"):    0.03,
    ("csv", "html_table", "json", "prose"):                 0.03,
    ("bulleted_list", "json", "markdown_table", "yaml"):    0.03,
    ("json", "prose", "xml", "yaml"):                       0.02,
}

# Legacy 5-bucket mapping — still used for exemplar routing and summary stats.
FORMAT_BUCKET_MAP: dict[str, str] = {
    "json":              "structured_data",
    "xml":               "structured_data",
    "yaml":              "structured_data",
    "csv":               "structured_data",
    "html_table":        "tables",
    "plain_text_table":  "tables",
    "markdown_table":    "tables",
    "bulleted_list":     "lists",
    "numbered_list":     "lists",
    "step_by_step":      "lists",
    "prose":             "prose",
    "dialogue":          "specialized",
    "poetry":            "specialized",
    "memo":              "specialized",
}

# Legacy bucket targets for summary display.
FORMAT_TARGETS: dict[str, float] = {
    "structured_data": 0.30,
    "tables":          0.15,
    "lists":           0.15,
    "prose":           0.25,
    "specialized":     0.15,
}


def canonical_format_key(labels) -> tuple[str, ...]:
    """Return the canonical sorted tuple for any iterable of format labels."""
    if isinstance(labels, str):
        labels = (labels,)
    cleaned = sorted({str(x).strip().lower() for x in labels if str(x).strip()})
    return tuple(cleaned) if cleaned else ("prose",)


def format_bucket_of(fmt) -> str:
    """Map a concrete output_format to its bucket.

    Accepts a single format string, a tuple/list of format strings (multi-label),
    or None. For multi-label, returns the bucket of the first label.
    """
    if not fmt:
        return "prose"
    if isinstance(fmt, (tuple, list)):
        if not fmt:
            return "prose"
        return FORMAT_BUCKET_MAP.get(str(fmt[0]).strip().lower(), "prose")
    return FORMAT_BUCKET_MAP.get(str(fmt).strip().lower(), "prose")


# 17 verifiable subcategory marginals. These are MARGINAL targets over the number
# of PROMPT OCCURRENCES: because a single prompt carries multiple subcats, the
# marginals sum above 1.0. The tracker compares observed-vs-target on a per-subcat
# basis (average multi-label appearance rate per prompt).
VERIFIABLE_MARGINAL_TARGETS: dict[str, float] = {
    # length_count family (sums to 0.95; we over-weight this family because length
    # checks are the classical IF-eval backbone).
    "word_count":            0.35,
    "sentence_count":        0.25,
    "paragraph_count":       0.10,
    "item_count":            0.15,
    "letter_condition":      0.10,
    # keywords_lexical family (sums to 0.86)
    "keyword_inclusion":     0.30,
    "keyword_frequency":     0.15,
    "forbidden_words":       0.10,
    "required_phrases":      0.10,
    "forbidden_letters":     0.08,
    "forbidden_punctuation": 0.05,
    "required_symbols":      0.03,
    "case_control":          0.05,
    # none_semantic family (sums to 0.50)
    "tone_requirement":      0.20,
    "style_requirement":     0.15,
    "quality_requirement":   0.05,
    "role_persona":          0.10,
}


def _hamilton_quotas(
    targets: dict, total: int, ordering_keys: list | None = None
) -> dict:
    """Largest-remainder (Hamilton) integer allocation that sums exactly to `total`.

    Works for any dict of target proportions, regardless of whether the values sum
    to 1.0 or to some other total (e.g. multi-label marginals summing to 2.3). In
    the latter case we interpret `total` as the total count of OCCURRENCES to
    distribute, not the number of prompts.
    """
    if total <= 0 or not targets:
        return {k: 0 for k in targets}
    share_sum = sum(targets.values())
    if share_sum <= 0:
        return {k: 0 for k in targets}
    raw = {k: total * (v / share_sum) for k, v in targets.items()}
    floors = {k: int(v) for k, v in raw.items()}
    remainder = total - sum(floors.values())
    keys_order = ordering_keys or list(targets.keys())
    idx = {k: i for i, k in enumerate(keys_order)}
    by_frac = sorted(
        raw.items(),
        key=lambda kv: (-(kv[1] - int(kv[1])), idx.get(kv[0], 10_000)),
    )
    for i in range(max(0, remainder)):
        k = by_frac[i % len(by_frac)][0]
        floors[k] += 1
    return floors


def format_combo_quotas(total: int) -> dict[tuple[str, ...], int]:
    """Integer quota per format combo summing exactly to `total`."""
    return _hamilton_quotas(FORMAT_COMBO_TARGETS, total, list(FORMAT_COMBO_TARGETS.keys()))


def format_bucket_quotas(total: int) -> dict[str, int]:
    """Integer quota per format BUCKET summing exactly to `total` (legacy)."""
    return _hamilton_quotas(FORMAT_TARGETS, total, list(FORMAT_TARGETS.keys()))


def verifiable_marginal_quotas(total: int) -> dict[str, int]:
    """Integer target per verifiable subcat.

    Each value represents the target NUMBER OF PROMPTS that should carry that
    subcat as one of their verifiable labels (out of `total` prompts). Because
    a prompt can carry several subcats, these do NOT sum to `total`; each target
    is computed independently as round(marginal * total).
    """
    if total <= 0:
        return {k: 0 for k in VERIFIABLE_MARGINAL_TARGETS}
    # Per-subcat independent targets -- no Hamilton remainder distribution
    # because the shares are not a partition of 1.0 (they overlap across the
    # same prompt).
    return {k: int(round(v * total)) for k, v in VERIFIABLE_MARGINAL_TARGETS.items()}


def canonical_verifiable_set(labels) -> tuple[str, ...]:
    """Canonical sorted tuple for any iterable of verifiable subcat labels."""
    if isinstance(labels, str):
        labels = (labels,)
    allowed = set(VERIFIABLE_MARGINAL_TARGETS.keys())
    cleaned = sorted({
        str(x).strip().lower()
        for x in labels
        if str(x).strip().lower() in allowed
    })
    return tuple(cleaned) if cleaned else ("word_count",)
