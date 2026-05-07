"""
Classifier rubrics and fallback schemas for the pipeline taxonomy.

Nine dimensions:
  Single-label:
    - rhetorical_framing       (imperative / conversational / contextual / narrative / question_based)
    - constraint_presentation  (explicit_list / embedded / implicit / mixed)
    - scenario_complexity      (bare_topic / light_context / rich_scenario)
    - block                    (A / B / C / D / E / G / H)
    - subcategory              (open-ended; validated against distribution.py at use site)
  Multi-label:
    - constraint_structure     (non-empty subset of {simple, parallel, chain, conditional})
    - interference_level       (non-empty subset of {compatible, tension, contradictory})
    - output_format            (non-empty subset of 14 format types; no "mixed" — list
                                specific formats instead, e.g. ["prose", "markdown_table"])
    - verifiable_constraint_type
         Multi-label over 17 verifiable-constraint subcategories, grouped in three families.
         A prompt can (and typically does) carry several at once. See
         VERIFIABLE_SUBCATEGORIES for the canonical ordering.

Each dimension has a three-tier fallback ladder (FULL / MERGED / MINIMAL). When no kappa
data is available (current mode: single classifier), FULL tier is used for every dim.
"""

from dataclasses import dataclass


SCHEMA_VERSION = 15


# ---------------------------------------------------------------------------
# Verifiable constraint subcategories (per-subcat multi-label)
# ---------------------------------------------------------------------------

# Canonical 17-item ordering, grouped by family. The classifier must pick a subset of
# these as the multi-label answer for `verifiable_constraint_type`. Families are grouping
# metadata only; they are NOT classifier labels.

VERIFIABLE_LENGTH_COUNT = (
    "word_count",         # exactly/at-most/at-least N words
    "sentence_count",     # exactly/at-most/at-least N sentences
    "paragraph_count",    # exactly/at-most/at-least N paragraphs
    "item_count",         # exactly/at-most/at-least N list items / rows / keys / sections
    "letter_condition",   # global letter properties (e.g. each sentence must include letter X)
)
VERIFIABLE_KEYWORDS_LEXICAL = (
    "keyword_inclusion",     # include word/phrase X
    "keyword_frequency",     # include word X exactly N times
    "forbidden_words",       # do not use word/phrase X
    "required_phrases",      # must include exact phrase X verbatim
    "forbidden_letters",     # do not use letter X anywhere
    "forbidden_punctuation", # do not use punctuation X
    "required_symbols",      # include symbol X (e.g. emoji, markdown symbol)
    "case_control",          # require uppercase / lowercase / alternating / titlecase
)
VERIFIABLE_NONE_SEMANTIC = (
    "tone_requirement",      # formal / casual / sarcastic / urgent / etc.
    "style_requirement",     # academic / journalistic / legal / narrative style
    "quality_requirement",   # "comprehensive" / "high-quality" / "authoritative"
    "role_persona",          # answer as X / voice of X
)

VERIFIABLE_SUBCATEGORIES = (
    VERIFIABLE_LENGTH_COUNT
    + VERIFIABLE_KEYWORDS_LEXICAL
    + VERIFIABLE_NONE_SEMANTIC
)

VERIFIABLE_FAMILY_OF = {
    **{sc: "length_count" for sc in VERIFIABLE_LENGTH_COUNT},
    **{sc: "keywords_lexical" for sc in VERIFIABLE_KEYWORDS_LEXICAL},
    **{sc: "none_semantic" for sc in VERIFIABLE_NONE_SEMANTIC},
}


# ---------------------------------------------------------------------------
# Output formats
# ---------------------------------------------------------------------------

OUTPUT_FORMATS = (
    "json",
    "xml",
    "yaml",
    "csv",
    "html_table",
    "plain_text_table",
    "markdown_table",
    "bulleted_list",
    "numbered_list",
    "step_by_step",
    "prose",
    "dialogue",
    "poetry",
    "memo",
)


# ---------------------------------------------------------------------------
# Rubric text (shown to the classifier)
# ---------------------------------------------------------------------------

RUBRIC_BLOCK = """\
block -- the dominant category of constraint. Pick EXACTLY ONE letter.

  A: Structured format compliance
     The primary constraint is that the OUTPUT must be in a specific machine-parseable
     format (JSON, XML, YAML, CSV, HTML table, markdown table, plain-text aligned table).
     Examples: "output as JSON with exactly keys a,b,c"; "give me a CSV with 5 rows";
     "return valid XML with this hierarchy"; "markdown table with per-cell word limits".
     Key cue: if you strip the format constraint, the prompt becomes a trivial prose
     request. The format IS the difficulty.

  B: Lexical & symbolic control
     The primary constraint is a rule on the SURFACE FORM of prose output -- which letters,
     symbols, punctuation, or word-count patterns are allowed.
     Examples: "avoid the letter 'e' throughout"; "exactly 100 words"; "no commas anywhere";
     "alternate caps and lowercase across sentences"; "every sentence must contain '*'".
     Key cue: the constraint can be checked by scanning characters or counting tokens,
     without understanding meaning.

  C: Stylistic & tonal control
     The primary constraint is a style, persona, register, or literary voice. The output
     is typically prose / dialogue / poetry / a memo, but the BINDING constraint is HOW
     it sounds rather than its format or surface lexical pattern.
     Examples: "in Shakespearean voice"; "as a cynical lawyer would write"; "sarcastic
     technical explanation"; "legal memo style"; "in the voice of a frustrated toddler";
     "register switch from formal to casual mid-response".
     Key cue: a style / persona / voice / tone / register noun or adjective is the main
     ask. Removing it removes the difficulty.
     Disambiguation vs A: C is about HOW, A is about FORMAT. If both are specified,
     choose by which is harder (stricter) to satisfy.
     Disambiguation vs G: C is voice/tone/register. G is ORDERING/PATTERNING of the text.
     "Shakespearean sonnet" -> C (the voice dominates; sonnet form is secondary). An
     acrostic poem where each line starts with a specific letter -> G.

  D: Bounded content generation
     The primary constraint is on the DOMAIN or SOURCES the output may reference -- which
     facts, sources, eras, places, or topics are allowed or excluded.
     Examples: "only events before 1900"; "only cite peer-reviewed sources"; "exclude
     anything about sports"; "use only facts from Japan"; "avoid any post-2020 references".
     Key cue: the constraint is on WHICH content is allowed, not on format, style, or form.

  E: Complex logic & control flow
     The primary constraint creates multi-step logic -- conditional branches, sequential
     dependencies between output parts, conflict prioritization, or explicit verification
     of sub-claims.
     Examples: "IF input is X, respond in mode A, else mode B"; "first extract claims,
     then verify each, then summarize"; "rank by priority, break ties with rule Y";
     "verify every claim before including it".
     Key cue: the prompt cannot be answered without multi-step reasoning over the input
     or its own intermediate output.

  G: Ordering & patterning
     The primary constraint is a STRUCTURAL pattern on the output -- alphabetical ordering,
     acrostic, alternating, sectioned with specific header patterns, creative formal poetry
     structures (villanelle, sonnet, haiku where structure dominates voice).
     Examples: "answer in alphabetical order A-Z"; "each paragraph starts with successive
     vowels"; "5 sections, each exactly 3 sentences"; "villanelle form"; "acrostic spelling
     EVALUATE"; "yaml_creative mapping with a prescribed key order".
     Key cue: removing the patterning constraint leaves a question that could be answered
     in any shape; the patterning is the point. Distinct from A: A is about machine-parseable
     output formats. G is about textual ordering/patterning within otherwise prose-like output.

  H: Multi-axis constraint stacking
     The prompt contains 4+ independent constraints drawn from DIFFERENT categories above
     (at least 3 of A/B/C/D/E/G involved), none of which dominates.
     Examples: "JSON output (A), avoid letter 'e' (B), in sarcastic tone (C), only about
     post-2000 events (D), exactly 200 words (B), sections alphabetized (G)".
     Key cue: if you try to pick a single dominant block from A/B/C/D/E/G, none feels
     right. You can only describe the prompt by listing a heterogeneous set of axes.
     Disambiguation: H requires HETEROGENEITY. Stacking many constraints of the SAME kind
     (e.g. "avoid letters e, a, and s AND exactly 100 words AND no commas" is all B) stays
     in B, not H. H needs at least 3 different block categories represented.

Tie-breaking when multiple blocks feel applicable:
  1) If 4+ axes are involved and 3+ are from different blocks -> H.
  2) Else, pick the block whose constraint is the HARDEST to satisfy (the limiting
     factor -- the one that would cause the most rewrites if violated).
  3) If still tied, use the order of difficulty usually imposed on models:
     E > H > G > B > D > C > A.
"""


RUBRIC_CONSTRAINT_STRUCTURE = """\
constraint_structure -- classify the CONSTRAINT GRAPH of the prompt using the SAME
node decomposition rules as the eval harness. Return a JSON LIST of labels from
{simple, parallel, chain, conditional}. Labels are NOT mutually exclusive.

=== NODE DECOMPOSITION RULES (aligned with eval harness) ===

  A NODE is any ATOMIC requirement in the prompt. This includes:

  1. The CORE TASK instruction — "Write about X", "Summarize Y", "List N items" —
     this is ALWAYS at least 1 node.
  2. EVERY separate verifiable constraint — word counts, keyword rules, forbidden
     letters, tone/style requirements, structural rules, content rules. Each one
     that a grader could independently pass/fail test is a separate node.
  3. FORMAT instructions — "return JSON", "output as CSV", "write as a table" —
     these ARE nodes when stated as an explicit, separate instruction.
     EXCEPTION: if the format is embedded in the core task ("Create a JSON object
     describing planets"), the format is part of the task node, not a separate node.
  4. CONDITION checks — "if X", "unless Y" — these are nodes of type "condition".
  5. BRANCH actions — instructions gated by a condition — each is a node.

  ATOMICITY RULE: Split compound instructions into separate nodes when they contain:
    - Multiple verbs ("summarize AND list takeaways" → 2 nodes)
    - Multiple measurable conditions ("under 100 words in formal tone" → 2 nodes)
    - Multiple formatting rules ("bullet points without the letter 'e'" → 2 nodes)

  RANGE RULE (do NOT over-split): A single numeric range is ONE node, not two.
    "between 100 and 200 words" → 1 node. "3 to 5 paragraphs" → 1 node.

  EDGE TYPES:
    - DEPENDS_ON: B uses the OUTPUT of A as input. Strict test: removing A makes B
      unevaluable. Cue words: "then", "based on", "using that result".
      NOT DEPENDS_ON: word limits, tone, style on the same output — these are
      independent constraints, NOT dependencies.
    - CONDITIONS: A is a branching gate that activates/deactivates B.
      Cue words: "if", "unless", "otherwise", "when", "in case".

=== LABEL DEFINITIONS (graph-based) ===

  - simple:       ≤2 total nodes AND 0 edges. The prompt has at most the core task
                  plus one additional requirement, with no dependencies or conditions.

  - chain:        At least one DEPENDS_ON edge exists. B needs A's output.

  - conditional:  At least one CONDITIONS edge exists. A gates B.

  - parallel:     3+ total nodes AND 2+ weakly connected components (disconnected
                  groups with no edges between them).

=== HOW TO CLASSIFY (step by step) ===

  1. Decompose the prompt into atomic nodes using the rules above. Count EVERY node:
     the core task, each constraint, each format instruction (if separate), each
     condition, each branch.
  2. Draw edges: DEPENDS_ON where B uses A's output; CONDITIONS where A gates B.
  3. Apply labels:
     - simple?      ≤ 2 total nodes AND 0 edges.
     - chain?       Any DEPENDS_ON edge exists.
     - conditional? Any CONDITIONS edge exists.
     - parallel?    3+ nodes AND 2+ disconnected components.
  4. A prompt can have MULTIPLE labels. They are NOT mutually exclusive.

=== SIMPLE: strict definition ===

  "simple" means the eval harness would decompose the prompt into AT MOST 2 nodes
  with ZERO edges. This is very restrictive. Typical simple prompts:
    - Core task only: "Write a haiku about the ocean." → 1 node → simple.
    - Core task + 1 constraint: "List 5 rivers in Africa using exactly 30 words."
      → C1: "List 5 rivers in Africa" (task, 1 node) + C2: "exactly 30 words"
      (1 node) = 2 nodes, 0 edges → simple.

  Examples that are NOT simple:
    - "Write exactly 100 words in formal tone." → C1: task (1) + C2: 100 words (1)
      + C3: formal tone (1) = 3 nodes → parallel.
    - "Write 3 sentences, then reverse them." → 2 nodes + DEPENDS_ON → chain.
    - "Return JSON with exactly 3 keys. Use formal tone." → C1: task+format (1)
      + C2: 3 keys (1) + C3: formal tone (1) = 3 nodes → parallel.

=== COMBINATION RULES ===

  - ["simple"] — ≤2 nodes, 0 edges. The minimal case.
  - ["chain"] — has DEPENDS_ON edges, all in one connected component.
  - ["conditional"] — has CONDITIONS edges, all in one connected component.
  - ["parallel"] — 3+ nodes, 2+ disconnected components.
  - ["chain", "conditional"] — has both edge types, could be one or more components.
  - ["chain", "parallel"] — has DEPENDS_ON AND 2+ disconnected groups.
  - ["conditional", "parallel"] — has CONDITIONS AND 2+ disconnected groups.
  - ["chain", "conditional", "parallel"] — both edge types AND 2+ disconnected groups.

  IMPORTANT: "simple" is a LEAF label — it NEVER co-occurs with any other label.
  - simple requires 0 edges, but chain/conditional require edges → incompatible.
  - simple requires ≤2 nodes, but parallel requires ≥3 nodes → incompatible.
  - NEVER output ["simple", "chain"], ["simple", "conditional"], or ["simple", "parallel"].

  The ONLY invalid output is an empty list []. Every prompt has at least one label.

=== PARALLEL: the disconnected-groups test ===

  "Parallel" does NOT mean "multiple constraints exist." It means the constraint graph
  has 2+ weakly connected components with no path between them via any edge.

  CRITICAL: if ALL nodes are connected (even loosely) via DEPENDS_ON or CONDITIONS
  edges, the graph has ONE connected component → NOT parallel, regardless of node count.

  Example: "Summarize X, then translate. Also keep it under 50 words." — the chain
  (summarize→translate) forms one component. "Under 50 words" is disconnected →
  2 components → parallel. Also chain. Result: ["chain", "parallel"].

  Example: "If topic is STEM, use 4 sentences; otherwise use 2." — one CONDITIONS edge,
  all nodes connected → 1 component → NOT parallel. Result: ["conditional"].

=== VALID EXAMPLES ===

  "Write a haiku about the ocean."
       → ["simple"]  (1 node: the task. 0 edges.)

  "List 5 rivers in Africa using exactly 30 words."
       → ["simple"]  (2 nodes: C1=task "list 5 rivers", C2="30 words". 0 edges.)

  "Generate a JSON object about planets with no letter 'e' anywhere."
       → ["simple"]  (2 nodes: C1=task+format "generate JSON about planets",
       C2="no letter e". 0 edges.)

  "Write exactly 100 words in formal tone."
       → ["parallel"]  (3 nodes: C1=task, C2=100 words, C3=formal tone. 0 edges,
       3 disconnected components.)

  "Write 5 bullets AND use formal tone AND keep each under 15 words AND
   include the word 'synergy' exactly 3 times."
       → ["parallel"]  (5 nodes: task + 4 constraints, all independent, 0 edges)

  "Summarize X, then translate your summary into French."
       → ["chain"]  (C1=summarize, C2=translate using C1's output. 1 DEPENDS_ON edge.)

  "If topic is STEM, write 4 sentences; otherwise write 2."
       → ["conditional"]  (COND1=topic check, B1a=4 sentences, B1b=2 sentences.
       CONDITIONS edges. All connected.)

  "Step 1: extract 3 claims. Step 2: for each claim, write a rebuttal."
       → ["chain"]  (2 action nodes with 1 DEPENDS_ON edge.)

  "Write a title AND a 50-word abstract AND 3 section headers."
       → ["parallel"]  (4 nodes: task + 3 independent deliverables, 0 edges)

  "Summarize X, then translate. Also separately write a haiku about X."
       → ["chain", "parallel"]  (chain: summarize→translate; independent: haiku;
       2+ components, has DEPENDS_ON)

  "First draft an outline, then using it write an essay. Keep it under
   500 words. Avoid the letter e."
       → ["chain", "parallel"]  (chain: outline→essay; independent: word_count,
       letter_ban; 3+ components, has DEPENDS_ON)

  "If the input mentions AI, include a citation AND use formal tone;
   otherwise keep it casual."
       → ["conditional", "parallel"]  (CONDITIONS edge; casual branch is a
       separate component; 2+ components)

  "Write exactly 5 sentences about climate change. Every sentence must
   start with a different vowel. The word 'carbon' must appear exactly
   twice. Use a hopeful tone throughout."
       → ["parallel"]  (5 nodes: task + 4 constraints, all independent, 0 edges)

  "Write a paragraph about dogs."
       -> ["simple"]  (1 node, 0 edges)

The _confidence value represents your overall confidence in the SET being correct (not in
any individual label).
"""


RUBRIC_INTERFERENCE_LEVEL = """\
interference_level -- how PAIRS of constraints interact in terms of satisfiability.
Return a JSON LIST of one or more labels from {compatible, tension, contradictory}.

A prompt with multiple constraints can have DIFFERENT pairwise interference levels:
some pairs may be compatible, others in tension, and at least one pair may be
contradictory. Report ALL interference types that exist between ANY pair of constraints.

=== LABEL DEFINITIONS (pairwise) ===

  - compatible:    at least one pair of constraints can be satisfied without either
                   making the other harder. They coexist cleanly.
                   Example pair: "formal tone" + "100-150 words" — no conflict.

  - tension:       at least one pair of constraints creates genuine difficulty — satisfying
                   one makes the other HARDER (but not impossible). The model must compress,
                   balance, or reconcile. Typical patterns: "comprehensive" + "short",
                   "technical" + "accessible", "creative" + "factual".
                   Example pair: "complete explanation of quantum entanglement" + "under 40
                   words" — hard to reconcile but a satisfying output exists.

  - contradictory: at least one pair of constraints is logically or mathematically
                   IMPOSSIBLE to satisfy simultaneously. No output can meet both.

                   IMPOSSIBILITY PATTERNS to check for:
                   (1) ARITHMETIC OVERFLOW: per-unit size × unit count > global cap.
                       "Each of 3 JSON fields must be exactly 17 words. Total output under
                       40 words." (3×17=51>40. Impossible.)
                   (2) LETTER/WORD BAN + FORCED INCLUSION: a required word contains a
                       banned letter. "Include 'energy' exactly twice. Avoid the letter y."
                       ('energy' contains 'y'. Impossible.)
                   (3) MUTUAL FORMAT EXCLUSION: two constraints that cannot coexist in the
                       same output. "Every sentence must contain 'z'. Each paragraph must
                       contain no 'z'." (Sentences are in paragraphs. Impossible.)
                   (4) PALINDROME + SEMANTIC CONTENT: "The paragraph must be a palindrome
                       AND a coherent summary." (Near-impossible in practice.)
                   (5) CONDITIONAL TRAP: a conditional whose antecedent is forced true by
                       another constraint, making the consequent impossible.

                   If you can find ANY of these patterns, include "contradictory".

=== HOW TO CLASSIFY (step by step) ===

  1. Enumerate all verifiable constraint PAIRS in the prompt.
  2. For each pair, ask:
     - Can both be satisfied with no trade-off? -> that pair is compatible.
     - Does satisfying one make the other genuinely harder? -> that pair is tension.
     - Can you PROVE (arithmetic/logic) that no output satisfies both? -> contradictory.
  3. Collect ALL distinct interference types across all pairs into the output list.

=== COMBINATION RULES ===

  All combinations are valid:
  - ["compatible"] — every constraint pair is cleanly co-satisfiable.
  - ["tension"] — every pair creates a trade-off, but all are satisfiable.
  - ["contradictory"] — at least one pair is impossible; no tension pairs, no compatible.
  - ["compatible", "tension"] — some pairs are easy, some create trade-offs.
  - ["compatible", "contradictory"] — some pairs are fine, but at least one is impossible.
  - ["contradictory", "tension"] — some pairs are hard, at least one is impossible.
  - ["compatible", "contradictory", "tension"] — all three pairwise types are present.

  The ONLY invalid output is an empty list [].

=== DISAMBIGUATION RULES ===

  - tension vs contradictory: can you PROVE with arithmetic or logic that no output can
    satisfy BOTH constraints in the pair? If yes -> that pair is contradictory. If no
    proof exists but they are hard to reconcile -> that pair is tension.
  - compatible vs tension: does satisfying constraint A make constraint B meaningfully
    harder? If no -> that pair is compatible.
  - When in doubt between compatible and tension for a pair, prefer compatible.
  - When in doubt between tension and contradictory: CHECK THE MATH. Count the words,
    letters, items. If the numbers don't add up, that pair is contradictory.

=== CRITICAL: structure is NOT interference ===

  A prompt with complex STRUCTURE (chain + conditional + parallel) is NOT automatically
  "tension". Structural complexity means the prompt has many parts -- it does NOT mean
  the parts fight each other. Interference is about whether INDIVIDUAL CONSTRAINT PAIRS
  conflict or create trade-offs.

  Examples:
    * "Step 1: extract 3 claims; Step 2: for each claim, write a rebuttal in formal tone."
      -- chain structure with per-step constraints, but no constraint pair conflicts.
      This is ["compatible"].
    * "Write a formal email (100-150 words) AND explain quantum entanglement under 40 words."
      -- the email pair (formal + 100-150 words) is compatible, but the quantum pair
      (explain + under 40 words) is tension. Result: ["compatible", "tension"].
    * "Write exactly 500 words AND keep it under 50 words AND use formal tone."
      -- the (500-word, under-50) pair is contradictory, the (formal, 500-word) pair is
      compatible. Result: ["compatible", "contradictory"].

=== NON-EXAMPLE of contradictory (trap to avoid) ===

  "If any sentence contains a comma, that sentence must also contain a semicolon."
  The solver can simply avoid commas, making the condition vacuous. This is compatible,
  NOT contradictory -- contradictory requires an UNAVOIDABLE conflict given the rest of
  the constraints.
"""


RUBRIC_VERIFIABLE = """\
verifiable_constraint_type -- the MECHANICAL rules imposed on the output. Return a JSON LIST
(non-empty) of one or more labels from the 17 subcategories below. A prompt typically
carries several types at once; include every type that is clearly present.

Three families (grouping only, NOT labels):

A. length_count  -- numeric size requirements
   - word_count:       exactly/at-most/at-least N words across the response (or per section)
   - sentence_count:   exactly/at-most/at-least N sentences
   - paragraph_count:  exactly/at-most/at-least N paragraphs
   - item_count:       exactly/at-most/at-least N items (list elements, table rows, JSON
                       keys, sections, headers, objects)
   - letter_condition: per-sentence or per-unit letter rules ("each sentence must contain
                       the letter 'q'", "at least one vowel in every word")

B. keywords_lexical  -- surface-form rules on words/letters/symbols
   - keyword_inclusion:     required word/phrase X must appear somewhere
   - keyword_frequency:     word/phrase X must appear EXACTLY N times (N >= 1 stated)
   - forbidden_words:       word/phrase X must NOT appear at all
   - required_phrases:      exact verbatim phrase X must appear (stronger than inclusion)
   - forbidden_letters:     letter X must not appear anywhere in the output
   - forbidden_punctuation: punctuation X must not appear
   - required_symbols:      symbol X (emoji, markdown, math, currency) must appear
   - case_control:          case rule (all uppercase / all lowercase / alternating / titlecase
                            / specific positions in specific case)

C. none_semantic  -- soft, interpretive constraints
   - tone_requirement:    formal / casual / sarcastic / urgent / angry / cheerful / etc.
   - style_requirement:   academic / journalistic / legal / narrative / technical style
   - quality_requirement: "comprehensive", "high-quality", "authoritative", "thorough",
                          "insightful" (adjectives about overall quality)
   - role_persona:        "answer as a senior lawyer", "voice of Shakespeare", "as if you
                          were an 8-year-old"

Classification rules:
  1. The list must be NON-EMPTY. If the prompt truly has no rules at all, pick the single
     best fit (word_count or tone_requirement are the most common defaults).
  2. Include a subcategory when the prompt clearly imposes that TYPE of rule, even if the
     exact numeric value isn't given. "Make it short" -> word_count (length pressure);
     "use formal tone" -> tone_requirement.
  3. Do NOT include a subcategory based on output SHAPE alone (that is output_format).
     "Output as JSON" does NOT add item_count unless the prompt fixes the number of keys.
  4. Prefer specific over generic. "Use exactly the word 'synergy' 3 times" -> keyword_frequency
     (NOT keyword_inclusion alone, because frequency is the binding rule).

Valid examples:
  "Summarize X in exactly 100 words, formal tone."
       -> ["word_count", "tone_requirement"]
  "JSON with 5 keys, each value must contain the word 'efficiency' at least once."
       -> ["item_count", "keyword_inclusion"]
  "No letter 'e', exactly 3 sentences, use the word 'because' exactly twice, all lowercase."
       -> ["forbidden_letters", "sentence_count", "keyword_frequency", "case_control"]
  "Respond as a sarcastic lawyer in under 40 words."
       -> ["word_count", "tone_requirement", "role_persona"]
  "Write an acrostic poem; first letters spell EVALUATE; comprehensive treatment."
       -> ["letter_condition", "quality_requirement"]

The _confidence value represents your overall confidence in the SET being correct.
"""


RUBRIC_OUTPUT_FORMAT = """\
output_format -- the SHAPE(S) of the required output. Return a JSON LIST of one or more
labels from the 14 values below. This is distinct from verifiable_constraint_type: format
is about the final artifact's shape, not the mechanical rules imposed on its contents.

Structured data:
  - json             valid JSON object or array is the required output
  - xml              valid XML document
  - yaml             valid YAML
  - csv              comma-separated-values (header optional per prompt)

Tables:
  - html_table       an <table> block with <tr>/<td>
  - plain_text_table ASCII / text-aligned columns with pipes/dashes (not markdown)
  - markdown_table   GitHub-style markdown table using pipes

Lists:
  - bulleted_list    markdown `- ` or `* ` bullets
  - numbered_list    `1.`, `2.` enumerated items
  - step_by_step     explicit "Step 1:", "Step 2:" prefixes

Free-form:
  - prose            paragraph text, essay, email, letter, story
  - dialogue         back-and-forth exchanges between speakers
  - poetry           verse with line breaks; includes haiku, sonnet, free verse, acrostic
  - memo             formal memorandum (To / From / Date / Re / body)

Classification rules:
  1. Pick the shape(s) the PROMPT explicitly requires. If the prompt says "respond in JSON",
     the format is ["json"] regardless of content.
  2. If the prompt requires MULTIPLE top-level shapes (e.g. "a summary paragraph AND then
     a markdown table"), list ALL required shapes: ["prose", "markdown_table"].
     Do NOT use "mixed" — list the specific formats instead.
  3. If no shape is specified, default to ["prose"] (the most common free-form).
  4. markdown_table vs html_table vs plain_text_table: go by the surface syntax required.
  5. memo is narrower than prose: only when the prompt explicitly asks for a memo with
     headers like To/From/Date/Re.

The _confidence is your confidence in the chosen format set.
"""


# ---------------------------------------------------------------------------
# Schemas and fallback ladder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DimSchema:
    """An active classification schema for one dimension."""
    name: str
    tier: str                    # "FULL" | "MERGED" | "MINIMAL"
    classes: tuple[str, ...]     # allowed class values
    rubric: str                  # rubric text shown to the classifier LLM
    default: str | tuple[str, ...]  # scalar for single-label; tuple for multi-label
    multi_label: bool = False    # True => classifier emits a list, default is a tuple


# --- block ---

BLOCK_FULL = DimSchema(
    name="block",
    tier="FULL",
    classes=("A", "B", "C", "D", "E", "G", "H"),
    rubric=RUBRIC_BLOCK,
    default="A",
)

# --- constraint_structure (multi-label) ---

STRUCTURE_FULL = DimSchema(
    name="constraint_structure",
    tier="FULL",
    classes=("simple", "parallel", "chain", "conditional"),
    rubric=RUBRIC_CONSTRAINT_STRUCTURE,
    default=("simple",),
    multi_label=True,
)

STRUCTURE_MERGED = DimSchema(
    name="constraint_structure",
    tier="MERGED",
    classes=("single_or_parallel", "chain", "conditional"),
    rubric=RUBRIC_CONSTRAINT_STRUCTURE + """

NOTE (MERGED schema in use): simple and parallel are collapsed into single_or_parallel.
Chain and conditional remain. Sets are subsets of {single_or_parallel, chain, conditional}
with single_or_parallel always present.
""",
    default=("single_or_parallel",),
    multi_label=True,
)

STRUCTURE_MINIMAL = DimSchema(
    name="constraint_structure",
    tier="MINIMAL",
    classes=("flat", "branching"),
    rubric=RUBRIC_CONSTRAINT_STRUCTURE + """

NOTE (MINIMAL schema in use): binary -- flat means no chain/conditional dependency;
branching means at least one chain or conditional relationship exists.
""",
    default=("flat",),
    multi_label=True,
)

# --- interference_level ---

INTERFERENCE_FULL = DimSchema(
    name="interference_level",
    tier="FULL",
    classes=("compatible", "tension", "contradictory"),
    rubric=RUBRIC_INTERFERENCE_LEVEL,
    default=("compatible",),
    multi_label=True,
)

INTERFERENCE_MERGED = DimSchema(
    name="interference_level",
    tier="MERGED",
    classes=("compatible", "non_compatible"),
    rubric=RUBRIC_INTERFERENCE_LEVEL + """

NOTE (MERGED binary schema in use): tension and contradictory are collapsed into
non_compatible. The pipeline no longer distinguishes 'hard but solvable' from 'impossible'.
""",
    default=("compatible",),
    multi_label=True,
)

INTERFERENCE_DROP = DimSchema(
    name="interference_level",
    tier="MINIMAL",
    classes=("unknown",),
    rubric="interference_level -- dropped from active pipeline (always 'unknown').",
    default=("unknown",),
    multi_label=True,
)


# --- verifiable_constraint_type (multi-label) ---

VERIFIABLE_FULL = DimSchema(
    name="verifiable_constraint_type",
    tier="FULL",
    classes=VERIFIABLE_SUBCATEGORIES,
    rubric=RUBRIC_VERIFIABLE,
    default=("word_count",),
    multi_label=True,
)

VERIFIABLE_MERGED = DimSchema(
    name="verifiable_constraint_type",
    tier="MERGED",
    classes=("length_count", "keywords_lexical", "none_semantic"),
    rubric=RUBRIC_VERIFIABLE + """

NOTE (MERGED schema in use): the 17 subcategories are collapsed to the 3 families.
""",
    default=("length_count",),
    multi_label=True,
)

VERIFIABLE_MINIMAL = DimSchema(
    name="verifiable_constraint_type",
    tier="MINIMAL",
    classes=("hard_countable", "soft_semantic"),
    rubric=RUBRIC_VERIFIABLE + """

NOTE (MINIMAL schema in use): binary -- hard_countable covers length_count + keywords_lexical;
soft_semantic covers none_semantic.
""",
    default=("hard_countable",),
    multi_label=True,
)


# --- output_format (single-label) ---

OUTPUT_FORMAT_FULL = DimSchema(
    name="output_format",
    tier="FULL",
    classes=OUTPUT_FORMATS,
    rubric=RUBRIC_OUTPUT_FORMAT,
    default=("prose",),
    multi_label=True,
)

OUTPUT_FORMAT_MERGED = DimSchema(
    name="output_format",
    tier="MERGED",
    classes=("structured_data", "tables", "lists", "prose", "specialized"),
    rubric=RUBRIC_OUTPUT_FORMAT + """

NOTE (MERGED schema in use): 14 formats collapsed into 5 buckets.
    structured_data = json/xml/yaml/csv
    tables          = html_table/plain_text_table/markdown_table
    lists           = bulleted_list/numbered_list/step_by_step
    prose           = prose (free text)
    specialized     = dialogue/poetry/memo
    List multiple buckets if the prompt requires shapes from different groups.
""",
    default=("prose",),
    multi_label=True,
)

OUTPUT_FORMAT_MINIMAL = DimSchema(
    name="output_format",
    tier="MINIMAL",
    classes=("machine_parseable", "natural_language"),
    rubric=RUBRIC_OUTPUT_FORMAT + """

NOTE (MINIMAL schema in use): binary -- machine_parseable covers any structured/table/list
shape; natural_language covers prose/dialogue/poetry/memo.
""",
    default=("natural_language",),
    multi_label=True,
)


# --- Fallback ladder ---

FALLBACK_LADDER: dict[str, list[DimSchema]] = {
    "constraint_structure":      [STRUCTURE_FULL,        STRUCTURE_MERGED,       STRUCTURE_MINIMAL],
    "interference_level":        [INTERFERENCE_FULL,     INTERFERENCE_MERGED,    INTERFERENCE_DROP],
    "verifiable_constraint_type":[VERIFIABLE_FULL,       VERIFIABLE_MERGED,      VERIFIABLE_MINIMAL],
    "output_format":             [OUTPUT_FORMAT_FULL,    OUTPUT_FORMAT_MERGED,   OUTPUT_FORMAT_MINIMAL],
}

KAPPA_THRESHOLDS = {
    "FULL":   0.70,
    "MERGED": 0.50,
}


def select_schema(dim: str, kappa: float) -> DimSchema:
    """Pick the active schema for a dim given the observed two-classifier kappa."""
    ladder = FALLBACK_LADDER[dim]
    if kappa >= KAPPA_THRESHOLDS["FULL"]:
        return ladder[0]
    if kappa >= KAPPA_THRESHOLDS["MERGED"]:
        return ladder[1]
    return ladder[2]


# ---------------------------------------------------------------------------
# Core dimension schemas (always FULL tier)
# ---------------------------------------------------------------------------

RHETORICAL_FRAMING_SCHEMA = DimSchema(
    name="rhetorical_framing",
    tier="FULL",
    classes=("imperative", "conversational", "contextual", "narrative", "question_based"),
    rubric="",
    default="imperative",
)

CONSTRAINT_PRESENTATION_SCHEMA = DimSchema(
    name="constraint_presentation",
    tier="FULL",
    classes=("explicit_list", "embedded", "implicit", "mixed"),
    rubric="",
    default="explicit_list",
)

SCENARIO_COMPLEXITY_SCHEMA = DimSchema(
    name="scenario_complexity",
    tier="FULL",
    classes=("bare_topic", "light_context", "rich_scenario"),
    rubric="",
    default="bare_topic",
)

SUBCATEGORY_SCHEMA = DimSchema(
    name="subcategory",
    tier="FULL",
    classes=(),  # open-ended; validated against distribution.py at use site
    rubric="",
    default="A1_json_schema",
)


def default_active_schemas() -> dict[str, DimSchema]:
    """Starting schema set: FULL tier on all dims. Replace after kappa analysis."""
    return {
        "rhetorical_framing": RHETORICAL_FRAMING_SCHEMA,
        "constraint_presentation": CONSTRAINT_PRESENTATION_SCHEMA,
        "scenario_complexity": SCENARIO_COMPLEXITY_SCHEMA,
        "block": BLOCK_FULL,
        "subcategory": SUBCATEGORY_SCHEMA,
        "constraint_structure": STRUCTURE_FULL,
        "interference_level": INTERFERENCE_FULL,
        "verifiable_constraint_type": VERIFIABLE_FULL,
        "output_format": OUTPUT_FORMAT_FULL,
    }


# ---------------------------------------------------------------------------
# Classifier prompt assembly
# ---------------------------------------------------------------------------

CLASSIFIER_SYSTEM_PROMPT = """\
You classify evaluation prompts across multiple categorical dimensions. For each prompt, output
ONLY a single JSON object with the required keys. Every classification key must be paired with
a confidence score in [0.0, 1.0] representing how sure you are of your answer. No explanation,
no markdown fences, no preamble -- JSON only.

Guidance for confidence scores:
  0.90-1.00  Textbook-clear, no ambiguity.
  0.70-0.89  Confident but some ambiguity present.
  0.50-0.69  Genuinely uncertain between two candidates.
  0.30-0.49  You guessed; a re-read might change your answer.
  below 0.30 Do not emit; pick a class and raise confidence to 0.30.

NOTE on multi-label dims: for `constraint_structure` and `verifiable_constraint_type`, emit a
JSON LIST (e.g. ["parallel", "chain"] or ["word_count", "tone_requirement"]). The confidence
is your confidence in the ENTIRE SET being correct, not any single label.
"""


def _format_dim_class_hint(dim_name: str, schema: DimSchema) -> str:
    if schema.multi_label:
        if schema.classes:
            return f"  {dim_name}: subset (JSON list) of [{', '.join(schema.classes)}]"
        return f"  {dim_name}: JSON list of strings"
    if schema.classes:
        return f"  {dim_name}: one of [{', '.join(schema.classes)}]"
    return f"  {dim_name}: string"


def build_classifier_user_prompt(
    prompt_text: str,
    active_schemas: dict[str, DimSchema],
    max_chars: int = 800,
) -> str:
    """Construct the user message for the classifier using the currently active schemas."""
    ordered_dims = [
        "rhetorical_framing",
        "constraint_presentation",
        "scenario_complexity",
        "block",
        "subcategory",
        "constraint_structure",
        "interference_level",
        "verifiable_constraint_type",
        "output_format",
    ]
    lines: list[str] = [
        "Classify this evaluation prompt across all nine dimensions below.",
        "",
        "PROMPT:",
        prompt_text[:max_chars],
        "",
        "DIMENSIONS AND CLASSES:",
    ]
    for dim_name in ordered_dims:
        lines.append(_format_dim_class_hint(dim_name, active_schemas[dim_name]))
    lines.append("")
    lines.append(
        "TAXONOMY RUBRICS (for block, constraint_structure, interference_level, "
        "verifiable_constraint_type, output_format):"
    )
    lines.append("")
    for dim_name in (
        "block",
        "constraint_structure",
        "interference_level",
        "verifiable_constraint_type",
        "output_format",
    ):
        lines.append(active_schemas[dim_name].rubric)
        lines.append("")
    lines.append(
        "OUTPUT SCHEMA (JSON object with exactly these 9 label keys and 9 confidence keys; "
        "constraint_structure and verifiable_constraint_type are LISTS, every other label "
        "is a string):"
    )
    lines.append("""\
{
  "rhetorical_framing": "<label>",               "rhetorical_framing_confidence": <float>,
  "constraint_presentation": "<label>",          "constraint_presentation_confidence": <float>,
  "scenario_complexity": "<label>",              "scenario_complexity_confidence": <float>,
  "block": "<label>",                            "block_confidence": <float>,
  "subcategory": "<label>",                      "subcategory_confidence": <float>,
  "constraint_structure": ["<label>", ...],      "constraint_structure_confidence": <float>,
  "interference_level": ["<label>", ...],        "interference_level_confidence": <float>,
  "verifiable_constraint_type": ["<label>", ...],"verifiable_constraint_type_confidence": <float>,
  "output_format": ["<label>", ...],              "output_format_confidence": <float>
}""")
    lines.append("")
    lines.append("Output ONLY the JSON object. No code fences.")
    return "\n".join(lines)
