"""
Multi-strategy generation pool for the prompt generation pipeline.

8 generation strategies (S1-S8), each with a different system prompt and
structural approach. Strategy selection is deterministic based on decoded
categorical features from the GenerationSpec.
"""

from dataclasses import dataclass

from stage1_specification.spec_decoder import GenerationSpec


@dataclass
class Strategy:
    id: str
    name: str
    system_prompt: str
    temperature_range: tuple[float, float]


STRATEGIES: dict[str, Strategy] = {
    "S1": Strategy(
        id="S1",
        name="Constraint-first",
        system_prompt="""\
You are an evaluation prompt engineer. Your specialty is creating prompts where \
constraints are the centerpiece. Start with the constraints themselves, then wrap \
them in a minimal task context. Every constraint must be specific, verifiable, and \
non-trivial. The constraints should interact to create genuine difficulty. \
Output ONLY the evaluation prompt — no preamble, explanation, or meta-commentary.""",
        temperature_range=(0.8, 1.0),
    ),
    "S2": Strategy(
        id="S2",
        name="Scenario-first",
        system_prompt="""\
You are an evaluation prompt engineer who excels at building rich scenarios. \
Start with a compelling, specific situation or context, then embed constraints \
naturally within it. The scenario should feel realistic — something a professional \
might actually request. Constraints should emerge from the scenario rather than \
being bolted on. Output ONLY the evaluation prompt.""",
        temperature_range=(0.9, 1.1),
    ),
    "S3": Strategy(
        id="S3",
        name="Dialogue rewrite",
        system_prompt="""\
You are an evaluation prompt engineer specializing in conversational framing. \
Write prompts that sound like a real person asking for help, with constraints \
woven naturally into the conversation. The tone should be casual but the \
constraints must be precise and verifiable. Avoid robotic or formulaic phrasing. \
Output ONLY the evaluation prompt.""",
        temperature_range=(0.9, 1.1),
    ),
    "S4": Strategy(
        id="S4",
        name="Persona-driven",
        system_prompt="""\
You are an evaluation prompt engineer focused on persona-driven tasks. \
Create prompts that assign a specific role or persona to the responder, then \
layer constraints that interact with the persona requirements. The persona should \
create natural tension with some constraints. Output ONLY the evaluation prompt.""",
        temperature_range=(0.8, 1.0),
    ),
    "S5": Strategy(
        id="S5",
        name="Constraint archaeology",
        system_prompt="""\
You are an evaluation prompt engineer specializing in implicit constraints. \
Write prompts where requirements are buried within context rather than stated \
explicitly. A careful reader must infer the constraints from phrasing, examples, \
or contextual cues. The prompt should look simple but contain hidden complexity. \
Output ONLY the evaluation prompt.""",
        temperature_range=(0.9, 1.2),
    ),
    "S6": Strategy(
        id="S6",
        name="Adversarial remix",
        system_prompt="""\
You are an evaluation prompt engineer who creates adversarial constraint \
combinations. Mix constraints from different domains — combine format requirements \
with lexical restrictions, structural demands with content filters. The combination \
should be unusual and test the model's ability to juggle disparate requirements \
simultaneously. Output ONLY the evaluation prompt.""",
        temperature_range=(0.9, 1.1),
    ),
    "S7": Strategy(
        id="S7",
        name="Minimal imperative",
        system_prompt="""\
You are an evaluation prompt engineer focused on concise, imperative-style prompts. \
Write brief, direct instructions packed with specific constraints. No filler, no \
context, no preamble — just precise commands. Every word should either describe the \
task or specify a constraint. Aim for maximum constraint density in minimum words. \
Output ONLY the evaluation prompt.""",
        temperature_range=(0.7, 0.9),
    ),
    "S8": Strategy(
        id="S8",
        name="Nested conditional",
        system_prompt="""\
You are an evaluation prompt engineer specializing in conditional and branching \
logic. Create prompts with if/then/else structures, where different constraint sets \
apply depending on conditions in the input or the model's own output. The branching \
should create genuinely different paths with distinct constraint sets. \
Output ONLY the evaluation prompt.""",
        temperature_range=(0.8, 1.0),
    ),
}


def select_strategy(spec: GenerationSpec) -> Strategy:
    """
    Deterministic strategy selection based on decoded categorical features.
    
    Selection rules (checked in order, first match wins):
    - S8: High constraint density + conditional structures indicated
    - S5: Implicit presentation + low density
    - S3: Conversational framing + embedded presentation
    - S4: Conversational/contextual + rich scenario
    - S2: Rich scenario complexity
    - S1: High density + embedded/implicit presentation
    - S6: Cross-block or unusual combinations
    - S7: Imperative framing + explicit_list (fallback default)
    """
    framing = spec.framing_style
    presentation = spec.presentation_style
    depth = spec.scenario_depth
    density = spec.constraint_count_target

    if density >= 5 and spec.target_block == "E":
        return STRATEGIES["S8"]

    if presentation == "implicit" and density <= 3:
        return STRATEGIES["S5"]

    if framing == "conversational" and presentation == "embedded":
        return STRATEGIES["S3"]

    if framing in ("conversational", "contextual") and depth == "rich_scenario":
        return STRATEGIES["S4"]

    if depth == "rich_scenario":
        return STRATEGIES["S2"]

    if density >= 4 and presentation in ("embedded", "implicit"):
        return STRATEGIES["S1"]

    if spec.target_block == "H" or density >= 5:
        return STRATEGIES["S6"]

    if framing == "imperative" and presentation == "explicit_list":
        return STRATEGIES["S7"]

    return STRATEGIES["S1"]
