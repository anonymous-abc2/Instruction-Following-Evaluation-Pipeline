"""
Curated few-shot exemplar bank, keyed by (structure_set, interference_level).

Populated after the classification pass in Phase 1. Each cell holds 2-3 short,
high-quality human prompts that exemplify that structure-set x interference combination.
The spec decoder rotates through them to give the generator LLM concrete guidance for
the assigned cell rather than keyword hints alone.

KEYS ARE MULTI-LABEL
--------------------
A cell key is (structure_set, interference_level), where structure_set is a canonically
sorted TUPLE over {simple, parallel, chain, conditional} with the invariant that exactly
one of {simple, parallel} is present. So possible structure keys include:
    ("simple",)
    ("parallel",)
    ("simple", "chain")
    ("parallel", "chain")
    ("parallel", "chain", "conditional")
    ...  (8 combinations that obey the mutex rule, minus ("simple", "conditional")
    edge cases which may or may not appear empirically.)

A cell file entry looks like:
    "cells": {
        "simple|compatible":                    [ ...exemplars... ],
        "parallel,chain|tension":               [ ...exemplars... ],
        "parallel,chain,conditional|contradictory": [ ...exemplars... ]
    }

The string key format is: "<comma-joined structure labels>|<interference label>".

Design choices:
  - We key on (structure_set, interference) because those are the most instructionally
    differentiated axes.
  - The bank is written to outputs/exemplar_bank_v<SCHEMA_VERSION>.json.
  - Cells can be empty; get_exemplars() falls back to adjacent cells so downstream
    callers always get something useful.
  - Exemplars are capped at 600 chars and filtered to >=25 words at curation time.
"""

from __future__ import annotations

import itertools
import json
import logging
import random
from dataclasses import dataclass, asdict, field
from pathlib import Path

from config.classifier_rubrics import SCHEMA_VERSION, DimSchema

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parent.parent
BANK_FILE = _DATA_DIR / "outputs" / f"exemplar_bank_v{SCHEMA_VERSION}.json"

MIN_EXEMPLAR_WORDS = 25
MAX_EXEMPLAR_CHARS = 600
TARGET_PER_CELL = 3
MIN_PER_CELL = 2

# Canonical label ordering for structure-set keys. Must match the ordering in
# RUBRIC_CONSTRAINT_STRUCTURE / STRUCTURE_FULL.classes.
_FULL_STRUCTURE_ORDER = ("simple", "parallel", "chain", "conditional")
_MERGED_STRUCTURE_ORDER = ("single_or_parallel", "chain", "conditional")
_MINIMAL_STRUCTURE_ORDER = ("flat", "branching")

CellKey = tuple[tuple[str, ...], tuple[str, ...]]  # (structure_set_tuple, interference_set_tuple)


def _canonicalise_structure_set(
    labels,
    schema: DimSchema,
) -> tuple[str, ...]:
    """Sort + de-dup a structure label set under the active schema's ordering."""
    if isinstance(labels, str):
        labels = (labels,)
    if isinstance(labels, (list, set, frozenset)):
        labels = tuple(labels)
    if not labels:
        default = schema.default
        return tuple(default) if isinstance(default, tuple) else (str(default),)
    ordering = {c: i for i, c in enumerate(schema.classes)}
    uniq = {l for l in labels if l in ordering}
    if not uniq:
        default = schema.default
        return tuple(default) if isinstance(default, tuple) else (str(default),)
    return tuple(sorted(uniq, key=lambda x: ordering[x]))


def _serialize_cell_key(key: CellKey) -> str:
    structure_set, interference_set = key
    return f"{','.join(structure_set)}|{','.join(interference_set)}"


def _deserialize_cell_key(raw: str) -> CellKey:
    structure_part, interference_part = raw.split("|", 1)
    structure_set = tuple(structure_part.split(",")) if structure_part else ()
    interference_set = tuple(interference_part.split(",")) if interference_part else ()
    return (structure_set, interference_set)


@dataclass
class BankExemplar:
    text: str
    source_prompt_id: int
    block: str = ""
    subcategory: str = ""
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "BankExemplar":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class ExemplarBank:
    """Mutable bank keyed by (structure_set_tuple, interference_level)."""
    cells: dict[CellKey, list[BankExemplar]] = field(default_factory=dict)
    rotation: dict[CellKey, int] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    # Snapshot of which schemas were active when the bank was populated. Used to
    # warn/invalidate if the pipeline is later run with a different tier.
    active_structure_tier: str = "FULL"
    active_interference_tier: str = "FULL"

    # ----------------------- Accessors -----------------------

    def get_exemplars(
        self,
        structure_set,
        interference,
        n: int = 2,
        rotate: bool = True,
        rng: random.Random | None = None,
        schema: DimSchema | None = None,
    ) -> list[BankExemplar]:
        """Return up to `n` exemplars for the (structure_set, interference_set) cell.

        `structure_set` and `interference` may be tuples / lists / strings. They are
        canonicalised before lookup. Falls back to adjacent cells if empty.
        """
        from config.classifier_rubrics import STRUCTURE_FULL
        schema = schema or STRUCTURE_FULL
        i_set = (interference,) if isinstance(interference, str) else tuple(sorted(interference))
        key: CellKey = (_canonicalise_structure_set(structure_set, schema), i_set)
        pool = self.cells.get(key, [])
        if not pool:
            pool = self._fallback_pool(key)
        if not pool:
            return []
        if rotate:
            start = self.rotation.get(key, 0) % len(pool)
            picked = [pool[(start + i) % len(pool)] for i in range(min(n, len(pool)))]
            self.rotation[key] = (start + n) % len(pool)
            return picked
        rng = rng or random.Random()
        return rng.sample(pool, k=min(n, len(pool)))

    def _fallback_pool(self, key: CellKey) -> list[BankExemplar]:
        """Fallback policy:
          1) same structure_set with interference=("compatible",);
          2) the base label only ((simple,) or (parallel,)) with this interference;
          3) ("simple",)/("compatible",);
          4) any non-empty cell.
        """
        structure_set, interference_set = key
        base = next((l for l in structure_set if l in {"simple", "parallel",
                                                       "single_or_parallel", "flat", "branching"}), None)
        candidates: list[CellKey] = [(structure_set, ("compatible",))]
        if base:
            candidates.append(((base,), interference_set))
            candidates.append(((base,), ("compatible",)))
        candidates.append((("simple",), ("compatible",)))
        for cand in candidates:
            if cand in self.cells and self.cells[cand]:
                return self.cells[cand]
        flattened = list(itertools.chain.from_iterable(self.cells.values()))
        return flattened

    def cell_sizes(self) -> dict[CellKey, int]:
        return {k: len(v) for k, v in self.cells.items()}

    def is_ready(
        self,
        structure_sets: list[tuple[str, ...]],
        interferences: list[tuple[str, ...]],
    ) -> bool:
        """Bank is ready iff every listed (structure_set, interference_set) cell has
        >= MIN_PER_CELL exemplars."""
        for s in structure_sets:
            for i in interferences:
                if len(self.cells.get((s, i), [])) < MIN_PER_CELL:
                    return False
        return True

    # ----------------------- Persistence -----------------------

    def save(self, path: Path | None = None) -> None:
        path = path or BANK_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.schema_version,
            "active_structure_tier": self.active_structure_tier,
            "active_interference_tier": self.active_interference_tier,
            "cells": {
                _serialize_cell_key(k): [ex.to_dict() for ex in v]
                for k, v in self.cells.items()
            },
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info(
            f"Wrote exemplar bank to {path} "
            f"({sum(len(v) for v in self.cells.values())} exemplars across {len(self.cells)} cells)"
        )

    @classmethod
    def load(cls, path: Path | None = None) -> "ExemplarBank":
        path = path or BANK_FILE
        if not path.exists():
            logger.info(f"No exemplar bank at {path}; returning empty bank")
            return cls()
        try:
            with open(path) as f:
                payload = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load exemplar bank at {path}: {e}")
            return cls()
        bank = cls(
            schema_version=payload.get("schema_version", SCHEMA_VERSION),
            active_structure_tier=payload.get("active_structure_tier", "FULL"),
            active_interference_tier=payload.get("active_interference_tier", "FULL"),
        )
        for cell_key, exs in payload.get("cells", {}).items():
            key = _deserialize_cell_key(cell_key)
            bank.cells[key] = [BankExemplar.from_dict(e) for e in exs]
        logger.info(
            f"Loaded exemplar bank from {path}: "
            f"{sum(len(v) for v in bank.cells.values())} exemplars across {len(bank.cells)} cells"
        )
        return bank


# ---------------------------------------------------------------------------
# Curation (called after Phase 1 classification)
# ---------------------------------------------------------------------------

def _active_cell_key(
    structure_labels,
    interference_labels,
    structure_schema: DimSchema,
    interference_schema: DimSchema,
) -> CellKey:
    """Map a fine-grained (structure_set, interference_set) to the active tier's cell key.

    In MERGED/MINIMAL tiers, multiple fine labels collapse:
      - FULL    -> labels passed through, sorted.
      - MERGED  -> simple/parallel collapse to single_or_parallel; chain/conditional preserved.
      - MINIMAL -> simple/parallel -> flat; chain/conditional -> branching.
    """
    if isinstance(structure_labels, str):
        structure_labels = (structure_labels,)
    if isinstance(structure_labels, (list, set, frozenset)):
        structure_labels = tuple(structure_labels)

    s_tier = structure_schema.tier
    structure_map = {
        "FULL":    {"simple": "simple", "parallel": "parallel", "chain": "chain", "conditional": "conditional"},
        "MERGED":  {"simple": "single_or_parallel", "parallel": "single_or_parallel", "chain": "chain", "conditional": "conditional"},
        "MINIMAL": {"simple": "flat", "parallel": "flat", "chain": "branching", "conditional": "branching"},
    }[s_tier]
    mapped = {structure_map.get(l, l) for l in structure_labels}
    ordering = {c: i for i, c in enumerate(structure_schema.classes)}
    s_key = tuple(sorted(mapped, key=lambda x: ordering.get(x, 99)))

    if isinstance(interference_labels, str):
        interference_labels = (interference_labels,)
    if isinstance(interference_labels, (list, set, frozenset)):
        interference_labels = tuple(interference_labels)

    i_tier = interference_schema.tier
    interference_map = {
        "FULL":    {"compatible": "compatible", "tension": "tension", "contradictory": "contradictory"},
        "MERGED":  {"compatible": "compatible", "tension": "non_compatible", "contradictory": "non_compatible"},
        "MINIMAL": {"compatible": "unknown", "tension": "unknown", "contradictory": "unknown"},
    }[i_tier]
    i_mapped = {interference_map.get(l, l) for l in interference_labels}
    i_ordering = {c: i for i, c in enumerate(interference_schema.classes)}
    i_key = tuple(sorted(i_mapped, key=lambda x: i_ordering.get(x, 99)))
    return (s_key, i_key)


def curate_from_classified_store(
    exemplars,
    structure_schema: DimSchema,
    interference_schema: DimSchema,
    target_per_cell: int = TARGET_PER_CELL,
    min_exemplar_words: int = MIN_EXEMPLAR_WORDS,
    max_exemplar_chars: int = MAX_EXEMPLAR_CHARS,
    rng: random.Random | None = None,
) -> ExemplarBank:
    """Build an ExemplarBank from a list of HumanExemplar objects with taxonomy fields.

    Selection policy per cell:
      1. Filter candidates: right cell key, >= min_exemplar_words, length <= 2 * max_chars.
      2. Sort by combined confidence (structure_conf + interference_conf) descending.
      3. Tiebreak by word-count sweet spot (40-120 words preferred).
      4. Keep top target_per_cell. If < MIN_PER_CELL, relax the word filter.
    """
    rng = rng or random.Random(42)
    bank = ExemplarBank(
        active_structure_tier=structure_schema.tier,
        active_interference_tier=interference_schema.tier,
    )

    grouped: dict[CellKey, list] = {}
    for ex in exemplars:
        structure_labels = getattr(ex, "constraint_structure", None)
        if not structure_labels:
            continue
        if not getattr(ex, "interference_level", ""):
            continue
        key = _active_cell_key(
            structure_labels,
            ex.interference_level,
            structure_schema,
            interference_schema,
        )
        grouped.setdefault(key, []).append(ex)

    def _score(ex) -> tuple[float, float]:
        s_conf = float(getattr(ex, "constraint_structure_confidence", 0.5) or 0.5)
        i_conf = float(getattr(ex, "interference_level_confidence", 0.5) or 0.5)
        wc = len(ex.prompt_text.split())
        sweet = 1.0 - abs(min(max(wc, 25), 180) - 80) / 100.0
        return (s_conf + i_conf, sweet)

    for key, cands in grouped.items():
        filtered = [
            ex for ex in cands
            if len(ex.prompt_text.split()) >= min_exemplar_words
            and len(ex.prompt_text) <= max_exemplar_chars * 2
        ]
        filtered.sort(key=_score, reverse=True)
        top = filtered[:target_per_cell]
        if len(top) < MIN_PER_CELL:
            top = sorted(cands, key=_score, reverse=True)[:MIN_PER_CELL]
        bank.cells[key] = [
            BankExemplar(
                text=ex.prompt_text[:max_exemplar_chars],
                source_prompt_id=int(getattr(ex, "prompt_id", -1)),
                block=getattr(ex, "classified_block", "") or getattr(ex, "original_block", ""),
                subcategory=getattr(ex, "classified_subcategory", "") or getattr(ex, "original_subcategory", ""),
                notes="",
            )
            for ex in top
        ]

    return bank


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_bank: ExemplarBank | None = None


def get_bank() -> ExemplarBank:
    global _bank
    if _bank is None:
        _bank = ExemplarBank.load()
    return _bank


def reset_bank() -> None:
    """For tests and post-curation reload."""
    global _bank
    _bank = None
