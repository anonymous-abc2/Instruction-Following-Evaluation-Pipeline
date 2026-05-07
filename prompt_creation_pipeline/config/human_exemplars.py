"""
Human exemplar loader for the GMM-sampled generation pipeline.

Loads, deduplicates, and LLM-classifies prompts from user-provided input files.
Supports both Excel (.xlsx) and JSONL (.jsonl) input formats.

Classifications cached to JSON to avoid re-running LLM calls.
"""

import asyncio
import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path

from config.classifier_rubrics import (
    SCHEMA_VERSION,
    CLASSIFIER_SYSTEM_PROMPT,
    DimSchema,
    build_classifier_user_prompt,
    default_active_schemas,
)

logger = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).resolve().parent.parent

CACHE_FILE = _DATA_DIR / "outputs" / f"human_exemplar_cache_v{SCHEMA_VERSION}.json"
LEGACY_CACHE_FILE = _DATA_DIR / "outputs" / "human_exemplar_cache.json"
DEDUP_PREFIX_LEN = 200


async def classify_single_prompt(
    prompt_text: str,
    client,
    active_schemas: dict[str, DimSchema] | None = None,
) -> dict | None:
    """Classify ONE prompt with the active rubric and return the parsed label dict."""
    schemas = active_schemas or default_active_schemas()
    user_prompt = build_classifier_user_prompt(prompt_text, schemas)
    resp = await client.generate(
        user_prompt,
        system=CLASSIFIER_SYSTEM_PROMPT,
        temperature=0.0,
        max_tokens=512,
    )
    return HumanExemplarStore._parse_classifier_output(resp.text, schemas)


@dataclass
class HumanExemplar:
    prompt_text: str
    source_file: str
    original_block: str
    original_subcategory: str
    original_format: str
    rhetorical_framing: str = ""
    constraint_presentation: str = ""
    scenario_complexity: str = ""
    classified_block: str = ""
    classified_subcategory: str = ""
    prompt_id: int = 0

    constraint_structure: tuple[str, ...] = ()
    interference_level: tuple[str, ...] = ()

    verifiable_constraint_type: tuple[str, ...] = ()
    output_format: tuple[str, ...] = ()

    rhetorical_framing_confidence: float = 0.5
    constraint_presentation_confidence: float = 0.5
    scenario_complexity_confidence: float = 0.5
    classified_block_confidence: float = 0.5
    classified_subcategory_confidence: float = 0.5
    constraint_structure_confidence: float = 0.5
    interference_level_confidence: float = 0.5
    verifiable_constraint_type_confidence: float = 0.5
    output_format_confidence: float = 0.5

    secondary_labels: dict | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        for multi_field in ("constraint_structure", "verifiable_constraint_type"):
            if isinstance(d.get(multi_field), tuple):
                d[multi_field] = list(d[multi_field])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "HumanExemplar":
        kwargs = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for multi_field in ("constraint_structure", "verifiable_constraint_type"):
            if isinstance(kwargs.get(multi_field), list):
                kwargs[multi_field] = tuple(kwargs[multi_field])
        return cls(**kwargs)


class HumanExemplarStore:
    """Loads, deduplicates, classifies, and serves human-written prompts."""

    def __init__(self):
        self.exemplars: list[HumanExemplar] = []
        self._loaded = False
        self._input_files: list[Path] = []

    def load(self, input_files: list[str | Path] | None = None):
        """Load and deduplicate from provided input files.

        Args:
            input_files: List of paths to .xlsx or .jsonl files containing prompts.
                         If None, looks for files in the data/ directory.
        """
        if self._loaded:
            return

        if input_files:
            self._input_files = [Path(f) for f in input_files]
        else:
            data_dir = _DATA_DIR / "data"
            if data_dir.exists():
                self._input_files = (
                    list(data_dir.glob("*.xlsx")) + list(data_dir.glob("*.jsonl"))
                )
            if not self._input_files:
                logger.warning(
                    "No input files provided and no files found in data/ directory. "
                    "Use --input-file to specify input data."
                )
                self._loaded = True
                return

        all_prompts = []
        for path in self._input_files:
            path = Path(path)
            if not path.exists():
                logger.warning(f"Input file not found: {path}")
                continue
            if path.suffix == ".jsonl":
                all_prompts.extend(self._load_jsonl(path))
            elif path.suffix == ".xlsx":
                all_prompts.extend(self._load_xlsx(path))
            else:
                logger.warning(f"Unsupported format: {path.suffix} (use .xlsx or .jsonl)")

        raw_count = len(all_prompts)
        self.exemplars = self._deduplicate(all_prompts)
        dedup_count = raw_count - len(self.exemplars)

        for i, ex in enumerate(self.exemplars):
            ex.prompt_id = i

        self._loaded = True
        logger.info(
            f"Human exemplars: {raw_count} raw -> {len(self.exemplars)} unique "
            f"({dedup_count} duplicates removed)"
        )

    def _load_jsonl(self, path: Path) -> list[HumanExemplar]:
        """Load prompts from a JSONL file.

        Expected format per line:
            {"prompt_text": "...", "block": "A", "subcategory": "...", "format": "..."}
        Only prompt_text is required.
        """
        exemplars = []
        try:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    prompt = data.get("prompt_text", "").strip()
                    if not prompt:
                        continue
                    exemplars.append(HumanExemplar(
                        prompt_text=prompt,
                        source_file=path.name,
                        original_block=data.get("block", ""),
                        original_subcategory=data.get("subcategory", ""),
                        original_format=data.get("format", ""),
                    ))
            logger.info(f"Loaded {len(exemplars)} prompts from {path.name}")
        except Exception as e:
            logger.error(f"Failed to load {path}: {e}")
        return exemplars

    def _load_xlsx(self, path: Path) -> list[HumanExemplar]:
        """Load prompts from an Excel file.

        Looks for a column named 'prompt_text' (or 'prompt' or 'text').
        Optional columns: 'block', 'subcategory', 'format'.
        Falls back to positional columns if named columns not found.
        """
        try:
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True)
            ws = wb.active
            exemplars = []

            headers = [str(cell.value or "").strip().lower() for cell in ws[1]]
            prompt_col = None
            block_col = None
            subcat_col = None
            fmt_col = None

            for i, h in enumerate(headers):
                if h in ("prompt_text", "prompt", "text", "final prompt"):
                    prompt_col = i
                elif h in ("block",):
                    block_col = i
                elif h in ("subcategory", "subcat"):
                    subcat_col = i
                elif h in ("format", "output_format"):
                    fmt_col = i

            if prompt_col is None:
                prompt_col = 0
                logger.warning(
                    f"No 'prompt_text' column found in {path.name}, using first column"
                )

            for row in ws.iter_rows(min_row=2, values_only=True):
                if prompt_col >= len(row):
                    continue
                prompt = str(row[prompt_col] or "").strip()
                if not prompt:
                    continue
                block = str(row[block_col] or "").strip() if block_col is not None and block_col < len(row) else ""
                subcat = str(row[subcat_col] or "").strip() if subcat_col is not None and subcat_col < len(row) else ""
                fmt = str(row[fmt_col] or "").strip() if fmt_col is not None and fmt_col < len(row) else ""
                exemplars.append(HumanExemplar(
                    prompt_text=prompt,
                    source_file=path.name,
                    original_block=block,
                    original_subcategory=subcat,
                    original_format=fmt,
                ))
            wb.close()
            logger.info(f"Loaded {len(exemplars)} prompts from {path.name}")
            return exemplars
        except Exception as e:
            logger.error(f"Failed to load {path}: {e}")
            return []

    def _deduplicate(self, exemplars: list[HumanExemplar]) -> list[HumanExemplar]:
        """Deduplicate by normalized prefix."""
        seen: dict[str, HumanExemplar] = {}
        for ex in exemplars:
            key = " ".join(ex.prompt_text.split())[:DEDUP_PREFIX_LEN].lower()
            if key not in seen:
                seen[key] = ex
        return list(seen.values())

    async def classify_all(
        self,
        client,
        secondary_client=None,
        active_schemas: dict[str, DimSchema] | None = None,
        batch_size: int = 20,
        save_cache: bool = True,
    ) -> None:
        """LLM-classify all exemplars for categorical features under the active schema."""
        active_schemas = active_schemas or default_active_schemas()
        if self._try_load_cache(active_schemas=active_schemas):
            return

        logger.info(
            f"Classifying {len(self.exemplars)} exemplars via primary classifier "
            f"({type(client).__name__}, model={getattr(client, 'model', '?')})..."
        )
        await self._classify_via_batch(
            self.exemplars, client, active_schemas, batch_size, label_target="primary"
        )

        if secondary_client is not None:
            logger.info(
                f"Secondary classifier pass via {type(secondary_client).__name__} "
                f"(model={getattr(secondary_client, 'model', '?')}) for kappa computation..."
            )
            await self._classify_via_batch(
                self.exemplars, secondary_client, active_schemas, batch_size,
                label_target="secondary",
            )

        if save_cache:
            self._save_cache(active_schemas=active_schemas)
        else:
            logger.info("Skipping cache write (save_cache=False).")

    async def _classify_via_batch(
        self,
        exemplars: list[HumanExemplar],
        client,
        active_schemas: dict[str, DimSchema],
        batch_size: int,
        label_target: str = "primary",
    ) -> None:
        for batch_start in range(0, len(exemplars), batch_size):
            batch = exemplars[batch_start:batch_start + batch_size]
            prompts = [
                build_classifier_user_prompt(ex.prompt_text, active_schemas)
                for ex in batch
            ]

            responses = await client.generate_batch(
                prompts,
                system=CLASSIFIER_SYSTEM_PROMPT,
                temperature=0.0,
                max_tokens=512,
            )

            for ex, resp in zip(batch, responses):
                if isinstance(resp, Exception):
                    logger.warning(
                        f"Classification failed for prompt {ex.prompt_id} "
                        f"(target={label_target}): {resp}"
                    )
                    if label_target == "primary":
                        self._apply_defaults(ex, active_schemas)
                    continue
                parsed = self._parse_classifier_output(resp.text, active_schemas)
                if parsed is None:
                    if label_target == "primary":
                        self._apply_defaults(ex, active_schemas)
                    continue
                if label_target == "primary":
                    self._assign_primary_labels(ex, parsed, active_schemas)
                else:
                    ex.secondary_labels = parsed

            done = min(batch_start + batch_size, len(exemplars))
            logger.info(
                f"Classified {done}/{len(exemplars)} exemplars ({label_target})"
            )

    @staticmethod
    def _coerce_structure_set(
        raw, schema: DimSchema
    ) -> tuple[str, ...]:
        if isinstance(raw, str):
            raw = [raw]
        if not isinstance(raw, list):
            return tuple(schema.default) if isinstance(schema.default, tuple) else (str(schema.default),)
        allowed = set(schema.classes)
        labels = {lbl.strip() for lbl in raw if isinstance(lbl, str) and lbl.strip() in allowed}
        if not labels:
            return tuple(schema.default) if isinstance(schema.default, tuple) else (str(schema.default),)

        if schema.tier == "FULL":
            non_simple = labels - {"simple"}
            if non_simple:
                labels = non_simple
            if not labels:
                labels.add("simple")
        elif schema.tier == "MERGED":
            if "single_or_parallel" not in labels:
                labels.add("single_or_parallel")
        elif schema.tier == "MINIMAL":
            if not (labels & {"flat", "branching"}):
                labels.add("flat")
            elif labels & {"flat"} and labels & {"branching"}:
                labels.discard("flat")

        return tuple(sorted(labels))

    @staticmethod
    def _coerce_generic_multi(
        raw, schema: DimSchema
    ) -> tuple[str, ...]:
        if isinstance(raw, str):
            raw = [raw]
        default_val = (
            tuple(schema.default) if isinstance(schema.default, tuple) else (str(schema.default),)
        )
        if not isinstance(raw, list):
            return default_val
        allowed = set(schema.classes)
        labels = {lbl.strip() for lbl in raw if isinstance(lbl, str) and lbl.strip() in allowed}
        if not labels:
            return default_val
        ordering = {c: i for i, c in enumerate(schema.classes)}
        return tuple(sorted(labels, key=lambda x: ordering.get(x, len(ordering))))

    @staticmethod
    def _parse_classifier_output(
        raw_text: str, active_schemas: dict[str, DimSchema]
    ) -> dict | None:
        text = raw_text.strip()
        if text.startswith("```"):
            try:
                text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            except IndexError:
                return None
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(data, dict):
            return None

        out: dict = {}
        for dim_name, schema in active_schemas.items():
            if schema.multi_label:
                if dim_name == "constraint_structure":
                    out[dim_name] = HumanExemplarStore._coerce_structure_set(
                        data.get(dim_name), schema
                    )
                else:
                    out[dim_name] = HumanExemplarStore._coerce_generic_multi(
                        data.get(dim_name), schema
                    )
            else:
                label = data.get(dim_name, schema.default)
                if schema.classes and label not in schema.classes:
                    label = schema.default
                out[dim_name] = label
            conf_key = f"{dim_name}_confidence"
            raw_conf = data.get(conf_key, 0.5)
            try:
                conf = float(raw_conf)
            except (TypeError, ValueError):
                conf = 0.5
            out[conf_key] = max(0.0, min(1.0, conf))
        return out

    @staticmethod
    def _assign_primary_labels(
        ex: HumanExemplar, parsed: dict, active_schemas: dict[str, DimSchema]
    ) -> None:
        ex.rhetorical_framing = parsed["rhetorical_framing"]
        ex.constraint_presentation = parsed["constraint_presentation"]
        ex.scenario_complexity = parsed["scenario_complexity"]
        ex.classified_block = parsed["block"]
        ex.classified_subcategory = parsed["subcategory"]
        ex.constraint_structure = parsed["constraint_structure"]
        ex.interference_level = parsed["interference_level"]
        ex.verifiable_constraint_type = parsed.get("verifiable_constraint_type", ())
        ex.output_format = parsed.get("output_format", ())
        ex.rhetorical_framing_confidence = parsed["rhetorical_framing_confidence"]
        ex.constraint_presentation_confidence = parsed["constraint_presentation_confidence"]
        ex.scenario_complexity_confidence = parsed["scenario_complexity_confidence"]
        ex.classified_block_confidence = parsed["block_confidence"]
        ex.classified_subcategory_confidence = parsed["subcategory_confidence"]
        ex.constraint_structure_confidence = parsed["constraint_structure_confidence"]
        ex.interference_level_confidence = parsed["interference_level_confidence"]
        ex.verifiable_constraint_type_confidence = parsed.get(
            "verifiable_constraint_type_confidence", 0.5
        )
        ex.output_format_confidence = parsed.get("output_format_confidence", 0.5)

    def _apply_defaults(
        self, ex: HumanExemplar, active_schemas: dict[str, DimSchema] | None = None
    ):
        schemas = active_schemas or default_active_schemas()
        ex.rhetorical_framing = ex.rhetorical_framing or schemas["rhetorical_framing"].default
        ex.constraint_presentation = (
            ex.constraint_presentation or schemas["constraint_presentation"].default
        )
        ex.scenario_complexity = (
            ex.scenario_complexity or schemas["scenario_complexity"].default
        )
        ex.classified_block = (
            ex.classified_block or ex.original_block or schemas["block"].default
        )
        ex.classified_subcategory = (
            ex.classified_subcategory or ex.original_subcategory or schemas["subcategory"].default
        )
        default_structure = schemas["constraint_structure"].default
        if not ex.constraint_structure:
            ex.constraint_structure = (
                tuple(default_structure) if isinstance(default_structure, tuple)
                else (str(default_structure),)
            )
        default_interference = schemas["interference_level"].default
        if not ex.interference_level:
            ex.interference_level = (
                tuple(default_interference) if isinstance(default_interference, tuple)
                else (str(default_interference),)
            )
        default_verif = schemas.get("verifiable_constraint_type")
        if default_verif is not None and not ex.verifiable_constraint_type:
            dv = default_verif.default
            ex.verifiable_constraint_type = (
                tuple(dv) if isinstance(dv, tuple) else (str(dv),)
            )
        default_of = schemas.get("output_format")
        if default_of is not None and not ex.output_format:
            dof = default_of.default
            ex.output_format = (
                tuple(dof) if isinstance(dof, tuple) else (str(dof),)
            )

    def _try_load_cache(self, active_schemas: dict[str, DimSchema] | None = None) -> bool:
        if not CACHE_FILE.exists():
            return False
        try:
            with open(CACHE_FILE) as f:
                cache_blob = json.load(f)
            if not isinstance(cache_blob, dict) or cache_blob.get("schema_version") != SCHEMA_VERSION:
                logger.info(f"Cache schema_version mismatch; re-classifying.")
                return False
            entries = cache_blob.get("entries", [])
            if len(entries) != len(self.exemplars):
                logger.info(
                    f"Cache size mismatch ({len(entries)} vs {len(self.exemplars)}), re-classifying"
                )
                return False
            _multi_fields = {"constraint_structure", "verifiable_constraint_type"}
            for ex, cached in zip(self.exemplars, entries):
                for field_name, value in cached.items():
                    if field_name in ex.__dataclass_fields__:
                        if field_name in _multi_fields and isinstance(value, list):
                            value = tuple(value)
                        setattr(ex, field_name, value)
            logger.info(
                f"Loaded classifications from cache v{SCHEMA_VERSION} ({len(entries)} entries)"
            )
            return True
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
            return False

    def _save_cache(self, active_schemas: dict[str, DimSchema] | None = None):
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "active_tiers": {
                dim: sch.tier for dim, sch in (active_schemas or {}).items()
            },
            "entries": [
                {
                    field_name: getattr(ex, field_name)
                    for field_name in ex.__dataclass_fields__
                    if field_name != "prompt_text"
                }
                for ex in self.exemplars
            ],
        }
        with open(CACHE_FILE, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        logger.info(f"Saved classification cache to {CACHE_FILE}")

    def get_prompt_texts(self) -> list[str]:
        return [ex.prompt_text for ex in self.exemplars]

    def get_blocks(self) -> list[str]:
        return [_normalize_block(ex.classified_block or ex.original_block or "A") for ex in self.exemplars]

    def get_exemplar_by_index(self, idx: int) -> HumanExemplar:
        return self.exemplars[idx]

    def get_categorical_labels(self):
        """Return CategoricalLabels objects for all exemplars."""
        from config.feature_space import CategoricalLabels
        labels = []
        for ex in self.exemplars:
            struct = ex.constraint_structure or ("simple",)
            if isinstance(struct, list):
                struct = tuple(struct)
            verif = ex.verifiable_constraint_type or ("word_count",)
            if isinstance(verif, list):
                verif = tuple(verif)
            labels.append(CategoricalLabels(
                rhetorical_framing=ex.rhetorical_framing or "imperative",
                constraint_presentation=ex.constraint_presentation or "explicit_list",
                scenario_complexity=ex.scenario_complexity or "bare_topic",
                block=ex.classified_block or ex.original_block or "A",
                subcategory=ex.classified_subcategory or ex.original_subcategory or "A1_json_schema",
                constraint_structure=struct,
                interference_level=ex.interference_level or ("compatible",),
                verifiable_subcats=verif,
                output_format=ex.output_format or ("prose",),
                constraint_structure_confidence=ex.constraint_structure_confidence,
                interference_level_confidence=ex.interference_level_confidence,
                verifiable_subcats_confidence=ex.verifiable_constraint_type_confidence,
                output_format_confidence=ex.output_format_confidence,
            ))
        return labels


def _normalize_block(raw: str) -> str:
    """Normalize block values to single letter."""
    raw = str(raw).strip()
    if raw and raw[0] in "ABCDEGH":
        return raw[0]
    if raw and raw[0] == "F":
        return "D"
    return "A"


_store: HumanExemplarStore | None = None


def get_exemplar_store() -> HumanExemplarStore:
    global _store
    if _store is None:
        _store = HumanExemplarStore()
    return _store
