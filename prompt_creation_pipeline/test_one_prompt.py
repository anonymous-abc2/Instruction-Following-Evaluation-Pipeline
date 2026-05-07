"""
Quick test: generate a single prompt through the full pipeline.

Demonstrates: GMM sample -> spec decode -> exemplar retrieval -> strategy selection
-> generate -> amplify -> Mahalanobis test -> output to console.
"""

import asyncio
import json
import os
from pathlib import Path

import numpy as np

env_path = Path(__file__).parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())

from config.human_exemplars import get_exemplar_store
from config.feature_space import (
    extract_continuous_features,
    fit_transform_config,
    extract_features_batch,
    extract_features,
    CategoricalLabels,
    CONTINUOUS_FEATURE_NAMES,
)
from config.gmm_model import GMMModel
from stage1_specification.spec_decoder import decode_specification
from stage2_generation.strategies import select_strategy
from stage2_generation.prompt_generator import generate_single_prompt
from stage3_validation.mahalanobis_gate import test_acceptance
from utils.anthropic_client import AnthropicClient

MODEL_DIR = Path(__file__).parent / "outputs" / "models"


async def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate a single test prompt")
    parser.add_argument("--input-file", type=str, nargs="+", help="Path(s) to input data files")
    args = parser.parse_args()

    print("=" * 70)
    print("SINGLE PROMPT TEST")
    print("=" * 70)

    # Stage 0: Load and prepare
    print("\n[Stage 0] Loading human exemplars...")
    store = get_exemplar_store()
    store.load(input_files=args.input_file)

    client = AnthropicClient()
    await store.classify_all(client)

    prompt_texts = store.get_prompt_texts()
    categorical_labels = store.get_categorical_labels()

    print(f"  Loaded {len(prompt_texts)} unique human exemplars")

    gmm_path = MODEL_DIR / "gmm_model.pkl"
    config_path = MODEL_DIR / "transform_config.json"

    if gmm_path.exists() and config_path.exists():
        from config.feature_space import FeatureTransformConfig
        transform_config = FeatureTransformConfig.load(str(config_path))
        gmm = GMMModel.load(str(gmm_path))
        print(f"  Loaded cached GMM (K={gmm.n_components}) and transform config")
    else:
        print("  Fitting GMM (first run)...")
        raw_continuous = np.array([
            [v for v in extract_continuous_features(text).values()]
            for text in prompt_texts
        ])
        transform_config = fit_transform_config(raw_continuous)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        transform_config.save(str(config_path))

        human_features = extract_features_batch(prompt_texts, categorical_labels, transform_config)
        gmm = GMMModel()
        gmm.fit(human_features)
        gmm.save(str(gmm_path))
        print(f"  GMM fitted: K={gmm.n_components}")

    human_features = extract_features_batch(prompt_texts, categorical_labels, transform_config)
    gmm.set_human_features(human_features)
    human_blocks = store.get_blocks()
    gmm.set_component_block_fractions(human_features, human_blocks)

    # Stage 1: Sample from GMM
    print("\n[Stage 1] Sampling from GMM...")
    components, targets = gmm.sample(n=1)
    component_k = int(components[0])
    x_target = targets[0]

    spec = decode_specification(x_target, component_k, transform_config)
    print(f"  Block: {spec.target_block}")
    print(f"  Subcategory: {spec.target_subcategory}")
    print(f"  Format: {spec.target_format}")
    print(f"  Framing: {spec.framing_style}")
    print(f"  Presentation: {spec.presentation_style}")
    print(f"  Scenario depth: {spec.scenario_depth}")
    print(f"  Constraint target: {spec.constraint_count_target}")
    print(f"  Component: {component_k}")

    exemplar_indices = gmm.get_nearest_exemplars(x_target, component_k, top_k=3)
    exemplars = [store.get_exemplar_by_index(idx) for idx in exemplar_indices]
    print(f"\n  Nearest exemplars: {len(exemplars)}")
    for i, ex in enumerate(exemplars, 1):
        preview = ex.prompt_text[:100] + "..." if len(ex.prompt_text) > 100 else ex.prompt_text
        print(f"    [{i}] {preview}")

    strategy = select_strategy(spec)
    print(f"\n  Strategy: {strategy.id} -- {strategy.name}")

    # Stage 2: Generate + amplify
    print("\n[Stage 2] Generating prompt...")
    candidate = await generate_single_prompt(
        spec=spec,
        strategy=strategy,
        exemplars=exemplars,
        exemplar_indices=exemplar_indices,
        client=client,
        transform_config=transform_config,
        gmm=gmm,
        amplify=True,
    )

    print(f"\n{'─' * 60}")
    print("INITIAL PROMPT:")
    print(f"{'─' * 60}")
    print(candidate.prompt_text)
    print(f"  [{candidate.generation_tokens} tokens, {candidate.generation_latency_ms:.0f}ms]")

    if candidate.amplification:
        amp = candidate.amplification
        print(f"\n{'─' * 60}")
        print(f"AMPLIFIED ({amp.mode_used}){'  [REVERTED]' if amp.reverted else ''}:")
        print(f"{'─' * 60}")
        print(candidate.final_prompt())
        print(f"  Mahalanobis: {amp.original_mahal:.2f} -> {amp.amplified_mahal:.2f}")

    # Stage 3: Acceptance test
    print(f"\n{'─' * 60}")
    print("ACCEPTANCE TEST:")
    print(f"{'─' * 60}")
    acceptance = test_acceptance(candidate.features, component_k, gmm)
    status = "ACCEPTED" if acceptance.accepted else "REJECTED"
    print(f"  {status}: d_M = {acceptance.mahalanobis_distance:.2f} (threshold = {acceptance.threshold:.2f})")

    if acceptance.diagnosis:
        print("  Top deviating features:")
        for name, z in acceptance.diagnosis.top_deviating_features[:5]:
            print(f"    {name}: z = {z:.2f}")

    # Summary
    print(f"\n{'═' * 60}")
    print("GENERATION SUMMARY:")
    print(f"{'═' * 60}")
    print(f"  GMM Component:   {component_k}")
    print(f"  Mahalanobis d:   {candidate.mahalanobis_distance:.3f}")
    print(f"  Strategy:        {strategy.id} -- {strategy.name}")
    print(f"  Block:           {spec.target_block}")
    print(f"  Subcategory:     {spec.target_subcategory}")
    print(f"  Format:          {spec.target_format}")
    print(f"  Framing:         {spec.framing_style}")
    print(f"  Presentation:    {spec.presentation_style}")
    if candidate.amplification:
        print(f"  Amplification:   {candidate.amplification.mode_used}")
        print(f"  Amp reverted:    {candidate.amplification.reverted}")

    print(f"\n  API usage: {json.dumps(client.get_usage_stats(), indent=2)}")


if __name__ == "__main__":
    asyncio.run(main())
