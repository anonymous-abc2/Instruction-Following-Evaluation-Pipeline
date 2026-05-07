"""
Prompt Generation Pipeline — Main Orchestrator

Iterative distribution-matching loop with GMM-sampled generation:

Stage 0: Load exemplars, extract features, fit GMM, compute MMD threshold
Stage 1: Sample targets from GMM with quota gating
Stage 2: For each target: decode spec -> retrieve exemplars -> select strategy
         -> generate -> amplify -> Mahalanobis accept/reject (up to 3 retries)
Stage 3: Difficulty calibration via Gemini 2.5 Flash (+ Claude spot-check)
Stage 4: Convergence check (MMD + quotas + per-feature tests)

If not converged: deficit-proportional reweighting, repeat from Stage 1.

Usage:
    python main.py --input-file data/prompts.jsonl
    python main.py --input-file data/prompts.xlsx --input-format xlsx
    python main.py --dry-run
    python main.py --batch-size 50 --max-rounds 5
"""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("pipeline.log"),
    ],
)
logger = logging.getLogger("pipeline")

OUTPUT_DIR = Path("outputs")
MODEL_DIR = OUTPUT_DIR / "models"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"


def parse_args():
    parser = argparse.ArgumentParser(description="Prompt Generation Pipeline")
    parser.add_argument("--input-file", type=str, nargs="+", help="Path(s) to input data files (.xlsx or .jsonl)")
    parser.add_argument("--input-format", type=str, choices=["xlsx", "jsonl", "auto"], default="auto", help="Input format (auto-detected if not specified)")
    parser.add_argument("--dry-run", action="store_true", help="Stage 0 only (fit GMM)")
    parser.add_argument("--batch-size", type=int, default=50, help="Prompts per generation round")
    parser.add_argument("--max-rounds", type=int, default=10, help="Max convergence rounds")
    parser.add_argument("--skip-calibration", action="store_true", help="Skip difficulty calibration")
    parser.add_argument("--skip-amplification", action="store_true", help="Skip amplification")
    parser.add_argument("--skip-spot-check", action="store_true", help="Skip Claude spot-check")
    parser.add_argument("--gmm-model", type=str, default=None, help="Path to pre-fitted GMM model")
    parser.add_argument("--cache-only", action="store_true", help="Only run classification caching")
    parser.add_argument("--anthropic-model", type=str, default=None, help="Anthropic model override")
    return parser.parse_args()


async def run_pipeline(args):
    start_time = time.monotonic()

    from config.distribution import get_total_target
    from config.human_exemplars import get_exemplar_store
    from config.feature_space import (
        extract_continuous_features,
        CONTINUOUS_FEATURE_NAMES,
        fit_transform_config,
        extract_features_batch,
        extract_features,
        CategoricalLabels,
        FeatureTransformConfig,
    )
    from config.gmm_model import GMMModel, compute_mmd
    from stage1_specification.spec_decoder import decode_specification
    from stage2_generation.strategies import select_strategy, STRATEGIES
    from stage2_generation.prompt_generator import generate_single_prompt, CandidatePrompt
    from stage3_validation.mahalanobis_gate import test_acceptance, adjust_spec_for_retry, MAX_RETRIES
    from stage3_validation.monitors import QuotaTracker, FeatureVarianceMonitor
    from stage3_validation.difficulty_calibrator import calibrate_batch
    from validation.certificates import generate_certificate
    from utils.anthropic_client import AnthropicClient

    target_total = get_total_target()

    logger.info("=" * 70)
    logger.info("PROMPT GENERATION PIPELINE")
    logger.info(f"Target: {target_total} prompts")
    logger.info("=" * 70)

    # --- STAGE 0: Human Exemplar Preparation ---
    logger.info("=" * 70)
    logger.info("STAGE 0: Loading and preparing human exemplars")

    store = get_exemplar_store()
    store.load(input_files=args.input_file)

    anthropic_client = AnthropicClient(model=args.anthropic_model)
    await store.classify_all(anthropic_client)

    if args.cache_only:
        logger.info("Cache-only mode -- stopping after classification")
        return

    logger.info("Extracting features from human exemplars...")
    prompt_texts = store.get_prompt_texts()
    categorical_labels = store.get_categorical_labels()

    raw_continuous = np.array([
        [v for v in extract_continuous_features(text).values()]
        for text in prompt_texts
    ])

    transform_config = fit_transform_config(raw_continuous)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    transform_config.save(str(MODEL_DIR / "transform_config.json"))

    human_features = extract_features_batch(prompt_texts, categorical_labels, transform_config)
    logger.info(f"Feature matrix: {human_features.shape}")

    if args.gmm_model and Path(args.gmm_model).exists():
        gmm = GMMModel.load(args.gmm_model)
        logger.info(f"Loaded pre-fitted GMM from {args.gmm_model}")
    else:
        gmm = GMMModel()
        fit_result = gmm.fit(human_features)
        gmm.save(str(MODEL_DIR / "gmm_model.pkl"))
        logger.info(f"GMM: K={fit_result.best_k}, type={fit_result.covariance_type}")

    gmm.set_human_features(human_features)
    human_blocks = store.get_blocks()
    gmm.set_component_block_fractions(human_features, human_blocks)
    mmd_threshold = gmm.compute_mmd_threshold(human_features)

    logger.info(f"MMD threshold: {mmd_threshold:.6f}")
    logger.info(f"Acceptance threshold (chi2): {gmm.acceptance_threshold():.2f}")

    if args.dry_run:
        logger.info("Dry run -- stopping after Stage 0")
        _save_stage0_report(gmm, human_features, transform_config, start_time)
        return

    # --- STAGE 1-4: Iterative Generation Loop ---
    quota_tracker = QuotaTracker()
    variance_monitor = FeatureVarianceMonitor(gmm, check_interval=100)
    all_accepted: list[CandidatePrompt] = []
    all_synthetic_features: list[np.ndarray] = []

    total_attempts = 0
    total_retries = 0
    first_attempt_accepts = 0

    gemini_client = None
    if not args.skip_calibration:
        try:
            from utils.openrouter_client import OpenRouterClient
            gemini_client = OpenRouterClient()
            logger.info(f"Gemini calibration: {gemini_client.model}")
        except ValueError as e:
            logger.warning(f"Gemini client unavailable: {e}. Skipping calibration.")
            args.skip_calibration = True

    spot_check_client = anthropic_client if not args.skip_spot_check else None
    spot_check_stats_all = {"total_spot_checked": 0, "disagreements": 0}

    for round_num in range(1, args.max_rounds + 1):
        if quota_tracker.all_quotas_met():
            logger.info("All quotas met!")
            break

        logger.info("=" * 70)
        logger.info(f"ROUND {round_num}/{args.max_rounds}")
        quota_tracker.log_status()

        adjusted_weights = quota_tracker.compute_adjusted_weights(gmm)
        components, targets = gmm.sample_with_weights(adjusted_weights, n=args.batch_size)

        round_accepted = []
        round_calibration_queue = []

        for i in range(len(targets)):
            component_k = int(components[i])
            x_target = targets[i]

            spec = decode_specification(x_target, component_k, transform_config)

            if quota_tracker.is_subcat_full(spec.target_subcategory):
                continue
            if quota_tracker.is_block_full(spec.target_block):
                continue

            exemplar_indices = gmm.get_nearest_exemplars(x_target, component_k, top_k=3)
            exemplars = [store.get_exemplar_by_index(idx) for idx in exemplar_indices]

            strategy = select_strategy(spec)

            accepted = False
            candidate = None
            for retry in range(MAX_RETRIES + 1):
                total_attempts += 1
                if retry > 0:
                    total_retries += 1

                try:
                    candidate = await generate_single_prompt(
                        spec=spec,
                        strategy=strategy if retry < MAX_RETRIES else STRATEGIES["S7"],
                        exemplars=exemplars,
                        exemplar_indices=exemplar_indices,
                        client=anthropic_client,
                        transform_config=transform_config,
                        gmm=gmm,
                        amplify=not args.skip_amplification,
                    )
                    candidate.retry_count = retry
                except Exception as e:
                    logger.error(f"Generation failed: {e}")
                    break

                acceptance = test_acceptance(candidate.features, component_k, gmm)
                candidate.mahalanobis_distance = acceptance.mahalanobis_distance

                if acceptance.accepted:
                    if retry == 0:
                        first_attempt_accepts += 1
                    accepted = True
                    break
                else:
                    if retry < MAX_RETRIES:
                        spec = adjust_spec_for_retry(
                            spec, acceptance.diagnosis, retry + 1, gmm, transform_config
                        )
                        logger.debug(
                            f"Retry {retry+1}: d_M={acceptance.mahalanobis_distance:.2f} "
                            f"(threshold={acceptance.threshold:.2f})"
                        )

            if accepted and candidate is not None:
                round_calibration_queue.append(candidate)

        if round_calibration_queue:
            if not args.skip_calibration and gemini_client:
                kept, cal_results, spot_stats = await calibrate_batch(
                    round_calibration_queue, gemini_client, spot_check_client
                )
                spot_check_stats_all["total_spot_checked"] += spot_stats["total_spot_checked"]
                spot_check_stats_all["disagreements"] += spot_stats["disagreements"]
            else:
                kept = round_calibration_queue

            for candidate in kept:
                if quota_tracker.is_subcat_full(candidate.spec.target_subcategory):
                    continue
                if quota_tracker.is_block_full(candidate.spec.target_block):
                    continue

                candidate.prompt_id = f"PROMPT_{len(all_accepted)+1:04d}"
                all_accepted.append(candidate)
                all_synthetic_features.append(candidate.features)
                quota_tracker.record(candidate.spec.target_block, candidate.spec.target_subcategory)
                variance_monitor.record(candidate.features)

        if variance_monitor.should_check():
            var_result = variance_monitor.run_check(transform_config.feature_names)
            if var_result.mode_collapse_detected:
                logger.warning("Mode collapse detected -- will increase temperature next round")

        logger.info(
            f"Round {round_num}: {len(kept if 'kept' in dir() else round_calibration_queue)} accepted, "
            f"total={quota_tracker.total_accepted()}/{target_total}"
        )

        _save_checkpoint(all_accepted, round_num)

    # --- CONVERGENCE CHECK ---
    logger.info("=" * 70)
    logger.info("CONVERGENCE CHECK")

    if all_synthetic_features:
        synthetic_matrix = np.array(all_synthetic_features)
        final_mmd = compute_mmd(human_features, synthetic_matrix)
        logger.info(f"Final MMD: {final_mmd:.6f} (threshold: {mmd_threshold:.6f})")
    else:
        synthetic_matrix = np.empty((0, human_features.shape[1]))
        final_mmd = float("inf")

    distribution_comparison = _build_distribution_comparison(all_accepted, quota_tracker)

    cert = generate_certificate(
        human_features=human_features,
        synthetic_features=synthetic_matrix,
        mmd_threshold=mmd_threshold,
        first_attempt_accepts=first_attempt_accepts,
        total_attempts=total_attempts,
        total_retries=total_retries,
        distribution_comparison=distribution_comparison,
        spot_check_stats=spot_check_stats_all,
        variance_results=[asdict_safe(r) for r in variance_monitor.all_results],
    )
    cert.save(str(OUTPUT_DIR / "validation_certificate.json"))

    # --- SAVE FINAL OUTPUTS ---
    _save_final_outputs(all_accepted)
    _save_final_report(all_accepted, anthropic_client, gemini_client, start_time, cert)

    elapsed = time.monotonic() - start_time
    logger.info("=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"Total prompts: {len(all_accepted)} (target: {target_total})")
    logger.info(f"Total time: {elapsed / 60:.1f} minutes")
    logger.info(f"Validation: {'PASSED' if cert.overall_passed else 'FAILED'}")


def _save_checkpoint(candidates: list, round_num: int):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    path = CHECKPOINT_DIR / f"round_{round_num:02d}.jsonl"
    with open(path, "w") as f:
        for c in candidates:
            f.write(json.dumps(c.to_dict(), default=str) + "\n")
    logger.info(f"Checkpoint: {path} ({len(candidates)} prompts)")


def _save_final_outputs(prompts: list):
    final_dir = OUTPUT_DIR / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = final_dir / "prompts_with_metadata.jsonl"
    with open(jsonl_path, "w") as f:
        for p in prompts:
            f.write(json.dumps(p.to_dict(), default=str) + "\n")

    txt_path = final_dir / "prompts.txt"
    with open(txt_path, "w") as f:
        for p in prompts:
            block = p.spec.target_block if p.spec else "?"
            subcat = p.spec.target_subcategory if p.spec else "?"
            f.write(f"--- {p.prompt_id} [{block}:{subcat}] ---\n")
            f.write(p.final_prompt())
            f.write("\n\n")

    by_block: dict[str, list] = defaultdict(list)
    for p in prompts:
        block = p.spec.target_block if p.spec else "?"
        by_block[block].append(p)

    from config.distribution import DISTRIBUTION
    for block_key, block_prompts in sorted(by_block.items()):
        block_name = DISTRIBUTION.get(block_key, {}).get("name", block_key).replace(" ", "_")
        block_path = final_dir / f"block_{block_key}_{block_name}.jsonl"
        with open(block_path, "w") as f:
            for p in block_prompts:
                f.write(json.dumps(p.to_dict(), default=str) + "\n")

    logger.info(f"Saved {len(prompts)} final prompts to {final_dir}/")


def _build_distribution_comparison(prompts: list, tracker) -> dict:
    from config.distribution import DISTRIBUTION
    comparison = {}
    for block_key, block in DISTRIBUTION.items():
        comparison[block_key] = {
            "name": block["name"],
            "target": block["total"],
            "actual": tracker.count(block_key),
            "subcategories": {},
        }
        for subcat_key, subcat in block["subcategories"].items():
            comparison[block_key]["subcategories"][subcat_key] = {
                "target": subcat["count"],
                "actual": tracker.subcat_count(subcat_key),
            }
    return comparison


def _save_final_report(prompts, anthropic_client, gemini_client, start_time, cert):
    elapsed = time.monotonic() - start_time
    report = {
        "timestamp": datetime.now().isoformat(),
        "total_prompts": len(prompts),
        "elapsed_minutes": elapsed / 60,
        "validation_passed": cert.overall_passed,
        "mmd_value": cert.mmd_value,
        "mmd_threshold": cert.mmd_threshold,
        "acceptance_rate_first": cert.acceptance_rate_first,
    }
    if anthropic_client:
        report["anthropic_usage"] = anthropic_client.get_usage_stats()
    if gemini_client:
        report["gemini_usage"] = gemini_client.get_usage_stats()

    report_path = OUTPUT_DIR / "pipeline_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    logger.info(f"Report saved to {report_path}")


def _save_stage0_report(gmm, human_features, transform_config, start_time):
    elapsed = time.monotonic() - start_time
    report = {
        "stage": "0_dry_run",
        "timestamp": datetime.now().isoformat(),
        "n_human_prompts": human_features.shape[0],
        "n_features": human_features.shape[1],
        "gmm_components": gmm.n_components,
        "gmm_covariance_type": gmm.covariance_type,
        "mmd_threshold": gmm.mmd_threshold,
        "acceptance_threshold": gmm.acceptance_threshold(),
        "elapsed_seconds": elapsed,
    }
    report_path = OUTPUT_DIR / "stage0_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Stage 0 report saved to {report_path}")


def asdict_safe(obj) -> dict:
    from dataclasses import asdict
    try:
        d = asdict(obj)
        for key, val in list(d.items()):
            if isinstance(val, np.ndarray):
                d[key] = val.tolist()
        return d
    except Exception:
        return {"error": str(obj)}


def main():
    args = parse_args()

    env_path = Path(__file__).parent / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip())

    if not os.environ.get("ANTHROPIC_API_KEY"):
        logger.error(
            "ANTHROPIC_API_KEY not set. Set it in .env or via:\n"
            "  export ANTHROPIC_API_KEY='your-key-here'\n"
            "Or use --dry-run to test without API calls."
        )
        sys.exit(1)

    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
