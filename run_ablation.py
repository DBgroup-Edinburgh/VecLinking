"""
Ablation experiment runner for GEH pipeline.

Runs 5 incremental variants (A0-A4), each adding one component:
  A0: Seeds-only baseline (1 iter, raw votes, fixed threshold 0.5)
  A1: +Bootstrapping (multi-iteration, raw votes, fixed threshold, fixed schedule)
  A2: +Beta-Bernoulli posterior (replaces raw votes)
  A3: +Otsu threshold (replaces fixed threshold)
  A4: +Adaptive schedule (replaces fixed schedule) = Full GEH
  Ax: Adaptive schedule + fixed threshold (interaction test, expected to fail)
"""

import argparse
import copy
import csv
import datetime
import os
import sys
import time
import traceback
from argparse import Namespace

import numpy as np
from loguru import logger

from veclink import test_clu

VARIANTS = [
    ("A0", "Seeds-only baseline"),
    ("A1", "+Bootstrapping"),
    ("A2", "+Beta-Bernoulli posterior"),
    ("A3", "+Otsu threshold"),
    ("A4", "+Adaptive schedule (Full GEH)"),
    ("Ax", "Adaptive sched + fixed threshold (interaction)"),
]


def build_base_args(cli_args, dataset, overlap_ratio, n_seeds):
    """Build the base args namespace from CLI arguments with per-combo overrides."""
    base = Namespace(
        dataset=dataset,
        ref_dataset=cli_args.ref_dataset,
        ref_ratio=cli_args.ref_ratio,
        n_seeds=n_seeds,
        base_dir=cli_args.base_dir,
        cache_dir=cli_args.cache_dir,
        emb1=cli_args.emb1,
        emb2=cli_args.emb2,
        emb_dim1=cli_args.emb_dim1,
        emb_dim2=cli_args.emb_dim2,
        partition=cli_args.partition,
        overlap_ratio=overlap_ratio,
        init_ratio=0.1,
        nonref_clu_choices=[0],
        n_clusters=cli_args.n_clusters,
        n_clusters_overlap=20,
        csls_neighborhood=50,
        cluster_method="kmeans",
        distance_metric=cli_args.distance_metric,
        ref_method="random",
        graph_method="knn",
        knn_k=500,
        topk=5,
        use_gpu=cli_args.use_gpu,
        multi_gpu_chunk_size=None,
        sample=False,
        anchor_mode=cli_args.anchor_mode,
        concat_seed_pairs=False,
        ensemble_n_ensembles=cli_args.ensemble_n_ensembles,
        ensemble_subset_ratio=cli_args.ensemble_subset_ratio,
        max_parallel_workers=cli_args.max_parallel_workers,
        ensemble_vote_threshold=0.6,
        ensemble_strategy=cli_args.ensemble_strategy,
        max_iter=cli_args.max_iter,
        use_procrustes=False,
        enable_ref_filtering=False,
        ref_filter_ratio=0.9,
        ref_filter_annealing="quality_adaptive",
        use_bernoulli_trials=False,
        posterior_threshold=0.1,
        overlap_inference_method="threshold",
        use_all_points_mnn=False,
        save_ref_indices=False,
        save_ref_indices_dir=None,
        memory_efficient=False,
        aggressive_memory_clear=False,
        ablation=None,
    )
    return base


def run_variant(variant_name, base_args, seed):
    """Run a single ablation variant and return results."""
    args = copy.deepcopy(base_args)
    args.ablation = variant_name

    t0 = time.time()
    accuracy, recall, ref_indices1, ref_indices2 = test_clu(args, seed=seed)
    elapsed = time.time() - t0

    return {
        "variant": variant_name,
        "seed": seed,
        "accuracy": accuracy,
        "recall": recall,
        "n_predicted_pairs": len(ref_indices1),
        "runtime_seconds": round(elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run GEH ablation experiments (A0-A4)"
    )

    # Dataset configuration (supports multiple values for sweep)
    parser.add_argument("--dataset", type=str, nargs="+", required=True,
                        help="One or more dataset names to sweep over")
    parser.add_argument("--emb1", type=str, required=True)
    parser.add_argument("--emb2", type=str, required=True)
    parser.add_argument("--ref_dataset", type=str, default="fiqa")
    parser.add_argument("--ref_ratio", type=float, default=0.01)
    parser.add_argument("--n_seeds", type=int, nargs="+", default=[None],
                        help="One or more n_seeds values to sweep over (default: None)")
    parser.add_argument("--base_dir", type=str, default="embeddings")
    parser.add_argument("--cache_dir", type=str, default="cache/ind")
    parser.add_argument("--emb_dim1", type=int, default=768)
    parser.add_argument("--emb_dim2", type=int, default=768)
    parser.add_argument("--partition", type=str, default="random")
    parser.add_argument("--overlap_ratio", type=float, nargs="+", default=[0.3],
                        help="One or more overlap ratios to sweep over (default: 0.3)")
    parser.add_argument("--n_clusters", type=int, default=10)
    parser.add_argument("--distance_metric", type=str, default="cosine")
    parser.add_argument("--anchor_mode", type=str, default="supervised",
                        choices=["supervised", "ood"])

    # Ensemble defaults (used as first-iteration values for fixed-schedule variants)
    parser.add_argument("--ensemble_n_ensembles", type=int, default=5)
    parser.add_argument("--ensemble_subset_ratio", type=float, default=0.4)
    parser.add_argument("--ensemble_strategy", type=str, default="furthest",
                        choices=["random", "cluster", "furthest", "nearest"])
    parser.add_argument("--max_parallel_workers", type=int, default=None)
    parser.add_argument("--max_iter", type=int, default=100)

    def str2bool(x):
        return x.lower() not in ("false", "0", "no", "n")

    parser.add_argument("--use_gpu", type=str2bool, default=True)

    # Experiment control
    parser.add_argument("--seeds", type=int, nargs="+", default=[42],
                        help="Random seeds for repeated runs (default: 42)")
    parser.add_argument("--variants", type=str, nargs="+", default=None,
                        choices=["A0", "A1", "A2", "A3", "A4", "Ax"],
                        help="Which variants to run (default: all)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output CSV path (default: ablation_results_{dataset}.csv)")
    parser.add_argument("--debug", action="store_true",
                        help="Enable verbose debug logging")

    cli_args = parser.parse_args()

    # Configure logging
    logger.remove()
    if cli_args.debug:
        logger.add(sys.stderr, level="DEBUG")
    else:
        logger.add(sys.stderr, level="INFO",
                   filter=lambda r: r["level"].no >= 30
                   or r["function"] == "test_clu"
                   or r["function"] == "main"
                   or r["function"] == "<module>")

    variants_to_run = cli_args.variants or [v[0] for v in VARIANTS]
    variant_desc = {v: d for v, d in VARIANTS}

    output_path = cli_args.output or "ablation_results.csv"

    # CSV columns (with dataset/overlap_ratio/n_seeds and timestamp)
    columns = [
        "timestamp", "dataset", "overlap_ratio", "n_seeds",
        "variant", "description", "seed",
        "accuracy", "recall", "n_predicted_pairs", "runtime_seconds",
    ]

    # Append-mode CSV helper: write header only if file is new/empty
    def append_rows_to_csv(rows):
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        file_exists = os.path.isfile(output_path) and os.path.getsize(output_path) > 0
        with open(output_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            if not file_exists:
                writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in columns})

    all_results = []

    for dataset in cli_args.dataset:
        for overlap_ratio in cli_args.overlap_ratio:
            for n_seeds in cli_args.n_seeds:
                logger.info(
                    f"\n{'#' * 70}\n"
                    f"# Config: dataset={dataset}, overlap_ratio={overlap_ratio}, "
                    f"n_seeds={n_seeds}\n"
                    f"{'#' * 70}"
                )

                base_args = build_base_args(cli_args, dataset, overlap_ratio, n_seeds)
                combo_results = []

                for variant_name in variants_to_run:
                    desc = variant_desc[variant_name]
                    for seed in cli_args.seeds:
                        logger.info(f"=== Running {variant_name}: {desc} (seed={seed}) ===")
                        try:
                            result = run_variant(variant_name, base_args, seed)
                            result["description"] = desc
                            result["dataset"] = dataset
                            result["overlap_ratio"] = overlap_ratio
                            result["n_seeds"] = n_seeds if n_seeds is not None else ""
                            result["timestamp"] = datetime.datetime.now().isoformat(timespec="seconds")
                            combo_results.append(result)
                            logger.info(
                                f"  {variant_name} seed={seed}: "
                                f"accuracy={result['accuracy']:.4f}, "
                                f"recall={result['recall']:.4f}, "
                                f"pairs={result['n_predicted_pairs']}, "
                                f"time={result['runtime_seconds']}s"
                            )
                        except Exception as e:
                            logger.error(f"  {variant_name} seed={seed} FAILED: {e}")
                            traceback.print_exc()
                            combo_results.append({
                                "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                                "dataset": dataset,
                                "overlap_ratio": overlap_ratio,
                                "n_seeds": n_seeds if n_seeds is not None else "",
                                "variant": variant_name,
                                "description": desc,
                                "seed": seed,
                                "accuracy": np.nan,
                                "recall": np.nan,
                                "n_predicted_pairs": 0,
                                "runtime_seconds": np.nan,
                            })

                # Flush this combo to CSV immediately (survives crashes)
                append_rows_to_csv(combo_results)
                all_results.extend(combo_results)
                logger.info(f"  >> Appended {len(combo_results)} rows to {output_path}")

    logger.info(f"All results saved to {output_path}")

    # Print summary table
    print("\n" + "=" * 110)
    print(
        f"{'Dataset':<12} {'Overlap':>7} {'Seeds':>5} "
        f"{'Variant':<6} {'Description':<40} "
        f"{'Acc':>8} {'Recall':>8} {'Pairs':>7} {'Time(s)':>8}"
    )
    print("-" * 110)
    for row in all_results:
        acc = f"{row['accuracy']:.4f}" if not np.isnan(row.get('accuracy', np.nan)) else "FAILED"
        rec = f"{row['recall']:.4f}" if not np.isnan(row.get('recall', np.nan)) else "FAILED"
        ns = str(row['n_seeds']) if row['n_seeds'] != "" else "auto"
        print(
            f"{row['dataset']:<12} {row['overlap_ratio']:>7} {ns:>5} "
            f"{row['variant']:<6} {row['description']:<40} "
            f"{acc:>8} {rec:>8} "
            f"{row['n_predicted_pairs']:>7} {row['runtime_seconds']:>8}"
        )
    print("=" * 110)


if __name__ == "__main__":
    main()
