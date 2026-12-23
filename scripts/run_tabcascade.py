"""
TabCascade reproduction script (official repo, GMM encoder, no R/rpy2 required).

Usage (run from external/tabcascade directory):
    python ../../scripts/run_tabcascade.py --datasets credit_g nmes phoneme
    python ../../scripts/run_tabcascade.py --datasets credit_g  # smoke test

Results are written to: ../../runs/tabcascade/<dataset>/results.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# When run from external/tabcascade, add it to sys.path so imports work
TABCASCADE_DIR = Path(__file__).parent.parent / "external" / "tabcascade"
if str(TABCASCADE_DIR) not in sys.path:
    sys.path.insert(0, str(TABCASCADE_DIR))

# Change working directory so relative paths inside tabcascade code work
os.chdir(TABCASCADE_DIR)

from data.data_preprocess import DataProcessor  # noqa: E402
from evaluation.eval_detection import DetectionScore  # noqa: E402
from model.tabcascade import TabCascade  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

OUTPUT_BASE = Path(__file__).parent.parent / "runs" / "tabcascade"


def run_dataset(dataset: str, seed: int = 0, num_steps_train: int = None) -> dict:
    print(f"\n{'=' * 60}")
    print(f"  Dataset: {dataset}  (seed={seed})")
    print(f"{'=' * 60}")
    t0 = time.time()

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    print("[1/4] Preprocessing data...")
    data_processor = DataProcessor(
        dataset,
        cat_encoding=None,  # uses default ordinal
        seed=seed,
        val_prop=0.1,
        test_prop=0.2,
        cat_min_freq=5,
        missing_mechanism=None,  # no simulated missings (avoids rpy2)
    )
    train_loader, _ = data_processor.get_data_loaders(mean_impute=False)
    x_cat_trn = train_loader.data[0]
    x_num_trn = train_loader.data[1]
    # remove missingness indicator columns (not needed without missing_mechanism)
    x_cat_trn = x_cat_trn[:, : len(data_processor.cat_cols)]

    n_train = x_num_trn.shape[0]
    n_cat = x_cat_trn.shape[1]
    n_num = x_num_trn.shape[1]
    print(f"    Train size: {n_train}, cat features: {n_cat}, num features: {n_num}")
    t_data = time.time() - t0

    # ------------------------------------------------------------------
    # Model config: override encoder to gmm (no R/disttree required)
    # ------------------------------------------------------------------
    config = OmegaConf.load("model/config.yaml")
    config.data.encoder = "gmm"

    if num_steps_train is not None:
        config.lowres.training.num_steps_train = num_steps_train

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    print("[2/4] Training TabCascade (GMM encoder)...")
    t_train_start = time.time()
    tabcascade = TabCascade(config, seed)
    tabcascade.train(x_cat_trn, x_num_trn)
    t_train = time.time() - t_train_start
    print(f"    Training time: {t_train:.1f}s")

    # Save checkpoint
    out_dir = OUTPUT_BASE / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    tabcascade.save_model(out_dir)
    print(f"    Checkpoint saved to {out_dir}")

    # ------------------------------------------------------------------
    # Generate
    # ------------------------------------------------------------------
    print("[3/4] Generating samples...")
    t_gen_start = time.time()
    x_cat_gen, x_num_gen = tabcascade.sample(n_train)
    t_gen = time.time() - t_gen_start
    print(f"    Generation time: {t_gen:.1f}s")

    df_gen = data_processor.postprocess(x_cat_gen, x_num_gen, includes_miss_ind=False)
    df_trn, _, _ = data_processor.get_data_splits()

    # Align dtypes of generated df to match training df (e.g. int cols must stay int)
    import polars as pl
    cast_map = {}
    for col in df_trn.columns:
        if col in df_gen.columns:
            trn_dtype = df_trn.schema[col]
            gen_dtype = df_gen.schema[col]
            if trn_dtype != gen_dtype:
                cast_map[col] = trn_dtype
    if cast_map:
        df_gen = df_gen.with_columns([pl.col(c).cast(t) for c, t in cast_map.items()])

    # ------------------------------------------------------------------
    # Evaluate
    # ------------------------------------------------------------------
    print("[4/4] Evaluating detection score...")
    t_eval_start = time.time()
    detect_score = DetectionScore(data_processor.cat_cols, data_processor.num_cols)
    results = detect_score.estimate_score(df_trn, df_gen, seed=seed, nfold=5)
    t_eval = time.time() - t_eval_start

    detection = results["detection_score"]
    print(f"    Detection score (1=best): {detection:.4f}")
    print(f"    Eval time: {t_eval:.1f}s")

    # ------------------------------------------------------------------
    # Collect results
    # ------------------------------------------------------------------
    t_total = time.time() - t0
    result = {
        "dataset": dataset,
        "seed": seed,
        "encoder": "gmm",
        "n_train": n_train,
        "n_cat_features": n_cat,
        "n_num_features": n_num,
        "detection_score": detection,
        "detection_score_per_fold": results.get("detection_score_folds", None),
        "runtime": {
            "data_s": round(t_data, 2),
            "train_s": round(t_train, 2),
            "gen_s": round(t_gen, 2),
            "eval_s": round(t_eval, 2),
            "total_s": round(t_total, 2),
        },
        "config": {
            "encoder": "gmm",
            "num_steps_train": config.lowres.training.num_steps_train,
            "k_max": config.data.k_max,
            "max_depth": config.data.max_depth,
            "missing_mechanism": None,
        },
    }

    out_path = out_dir / "results.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"    Results saved to {out_path}")
    print(f"  Total runtime: {t_total:.1f}s ({t_total/60:.1f} min)")

    return result


def main():
    parser = argparse.ArgumentParser(description="TabCascade reproduction (GMM encoder)")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["credit_g"],
        help="Datasets to run (default: credit_g for smoke test)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke test: reduce num_steps_train to 500 for fast verification",
    )
    args = parser.parse_args()

    num_steps = 500 if args.smoke else None
    all_results = []
    for dataset in args.datasets:
        try:
            r = run_dataset(dataset, seed=args.seed, num_steps_train=num_steps)
            all_results.append(r)
        except Exception as e:
            print(f"ERROR on {dataset}: {e}")
            import traceback
            traceback.print_exc()
            all_results.append({"dataset": dataset, "error": str(e)})

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for r in all_results:
        if "error" in r:
            print(f"  {r['dataset']:15s}  ERROR: {r['error'][:60]}")
        else:
            print(
                f"  {r['dataset']:15s}  detection={r['detection_score']:.4f}"
                f"  train={r['runtime']['train_s']:.0f}s"
                f"  total={r['runtime']['total_s']:.0f}s"
            )

    # Write combined summary
    summary_path = OUTPUT_BASE / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nCombined summary: {summary_path}")


if __name__ == "__main__":
    main()
