from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from perturbinggenes.models import compositional_latent as cl
from perturbinggenes.poster_evaluation import evaluate_sampler
from perturbinggenes.poster_panels import build_panel_artifacts
from perturbinggenes.poster_train_models import train_poster_model_bundle
from perturbinggenes.utils import set_deterministic_seed


REPO_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Retrain only the models and samplers needed for the poster."
    )
    parser.add_argument("--project-root", default=str(REPO_ROOT))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument(
        "--size", default="default", choices=["small", "default", "big"]
    )
    parser.add_argument("--device", default="auto", choices=cl.DEVICE_CHOICES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", default=str(REPO_ROOT / "artifacts" / "poster_training")
    )
    parser.add_argument("--n-generated-cells", type=int, default=100)
    parser.add_argument("--max-reference-cells", type=int, default=3000)
    parser.add_argument("--n-pca", type=int, default=30)
    parser.add_argument("--umap-neighbors", type=int, default=30)
    parser.add_argument("--umap-min-dist", type=float, default=0.35)
    parser.add_argument("--panel-a-top-k-per-class", type=int, default=1)
    parser.add_argument("--epochs-ae", type=int, default=None)
    parser.add_argument("--epochs-additive", type=int, default=None)
    parser.add_argument("--epochs-sampler", type=int, default=None)
    parser.add_argument("--epochs-variance", type=int, default=None)
    return parser


def main() -> None:
    """Retrain the final poster models and write the artifacts consumed by the poster renderer."""

    args = build_parser().parse_args()
    set_deterministic_seed(args.seed)
    output_dir = Path(args.output_dir).resolve()
    models_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    trained = train_poster_model_bundle(args, models_dir)

    comparison_df = pd.concat(
        [
            evaluate_sampler(
                experiment_id="E00_identity_current",
                seed=args.seed,
                context=trained.identity_context,
                mean_model=trained.identity_mean_model,
                sampler=trained.identity_current,
                n_generated_cells=args.n_generated_cells,
            ),
            evaluate_sampler(
                experiment_id="E01_flat_current",
                seed=args.seed,
                context=trained.flat_context,
                mean_model=trained.flat_mean_model,
                sampler=trained.flat_current,
                n_generated_cells=args.n_generated_cells,
            ),
            evaluate_sampler(
                experiment_id="E02_hvae_default_current",
                seed=args.seed,
                context=trained.hvae_context,
                mean_model=trained.hvae_mean_model,
                sampler=trained.hvae_current,
                n_generated_cells=args.n_generated_cells,
            ),
            evaluate_sampler(
                experiment_id="E06_identity_state_mfa_k4",
                seed=args.seed,
                context=trained.identity_context,
                mean_model=trained.identity_mean_model,
                sampler=trained.identity_state_mfa,
                n_generated_cells=args.n_generated_cells,
            ),
            evaluate_sampler(
                experiment_id="new_hvae_hierarchical_state_residual_sampler",
                seed=args.seed,
                context=trained.hvae_context,
                mean_model=trained.hvae_mean_model,
                sampler=trained.hierarchical_sampler,
                n_generated_cells=args.n_generated_cells,
            ),
        ],
        ignore_index=True,
    )
    comparison_df.to_csv(output_dir / "comparison_by_perturbation.csv", index=False)
    summary_df = comparison_df.groupby("experiment_id", as_index=False)[
        ["expression_mse", "mean_pearson_delta", "mmd_sampled", "program_l1"]
    ].mean()
    summary_df.to_csv(output_dir / "leaderboard_mean_by_experiment.csv", index=False)

    panel_groups = build_panel_artifacts(
        output_dir=output_dir,
        seed=args.seed,
        n_generated_cells=args.n_generated_cells,
        max_reference_cells=args.max_reference_cells,
        n_pca=args.n_pca,
        umap_neighbors=args.umap_neighbors,
        umap_min_dist=args.umap_min_dist,
        panel_a_top_k_per_class=args.panel_a_top_k_per_class,
        comparison_df=comparison_df,
        hvae_context=trained.hvae_context,
        hvae_mean_model=trained.hvae_mean_model,
        hierarchical_sampler=trained.hierarchical_sampler,
    )

    manifest = {
        "size": args.size,
        "seed": int(args.seed),
        "n_generated_cells": int(args.n_generated_cells),
        "panel_a_perturbations_by_class": panel_groups,
        "selected_models": [
            "E00_identity_current",
            "E01_flat_current",
            "E02_hvae_default_current",
            "E06_identity_state_mfa_k4",
            "new_hvae_hierarchical_state_residual_sampler",
        ],
        "comparison_by_perturbation": str(
            output_dir / "comparison_by_perturbation.csv"
        ),
        "leaderboard_mean_by_experiment": str(
            output_dir / "leaderboard_mean_by_experiment.csv"
        ),
        "panel_a_coordinates": str(output_dir / "panel_A_coordinates.csv"),
        "panel_b_coordinates": str(output_dir / "panel_B_coordinates.csv"),
    }
    (output_dir / "poster_training_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
