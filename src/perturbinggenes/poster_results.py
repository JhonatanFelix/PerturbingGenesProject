from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


MODEL_SPECS = [
    ("E00_identity_current", "Additive\nbaseline", "Additive baseline", "#5A6378"),
    ("E01_flat_current", "Flat VAE\ncenter", "Flat VAE center", "#53C9B4"),
    ("E02_hvae_default_current", "HVAE +\nnaive", "HVAE + naive sampler", "#5DA4E6"),
    (
        "new_hvae_hierarchical_state_residual_sampler",
        "HVAE +\nhierarchy",
        "HVAE + hierarchy-aware sampler",
        "#5E63E8",
    ),
    (
        "E06_identity_state_mfa_k4",
        "Identity\nstate-MFA",
        "Identity/state-aware MFA",
        "#B247DB",
    ),
]
STATE_COLORS = {
    "pre_adipo": "#f4a261",
    "adipo_non_lipo": "#2a9d8f",
    "adipo_lipo": "#d62839",
    "other": "#7a8793",
}
PANEL_COLORS = ["#2563eb", "#0f766e", "#d97706", "#7c3aed"]


def build_quantitative_summary(training_dir: Path) -> pd.DataFrame:
    """Collect the final poster metrics from the training artifacts."""

    leaderboard = pd.read_csv(training_dir / "leaderboard_mean_by_experiment.csv")
    rows: list[dict[str, object]] = []
    for experiment_id, label, short_label, color in MODEL_SPECS:
        sub = leaderboard[leaderboard["experiment_id"] == experiment_id]
        if sub.empty:
            raise ValueError(
                f"Missing summary row for {experiment_id!r} in {training_dir}."
            )
        row = sub.iloc[0]
        rows.append(
            {
                "experiment_id": experiment_id,
                "model_label": label,
                "model_display": short_label,
                "color": color,
                "pearson_delta": float(row["mean_pearson_delta"]),
                "mmd_sampled": float(row["mmd_sampled"]),
                "program_l1": float(row["program_l1"]),
            }
        )
    return pd.DataFrame(rows)


def make_quantitative_plot(summary: pd.DataFrame) -> plt.Figure:
    """Render the three-metric quantitative comparison used in the poster."""

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "axes.edgecolor": "black",
            "axes.linewidth": 1.6,
            "axes.labelsize": 12,
            "axes.titlesize": 15,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 11,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.2), constrained_layout=True)
    x = np.arange(len(summary))
    colors = summary["color"].tolist()
    labels = summary["model_label"].tolist()
    metrics = [
        ("pearson_delta", "Pearson Delta ↑", "#3A4B68"),
        ("mmd_sampled", "Sampled MMD ↓", "#5A3F6D"),
        ("program_l1", "Program L1 ↓", "#2F6E6A"),
    ]
    for ax, (column, title, title_color) in zip(axes, metrics, strict=False):
        values = summary[column].to_numpy(dtype=float)
        ax.bar(x, values, color=colors, edgecolor="black", linewidth=0.9, width=0.74)
        ax.set_title(title, color=title_color, pad=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(axis="y", color="#B4B4B4", linewidth=1.15, alpha=0.85)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_linewidth(1.6)
        ax.set_ylim(0.0, float(values.max()) * 1.16)
    return fig


def write_quantitative_outputs(
    training_dir: Path, output_dir: Path
) -> dict[str, object]:
    """Write the quantitative poster assets from the rerun artifacts."""

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_quantitative_summary(training_dir)
    summary_csv = output_dir / "selected_models_metrics.csv"
    summary.to_csv(summary_csv, index=False)
    fig = make_quantitative_plot(summary)
    png_path = output_dir / "poster_quantitative_bar_chart.png"
    pdf_path = output_dir / "poster_quantitative_bar_chart.pdf"
    svg_path = output_dir / "poster_quantitative_bar_chart.svg"
    fig.savefig(
        png_path,
        dpi=320,
        facecolor="white",
        edgecolor="none",
        bbox_inches="tight",
        pad_inches=0.05,
    )
    fig.savefig(
        pdf_path,
        facecolor="white",
        edgecolor="none",
        bbox_inches="tight",
        pad_inches=0.05,
    )
    fig.savefig(
        svg_path,
        facecolor="white",
        edgecolor="none",
        bbox_inches="tight",
        pad_inches=0.05,
    )
    plt.close(fig)
    return {
        "summary_csv": str(summary_csv),
        "chart_png": str(png_path),
        "chart_pdf": str(pdf_path),
        "chart_svg": str(svg_path),
        "models": summary["model_display"].tolist(),
    }


def _save_figure(fig: plt.Figure, path_base: Path) -> str:
    fig.savefig(
        path_base.with_suffix(".png"), dpi=320, bbox_inches="tight", facecolor="white"
    )
    plt.close(fig)
    return str(path_base.with_suffix(".png"))


def _render_panel_a(
    training_dir: Path, output_dir: Path, manifest: dict[str, object]
) -> list[str]:
    coords = pd.read_csv(training_dir / "panel_A_coordinates.csv")
    written: list[str] = []
    panel_groups = manifest["panel_a_perturbations_by_class"]
    for group_name, perturbations in panel_groups.items():
        use = coords[coords["panel_group"] == group_name].copy()
        if use.empty:
            continue
        n_cols = min(5, max(1, len(perturbations)))
        n_rows = int(np.ceil(len(perturbations) / n_cols))
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(4.8 * n_cols, 4.6 * n_rows),
            constrained_layout=True,
        )
        axes_arr = np.atleast_1d(axes).reshape(-1)
        for ax in axes_arr[len(perturbations) :]:
            ax.axis("off")
        for idx, (ax, perturbation) in enumerate(
            zip(axes_arr, perturbations, strict=False)
        ):
            block = use[
                use["perturbation"].eq(perturbation) | use["source"].eq("background")
            ].copy()
            background = block[block["source"] == "background"]
            real = block[block["source"] == "real_valid"]
            generated = block[block["source"] == "generated_new"]
            color = PANEL_COLORS[idx % len(PANEL_COLORS)]
            ax.scatter(
                background["x"],
                background["y"],
                s=4.0,
                c="#d7dde5",
                alpha=0.35,
                linewidths=0,
                rasterized=True,
            )
            ax.scatter(
                real["x"],
                real["y"],
                s=32.0,
                c=color,
                alpha=0.85,
                linewidths=0.30,
                edgecolors="white",
            )
            ax.scatter(
                generated["x"],
                generated["y"],
                s=54.0,
                facecolors="none",
                edgecolors=color,
                linewidths=1.1,
                marker="^",
                alpha=0.95,
            )
            ax.set_title(perturbation, fontsize=12, pad=12)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#4c566a",
                markeredgecolor="white",
                markersize=8,
                label="Real held-out",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                color=PANEL_COLORS[0],
                markerfacecolor="none",
                markersize=8,
                linewidth=0,
                label="Generated",
            ),
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, 1.02),
        )
        fig.suptitle(
            f"A. Real vs Generated UMAP: Best Held-out {str(group_name).title()} Perturbations",
            fontsize=16,
            y=1.04,
        )
        slug = str(group_name).replace(" ", "_").lower()
        written.append(
            _save_figure(fig, output_dir / f"panel_A_real_vs_generated_umap__{slug}")
        )
    return written


def _render_panel_b(training_dir: Path, output_dir: Path) -> str:
    coords = pd.read_csv(training_dir / "panel_B_coordinates.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    for ax, mode_name in zip(axes, ["Top latent", "Full latent"], strict=False):
        block = coords[coords["embedding"] == mode_name].copy()
        for state_name, color in STATE_COLORS.items():
            sub = block[block["state_label"] == state_name]
            ax.scatter(
                sub["x"],
                sub["y"],
                s=7,
                c=color,
                alpha=0.70,
                linewidths=0,
                label=state_name.replace("_", " "),
            )
        ax.set_title(mode_name, fontsize=13, pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=color,
            markeredgecolor="none",
            markersize=7,
            label=label.replace("_", " "),
        )
        for label, color in STATE_COLORS.items()
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.suptitle("B. HVAE UMAP Colored by Program State", fontsize=16, y=1.07)
    return _save_figure(fig, output_dir / "panel_B_program_state_umap")


def render_qualitative_outputs(
    training_dir: Path, output_dir: Path
) -> dict[str, object]:
    """Render the qualitative poster panels from the rerun coordinate artifacts."""

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(
        (training_dir / "poster_training_manifest.json").read_text(encoding="utf-8")
    )
    panel_a = _render_panel_a(training_dir, output_dir, manifest)
    panel_b = _render_panel_b(training_dir, output_dir)
    return {
        "copied_files": [*panel_a, panel_b],
        "panel_metadata": {
            "size": manifest.get("size"),
            "seed": manifest.get("seed"),
            "selected_panel_a_perturbations": [
                perturbation
                for values in manifest.get(
                    "panel_a_perturbations_by_class", {}
                ).values()
                for perturbation in values
            ],
        },
    }


def reproduce_poster_results(
    *,
    training_dir: Path,
    output_dir: Path,
) -> dict[str, object]:
    """Produce the poster figures from the rerun training artifacts."""

    output_dir.mkdir(parents=True, exist_ok=True)
    quantitative_dir = output_dir / "quantitative"
    qualitative_dir = output_dir / "qualitative"
    quantitative = write_quantitative_outputs(training_dir, quantitative_dir)
    qualitative = render_qualitative_outputs(training_dir, qualitative_dir)
    manifest = {
        "training_dir": str(training_dir),
        "output_dir": str(output_dir),
        "quantitative": quantitative,
        "qualitative": qualitative,
    }
    manifest_path = output_dir / "poster_results_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


__all__ = [
    "build_quantitative_summary",
    "make_quantitative_plot",
    "reproduce_poster_results",
    "render_qualitative_outputs",
    "write_quantitative_outputs",
]
