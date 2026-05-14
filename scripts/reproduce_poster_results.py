from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproduce only the final poster outputs."
    )
    parser.add_argument(
        "--training-dir",
        default=str(REPO_ROOT / "artifacts" / "poster_training"),
        help="Directory produced by train_poster_models.py.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "artifacts" / "poster_results"),
        help="Directory where the reduced poster outputs will be written.",
    )
    return parser


def main() -> None:
    """Run the reduced poster-results reproduction workflow from the command line."""

    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from perturbinggenes.poster_results import reproduce_poster_results

    args = build_parser().parse_args()
    manifest = reproduce_poster_results(
        training_dir=Path(args.training_dir).resolve(),
        output_dir=Path(args.output_dir).resolve(),
    )
    print(f"Wrote poster results to {manifest['output_dir']}", flush=True)
    print(f"Manifest: {manifest['manifest_path']}", flush=True)


if __name__ == "__main__":
    main()
