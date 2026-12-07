"""Generate the validated Gaussian CDF lookup table from source code."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Rebuild an existing generated table.")
    args = parser.parse_args()
    from wpbai_operator.vendor.validated_gaussian import (
        DEFAULT_TABLE_PATH, ValidatedNormalCdf, build_validated_normal_cdf_table,
    )
    if args.force or not DEFAULT_TABLE_PATH.is_file():
        build_validated_normal_cdf_table(DEFAULT_TABLE_PATH)
    table = ValidatedNormalCdf.load(DEFAULT_TABLE_PATH)
    print(f"Validated CDF table ready: {DEFAULT_TABLE_PATH} ({table.metadata['n_cells']} cells)")


if __name__ == "__main__":
    main()
