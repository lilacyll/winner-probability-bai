"""Build validated numerical tables from the original construction routines."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--component', choices=('all', 'baseline', 'ours'), default='all')
    args = parser.parse_args()
    if args.component == 'all':
        for component in ('baseline', 'ours'):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '--component', component], check=True)
        return
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / args.component / 'src'))
    from wpbai_known.vendor.validated_gaussian import DEFAULT_TABLE_PATH, build_validated_normal_cdf_table
    if not DEFAULT_TABLE_PATH.exists():
        build_validated_normal_cdf_table()
    print(f'CDF enclosure table: {DEFAULT_TABLE_PATH}', flush=True)
    if args.component == 'ours':
        from wpbai_known.rho10.validated_quadrature import CACHE, make_table
        if not CACHE.exists():
            make_table()
        print(f'Validated quadrature table: {CACHE}', flush=True)


if __name__ == '__main__':
    main()
