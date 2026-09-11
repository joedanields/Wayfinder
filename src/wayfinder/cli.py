"""Command-line entry point: ``wayfinder <command>`` or ``python -m wayfinder <command>``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from wayfinder.ingest.schema import SchemaError


def _cmd_ingest(args: argparse.Namespace) -> int:
    from wayfinder.ingest import onet

    ir = onet.load_ir(args.raw, args.out, force=args.force)
    print(f"O*NET IR at {args.out} (release: {ir.manifest.get('onet_release') or 'unknown'})")
    for name, n in ir.manifest.get("row_counts", {}).items():
        print(f"  {name:<22} {n:>8,} rows")
    warnings = ir.manifest.get("warnings", [])
    if warnings:
        print(f"  {len(warnings)} warning(s); see {args.out / 'manifest.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wayfinder", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="validate O*NET text files and cache the IR to parquet")
    p.add_argument("--raw", type=Path, default=Path("data/raw/onet"))
    p.add_argument("--out", type=Path, default=Path("data/interim/onet"))
    p.add_argument("--force", action="store_true", help="rebuild even if the cache is fresh")
    p.set_defaults(func=_cmd_ingest)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return args.func(args)
    except (FileNotFoundError, SchemaError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
