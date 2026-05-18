"""One-off utility: convert a directory of WoS plain-text exports to a single xlsx.

Reads all *.txt files in the source directory (sorted by filename), parses
each using the same WoS plain-text parser used by the pipeline, and writes
a single merged xlsx to data/temp/.

The xlsx column headers match the WoS Excel export schema configured in
config/sources/wos.yaml, so the file is interchangeable with a standard
WoS Excel download — a teammate can feed it directly into any tool that
expects a WoS xlsx export.

Usage:
    python scripts/export_wos_txt_to_xlsx.py
    python scripts/export_wos_txt_to_xlsx.py --src data/raw/wilden_source_enhanced
    python scripts/export_wos_txt_to_xlsx.py --src data/raw/wilden_source_enhanced \\
                                              --out data/temp/wilden_enhanced.xlsx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.ingestion.wos import _parse_wos_plain_text


def export_txt_dir_to_xlsx(src: Path, out: Path) -> None:
    txt_files = sorted(p for p in src.iterdir() if p.suffix.lower() == ".txt")
    if not txt_files:
        raise FileNotFoundError(f"No .txt files in {src}")

    print(f"Parsing {len(txt_files)} file(s) …")
    frames = []
    for f in txt_files:
        df = _parse_wos_plain_text(f)
        print(f"  {f.name}: {len(df)} records")
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)
    print(f"\nTotal records: {len(merged)}")
    print(f"With abstract: {merged['Abstract'].notna().sum()}")

    out.parent.mkdir(parents=True, exist_ok=True)

    # xlsx — some reference cells are truncated at Excel's 32,767-char limit.
    # This only affects the Cited References column in records with many refs;
    # the pipeline reads references from parquet, not from this xlsx.
    merged.to_excel(out, index=False, engine="openpyxl")
    print(f"\nSaved xlsx: {out.relative_to(project_root)}")
    print(f"  Size: {out.stat().st_size / 1024:.0f} KB")
    print("  Note: Cited References cells > 32,767 chars are truncated by xlsx.")
    print("        All other fields are complete. Use the CSV for full references.")

    # csv — no length limit, no truncation
    csv_out = out.with_suffix(".csv")
    merged.to_csv(csv_out, index=False, encoding="utf-8-sig")
    print(f"\nSaved csv:  {csv_out.relative_to(project_root)}")
    print(f"  Size: {csv_out.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--src",
        type=Path,
        default=project_root / "data" / "raw" / "wilden_source_enhanced",
        help="Directory of WoS .txt files",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=project_root / "data" / "temp" / "wilden_source_enhanced_merged.xlsx",
        help="Output .xlsx path",
    )
    args = parser.parse_args()
    export_txt_dir_to_xlsx(args.src, args.out)
