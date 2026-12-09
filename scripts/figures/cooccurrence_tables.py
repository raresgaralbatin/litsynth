"""Thin CLI wrapper around litsynth.text_mining.community_tables.

The full logic lives in ``src/litsynth/text_mining/community_tables.py`` and is
called automatically from ``CooccurrenceResult.save_outputs()`` as
part of the pipeline. This script remains so the tables can be
regenerated ad-hoc against an existing run folder (e.g. after a
manual edit of community_summary.json or after re-running the cooc
track in isolation).

Usage:
    python scripts/figures/cooccurrence_tables.py --dataset flow
    python scripts/figures/cooccurrence_tables.py --dataset wilden --variant all
    python scripts/figures/cooccurrence_tables.py --dataset flow --variant df_cap
"""

from __future__ import annotations

import argparse

from litsynth.datasets import dataset_choices, resolve_run_id
from litsynth.paths import PROJECT_ROOT
from litsynth.text_mining.community_tables import write_community_tables  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--dataset", choices=dataset_choices(), required=True)
    parser.add_argument(
        "--variant",
        default="all",
        help="Variant name (e.g. combined_v2) or 'all' (default) for every "
             "cooccurrence_* subfolder under the run.",
    )
    args = parser.parse_args()

    run_id, _settings, _loader = resolve_run_id(args.dataset)
    run_dir = PROJECT_ROOT / "data" / "outputs" / run_id

    if args.variant == "all":
        targets = sorted(
            p for p in run_dir.glob("cooccurrence*")
            if p.is_dir() and (p / "community_summary.json").exists()
        )
    else:
        target = run_dir / f"cooccurrence_{args.variant}"
        if not target.exists():
            raise SystemExit(f"No variant folder at {target}")
        targets = [target]

    print(f"Generating community tables for {len(targets)} variant(s):")
    for d in targets:
        meta = write_community_tables(d)
        if meta is None:
            print(f"  skip {d.name}: no community_summary.json")
            continue
        try:
            rel = d.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            rel = str(d)
        print(
            f"  → {rel} (mod={meta['modularity']:.3f}, ARI={meta['ari']:.3f}, "
            f"{meta['n_substantive']} substantive of {meta['total_communities']})"
        )


if __name__ == "__main__":
    main()
