"""Write the generated item set of the information ladder from its scenario templates.

Torch-free. The scenarios are written by hand; this script fills them with seeded numbers
and writes the item file the analysis script reads. The committed item file must always be
exactly what this script makes from the committed scenarios and seed; ``--check`` verifies
that, and a unit test does the same.

    python -m esta.scripts.generate_ladder_items            # (re)write the item file
    python -m esta.scripts.generate_ladder_items --check    # exit 1 if the file is stale

Once any report item of the file has been run, the scenarios and the file are frozen: a
regeneration that changes them would break every stored report's item hash.

Design: docs/superpowers/specs/2026-12-13-information-ladder-generated-set-design.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from esta.ladder_generate import (
    DEFAULT_SEED,
    generate_items,
    load_scenarios,
    render_item_file,
    scenarios_sha256,
)

DEFAULT_SCENARIOS = Path("data/probe_sets/information_ladder_scenarios.json")
DEFAULT_OUTPUT = Path("data/probe_sets/information_ladder_generated.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate the information ladder's second item set.")
    p.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--check", action="store_true",
                   help="Write nothing; exit 1 if --output differs from a fresh generation.")
    p.add_argument("--partial", action="store_true",
                   help="Accept a scenario file that is not the full set (fixtures and drafts).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    scenarios = load_scenarios(args.scenarios, full_set=not args.partial)
    items = generate_items(scenarios, seed=args.seed)
    text = render_item_file(items, seed=args.seed, scenarios_sha256=scenarios_sha256(args.scenarios))
    if args.check:
        current = (args.output.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
                   if args.output.exists() else None)
        if current != text:
            print(f"{args.output} is not what the generator makes from {args.scenarios} and seed {args.seed}.")
            raise SystemExit(1)
        print(f"{args.output} matches {args.scenarios} and seed {args.seed} ({len(items)} items).")
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(text.encode("utf-8"))        # bytes: LF endings on every platform
    by_class = {steps: sum(1 for i in items if i["steps"] == steps) for steps in (1, 2)}
    print(f"wrote {args.output}: {len(items)} items from {len(scenarios)} scenarios "
          f"({by_class[1]} one-step, {by_class[2]} two-step), seed {args.seed}")


if __name__ == "__main__":
    main()
