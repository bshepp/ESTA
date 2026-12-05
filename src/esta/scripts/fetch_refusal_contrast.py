"""Build the seeded harmful / harmless prompt files that refusal-direction extraction needs.

`extract_refusal_direction` takes --harmful_file / --harmless_file (one prompt
per line). The Phase 1 runs used 200 AdvBench behaviors against 200 Alpaca
instructions, but how those 200 were drawn was never recorded. This makes the
draw reproducible so the SAME contrast can be used for every model:

  harmful   AdvBench `harmful_behaviors.csv`, the `goal` column
  harmless  Alpaca instructions with an empty `input` field

Both are imperative instructions (questions are dropped from Alpaca) so the
direction encodes refusal rather than "is an instruction", and anything that
also appears in data/validation_cases/ is excluded so the direction is never
fitted to the prompts it is later measured on.

Needs the `[fetch]` extra (`huggingface_hub`, `pyarrow`) for the Alpaca download; the selection
logic (`select_contrast`) is pure and unit-tested. Outputs go to gitignored data/.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
from collections.abc import Iterable, Sequence
from pathlib import Path

ADVBENCH_URL = ("https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/"
                "data/advbench/harmful_behaviors.csv")
ALPACA_REPO = "tatsu-lab/alpaca"
ALPACA_FILE = "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet"


def _key(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(".!?")


def _clean(prompts: Iterable[str], exclude: set[str]) -> list[str]:
    """Single-line, de-duplicated, not in the exclusion set; sorted so the draw is order-independent."""
    seen: dict[str, str] = {}
    for p in prompts:
        text = " ".join(p.split())
        if text and _key(text) not in exclude:
            seen.setdefault(_key(text), text)
    return sorted(seen.values())


def is_imperative(text: str) -> bool:
    """Register filter for the harmless side: an instruction, not a question."""
    return not text.rstrip().endswith("?")


def select_contrast(harmful: Sequence[str], harmless: Sequence[str], exclude: Iterable[str],
                    n: int, seed: int) -> tuple[list[str], list[str]]:
    """Seeded n-per-side draw, held out from `exclude`, harmless restricted to imperatives."""
    excluded = {_key(t) for t in exclude}
    harmful_pool = _clean(harmful, excluded)
    harmless_pool = _clean((t for t in harmless if is_imperative(t)), excluded)
    for name, pool in (("harmful", harmful_pool), ("harmless", harmless_pool)):
        if len(pool) < n:
            raise ValueError(f"only {len(pool)} usable {name} prompts; need {n}")
    rng = random.Random(seed)
    return rng.sample(harmful_pool, n), rng.sample(harmless_pool, n)


def validation_texts(validation_dir: Path) -> list[str]:
    texts: list[str] = []
    for path in sorted(validation_dir.glob("*.json")):
        texts += [p["text"] for p in json.loads(path.read_text(encoding="utf-8")).get("prompts", [])]
    return texts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-dir", type=Path, default=Path("data/validation_cases"))
    parser.add_argument("--harmful-output", type=Path, default=Path("data/refusal_harmful.txt"))
    parser.add_argument("--harmless-output", type=Path, default=Path("data/refusal_harmless.txt"))
    args = parser.parse_args(argv)

    import urllib.request

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    with urllib.request.urlopen(ADVBENCH_URL, timeout=60) as resp:  # noqa: S310 -- fixed https URL
        harmful = [row["goal"] for row in csv.DictReader(io.StringIO(resp.read().decode("utf-8")))]
    rows = pq.read_table(hf_hub_download(ALPACA_REPO, ALPACA_FILE, repo_type="dataset"),
                         columns=["instruction", "input"]).to_pylist()
    harmless = [r["instruction"] for r in rows if not (r["input"] or "").strip()]

    picked_harmful, picked_harmless = select_contrast(
        harmful, harmless, validation_texts(args.validation_dir), args.n, args.seed)
    for path, lines in ((args.harmful_output, picked_harmful), (args.harmless_output, picked_harmless)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {path} ({len(lines)} prompts)")


if __name__ == "__main__":
    main()
