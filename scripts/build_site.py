"""Builds the static demo site: real gate reports from the benchmark's stored runs.

Every page is produced by `tripwire compare ... --out` from samples already in the
database; no answer is generated. Resolving a suite still asks the Ollama server for the
model digest, so run this on the machine that holds the models and commit the output:

    python scripts/build_site.py demo/site
"""

import gzip
import html
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "experiments" / "zoo.toml"
DATABASE = ROOT / "tripwire.db"
BASE = "zoo-baseline"

# (head suite, what was changed); each is compared with BASE on the same 1,500 cases.
CHANGES = [
    ("zoo-no-examples", "Removed the few-shot examples from the prompt"),
    (
        "zoo-more-examples-overflow",
        "Added so many examples that the prompt overflows the context window",
    ),
    ("zoo-truncate-25", "Cut the input text to its first 25%"),
    ("zoo-drop-5-intents", "Removed 5 intents from the label list"),
    ("zoo-mislabelled-16", "Mislabelled 16 of the few-shot examples"),
    ("swap-gemma-1b", "Swapped gemma3:4b for the smaller gemma3:1b"),
    ("swap-qwen", "Swapped gemma3:4b for qwen2.5:7b"),
    ("zoo-whitespace", "Changed whitespace only (should change nothing)"),
    ("zoo-salt", "Added a meaningless salt to the prompt (should change nothing)"),
    ("zoo-hot", "Raised sampling temperature"),
    ("zoo-reorder-labels", "Shuffled the order of the label list"),
    ("zoo-polite-preamble", "Added a polite preamble to the instructions"),
]


def main(out: Path) -> int:
    out = out.resolve()
    if not DATABASE.exists():
        with gzip.open(ROOT / "demo" / "tripwire-demo.db.gz") as packed, DATABASE.open("wb") as f:
            shutil.copyfileobj(packed, f)
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"PYTHONIOENCODING": "utf-8", "NO_COLOR": "1", "TERM": "dumb"}
    rows = []
    for head, change in CHANGES:
        page = out / f"{head}.html"
        done = subprocess.run(
            [
                sys.executable,
                "-c",
                "from tripwire.cli import app; app()",
                "compare",
                BASE,
                head,
                "-c",
                str(CONFIG),
                "--out",
                str(page),
            ],
            capture_output=True,
            text=True,
            env=env,
            cwd=ROOT,
        )  # exits 1 on REGRESSED by design
        if not page.exists():
            raise SystemExit(f"no report for {head}:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
        rows.append((head, change, _verdict(page)))

    cells = "".join(
        f'<tr><td>{html.escape(change)}</td><td class="v v-{verdict.split()[0].lower()}">'
        f'{html.escape(verdict)}</td><td><a href="{head}.html">report</a></td></tr>'
        for head, change, verdict in rows
    )
    figure = ROOT / "experiments" / "reports" / "dose_response.svg"
    if figure.exists():
        shutil.copy(figure, out / "dose_response.svg")
    (out / "index.html").write_text(
        f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tripwire: statistical regression gate for LLM apps</title>
<style>
:root {{ color-scheme: light dark; }}
body {{ font: 15px/1.55 system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; }}
table {{ border-collapse: collapse; width: 100%; }}
td, th {{ border-bottom: 1px solid #8884; padding: 5px 6px; text-align: left; }}
.v {{ font-weight: 600; white-space: nowrap; }} .v-regressed {{ color: #c2410c; }}
.v-pass, .v-improved {{ color: #15803d; }} img {{ max-width: 100%; background: #fff; }}
code {{ font-size: .9em; }}
</style></head><body>
<h1>Tripwire</h1>
<p>A statistical regression gate for LLM systems. It runs the old and the new version of a
prompt or pipeline on the same cases and blocks the change only when the new one is
measurably worse, with a confidence interval instead of a fixed threshold.
Source: <a href="https://github.com/athacoder/tripwire">github.com/athacoder/tripwire</a>.</p>

<h2>Real gate reports</h2>
<p>Each row is a deliberate change to a Banking77 intent classifier (<code>gemma3:4b</code>
on Ollama), compared with the unchanged baseline on the same 1,500 cases. The reports are the
tool's own HTML output from stored runs; nothing here was edited by hand.</p>
<table><tr><th>Change</th><th>Verdict</th><th></th></tr>{cells}</table>

<h2>How good is the gate?</h2>
<p>Replayed 1,000 times per change on random draws: at 700 cases it called 99% of real
regressions beyond the margin <code>REGRESSED</code>, with 3% false alarms on changes that
did nothing. A fixed "any drop" threshold blocked 23 to 26% of those harmless changes.
Method and every table: <a href="https://github.com/athacoder/tripwire/blob/main/docs/benchmark.md">docs/benchmark.md</a>.</p>
<img src="dose_response.svg" alt="Share of gates that say REGRESSED, by the true size of the change">
</body></html>
""",
        encoding="utf-8",
    )
    print(json.dumps({"pages": len(rows), "out": str(out)}))
    return 0


def _verdict(page: Path) -> str:
    """The verdict the report itself states in its title, e.g. "Tripwire: REGRESSED · ..."."""
    title = re.search(r"<title>Tripwire: ([^<]+?) · ", page.read_text(encoding="utf-8"))
    return title.group(1) if title else "?"


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1] if len(sys.argv) > 1 else "demo/site")))
