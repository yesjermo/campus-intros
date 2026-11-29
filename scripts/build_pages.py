"""Build a static, server-free copy of the Learning Lab for GitHub Pages.

The Lab only reads simulation reports, so it can run from committed JSON files.
Usage: python scripts/build_pages.py  ->  site/
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
REPO = "https://github.com/yesjermo/campus-intros"


def main() -> None:
    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "data").mkdir(parents=True)
    for name in ("learning", "policy", "methods", "evaluation"):
        src = ROOT / "reports" / f"{name}.json"
        data = json.loads(src.read_text())
        (SITE / "data" / f"{name}.json").write_text(json.dumps(data))
    shutil.copy(ROOT / "web" / "base.css", SITE / "base.css")
    shutil.copy(ROOT / "docs" / "roadmap.html", SITE / "roadmap.html")

    lab = (ROOT / "web" / "lab.html").read_text()
    swaps = {
        'href="/static/base.css"': 'href="base.css"',
        'fetch("/api/eval/learning")': 'fetch("data/learning.json")',
        'fetch("/api/eval/policy")': 'fetch("data/policy.json")',
        'fetch("/api/eval/methods")': 'fetch("data/methods.json")',
        '<a class="btn" href="/app">App demo</a><a class="btn quiet" href="/dashboard">Evaluation</a>':
            f'<a class="btn" href="{REPO}">Code on GitHub</a><a class="btn quiet" href="roadmap.html">Roadmap</a>',
        # the live per-student section needs the API; the static copy explains instead of calling it
        'const people = await (await fetch("/api/students?demo=true")).json();':
            'const people = []; $("#polLive").innerHTML = `<tr><td class="muted">Live per-student decisions need the API. Run the project locally to see them.</td></tr>`; return;',
    }
    for a, b in swaps.items():
        if a not in lab:
            raise SystemExit(f"build_pages: expected text not found in lab.html: {a[:60]}")
        lab = lab.replace(a, b)
    lab = lab.replace('<div class="banner" id="label">Loading…</div>',
                      '<div class="banner" id="label">Loading…</div>\n  <p class="small muted" style="margin-top:8px">'
                      'Static snapshot of the Learning Lab, built from the simulation reports in the repository. '
                      'The full app (student check-ins, live API) runs locally: see the README.</p>')
    (SITE / "index.html").write_text(lab)
    (SITE / ".nojekyll").write_text("")
    print(f"built {SITE} ({sum(1 for _ in SITE.rglob('*'))} files)")


if __name__ == "__main__":
    main()
