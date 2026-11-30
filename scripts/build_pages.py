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
    shutil.copy(ROOT / "web" / "glass.js", SITE / "glass.js")
    shutil.copy(ROOT / "docs" / "roadmap.html", SITE / "roadmap.html")

    lab = (ROOT / "web" / "lab.html").read_text()
    swaps = {
        'href="/static/base.css?v=glass6"': 'href="base.css?v=glass6"',
        'src="/static/glass.js?v=glass6"': 'src="glass.js?v=glass6"',
        'fetch("/api/eval/learning")': 'fetch("data/learning.json")',
        'fetch("/api/eval/policy")': 'fetch("data/policy.json")',
        'fetch("/api/eval/methods")': 'fetch("data/methods.json")',
        '<nav class="tabs" aria-label="Pages"><a href="/app">Student app</a><a href="/lab" aria-current="page">Learning Lab</a><a href="/dashboard">Evaluation</a><a href="/docs">API</a></nav>':
            f'<nav class="tabs" aria-label="Pages"><a href="./" aria-current="page">Learning Lab</a><a href="roadmap.html">Roadmap</a><a href="{REPO}">Code on GitHub</a></nav>',
        # the live per-student section needs the API; the static copy explains instead of calling it
        '$("#polLive").innerHTML = `<tr><td class="muted">Asking the live API…</td></tr>`;':
            '$("#polLive").innerHTML = `<tr><td class="muted">Live per-student decisions need the API. Run the project locally to see them.</td></tr>`; return;',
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
