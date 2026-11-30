"""Rewrite the auto-generated result blocks in README.md from reports/*.json,
so the README can never drift from the latest simulation.
Usage: python scripts/update_readme_results.py"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
R = {n: json.loads((ROOT / "reports" / f"{n}.json").read_text()) for n in ("evaluation", "learning", "policy", "methods")}


def ci(m):
    return f"{m['per_100']} ({m['ci95'][0]}–{m['ci95'][1]})"


def evaluation() -> str:
    r = R["evaluation"]
    lab = {"adaptive_planaware_global": "Adaptive follow-up, plan-aware, global (base)",
           "fixed_followup": f"Fixed follow-up, same budget (always {r['design']['fixed_followup_question']})",
           "checkin_only": "Check-in only, no follow-up", "profile_only_ranking": "Profile-only ranking",
           "greedy_allocation": "Greedy allocation"}
    rows = ["| Arm | Assigned | Mutual yes /100 | Accepted plans /100 | View rate % | Eligible coverage % | Follow-ups per check-in |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for k, l in lab.items():
        m = r["arms"][k]
        rows.append(f"| {l} | {m['assigned_introductions']} | {ci(m['mutual_yes_per_100'])} | {ci(m['accepted_plans_per_100'])} | "
                    f"{m['view_rate']['per_100']} | {m['eligible_user_coverage']['per_100']} | {m['followups_asked_per_participant']:.2f} |")
    M = r["models"]
    return (f"**All numbers below are simulated** (seed {r['seed']}, {r['population']['students']} fictional students, "
            f"evaluation {r['design']['evaluation_weeks']}). Rates are per 100 assigned introductions with 95% Wilson intervals.\n\n"
            + "\n".join(rows) +
            f"\n\nModels on a chronological holdout: mutual interest AUC {M['interest']['holdout_logistic']['auc']} "
            f"(rules {M['interest']['holdout_rules_baseline']['auc']}); plan acceptance AUC {M['plan']['holdout_logistic']['auc']} "
            f"(rules {M['plan']['holdout_rules_baseline']['auc']}). The learned models are better calibrated (lower log loss) in both.\n")


def learning() -> str:
    L = R["learning"]
    A, a = L["ablation"], L["arms"]
    return (f"**Learning Lab** (`/lab`, `python -m intros.cli learning`): five policies replay {L['weeks']} weeks from a cold start "
            f"on {L['students']} students, two introductions per student per week. Pick a tracked student and press Play.\n\n"
            f"What the simulation shows (simulated, seed {L['seed']}):\n\n"
            f"- **Regret** against the best possible matching: static {a['static']['total_regret_best_slot']}, learning with nightly "
            f"taste refits {a['learning_nightly_taste']['total_regret_best_slot']}, learning with live taste updates "
            f"{a['learning']['total_regret_best_slot']}.\n"
            f"- **Dates that happened** (\"We met\"): {a['static']['met_per_100']['per_100']} per 100 introductions (static) vs "
            f"{a['learning']['met_per_100']['per_100']} (learning).\n"
            f"- **What adds accuracy** (held-out AUC): {A['profile + check-in only']['auc']} → +habits {A['+ habit activity affinity']['auc']} "
            f"→ +stated values {A['+ stated values']['auc']} → +prompt-topic likes {A['+ prompt-topic likes']['auc']} → +taste vectors "
            f"{A['+ taste vectors (all)']['auc']}; ceiling {A['ceiling (true probabilities)']['auc']}.\n"
            f"- **\"Something different\"**: {a['learning_novel']['novel_mutual_matches']} novel mutual matches; its picks got "
            f"{a['learning_novel']['second_slot_mutual_per_100']['per_100']} mutual yeses per 100 vs "
            f"{a['learning']['second_slot_mutual_per_100']['per_100']} for the safe next-best pick.\n")


def policy() -> str:
    P = R["policy"]
    E = P["evaluation"]
    rows = ["| Policy | Family | Return per student (per population) | Questions per check-in | Still active at end % |",
            "|---|---|---|---:|---:|"]
    for k, m in E.items():
        rows.append(f"| {k} | {m.get('family', 'baseline')} | {m['return_per_student']} ({', '.join(map(str, m['per_population_return']))}) | "
                    f"{m['questions_per_checkin']} | {m['still_active_at_end']['per_100']} |")
    dep = P.get("deployed_policy") or {}
    return (f"**Results (simulated, {P['design']['evaluation']}):**\n\n" + "\n".join(rows) +
            f"\n\nDeployed: **{dep.get('name')}** ({dep.get('family')}). Rule: {dep.get('rule')}.\n")


def methods() -> str:
    M = R["methods"]
    out = ["Every method family was compared on the same simulated data; the winner for each outcome is deployed automatically. **All simulated.**", "",
           "| Outcome | Deployed choice | Why |", "|---|---|---|"]
    out += [f"| {r['outcome']} | **{r['choice']}** | {r['why']} |" for r in M["recommendations"]]
    for task, b in M["prediction"].items():
        out += ["", f"**Accuracy: {task}** (train n={b['train_n']}, holdout n={b['test_n']}; lower log loss is better):", "",
                "| Model | Log loss | AUC | Brier | Calibration error | Fit s |", "|---|---:|---:|---:|---:|---:|"]
        out += [f"| {k} | {v['log_loss']} | {v['auc']} | {v['brier']} | {v['ece']} | {v['fit_seconds']} |" for k, v in b["results"].items()]
    A = M["allocation"]
    out += ["", f"**Matchmaking** (same edges, scored against the simulator's true preferences): global {A['global']['true_expected_mutual_per_batch']} "
            f"vs greedy {A['greedy']['true_expected_mutual_per_batch']} true expected mutual matches per batch; coverage "
            f"{A['global']['coverage_pct']}% vs {A['greedy']['coverage_pct']}%; greedy is stable ({A['greedy']['blocking_pairs_per_batch']} "
            f"blocking pairs vs {A['global']['blocking_pairs_per_batch']}).", ""]
    return "\n".join(out)


def headline() -> str:
    M, L = R["methods"], R["learning"]
    A = M["allocation"]
    ab = L["ablation"]
    rec = {r["outcome"]: r for r in M["recommendations"]}
    pol = rec.get("Sequential decisions: weekly policy", {})
    return ("**Headline results (simulated):**\n\n"
            f"- **Matching:** global matching gives {A['global']['true_expected_mutual_per_batch']} true expected mutual matches per batch "
            f"vs {A['greedy']['true_expected_mutual_per_batch']} for greedy, and reaches {A['global']['coverage_pct']}% of eligible students "
            f"vs {A['greedy']['coverage_pct']}%.\n"
            f"- **Learning from behaviour:** taste vectors lift prediction accuracy from AUC {ab['+ prompt-topic likes']['auc']} to "
            f"{ab['+ taste vectors (all)']['auc']} (ceiling {ab['ceiling (true probabilities)']['auc']}).\n"
            f"- **Reinforcement learning, honestly:** four RL families were compared on a weekly MDP. Winner: {pol.get('choice')}. "
            f"{(lambda w: w[:1].upper() + w[1:])(pol.get('why', ''))}\n")


def main() -> None:
    p = ROOT / "README.md"
    s = p.read_text()
    for name, fn in (("headline", headline), ("evaluation", evaluation), ("learning", learning), ("policy", policy), ("methods", methods)):
        s, n = re.subn(rf"<!-- auto:{name} -->.*?<!-- /auto:{name} -->",
                       lambda _m: f"<!-- auto:{name} -->\n{fn()}\n<!-- /auto:{name} -->", s, flags=re.S)
        if n != 1:
            raise SystemExit(f"marker for {name} not found")
    p.write_text(s)
    print("README result blocks updated")


if __name__ == "__main__":
    main()
