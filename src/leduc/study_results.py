"""Serve the researcher's matchup matrix from saved experiments and study logs."""

from html import escape
from importlib.resources import files
from string import Template


DISPLAY_NAMES = {
    "random": "Random", "bayesian": "Bayesian", "qlearning": "Q-learning",
    "supervised": "Supervised", "llm": "LLM · no memory",
    "llm-memory": "LLM · memory", "cfr": "CFR", "human": "Human",
}


def matchup_cell(row):
    status = row["status"]
    planned = row.get("planned_hands")
    if status == "diagonal":
        return '<td class="diagonal" aria-label="Same player">—</td>'
    if status != "measured":
        label = "Pending" if status == "missing" else "Config differs"
        sample = f'<small>0/{planned:,} hands</small>' if planned and status == "missing" else ""
        return f'<td class="pending" title="{escape(row["configuration_note"] or label)}">{label}{sample}</td>'

    name, opponent = (DISPLAY_NAMES[row[key]] for key in ("agent", "opponent"))
    payoff = row["chips_per_hand"]
    sign = "win" if payoff > 0 else "loss" if payoff < 0 else "tie"
    details = [f"{name} vs {opponent}", f"{payoff:+.3f} net chips per hand"]
    units = "participants" if row["replicate_unit"] == "participant" else "matches"
    if row["ci95_low"] is not None:
        details.append(f'95% CI [{row["ci95_low"]:+.3f}, {row["ci95_high"]:+.3f}]')
    elif planned and row["replicates"] == 1:
        details.append(f"95% CI requires at least two {units}")
    unit = row["replicate_unit"]
    if row["replicates"] != 1:
        unit += "es" if unit == "match" else "s"
    if planned:
        sample = f'{row["hands"]:,}/{planned:,} hands'
        details.append(f'{row["hands"]:,} of {planned:,} planned hands')
        details.append(f'{row["replicates"]} of {row["planned_replicates"]} planned {units}')
        pending = row.get("pending_replicate_ids")
        if pending:
            details.append("Pending " + ("replicate " if len(pending) == 1 else "replicates ") + ", ".join(map(str, pending)))
    else:
        sample = f'{row["hands"]:,} hands'
        details.append(f'{row["replicates"]} {unit}')
    for side in ("agent", "opponent"):
        if row[f"{side}_fallbacks"] is not None:
            details.append(f'{DISPLAY_NAMES[row[side]]} used fallback on '
                           f'{row[f"{side}_fallbacks"]} of {row[f"{side}_decisions"]} decisions')
    details.append("Participant blocks" if unit.startswith("participant") else str(row["source"]))
    desc = escape(" · ".join(details), quote=True)
    return (f'<td class="{sign}"><button type="button" data-detail="{desc}" aria-label="{desc}">'
            f'<strong>{payoff:+.3f}</strong><small>{sample}</small></button></td>')


def render_results(rows, *, live):
    players = list(dict.fromkeys(r["agent"] for r in rows))
    pairs = {(r["agent"], r["opponent"]): r for r in rows}
    header = "".join(f'<th scope="col">{DISPLAY_NAMES[p]}</th>' for p in players)
    body = []
    for player in players:
        cells = "".join(matchup_cell(pairs[player, other]) for other in players)
        body.append(f'<tr><th scope="row">{DISPLAY_NAMES[player]}</th>{cells}</tr>')
    observed = sum(r["status"] == "measured" for r in rows) // 2
    possible = len(players) * (len(players) - 1) // 2
    template = Template(files("leduc").joinpath("web/results.html").read_text(encoding="utf-8"))
    methods = ("Agent intervals use independent matches. Human scores give each participant equal weight within a matchup. "
               "Pending cells fill as participants finish opponent blocks.")
    if any("planned_hands" in row for row in rows):
        methods = ("Cells show completed hands over planned hands. A pairing counts as measured after one completed match "
                   "or participant block. Agent intervals use independent matches. Human scores give each participant equal "
                   "weight within a matchup.")
    return template.substitute(
        header=header, rows="\n".join(body), count=f"{observed} of {possible}",
        methods=methods,
        refresh='<a href="/results">Refresh</a>' if live else "",
        matrix_csv="/results.csv" if live else "matchup-matrix.csv",
        evidence_csv="/results-evidence.csv" if live else "matchup-evidence.csv",
    )


def serve_results(handler, path, experiments_dir, study_dir, *, block_hands=None):
    if path not in {"/results", "/results.csv", "/results-evidence.csv"}:
        return False
    from leduc.matrix import build_matrix, evidence_csv, matrix_csv

    try:
        # Only finalized blocks are published under human-*.jsonl by the study.
        rows = build_matrix(experiments_dir, human_logs=sorted(study_dir.glob("human-*.jsonl")),
                            legacy_block_hands=block_hands, include_saved_humans=True)
        if path == "/results":
            handler.send(200, render_results(rows, live=True).encode(), "text/html; charset=utf-8")
        else:
            content = matrix_csv(rows) if path == "/results.csv" else evidence_csv(rows)
            handler.send(200, content.encode(), "text/csv; charset=utf-8")
    except (OSError, ValueError) as exc:
        handler.send(422, f"Could not load the matchup matrix. {exc}".encode(), "text/plain; charset=utf-8")
    return True
