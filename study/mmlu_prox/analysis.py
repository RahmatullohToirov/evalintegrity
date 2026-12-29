"""Offline sensitivity calculation for each subject and the pooled panel."""

import hashlib
from math import comb

from evalintegrity import padding_risk
from evalintegrity.cli import read
from study.reproduce import table

from . import ROOT, SUBJECTS

SOURCE = "3a204f11fd3a6da7314d7878db493fc02335d682f74c3d57d7e97e2d771b209c"
BATCHES = (8, 16, 32, 64, 128)


def panels():
    path = ROOT / "paired.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Unexpected paired.csv digest")
    groups = {s: [] for s in SUBJECTS}
    pooled = []
    for r in read(path):
        subject, local = r["id"].split("/")
        if local != str(len(groups[subject])):
            raise ValueError("Changed subject order or ID")
        row = dict(
            id=r["id"], baseline=int(r["baseline"]), candidate=int(r["candidate"])
        )
        groups[subject].append(row)
        pooled.append(row)
    return {**groups, "pooled": pooled}


def output():
    results = []
    for name, rows in panels().items():
        for batch in BATCHES:
            risk = padding_risk(rows, global_batch=batch)
            a, b = risk.reference_totals
            x, y = risk.padded_totals_in_order
            if risk.subsets != comb(len(rows), risk.repeats):
                raise ValueError("Invalid subset count")
            results.append(
                dict(
                    subject=name,
                    tasks=len(rows),
                    global_batch=batch,
                    repeats=risk.repeats,
                    olmo=a,
                    llama=b,
                    padded_olmo=x,
                    padded_llama=y,
                    reversal_probability=f"{risk.reversal_probability:.12g}",
                    tie_probability=f"{risk.tie_probability:.12g}",
                )
            )
    return table(results)


def figure():
    """Compare all distinct padding lengths for Biology in the study grid."""
    rows = panels()["biology"]
    parts = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="960" height="310" viewBox="0 0 960 310" role="img" aria-labelledby="title desc">
<title id="title">Who leads after padding?</title>
<desc id="desc">Outcomes over all uniform orderings for 717 Biology items. The unpadded scores are 453 for Olmo and 452 for Llama.</desc>
<defs><pattern id="stripe" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M-1 1L1 -1M0 6L6 0M5 7L7 5" stroke="#171717" stroke-width="2"/></pattern></defs>
<rect width="960" height="310" fill="white"/>
<g font-family="Arial, Helvetica, sans-serif" fill="#171717">
<text x="32" y="40" font-weight="bold" font-size="26">Who leads after padding?</text>
<text x="928" y="39" text-anchor="end" font-size="17">MMLU-ProX   /   Biology   /   717 questions</text>
<path d="M32 58H928" stroke="#171717"/>
<g font-size="16"><text x="32" y="92">Repeats</text><text x="140" y="92">Share of uniform orderings</text>
<text x="688" y="92" text-anchor="end">Olmo</text><text x="792" y="92" text-anchor="end">Tie</text>
<text x="926" y="92" text-anchor="end">Llama</text></g>"""
    ]
    repeats = sorted({(-len(rows)) % width for width in BATCHES})
    for i, k in enumerate(repeats):
        risk = padding_risk(rows, global_batch=len(rows) + k)
        p, t = risk.reversal_probability, risk.tie_probability
        y = 110 + i * 50
        parts.append(f'<text x="32" y="{y + 21}" font-size="19">{k}</text>')
        x = 140
        for prob, fill, end in zip(
            (1 - p - t, t, p), ("#171717", "white", "url(#stripe)"), (688, 792, 926)
        ):
            w = prob * 430
            parts.append(
                f'<rect x="{x:.4f}" y="{y}" width="{w:.4f}" height="28" fill="{fill}" stroke="#171717"/>'
            )
            parts.append(
                f'<text x="{end}" y="{y + 21}" font-size="19" text-anchor="end">{prob:.2%}</text>'
            )
            x += w
    parts.append("""<path d="M32 260H928" stroke="#171717"/>
<text x="32" y="291" font-size="17">Without padding, Olmo leads 453 to 452. In file order, 51 repeated rows produce a tie.</text>
</g></svg>
""")
    return "\n".join(parts).encode()
