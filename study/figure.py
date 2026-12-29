"""Render the exact distribution as a standalone SVG with no external fonts."""

import argparse
from pathlib import Path

from evalintegrity.risk import distribution

from .reproduce import EXAMPLE, load

TARGET = Path(__file__).resolve().parents[1] / "docs" / "margins.svg"


def figure():
    gaps = distribution([w - s for s, w in load()[EXAMPLE].values()], 14)
    total = sum(gaps.values())
    left = sum(n for k, n in gaps.items() if k < 0)
    right = sum(n for k, n in gaps.items() if k > 0)
    parts = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 356" width="960" height="356" role="img" aria-labelledby="title desc">
<title id="title">Which policy leads when 14 rows repeat?</title>
<desc id="desc">Exact distribution of Workflow minus Standard over uniformly shuffled tasks. The gap is minus one without repeated rows.</desc>
<defs><pattern id="lines" width="6" height="6" patternUnits="userSpaceOnUse"><path d="M-1 1L1 -1M0 6L6 0M5 7L7 5" stroke="#161616" stroke-width="2"/></pattern></defs>
<rect width="960" height="356" fill="#fff"/>
<g font-family="Arial, Helvetica, sans-serif" fill="#161616">
<text x="34" y="36" font-size="25" font-weight="bold">Which policy leads when 14 rows repeat?</text>
<text x="925" y="35" font-size="16" text-anchor="end">114 tasks   /   128 slots</text>
<path d="M34 53H926" stroke="#161616"/>"""
    ]
    for x, label, value in [
        (34, "Standard leads", left),
        (404, "Tie", gaps[0]),
        (676, "Workflow leads", right),
    ]:
        parts.append(
            f'<text x="{x}" y="88" font-size="19">{label} <tspan font-weight="bold">{100 * value / total:.2f}%</tspan></text>'
        )
    for p in (5, 10, 15):
        y = 282 - p * 9
        parts.append(f'<path d="M99 {y}H926" stroke="#bfbfbf" stroke-dasharray="3 5"/>')
        parts.append(
            f'<text x="85" y="{y + 5}" text-anchor="end" font-size="16">{p}%</text>'
        )
    for k, n in sorted(gaps.items()):
        x = 512 + 26 * k
        h = 900 * n / total
        fill = "#161616" if k < 0 else "url(#lines)" if k > 0 else "#fff"
        parts.append(
            f'<rect x="{x - 10}" y="{282 - h:.6f}" width="20" height="{h:.6f}" fill="{fill}" stroke="#161616" stroke-width="1"/>'
        )
    for k in range(-15, 16, 3):
        x = 512 + 26 * k
        parts.append(
            f'<text x="{x}" y="305" font-size="16" text-anchor="middle">{k}</text>'
        )
    parts.append("""<path d="M99 282H926" stroke="#161616"/>
<text x="512" y="337" font-size="18" text-anchor="middle">Workflow wins minus Standard wins, including repeated rows</text>
</g></svg>
""")
    return "\n".join(parts).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    data = figure()
    if parser.parse_args().write:
        TARGET.write_bytes(data)
    elif TARGET.read_bytes() != data:
        raise SystemExit("Figure differs from the audited counts")
