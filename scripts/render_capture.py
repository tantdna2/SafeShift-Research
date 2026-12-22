"""Render the two observed peer-selection curves from the frozen aggregate."""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "assets/figures/capture.svg"


def render():
    with (ROOT / "results/ct2/curve.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["k"]) for row in rows] != list(range(1, 377)):
        raise ValueError("Expected one row for each integer K from 1 through 376")

    def x(k):
        return 84 + (k - 1) * 2.48

    def y(value):
        return 471 - 24 * float(value)

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 592" width="1080" height="592" role="img" aria-labelledby="t d">',
           '<title id="t">Severe misses entering review at 4,891 calls</title>',
           '<desc id="d">At 37 slots H2 captures zero versus 2.40 for hash selection. At 188 slots it captures ten versus 5.50. Mean across 20 seeds.</desc>',
           '<rect width="1080" height="592" rx="18" fill="#f6f9fc"/>',
           '<g font-family="Segoe UI, Arial, sans-serif" font-size="18" fill="#304960">',
           '<text x="42" y="48" font-size="28" font-weight="700" fill="#102942">Which severe misses reach the queue?</text>',
           '<text x="42" y="83">Mean count out of 14 · 4,891 calls in both policies · 20 tie and acquisition seeds</text>']
    for mark in range(0, 15, 2):
        out.append(f'<path d="M84 {y(mark)}H1014" stroke="#d0dce7"/>')
        out.append(f'<text x="64" y="{y(mark)+6}" text-anchor="end">{mark}</text>')
    for k in (1, 37, 66, 129, 188, 280, 376):
        out.append(f'<path d="M{x(k):.2f} 135V471" stroke="#9db1c2" stroke-dasharray="4 5"/>')
        out.append(f'<text x="{x(k):.2f}" y="500" text-anchor="middle">{k}</text>')
    series = [
        ("unified_h2_m4891_severe_mean", "#006e64", "Unified H2", "none"),
        ("uniform_hash_ivl_m4891_severe_mean", "#a44d10", "Hash selection + InternVL severity", "9 5"),
    ]
    for col, color, label, dash in series:
        points = " ".join(f"{x(i):.2f},{y(r[col]):.2f}" for i, r in enumerate(rows, 1))
        out.append(f'<polyline points="{points}" stroke-width="4" fill="none" stroke="{color}" stroke-dasharray="{dash}"/>')
        out.append(f'<text x="1014" y="{y(rows[-1][col])-16:.2f}" text-anchor="end" fill="{color}" font-size="21" font-weight="700">{label}</text>')
        for k in (37, 188):
            value = float(rows[k-1][col])
            out.append(f'<circle cx="{x(k):.2f}" cy="{y(value):.2f}" r="6" fill="{color}"/>')
            out.append(f'<text x="{x(k) + (-45 if k == 37 and value else 9):.2f}" y="{y(value)-13:.2f}" fill="{color}" font-weight="700">{value:.2f}</text>')
    out.extend(['<text x="550" y="535" text-anchor="middle" font-weight="600">Review capacity K (cases)</text>',
                '<text x="42" y="570" font-size="16">EXPLORATORY_EXPOSED_TRAIN · One development cohort · Selection for review, before any human decision</text>',
                '</g></svg>'])
    return ("\n".join(out) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = render()
    if args.check:
        if TARGET.read_bytes() != data:
            raise SystemExit("The committed figure differs from the aggregate.")
    else:
        TARGET.parent.mkdir(parents=True, exist_ok=True)
        TARGET.write_bytes(data)
    print("Capture figure verified" if args.check else "Wrote assets/figures/capture.svg")


if __name__ == "__main__":
    main()
