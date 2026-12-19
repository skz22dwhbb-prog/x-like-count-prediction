"""Recreate the README figure from the two aggregate reports, without a graphics stack."""

from pathlib import Path

from .study import read_report

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def render(exploration, replication):
    width, height = 1000, 332
    items = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-labelledby="heading description">'
        ),
        '<title id="heading">Added value of eight LLM ratings</title>',
        '<desc id="description">The interval crosses zero for unseen authors.</desc>',
        '<rect width="100%" height="100%" fill="#f6f7f3" rx="14"/>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#142f34">',
    ]

    def text(x, y, label, size=16, weight=400, color="#142f34", anchor="start"):
        items.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{label}</text>'
        )

    def pos(pp):
        return 300 + 26 * pp

    text(32, 40, "Does the same model rank posts better with LLM ratings?", 26, 700)
    text(
        32,
        69,
        "Difference in paired accuracy   /   percentage points, 95% bootstrap intervals",
        17,
        400,
        "#485e60",
    )
    for tick in (0, 5, 10, 15):
        x = pos(tick)
        color = "#698083" if tick == 0 else "#d6dedc"
        items.append(f'<path d="M{x} 99V257" stroke="{color}" stroke-width="1.5"/>')
        text(x, 280, f"+{tick}" if tick else "0", 15, 600, "#53686d", "middle")
    for i, (report, title, color) in enumerate(
        [(exploration, "Discovery", "#657882"), (replication, "New authors", "#00695f")]
    ):
        p = report["primary"]
        y = 135 + i * 82
        x = pos(p["delta"] * 100)
        left, right = [pos(100 * q) for q in p["ci95"]]
        text(32, y - 2, title, 19, 700)
        text(32, y + 20, f"{p['n']} pairs", 16, 400, "#485e60")
        items.append(
            f'<path d="M{left:.2f} {y}H{right:.2f} M{left:.2f} {y - 8}v16 '
            f'M{right:.2f} {y - 8}v16" stroke="{color}" stroke-width="3"/>'
        )
        items.append(f'<circle cx="{x:.2f}" cy="{y}" r="8" fill="{color}"/>')
        text(804, y - 1, f"{100 * p['delta']:+.2f} pp", 21, 700, color)
        text(
            804, y + 21, "[{:+.2f}, {:+.2f}]".format(*(100 * q for q in p["ci95"])), 16, 400, color
        )
    text(
        32,
        311,
        "One pair per author. The interval for new authors includes zero.",
        16,
        400,
        "#485e60",
    )
    items.extend(["</g>", "</svg>"])
    return "\n".join(items) + "\n"


if __name__ == "__main__":
    figure = render(*(read_report(REPORTS / name) for name in ("discovery.json", "holdout.json")))
    (REPORTS / "result.svg").write_text(figure, encoding="utf-8")
