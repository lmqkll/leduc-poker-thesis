"""Plot the frozen C6 memory-use diagnostics from tournament profiles."""

from __future__ import annotations

import argparse
import ast
import csv
import pathlib

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


WIDTH, HEIGHT = 2400, 1900
TEXT, MUTED, GRID = "#17202A", "#5F6B76", "#DDE2E7"
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
BUDGET_COLORS = {"B-low": "#56B4E9", "B-high": "#D55E00"}


def _font(name: str, size: int):
    return ImageFont.truetype(str(pathlib.Path("C:/Windows/Fonts") / name), size=size)


def _diamond(draw, x, y, radius=13):
    draw.polygon(
        [(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)],
        fill="#111111", outline="white", width=3,
    )


def _draw_horizontal_metric(draw, rows, key, *, top, bottom, title, subtitle, seed_colors):
    title_font = _font("arialbd.ttf", 35)
    subtitle_font = _font("arial.ttf", 23)
    label_font = _font("arial.ttf", 24)
    tick_font = _font("arial.ttf", 21)
    left, right = 580, 2260
    draw.text((82, top - 100), title, font=title_font, fill=TEXT)
    draw.text((82, top - 55), subtitle, font=subtitle_font, fill=MUTED)
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        x = left + tick * (right - left)
        draw.line((x, top, x, bottom), fill=GRID, width=2)
        draw.text((x - 18, bottom + 12), f"{tick:.2g}", font=tick_font, fill=MUTED)
    groups = []
    for row in rows:
        label = row["label"]
        if label not in groups:
            groups.append(label)
    row_height = (bottom - top) / len(groups)
    for index, label in enumerate(groups):
        y = top + row_height * (index + 0.5)
        if index % 2 == 0:
            draw.rectangle((65, y - row_height / 2, right, y + row_height / 2), fill="#F7F9FA")
            for tick in (0, 0.25, 0.5, 0.75, 1.0):
                x = left + tick * (right - left)
                draw.line((x, y - row_height / 2, x, y + row_height / 2), fill=GRID, width=2)
        draw.text((90, y - 15), label, font=label_font, fill=TEXT)
        group_rows = [row for row in rows if row["label"] == label]
        values = [float(row[key]) for row in group_rows]
        x_values = [left + value * (right - left) for value in values]
        draw.line((min(x_values), y, max(x_values), y), fill="#AEB7BF", width=5)
        offsets = {seed: (i - (len(seed_colors) - 1) / 2) * 12 for i, seed in enumerate(sorted(seed_colors))}
        for row, x in zip(group_rows, x_values):
            seed = int(row["seed"])
            offset = offsets[seed]
            draw.ellipse((x - 8, y + offset - 8, x + 8, y + offset + 8), fill=seed_colors[seed])
        _diamond(draw, left + (sum(values) / len(values)) * (right - left), y)


def render(run_id: str, output_dir: pathlib.Path):
    path = pathlib.Path("measurements") / "tournament" / run_id / "c6_profile_summary.csv"
    raw_rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    seeds = sorted({int(row["seed"]) for row in raw_rows})
    seed_colors = {seed: PALETTE[i % len(PALETTE)] for i, seed in enumerate(seeds)}
    rows = []
    for row in raw_rows:
        copy = dict(row)
        copy["label"] = f'{row["condition"]} {row["budget"]}'
        rows.append(copy)
    memory_rows = [row for row in rows if row["tv_status"] == "measurable"]
    m2_rows = [row for row in rows if row["condition"] == "M2"]

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "memory_mechanism_c6.png"
    pdf_path = output_dir / "memory_mechanism_c6.pdf"
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font("arialbd.ttf", 55)
    subtitle_font = _font("arial.ttf", 29)
    panel_font = _font("arialbd.ttf", 35)
    label_font = _font("arial.ttf", 22)
    note_font = _font("arial.ttf", 22)

    draw.text((80, 55), "Memory engagement under the tournament distribution", font=title_font, fill=TEXT)
    draw.text(
        (82, 127),
        "C6 diagnostics separate exposure to policy cells from behavioural change across memory bins",
        font=subtitle_font, fill=MUTED,
    )

    _draw_horizontal_metric(
        draw, rows, "cell_coverage", top=300, bottom=720,
        title="A. Policy-cell coverage",
        subtitle="Fraction of the condition's (infoset, memory-bin) policy cells visited in formal tournament play.",
        seed_colors=seed_colors,
    )
    _draw_horizontal_metric(
        draw, memory_rows, "fraction_substantial", top=940, bottom=1260,
        title="B. Memory-conditional behavioural change",
        subtitle="Among eligible infosets, fraction whose maximum legal-action TV distance is at least 0.10; M0 is not applicable.",
        seed_colors=seed_colors,
    )

    # Panel C: the M2 bin concentration that limits the richer representation.
    c_left, c_right, c_top, c_bottom = 230, 2200, 1485, 1780
    draw.text((82, 1345), "C. M2 memory-bin occupancy", font=panel_font, fill=TEXT)
    draw.text(
        (82, 1390),
        "Across-seed mean bin share; dots show seed values. Bins are the frozen 3 x 3 raise/fold grid.",
        font=note_font, fill=MUTED,
    )
    parsed = []
    for row in m2_rows:
        parsed.append((row["budget"], int(row["seed"]), [float(x) for x in ast.literal_eval(row["bin_shares"])]))
    bin_count = len(parsed[0][2])
    budgets = []
    for budget, _, _ in parsed:
        if budget not in budgets:
            budgets.append(budget)
    max_share = max(max(values) for _, _, values in parsed) * 1.12
    for fraction in (0, 0.25, 0.5, 0.75, 1.0):
        value = max_share * fraction
        y = c_bottom - fraction * (c_bottom - c_top)
        draw.line((c_left, y, c_right, y), fill=GRID, width=2)
        draw.text((105, y - 12), f"{value:.0%}", font=label_font, fill=MUTED)
    group_width = (c_right - c_left) / bin_count
    bar_width = min(52, group_width / (len(budgets) + 1))
    for bin_id in range(bin_count):
        center = c_left + group_width * (bin_id + 0.5)
        draw.text((center - 22, c_bottom + 12), f"bin {bin_id}", font=label_font, fill=TEXT)
        for budget_index, budget in enumerate(budgets):
            values = [vals[bin_id] for b, _, vals in parsed if b == budget]
            mean = sum(values) / len(values)
            x = center + (budget_index - (len(budgets) - 1) / 2) * (bar_width + 8)
            y = c_bottom - mean / max_share * (c_bottom - c_top)
            draw.rectangle((x - bar_width / 2, y, x + bar_width / 2, c_bottom), fill=BUDGET_COLORS[budget])
            for value_index, value in enumerate(values):
                dot_y = c_bottom - value / max_share * (c_bottom - c_top)
                dot_x = x + (value_index - (len(values) - 1) / 2) * 8
                draw.ellipse((dot_x - 4, dot_y - 4, dot_x + 4, dot_y + 4), fill="#111111")
    legend_x, legend_y = 1510, 1390
    for budget in budgets:
        draw.rectangle((legend_x, legend_y, legend_x + 24, legend_y + 18), fill=BUDGET_COLORS[budget])
        draw.text((legend_x + 34, legend_y - 5), budget, font=note_font, fill=TEXT)
        legend_x += 175

    note = "Dots are the complete pre-specified seed set; diamonds in panels A-B are across-seed means."
    box = draw.textbbox((0, 0), note, font=note_font)
    draw.text(((WIDTH - (box[2] - box[0])) / 2, 1855), note, font=note_font, fill=MUTED)

    image.save(png_path, dpi=(300, 300), optimize=True)
    pdf = canvas.Canvas(str(pdf_path), pagesize=landscape((WIDTH, HEIGHT)))
    pdf.drawImage(ImageReader(image), 0, 0, width=WIDTH, height=HEIGHT)
    pdf.showPage()
    pdf.save()
    return png_path, pdf_path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", default="figures")
    args = parser.parse_args(argv)
    for path in render(args.run_id, pathlib.Path(args.output_dir)):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
