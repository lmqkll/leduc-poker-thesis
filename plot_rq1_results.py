"""Plot the frozen RQ1 memory contrasts from formal survival metrics."""

from __future__ import annotations

import argparse
import csv
import pathlib

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


WIDTH, HEIGHT = 2400, 1550
TEXT, MUTED, GRID, ZERO = "#17202A", "#5F6B76", "#DDE2E7", "#79838D"
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]


def _font(name: str, size: int):
    return ImageFont.truetype(str(pathlib.Path("C:/Windows/Fonts") / name), size=size)


def _diamond(draw, x, y, radius=13):
    draw.polygon(
        [(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)],
        fill="#111111", outline="white", width=3,
    )


def _load_primary(run_id: str):
    path = pathlib.Path("measurements") / "replicator" / run_id / "primary_survival_metrics.csv"
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    return rows


def _load_contrasts(run_id: str):
    path = pathlib.Path("measurements") / "analysis" / run_id / "rq1_contrasts.csv"
    return list(csv.DictReader(path.open(newline="", encoding="utf-8")))


def render(run_id: str, output_dir: pathlib.Path):
    primary = _load_primary(run_id)
    contrast_rows = _load_contrasts(run_id)
    evolved = [row for row in primary if row["entrant"] not in ("CFR", "RandomBot")]
    seeds = sorted({int(row["seed"]) for row in evolved})
    seed_colors = {seed: PALETTE[i % len(PALETTE)] for i, seed in enumerate(seeds)}
    budgets = []
    conditions = []
    shares = {}
    for row in evolved:
        condition, budget = row["entrant"].rsplit("_", 1)
        if budget not in budgets:
            budgets.append(budget)
        if condition not in conditions:
            conditions.append(condition)
        shares[(condition, budget, int(row["seed"]))] = float(row["time_averaged_share"])
    if "M0" not in conditions:
        raise RuntimeError("Formal RQ1 plot requires the M0 baseline")
    memory_conditions = [condition for condition in conditions if condition != "M0"]

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "rq1_memory_survival_contrasts.png"
    pdf_path = output_dir / "rq1_memory_survival_contrasts.pdf"
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font("arialbd.ttf", 55)
    subtitle_font = _font("arial.ttf", 29)
    panel_font = _font("arialbd.ttf", 36)
    label_font = _font("arial.ttf", 26)
    small_font = _font("arial.ttf", 22)
    note_font = _font("arial.ttf", 22)

    draw.text((80, 55), "Memory contrasts in replicator survival", font=title_font, fill=TEXT)
    draw.text(
        (82, 127),
        "Seed-level contrasts from the frozen primary time-averaged population shares",
        font=subtitle_font, fill=MUTED,
    )

    # Panel A: each memory condition relative to M0 at the same budget and seed.
    left, right, top, bottom = 180, 2240, 300, 760
    draw.text((82, 215), "A. RQ1: memory condition minus M0", font=panel_font, fill=TEXT)
    all_deltas = [
        shares[(condition, budget, seed)] - shares[("M0", budget, seed)]
        for condition in memory_conditions for budget in budgets for seed in seeds
    ]
    lower = min(all_deltas) * 1.10
    upper = max(0.0, max(all_deltas))
    if upper <= 0.0:
        upper = abs(lower) * 0.08

    def y_a(value):
        return bottom - (value - lower) / (upper - lower) * (bottom - top)

    for value in (lower, lower * 2 / 3, lower / 3, 0.0, upper):
        y = y_a(value)
        draw.line((left, y, right, y), fill=ZERO if value == 0 else GRID, width=4 if value == 0 else 2)
        label = f"{value * 1e4:+.1f}"
        draw.text((75, y - 14), label, font=small_font, fill=MUTED)
    draw.text((72, top - 44), "Difference (x1e-4)", font=small_font, fill=MUTED)

    groups = [(condition, budget) for budget in budgets for condition in memory_conditions]
    step = (right - left) / len(groups)
    offsets = {seed: (i - (len(seeds) - 1) / 2) * 18 for i, seed in enumerate(seeds)}
    for index, (condition, budget) in enumerate(groups):
        x = left + step * (index + 0.5)
        values = []
        for seed in seeds:
            value = shares[(condition, budget, seed)] - shares[("M0", budget, seed)]
            values.append(value)
            sx = x + offsets[seed]
            y = y_a(value)
            draw.ellipse((sx - 9, y - 9, sx + 9, y + 9), fill=seed_colors[seed])
        _diamond(draw, x, y_a(sum(values) / len(values)))
        draw.text((x - 65, bottom + 18), condition, font=label_font, fill=TEXT)
        draw.text((x - 52, bottom + 52), budget, font=small_font, fill=MUTED)

    # Panel B: the two single-variable supplementary contrasts.
    b_left, b_right, b_top, b_bottom = 250, 2150, 990, 1340
    draw.text((82, 875), "B. RQ1a and RQ1b: supplementary single-variable contrasts", font=panel_font, fill=TEXT)
    seed_rows = [
        row for row in contrast_rows
        if row["row_kind"] == "seed" and row["rq"] in ("RQ1a", "RQ1b")
    ]
    values_b = [float(row["difference"]) for row in seed_rows]
    b_limit = max(abs(min(values_b)), abs(max(values_b))) * 1.15

    def y_b(value):
        return b_bottom - (value + b_limit * 0.25) / (b_limit * 1.5) * (b_bottom - b_top)

    for value in (-b_limit * 0.25, 0, b_limit * 0.5, b_limit):
        y = y_b(value)
        draw.line((b_left, y, b_right, y), fill=ZERO if value == 0 else GRID, width=4 if value == 0 else 2)
        draw.text((125, y - 14), f"{value * 1e5:+.1f}", font=small_font, fill=MUTED)
    draw.text((120, b_top - 42), "Difference (x1e-5)", font=small_font, fill=MUTED)

    contrast_keys = []
    for row in seed_rows:
        key = (row["rq"], row["contrast"], row["budget"])
        if key not in contrast_keys:
            contrast_keys.append(key)
    step_b = (b_right - b_left) / len(contrast_keys)
    for index, key in enumerate(contrast_keys):
        rq, contrast, budget = key
        x = b_left + step_b * (index + 0.5)
        rows = [row for row in seed_rows if (row["rq"], row["contrast"], row["budget"]) == key]
        vals = []
        for row in rows:
            seed, value = int(row["seed"]), float(row["difference"])
            vals.append(value)
            sx = x + offsets[seed]
            y = y_b(value)
            draw.ellipse((sx - 9, y - 9, sx + 9, y + 9), fill=seed_colors[seed])
        _diamond(draw, x, y_b(sum(vals) / len(vals)))
        short = "M1-long - M2" if rq == "RQ1a" else "M1-long - M1"
        draw.text((x - 105, b_bottom + 18), f"{rq}: {short}", font=label_font, fill=TEXT)
        draw.text((x - 45, b_bottom + 52), budget, font=small_font, fill=MUTED)

    legend_y, legend_x = 1460, 690
    for seed in seeds:
        draw.ellipse((legend_x, legend_y, legend_x + 20, legend_y + 20), fill=seed_colors[seed])
        draw.text((legend_x + 30, legend_y - 5), f"Seed {seed}", font=note_font, fill=TEXT)
        legend_x += 210
    _diamond(draw, legend_x + 10, legend_y + 10)
    draw.text((legend_x + 32, legend_y - 5), "Across-seed mean", font=note_font, fill=TEXT)
    note = "Panel A: negative values favor M0. Panel B: positive values favor M1-long. No p-values are used (n=3)."
    box = draw.textbbox((0, 0), note, font=note_font)
    draw.text(((WIDTH - (box[2] - box[0])) / 2, 1510), note, font=note_font, fill=MUTED)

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
