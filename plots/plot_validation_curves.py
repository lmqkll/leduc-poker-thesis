"""Plot formal fixed-RandomBot validation curves for training diagnostics."""

from __future__ import annotations

import argparse
import csv
import pathlib

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


WIDTH, HEIGHT = 2400, 1500
TEXT, MUTED, GRID = "#17202A", "#5F6B76", "#DDE2E7"
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]
SMOOTHING_WINDOW = 20


def _font(name: str, size: int):
    return ImageFont.truetype(str(pathlib.Path("C:/Windows/Fonts") / name), size=size)


def _lighten(hex_color: str, factor: float = 0.72):
    rgb = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    mixed = [round(value + (255 - value) * factor) for value in rgb]
    return "#" + "".join(f"{value:02X}" for value in mixed)


def _trailing_mean(values, window):
    result = []
    running = 0.0
    for index, value in enumerate(values):
        running += value
        if index >= window:
            running -= values[index - window]
        count = min(index + 1, window)
        result.append(running / count)
    return result


def render(run_id: str, output_dir: pathlib.Path):
    path = pathlib.Path("measurements") / "full" / run_id / "learning_curves.csv"
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    conditions = []
    seeds = sorted({int(row["seed"]) for row in rows})
    for row in rows:
        if row["condition"] not in conditions:
            conditions.append(row["condition"])
    seed_colors = {seed: PALETTE[i % len(PALETTE)] for i, seed in enumerate(seeds)}
    max_hands = max(int(row["training_hands"]) for row in rows)
    values = [float(row["validation_score"]) for row in rows]
    y_min = min(values)
    y_max = max(values)
    padding = (y_max - y_min) * 0.08
    y_min, y_max = y_min - padding, y_max + padding

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "formal_validation_learning_curves.png"
    pdf_path = output_dir / "formal_validation_learning_curves.pdf"
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font("arialbd.ttf", 55)
    subtitle_font = _font("arial.ttf", 29)
    panel_font = _font("arialbd.ttf", 34)
    label_font = _font("arial.ttf", 22)
    note_font = _font("arial.ttf", 22)

    draw.text((80, 55), "Formal validation trajectories", font=title_font, fill=TEXT)
    draw.text(
        (82, 127),
        "Fixed RandomBot validation ruler; thin lines are raw scores and thick lines are trailing 20-generation means",
        font=subtitle_font, fill=MUTED,
    )

    panel_positions = [(80, 260), (1230, 260), (80, 800), (1230, 800)]
    for condition, (left, top) in zip(conditions, panel_positions):
        right, bottom = left + 1070, top + 440
        plot_left, plot_right = left + 120, right - 55
        plot_top, plot_bottom = top + 65, bottom - 65
        draw.text((left, top), condition, font=panel_font, fill=TEXT)

        def x(hands):
            return plot_left + hands / max_hands * (plot_right - plot_left)

        def y(value):
            return plot_bottom - (value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)

        for fraction in (0, 0.25, 0.5, 0.75, 1.0):
            value = y_min + fraction * (y_max - y_min)
            py = y(value)
            draw.line((plot_left, py, plot_right, py), fill=GRID, width=2)
            draw.text((left + 5, py - 12), f"{value:+.1f}", font=label_font, fill=MUTED)
        for hands in (0, 2_000_000, 4_000_000, 6_000_000, 8_000_000):
            px = x(hands)
            draw.line((px, plot_top, px, plot_bottom), fill=GRID, width=2)
            draw.text((px - 25, plot_bottom + 14), f"{hands / 1e6:.0f}M", font=label_font, fill=MUTED)

        for budget_hands, budget_label in ((2_040_000, "B-low"), (8_160_000, "B-high")):
            px = x(budget_hands)
            draw.line((px, plot_top, px, plot_bottom), fill="#111111", width=3)
            label_x = px - 72 if budget_label == "B-high" else px + 8
            draw.text((label_x, plot_top + 6), budget_label, font=label_font, fill=TEXT)

        for seed in seeds:
            group = [row for row in rows if row["condition"] == condition and int(row["seed"]) == seed]
            group.sort(key=lambda row: int(row["generation"]))
            hands = [int(row["training_hands"]) for row in group]
            scores = [float(row["validation_score"]) for row in group]
            smooth = _trailing_mean(scores, SMOOTHING_WINDOW)
            raw_points = [(x(h), y(score)) for h, score in zip(hands, scores)]
            smooth_points = [(x(h), y(score)) for h, score in zip(hands, smooth)]
            draw.line(raw_points, fill=_lighten(seed_colors[seed]), width=2)
            draw.line(smooth_points, fill=seed_colors[seed], width=5)

    legend_y, legend_x = 1405, 700
    for seed in seeds:
        draw.line((legend_x, legend_y + 10, legend_x + 45, legend_y + 10), fill=seed_colors[seed], width=6)
        draw.text((legend_x + 55, legend_y - 4), f"Seed {seed}", font=note_font, fill=TEXT)
        legend_x += 220
    note = "Validation is diagnostic against a fixed RandomBot, not co-evolutionary fitness or survival."
    box = draw.textbbox((0, 0), note, font=note_font)
    draw.text(((WIDTH - (box[2] - box[0])) / 2, 1460), note, font=note_font, fill=MUTED)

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
