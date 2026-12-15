"""Plot the frozen paired B-low to B-high survival contrasts."""

from __future__ import annotations

import argparse
import csv
import math
import pathlib

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


WIDTH, HEIGHT = 2400, 1400
TEXT, MUTED, GRID = "#17202A", "#5F6B76", "#DDE2E7"
SEED_COLORS = {101: "#0072B2", 202: "#D55E00", 303: "#009E73"}


def _font(name, size):
    return ImageFont.truetype(str(pathlib.Path("C:/Windows/Fonts") / name), size=size)


def render(run_id: str, output_dir: pathlib.Path):
    path = pathlib.Path("measurements") / "analysis" / run_id / "rq2_paired_differences.csv"
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    conditions = []
    for row in rows:
        if row["condition"] not in conditions:
            conditions.append(row["condition"])
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "rq2_paired_budget_survival.png"
    pdf_path = output_dir / "rq2_paired_budget_survival.pdf"
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font("arialbd.ttf", 56)
    subtitle_font = _font("arial.ttf", 29)
    panel_font = _font("arialbd.ttf", 38)
    label_font = _font("arial.ttf", 27)
    note_font = _font("arial.ttf", 23)
    draw.text((80, 55), "Paired training-budget effect on replicator survival", font=title_font, fill=TEXT)
    draw.text(
        (82, 128),
        "Each line is one seed from B-low to B-high; y-axis is logarithmic and shared across panels",
        font=subtitle_font, fill=MUTED,
    )

    panel_positions = [(90, 260), (1230, 260), (90, 780), (1230, 780)]
    log_min, log_max = -5.0, -3.0
    for condition, (left, top) in zip(conditions, panel_positions):
        right, bottom = left + 1030, top + 400
        plot_left, plot_right = left + 240, right - 90
        plot_top, plot_bottom = top + 70, bottom - 70
        draw.text((left, top), condition, font=panel_font, fill=TEXT)
        for exponent in (-5, -4, -3):
            y = plot_bottom - (exponent - log_min) / (log_max - log_min) * (
                plot_bottom - plot_top
            )
            draw.line((plot_left, y, plot_right, y), fill=GRID, width=2)
            draw.text((left + 25, y - 14), f"1e{exponent}", font=label_font, fill=MUTED)
        x_low, x_high = plot_left + 120, plot_right - 120
        draw.text((x_low - 42, plot_bottom + 20), "B-low", font=label_font, fill=TEXT)
        draw.text((x_high - 48, plot_bottom + 20), "B-high", font=label_font, fill=TEXT)
        condition_rows = [row for row in rows if row["condition"] == condition]
        for row in condition_rows:
            seed = int(row["seed"])
            low, high = float(row["low_share"]), float(row["high_share"])
            to_y = lambda value: plot_bottom - (
                (math.log10(value) - log_min) / (log_max - log_min)
            ) * (plot_bottom - plot_top)
            y_low, y_high = to_y(low), to_y(high)
            color = SEED_COLORS[seed]
            draw.line((x_low, y_low, x_high, y_high), fill=color, width=5)
            draw.ellipse((x_low - 10, y_low - 10, x_low + 10, y_low + 10), fill=color)
            draw.ellipse((x_high - 10, y_high - 10, x_high + 10, y_high + 10), fill=color)

    legend_y, x = 1305, 775
    for seed in sorted(SEED_COLORS):
        draw.ellipse((x, legend_y, x + 20, legend_y + 20), fill=SEED_COLORS[seed])
        draw.text((x + 30, legend_y - 5), f"Seed {seed}", font=note_font, fill=TEXT)
        x += 230
    note = "All paired differences are positive; n=3 is shown directly rather than summarized by a p-value."
    box = draw.textbbox((0, 0), note, font=note_font)
    draw.text(((WIDTH - (box[2] - box[0])) / 2, 1355), note, font=note_font, fill=MUTED)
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
