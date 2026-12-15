"""Plot the frozen secondary replicator metric: time to 1% extinction."""

from __future__ import annotations

import argparse
import csv
import pathlib

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


WIDTH, HEIGHT = 2400, 1350
TEXT, MUTED, GRID = "#17202A", "#5F6B76", "#DDE2E7"
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]


def _font(name: str, size: int):
    return ImageFont.truetype(str(pathlib.Path("C:/Windows/Fonts") / name), size=size)


def _diamond(draw, x, y, radius=14):
    draw.polygon(
        [(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)],
        fill="#111111", outline="white", width=3,
    )


def render(run_id: str, output_dir: pathlib.Path):
    path = pathlib.Path("measurements") / "replicator" / run_id / "primary_survival_metrics.csv"
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    finite_rows = [row for row in rows if row["time_to_extinction"] != ""]
    seeds = sorted({int(row["seed"]) for row in finite_rows})
    seed_colors = {seed: PALETTE[i % len(PALETTE)] for i, seed in enumerate(seeds)}
    grouped = {}
    for row in finite_rows:
        grouped.setdefault(row["entrant"], {})[int(row["seed"])] = int(row["time_to_extinction"])
    ordered = sorted(grouped.items(), key=lambda item: -sum(item[1].values()) / len(item[1]))
    max_step = max(value for _, values in ordered for value in values.values())

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "replicator_extinction_times.png"
    pdf_path = output_dir / "replicator_extinction_times.pdf"
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font("arialbd.ttf", 56)
    subtitle_font = _font("arial.ttf", 29)
    label_font = _font("arial.ttf", 29)
    tick_font = _font("arial.ttf", 23)
    note_font = _font("arial.ttf", 23)

    draw.text((80, 55), "Time to extinction under the frozen primary dynamics", font=title_font, fill=TEXT)
    draw.text(
        (82, 128),
        "Secondary metric: first update at which population share is strictly below 1%",
        font=subtitle_font, fill=MUTED,
    )

    left, right, top, bottom = 660, 2240, 280, 1090
    axis_max = max_step + 1

    def x(value):
        return left + value / axis_max * (right - left)

    tick_step = 2 if axis_max <= 22 else 5
    for tick in range(0, axis_max + 1, tick_step):
        px = x(tick)
        draw.line((px, top, px, bottom), fill=GRID, width=2)
        draw.text((px - 9, bottom + 18), str(tick), font=tick_font, fill=MUTED)
    draw.text((right - 175, bottom + 55), "Replicator updates", font=tick_font, fill=MUTED)

    row_height = (bottom - top) / len(ordered)
    offsets = {seed: (i - (len(seeds) - 1) / 2) * 13 for i, seed in enumerate(seeds)}
    for index, (entrant, values) in enumerate(ordered):
        y = top + row_height * (index + 0.5)
        if index % 2 == 0:
            draw.rectangle((65, y - row_height / 2, right, y + row_height / 2), fill="#F7F9FA")
            for tick in range(0, axis_max + 1, tick_step):
                px = x(tick)
                draw.line((px, y - row_height / 2, px, y + row_height / 2), fill=GRID, width=2)
        draw.text((90, y - 18), entrant, font=label_font, fill=TEXT)
        points = [x(value) for value in values.values()]
        draw.line((min(points), y, max(points), y), fill="#AEB7BF", width=5)
        for seed in seeds:
            value = values[seed]
            px, py = x(value), y + offsets[seed]
            draw.ellipse((px - 9, py - 9, px + 9, py + 9), fill=seed_colors[seed], outline="white", width=2)
        mean = sum(values.values()) / len(values)
        _diamond(draw, x(mean), y)

    legend_y, legend_x = 1190, 680
    for seed in seeds:
        draw.ellipse((legend_x, legend_y, legend_x + 20, legend_y + 20), fill=seed_colors[seed])
        draw.text((legend_x + 30, legend_y - 5), f"Seed {seed}", font=note_font, fill=TEXT)
        legend_x += 215
    _diamond(draw, legend_x + 10, legend_y + 10)
    draw.text((legend_x + 33, legend_y - 5), "Across-seed mean", font=note_font, fill=TEXT)
    note = (
        "CFR is omitted because it never crosses the extinction threshold. "
        "Time-averaged share remains the frozen primary metric."
    )
    box = draw.textbbox((0, 0), note, font=note_font)
    draw.text(((WIDTH - (box[2] - box[0])) / 2, 1275), note, font=note_font, fill=MUTED)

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
