"""Plot formal time-averaged shares with a transparent non-CFR zoom."""

from __future__ import annotations

import argparse
import csv
import math
import pathlib

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


WIDTH = 2400
HEIGHT = 1900
BACKGROUND = "#FFFFFF"
TEXT = "#17202A"
MUTED = "#5F6B76"
GRID = "#DDE2E7"
SEED_COLORS = {101: "#0072B2", 202: "#D55E00", 303: "#009E73"}


def _font(name: str, size: int):
    return ImageFont.truetype(str(pathlib.Path("C:/Windows/Fonts") / name), size=size)


def _diamond(draw, x, y, radius=14):
    draw.polygon(
        [(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)],
        fill="#111111", outline=BACKGROUND, width=3,
    )


def _load(run_id: str):
    path = pathlib.Path("measurements") / "replicator" / run_id / \
        "primary_survival_metrics.csv"
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    grouped = {}
    for row in rows:
        grouped.setdefault(row["entrant"], {})[int(row["seed"])] = float(
            row["time_averaged_share"]
        )
    return sorted(
        grouped.items(), key=lambda item: -sum(item[1].values()) / len(item[1])
    )


def _draw_rows(draw, ordered, *, top, bottom, left, right, transform,
               ticks, tick_labels, title, subtitle):
    title_font = _font("arialbd.ttf", 37)
    subtitle_font = _font("arial.ttf", 25)
    label_font = _font("arial.ttf", 27)
    tick_font = _font("arial.ttf", 22)
    draw.text((90, top - 105), title, font=title_font, fill=TEXT)
    draw.text((90, top - 57), subtitle, font=subtitle_font, fill=MUTED)
    for tick, label in zip(ticks, tick_labels):
        x = transform(tick)
        draw.line((x, top, x, bottom), fill=GRID, width=2)
        box = draw.textbbox((0, 0), label, font=tick_font)
        draw.text((x - (box[2] - box[0]) / 2, bottom + 12), label, font=tick_font, fill=MUTED)
    row_height = (bottom - top) / len(ordered)
    for index, (entrant, values) in enumerate(ordered):
        y = top + row_height * (index + 0.5)
        if index % 2 == 0:
            draw.rectangle((65, y - row_height / 2, right, y + row_height / 2), fill="#F7F9FA")
            for tick in ticks:
                x = transform(tick)
                draw.line((x, y - row_height / 2, x, y + row_height / 2), fill=GRID, width=2)
        draw.text((90, y - 17), entrant, font=label_font, fill=TEXT)
        scores = list(values.values())
        draw.line((transform(min(scores)), y, transform(max(scores)), y), fill="#AEB7BF", width=5)
        offsets = {101: -12, 202: 0, 303: 12}
        for seed in sorted(values):
            x = transform(values[seed])
            offset = offsets[seed]
            draw.ellipse(
                (x - 9, y + offset - 9, x + 9, y + offset + 9),
                fill=SEED_COLORS[seed], outline=BACKGROUND, width=2,
            )
        _diamond(draw, transform(sum(scores) / len(scores)), y)


def render(run_id: str, output_dir: pathlib.Path):
    ordered = _load(run_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "replicator_time_averaged_share.png"
    pdf_path = output_dir / "replicator_time_averaged_share.pdf"
    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    title_font = _font("arialbd.ttf", 56)
    subtitle_font = _font("arial.ttf", 29)
    note_font = _font("arial.ttf", 23)
    draw.text((85, 55), "Replicator survival across formal tournament seeds", font=title_font, fill=TEXT)
    draw.text(
        (87, 128),
        "Primary metric: time-averaged population share, uniform initialization, 10,000 updates",
        font=subtitle_font, fill=MUTED,
    )

    full_left, full_right = 615, 2260
    full_max = 1.0
    full_transform = lambda value: full_left + value / full_max * (full_right - full_left)
    _draw_rows(
        draw, ordered, top=300, bottom=770, left=full_left, right=full_right,
        transform=full_transform,
        ticks=[0, 0.25, 0.5, 0.75, 1.0],
        tick_labels=["0", "0.25", "0.50", "0.75", "1.00"],
        title="A. Complete population",
        subtitle="CFR dominance is shown on the true linear scale.",
    )

    zoomed = [(label, values) for label, values in ordered if label != "CFR"]
    log_min, log_max = -5.0, -3.0
    zoom_left, zoom_right = 615, 2260
    zoom_transform = lambda value: zoom_left + (
        (math.log10(max(value, 10 ** log_min)) - log_min) / (log_max - log_min)
    ) * (zoom_right - zoom_left)
    tick_values = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
    _draw_rows(
        draw, zoomed, top=1035, bottom=1650, left=zoom_left, right=zoom_right,
        transform=zoom_transform,
        ticks=tick_values,
        tick_labels=["1e-5", "3e-5", "1e-4", "3e-4", "1e-3"],
        title="B. Non-CFR strategies, logarithmic zoom",
        subtitle="Zoom changes visibility only; it does not change the survival metric or ranking.",
    )

    legend_y = 1770
    x = 650
    for seed in sorted(SEED_COLORS):
        draw.ellipse((x, legend_y, x + 20, legend_y + 20), fill=SEED_COLORS[seed])
        draw.text((x + 30, legend_y - 5), f"Seed {seed}", font=note_font, fill=TEXT)
        x += 205
    _diamond(draw, x + 10, legend_y + 10, 13)
    draw.text((x + 32, legend_y - 5), "Across-seed mean", font=note_font, fill=TEXT)
    note = "Time average includes t=0. Extinction threshold is 1%."
    box = draw.textbbox((0, 0), note, font=note_font)
    draw.text(((WIDTH - (box[2] - box[0])) / 2, 1840), note, font=note_font, fill=MUTED)

    image.save(png_path, dpi=(300, 300), optimize=True)
    page_size = landscape((WIDTH, HEIGHT))
    pdf = canvas.Canvas(str(pdf_path), pagesize=page_size)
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
