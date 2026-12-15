"""Create the current head-to-head tournament result figure.

Run with the bundled artifact Python because the thesis venv intentionally only
contains experiment dependencies and does not include Pillow/reportlab.
"""

from __future__ import annotations

import argparse
import csv
import pathlib

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


WIDTH = 2400
HEIGHT = 1500
BACKGROUND = "#FFFFFF"
TEXT = "#17202A"
MUTED = "#5F6B76"
GRID = "#DDE2E7"
ZERO = "#79838D"
SEED_COLORS = {
    101: "#0072B2",
    202: "#D55E00",
    303: "#009E73",
}


def _font(name: str, size: int):
    path = pathlib.Path("C:/Windows/Fonts") / name
    return ImageFont.truetype(str(path), size=size)


def _diamond(draw, center_x: float, center_y: float, radius: int, fill: str):
    draw.polygon([
        (center_x, center_y - radius),
        (center_x + radius, center_y),
        (center_x, center_y + radius),
        (center_x - radius, center_y),
    ], fill=fill, outline=BACKGROUND, width=3)


def load_rankings(tournament_root: pathlib.Path):
    path = tournament_root / "head_to_head_rankings.csv"
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    grouped = {}
    for row in rows:
        grouped.setdefault(row["entrant"], {})[int(row["seed"])] = float(
            row["mean_pairwise_payoff"]
        )
    seed_set = set(SEED_COLORS)
    for entrant, values in grouped.items():
        if set(values) != seed_set:
            raise RuntimeError(f"Incomplete seed results for {entrant}: {sorted(values)}")
    ordered = sorted(
        grouped.items(),
        key=lambda item: -sum(item[1].values()) / len(item[1]),
    )
    return ordered


def render(run_id: str, output_dir: pathlib.Path):
    root = pathlib.Path("measurements") / "tournament" / run_id
    ordered = load_rankings(root)
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "tournament_mean_pairwise_payoff.png"
    pdf_path = output_dir / "tournament_mean_pairwise_payoff.pdf"

    image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    title_font = _font("arialbd.ttf", 58)
    subtitle_font = _font("arial.ttf", 30)
    label_font = _font("arial.ttf", 31)
    label_bold = _font("arialbd.ttf", 31)
    tick_font = _font("arial.ttf", 25)
    note_font = _font("arial.ttf", 25)

    draw.text(
        (105, 65), "Head-to-head tournament performance across seeds",
        font=title_font, fill=TEXT,
    )
    draw.text(
        (107, 140),
        "Complete payoff-matrix row mean (measured diagonal included); diamond shows the across-seed mean",
        font=subtitle_font, fill=MUTED,
    )

    plot_left = 620
    plot_right = 2260
    plot_top = 265
    plot_bottom = 1290
    axis_min = -0.65
    axis_max = 0.70

    def x_position(value):
        return plot_left + (value - axis_min) / (axis_max - axis_min) * (plot_right - plot_left)

    ticks = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]
    for tick in ticks:
        x = x_position(tick)
        color = ZERO if tick == 0 else GRID
        width = 4 if tick == 0 else 2
        draw.line((x, plot_top - 10, x, plot_bottom), fill=color, width=width)
        text = f"{tick:+.1f}" if tick != 0 else "0.0"
        box = draw.textbbox((0, 0), text, font=tick_font)
        draw.text(
            (x - (box[2] - box[0]) / 2, plot_bottom + 20),
            text, font=tick_font, fill=MUTED,
        )

    row_height = (plot_bottom - plot_top) / len(ordered)
    for index, (entrant, values) in enumerate(ordered):
        y = plot_top + row_height * (index + 0.5)
        row_color = "#F7F9FA" if index % 2 == 0 else BACKGROUND
        draw.rectangle(
            (80, y - row_height / 2, plot_right, y + row_height / 2),
            fill=row_color,
        )
        # Redraw grid over alternating row backgrounds.
        for tick in ticks:
            x = x_position(tick)
            draw.line(
                (x, y - row_height / 2, x, y + row_height / 2),
                fill=ZERO if tick == 0 else GRID,
                width=4 if tick == 0 else 2,
            )

        font = label_bold if entrant in ("CFR", "RandomBot") else label_font
        draw.text((105, y - 19), entrant, font=font, fill=TEXT)
        scores = list(values.values())
        draw.line(
            (x_position(min(scores)), y, x_position(max(scores)), y),
            fill="#AEB7BF", width=5,
        )
        seed_offsets = {101: -13, 202: 0, 303: 13}
        for seed in sorted(values):
            x = x_position(values[seed])
            offset = seed_offsets[seed]
            draw.ellipse(
                (x - 10, y + offset - 10, x + 10, y + offset + 10),
                fill=SEED_COLORS[seed], outline=BACKGROUND, width=2,
            )
        mean = sum(scores) / len(scores)
        _diamond(draw, x_position(mean), y, 15, "#111111")

    legend_y = 1380
    legend_x = 665
    for seed in sorted(SEED_COLORS):
        draw.ellipse(
            (legend_x, legend_y, legend_x + 20, legend_y + 20),
            fill=SEED_COLORS[seed],
        )
        draw.text(
            (legend_x + 31, legend_y - 5), f"Seed {seed}",
            font=note_font, fill=TEXT,
        )
        legend_x += 205
    _diamond(draw, legend_x + 10, legend_y + 10, 13, "#111111")
    draw.text((legend_x + 34, legend_y - 5), "Mean", font=note_font, fill=TEXT)
    note = (
        "Diagonal-excluded ranking robustness is in the companion CSV. "
        "Replicator survival is reported in the companion survival figures."
    )
    note_box = draw.textbbox((0, 0), note, font=note_font)
    draw.text(
        ((WIDTH - (note_box[2] - note_box[0])) / 2, 1440),
        note, font=note_font, fill=MUTED,
    )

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
    png_path, pdf_path = render(args.run_id, pathlib.Path(args.output_dir))
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
