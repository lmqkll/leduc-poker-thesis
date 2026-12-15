"""Plot head-to-head and replicator-survival rank divergence by seed."""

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
HIGHLIGHT = {"CFR": "#7A5195", "M0_B-high": "#D55E00"}


def _font(name: str, size: int):
    return ImageFont.truetype(str(pathlib.Path("C:/Windows/Fonts") / name), size=size)


def render(run_id: str, output_dir: pathlib.Path):
    analysis_root = pathlib.Path("measurements") / "analysis" / run_id
    rows = list(csv.DictReader(
        (analysis_root / "payoff_survival_rank_comparison.csv").open(newline="", encoding="utf-8")
    ))
    correlation_rows = list(csv.DictReader(
        (analysis_root / "rank_correlations.csv").open(newline="", encoding="utf-8")
    ))
    correlations = {int(row["seed"]): float(row["spearman_rank_correlation"]) for row in correlation_rows}
    seeds = sorted({int(row["seed"]) for row in rows})
    entrant_count = len([row for row in rows if int(row["seed"]) == seeds[0]])

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "payoff_survival_rank_divergence.png"
    pdf_path = output_dir / "payoff_survival_rank_divergence.pdf"
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font("arialbd.ttf", 56)
    subtitle_font = _font("arial.ttf", 29)
    panel_font = _font("arialbd.ttf", 35)
    label_font = _font("arial.ttf", 20)
    label_bold = _font("arialbd.ttf", 20)
    axis_font = _font("arialbd.ttf", 22)
    note_font = _font("arial.ttf", 23)

    draw.text((80, 55), "Head-to-head payoff rank versus replicator survival rank", font=title_font, fill=TEXT)
    draw.text(
        (82, 128),
        "Each line follows one entrant; highlighted lines show the recurrent top-rank comparison",
        font=subtitle_font, fill=MUTED,
    )

    margin, gap = 80, 45
    panel_width = (WIDTH - 2 * margin - gap * (len(seeds) - 1)) / len(seeds)
    plot_top, plot_bottom = 350, 1300
    for panel_index, seed in enumerate(seeds):
        left = margin + panel_index * (panel_width + gap)
        right = left + panel_width
        x_left, x_right = left + 185, right - 185
        draw.text((left + 10, 210), f"Seed {seed}", font=panel_font, fill=TEXT)
        draw.text(
            (left + 10, 255), f"Spearman rho = {correlations[seed]:.3f}",
            font=note_font, fill=MUTED,
        )
        draw.text((x_left - 82, 300), "Payoff", font=axis_font, fill=TEXT)
        draw.text((x_right - 85, 300), "Survival", font=axis_font, fill=TEXT)
        draw.line((x_left, plot_top, x_left, plot_bottom), fill=GRID, width=3)
        draw.line((x_right, plot_top, x_right, plot_bottom), fill=GRID, width=3)

        def y(rank: int):
            return plot_top + (rank - 1) / max(1, entrant_count - 1) * (plot_bottom - plot_top)

        seed_rows = [row for row in rows if int(row["seed"]) == seed]
        seed_rows.sort(key=lambda row: int(row["payoff_rank_including_diagonal"]))
        for row in seed_rows:
            entrant = row["entrant"]
            payoff_rank = int(row["payoff_rank_including_diagonal"])
            survival_rank = int(row["survival_rank"])
            color = HIGHLIGHT.get(entrant, "#AEB7BF")
            width = 7 if entrant in HIGHLIGHT else 3
            y_left, y_right = y(payoff_rank), y(survival_rank)
            draw.line((x_left, y_left, x_right, y_right), fill=color, width=width)
            radius = 8 if entrant in HIGHLIGHT else 5
            draw.ellipse((x_left - radius, y_left - radius, x_left + radius, y_left + radius), fill=color)
            draw.ellipse((x_right - radius, y_right - radius, x_right + radius, y_right + radius), fill=color)
            font = label_bold if entrant in HIGHLIGHT else label_font
            draw.text((left + 3, y_left - 12), f"{payoff_rank}. {entrant}", font=font, fill=TEXT)
            draw.text((x_right + 18, y_right - 12), f"{survival_rank}. {entrant}", font=font, fill=TEXT)

    note = (
        "Ranks are highly concordant. CFR and M0_B-high exchange the top two positions in seeds where "
        "M0_B-high leads the payoff ranking."
    )
    box = draw.textbbox((0, 0), note, font=note_font)
    draw.text(((WIDTH - (box[2] - box[0])) / 2, 1415), note, font=note_font, fill=MUTED)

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
