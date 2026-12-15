"""Plot convergence of the formal OpenSpiel CFR average-policy benchmark."""

from __future__ import annotations

import argparse
import json
import pathlib

from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import landscape
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


WIDTH, HEIGHT = 2400, 1500
TEXT, MUTED, GRID = "#17202A", "#5F6B76", "#DDE2E7"
CFR_COLOR, CFR_LIGHT = "#7A5195", "#D8CBE2"


def _font(name: str, size: int):
    return ImageFont.truetype(str(pathlib.Path("C:/Windows/Fonts") / name), size=size)


def _load_formal_log(run_id: str):
    manifest_path = (
        pathlib.Path("measurements") / "tournament" / run_id / "cfr" / "cfr_manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError("CFR manifest is not marked complete")
    if manifest.get("uses_average_policy") is not True:
        raise ValueError("Formal benchmark must use OpenSpiel average_policy()")
    if manifest.get("policy_kind") != "OpenSpiel CFR average_policy()":
        raise ValueError("Unexpected CFR policy kind")

    rows = manifest.get("exploitability_log", [])
    if not rows:
        raise ValueError("CFR manifest has no exploitability log")
    iterations = [int(row["iteration"]) for row in rows]
    values = [float(row["exploitability"]) for row in rows]
    if iterations != sorted(iterations) or len(iterations) != len(set(iterations)):
        raise ValueError("CFR iterations must be unique and increasing")
    if any(later > earlier for earlier, later in zip(values, values[1:])):
        raise ValueError("Formal CFR exploitability log is not monotonically non-increasing")
    if iterations[-1] != int(manifest["iterations"]):
        raise ValueError("Final logged iteration does not match manifest")
    if abs(values[-1] - float(manifest["final_exploitability"])) > 1e-15:
        raise ValueError("Final logged exploitability does not match manifest")
    return manifest_path, iterations, values


def render(run_id: str, output_dir: pathlib.Path):
    manifest_path, iterations, values = _load_formal_log(run_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "cfr_exploitability_convergence.png"
    pdf_path = output_dir / "cfr_exploitability_convergence.pdf"

    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font("arialbd.ttf", 58)
    subtitle_font = _font("arial.ttf", 30)
    axis_font = _font("arialbd.ttf", 27)
    label_font = _font("arial.ttf", 24)
    value_font = _font("arialbd.ttf", 25)
    note_font = _font("arial.ttf", 24)

    draw.text((110, 70), "CFR benchmark convergence", font=title_font, fill=TEXT)
    draw.text(
        (112, 150),
        "OpenSpiel CFR average policy; exploitability evaluated every 100 iterations",
        font=subtitle_font,
        fill=MUTED,
    )

    plot_left, plot_right = 300, 2240
    plot_top, plot_bottom = 300, 1240
    x_min, x_max = 0, max(iterations)
    y_min, y_max = 0.0, 0.10

    def x(iteration):
        return plot_left + (iteration - x_min) / (x_max - x_min) * (plot_right - plot_left)

    def y(value):
        return plot_bottom - (value - y_min) / (y_max - y_min) * (plot_bottom - plot_top)

    for tick in range(0, 1001, 100):
        px = x(tick)
        draw.line((px, plot_top, px, plot_bottom), fill=GRID, width=2)
        draw.text((px - 28, plot_bottom + 22), f"{tick}", font=label_font, fill=MUTED)
    for tick in (0.00, 0.02, 0.04, 0.06, 0.08, 0.10):
        py = y(tick)
        draw.line((plot_left, py, plot_right, py), fill=GRID, width=2)
        draw.text((170, py - 15), f"{tick:.2f}", font=label_font, fill=MUTED)

    draw.line((plot_left, plot_top, plot_left, plot_bottom), fill=TEXT, width=3)
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=TEXT, width=3)
    draw.text((1120, 1315), "CFR iteration", font=axis_font, fill=TEXT)
    draw.text((60, 690), "Exploitability", font=axis_font, fill=TEXT)

    points = [(x(iteration), y(value)) for iteration, value in zip(iterations, values)]
    draw.line(points, fill=CFR_LIGHT, width=14)
    draw.line(points, fill=CFR_COLOR, width=7)
    for px, py in points:
        draw.ellipse((px - 11, py - 11, px + 11, py + 11), fill="white", outline=CFR_COLOR, width=6)

    annotations = {
        100: (25, -70),
        500: (-30, -70),
        1000: (-190, -70),
    }
    value_by_iteration = dict(zip(iterations, values))
    for iteration, (dx, dy) in annotations.items():
        px, py = x(iteration), y(value_by_iteration[iteration])
        label = f"{iteration}: {value_by_iteration[iteration]:.4f}"
        draw.rounded_rectangle(
            (px + dx - 12, py + dy - 8, px + dx + 175, py + dy + 34),
            radius=8,
            fill="white",
            outline=CFR_LIGHT,
            width=3,
        )
        draw.text((px + dx, py + dy), label, font=value_font, fill=TEXT)

    note = (
        "Exploitability decreased monotonically from 0.0957 at iteration 100 "
        "to 0.0118 at iteration 1,000; lower values indicate a closer approximation to equilibrium."
    )
    note_box = draw.textbbox((0, 0), note, font=note_font)
    draw.text(((WIDTH - (note_box[2] - note_box[0])) / 2, 1410), note, font=note_font, fill=MUTED)

    image.save(png_path, dpi=(300, 300), optimize=True)
    pdf = canvas.Canvas(str(pdf_path), pagesize=landscape((WIDTH, HEIGHT)))
    pdf.setTitle("CFR benchmark convergence")
    pdf.setSubject(f"Generated from {manifest_path.as_posix()}")
    pdf.drawImage(ImageReader(image), 0, 0, width=WIDTH, height=HEIGHT)
    pdf.showPage()
    pdf.save()
    return png_path, pdf_path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="full_20260810")
    parser.add_argument("--output-dir", default="figures")
    args = parser.parse_args(argv)
    for path in render(args.run_id, pathlib.Path(args.output_dir)):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
