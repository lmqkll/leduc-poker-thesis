"""Use the original Arial faces when available, with portable alternatives."""
from pathlib import Path

from PIL import ImageFont
import reportlab


def load_font(name: str, size: int):
    bold = name == "arialbd.ttf"
    candidates = (
        name,
        "Arial Bold.ttf" if bold else "Arial.ttf",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue

    # ReportLab ships scalable regular and bold faces even on headless systems.
    vera = "VeraBd.ttf" if bold else "Vera.ttf"
    return ImageFont.truetype(str(Path(reportlab.__file__).parent / "fonts" / vera), size=size)
