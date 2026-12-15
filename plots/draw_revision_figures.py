"""Illustrative figures for the revised thesis: game tree, worked hand, study design.

Usage: python draw_revision_figures.py <output_dir>
The worked hand is hand 160 of the archived seed-303 formal match between
M0 B-high and M1-long B-high, replayed with its formal match seed.
"""
import sys
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

# Same text, grid and palette values as the plot_*.py scripts of the thesis
INK, GREY, LIGHT, RULE = "#17202A", "#5F6B76", "#F5F7F9", "#C5CCD3"
P0, P1 = "#0072B2", "#D55E00"       # player colours; shape also differs (circle, square)
NEXT, END = "#F5F7F9", "#ffffff"
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1: game tree
# Betting tree of round 1, verified against OpenSpiel's leduc_poker.
# Leaf = ("end", winner, amount) or ("next", pot).
TREE = ("P0", [
    ("check", ("P1", [
        ("check", ("next", 2)),
        ("raise 2", ("P0", [
            ("fold", ("end", "P1", 1)),
            ("call", ("next", 6)),
            ("raise 2", ("P1", [
                ("fold", ("end", "P0", 3)),
                ("call", ("next", 10)),
            ])),
        ])),
    ])),
    ("raise 2", ("P1", [
        ("fold", ("end", "P0", 1)),
        ("call", ("next", 6)),
        ("raise 2", ("P0", [
            ("fold", ("end", "P1", 3)),
            ("call", ("next", 10)),
        ])),
    ])),
])


def layout(node, depth, counter, pos, path=()):
    # Positions are keyed by the path from the root, never by object identity.
    kind = node[0]
    if kind in ("end", "next"):
        x = counter[0]
        counter[0] += 1
    else:
        xs = [layout(child, depth + 1, counter, pos, path + (k,)) for k, (_, child) in enumerate(node[1])]
        x = sum(xs) / len(xs)
    pos[path] = (x, -depth)
    return x


def draw_tree(out):
    pos = {}
    layout(TREE, 0, [0], pos)
    fig, ax = plt.subplots(figsize=(9.2, 5.8))

    def draw(node, path=()):
        x, y = pos[path]
        kind = node[0]
        if kind == "end":
            colour = P0 if node[1] == "P0" else P1
            who = "Player 0" if node[1] == "P0" else "Player 1"
            ax.add_patch(FancyBboxPatch((x - 0.42, y - 0.3), 0.84, 0.44, boxstyle="round,pad=0.02",
                                        fc=END, ec=colour, lw=1.1, zorder=2))
            ax.text(x, y - 0.08, f"{who}\nwins {node[2]}", ha="center", va="center", fontsize=7.6, color=colour, zorder=3)
            return
        if kind == "next":
            ax.add_patch(FancyBboxPatch((x - 0.42, y - 0.3), 0.84, 0.44, boxstyle="round,pad=0.02",
                                        fc=NEXT, ec=RULE, lw=0.9, zorder=2))
            ax.text(x, y - 0.08, f"round 2\npot {node[1]}", ha="center", va="center", fontsize=7.6, color=INK, zorder=3)
            return
        colour = P0 if kind == "P0" else P1
        for k, (label, child) in enumerate(node[1]):
            cx, cy = pos[path + (k,)]
            top = cy + 0.14
            ax.plot([x, cx], [y, top], color=GREY, lw=0.9, zorder=1)
            mx, my = x + (cx - x) * 0.56, y + (top - y) * 0.56
            ax.text(mx, my, label, ha="center", va="center", fontsize=7.8, color=INK,
                    bbox=dict(fc="white", ec="none", pad=1.2), zorder=2)
            draw(child, path + (k,))
        ax.scatter([x], [y], s=520 if kind == "P0" else 430, color=colour, marker="o" if kind == "P0" else "s", zorder=3)
        ax.text(x, y, kind, ha="center", va="center", color="white", fontsize=8, fontweight="bold", zorder=4)

    draw(TREE)
    root_x = pos[()][0]
    ax.add_patch(FancyBboxPatch((root_x - 3.1, 0.62), 6.2, 0.5, boxstyle="round,pad=0.02", fc=LIGHT, ec=RULE, lw=0.8))
    ax.text(root_x, 0.87, "Deal: each player antes 1 and receives one private card from J J Q Q K K",
            ha="center", va="center", fontsize=8.4, color=INK)
    ax.plot([root_x, root_x], [0.62, 0], color=GREY, lw=0.9, zorder=1)
    ax.text(4.0, -4.95,
            "After round 1 one public card is revealed. Round 2 has the same betting structure with raises of 4.\n"
            "At showdown a private card that pairs the public card wins; otherwise the higher private card wins.\n"
            "A player may fold only when facing a raise, and each round allows at most two raises.\n"
            "Circles mark decisions of player 0 and squares mark decisions of player 1.",
            ha="center", va="top", fontsize=8.2, color=GREY, linespacing=1.5)
    ax.set_xlim(-0.7, 8.7)
    ax.set_ylim(-6.15, 1.3)
    ax.axis("off")
    save(fig, out, "fig_leduc_game_tree")


# ---------------------------------------------------------------- Figure 2: worked hand
WINDOW = [0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0,
          1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1]


def card(ax, x, y, rank, colour, label=None):
    ax.add_patch(FancyBboxPatch((x - 0.17, y - 0.25), 0.34, 0.5, boxstyle="round,pad=0.015", fc="white", ec=colour, lw=1.3))
    ax.text(x, y, rank, ha="center", va="center", fontsize=12, color=colour, fontweight="bold")
    if label:
        ax.text(x, y - 0.42, label, ha="center", va="center", fontsize=7.4, color=GREY)


def draw_hand(out):
    fig, ax = plt.subplots(figsize=(9.2, 5.3))
    # Step columns
    steps = [
        ("Deal", ["both ante 1"], 2),
        ("Round 1", ["P0 checks", "P1 raises 2", "P0 calls"], 6),
        ("Public card", ["Q is revealed"], 6),
        ("Round 2", ["P0 raises 4", "P1 calls"], 14),
        ("Showdown", ["P1 pairs the Q", "P1 wins 7"], None),
    ]
    xs = [0.9, 2.75, 4.6, 6.45, 8.3]
    ax.text(0.0, 4.95, "Player 0: M1-long (B-high), uses opponent memory", color=P0, fontsize=9, fontweight="bold")
    ax.text(0.0, 4.62, "Player 1: M0 (B-high), no memory", color=P1, fontsize=9, fontweight="bold")
    for (title, lines, pot), x in zip(steps, xs):
        ax.add_patch(FancyBboxPatch((x - 0.8, 2.35), 1.6, 1.85, boxstyle="round,pad=0.02", fc=LIGHT, ec=RULE, lw=0.8))
        ax.text(x, 4.0, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color=INK)
        for k, line in enumerate(lines):
            colour = P0 if line.startswith("P0") else P1 if line.startswith("P1") else INK
            ax.text(x, 3.3 - 0.27 * k if title not in ("Deal", "Public card", "Showdown") else 2.88 - 0.25 * k,
                    line, ha="center", va="center", fontsize=8.4, color=colour)
        if pot is not None:
            ax.text(x, 2.5, f"pot {pot}", ha="center", va="center", fontsize=7.8, color=GREY)
    for a, b in zip(xs[:-1], xs[1:]):
        ax.annotate("", xy=(b - 0.84, 3.27), xytext=(a + 0.84, 3.27), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9))
    for cx in (xs[0], xs[4]):
        card(ax, cx - 0.3, 3.5, "J", P0)
        card(ax, cx + 0.3, 3.5, "Q", P1)
        ax.text(cx - 0.3, 3.1, "P0", ha="center", va="center", fontsize=7, color=P0)
        ax.text(cx + 0.3, 3.1, "P1", ha="center", va="center", fontsize=7, color=P1)
    card(ax, xs[2], 3.5, "Q", INK)

    # Memory panel
    ax.text(0.0, 1.78, "What player 0 remembers before this hand", fontsize=9.2, fontweight="bold", color=INK)
    ax.text(0.0, 1.47, "Last 50 hands: did the opponent raise at least once?  (filled = yes)", fontsize=8.2, color=GREY)
    for k, flag in enumerate(WINDOW):
        ax.add_patch(Rectangle((0.02 + k * 0.172, 0.98), 0.14, 0.26, fc=P1 if flag else "white", ec=P1, lw=0.7))
    ax.text(0.02, 0.78, "oldest", fontsize=7, color=GREY, va="center")
    ax.text(0.02 + 49 * 0.172 + 0.14, 0.78, "most recent", fontsize=7, color=GREY, va="center", ha="right")
    # Frequency to bin
    ax.text(0.0, 0.33, "29 of 50  =  0.58", fontsize=9, color=INK, va="center")
    ax.annotate("", xy=(2.25, 0.33), xytext=(1.75, 0.33), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9))
    bx, bw = 2.4, 1.15
    for k, (name, rng_text) in enumerate([("low", "below 1/3"), ("medium", "1/3 to 2/3"), ("high", "2/3 and above")]):
        active = k == 1
        ax.add_patch(FancyBboxPatch((bx + k * (bw + 0.08), 0.1), bw, 0.46, boxstyle="round,pad=0.015",
                                    fc=P0 if active else "white", ec=P0, lw=1.0))
        ax.text(bx + k * (bw + 0.08) + bw / 2, 0.41, name, ha="center", va="center", fontsize=8.4,
                color="white" if active else P0, fontweight="bold" if active else "normal")
        ax.text(bx + k * (bw + 0.08) + bw / 2, 0.22, rng_text, ha="center", va="center", fontsize=7,
                color="white" if active else GREY)
    ax.annotate("", xy=(6.75, 0.33), xytext=(6.25, 0.33), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9))
    ax.text(6.9, 0.33, "selects the policy row for\n(information set, medium bin)", fontsize=8.4, color=INK, va="center", linespacing=1.4)
    ax.text(0.0, -0.3,
            "Player 1 raised in this hand, so the window gains a filled square and drops its oldest entry before the next hand.\n"
            "M0 has a single bin and plays the same policy row whatever the opponent did earlier.",
            fontsize=8.2, color=GREY, va="top", linespacing=1.5)
    ax.set_xlim(-0.15, 9.35)
    ax.set_ylim(-0.95, 5.2)
    ax.axis("off")
    save(fig, out, "fig_worked_hand_memory")


# ---------------------------------------------------------------- Figure 3: study design
def draw_design(out):
    fig, ax = plt.subplots(figsize=(10.0, 3.9))
    boxes = [
        ("Four representations",
         ["M0   no memory, 1 bin", "M1   raises, 10 hands,", "        3 bins", "M1-long   raises,",
          "        50 hands, 3 bins", "M2   raises and folds,", "        50 hands, 9 bins"]),
        ("Coevolutionary training",
         ["genetic algorithm", "population of 30", "30,000 hands", "   per generation", "3 seeds", "12 trajectories"]),
        ("Two budgets",
         ["taken from the same", "   trajectory", "B-low   2.04 million", "B-high   8.16 million", "   training hands",
          "24 champions"]),
        ("Tournament per seed",
         ["8 champions", "+ random player", "+ CFR benchmark", "55 pairings,", "   5,000 hands each", "payoff matrix"]),
        ("Replicator dynamics",
         ["uniform start", "10,000 updates", "time-averaged share", "extinction time", "   (share below 0.01)"]),
    ]
    w, gap, h = 1.86, 0.24, 2.7
    for k, (title, lines) in enumerate(boxes):
        x = k * (w + gap)
        ax.add_patch(Rectangle((x, 0), w, h, fc="white", ec=RULE, lw=0.9))
        ax.plot([x + 0.1, x + w - 0.1], [h - 0.46, h - 0.46], color=RULE, lw=0.8)
        ax.text(x + 0.1, h - 0.23, title, ha="left", va="center", color=INK, fontsize=8, fontweight="bold")
        for j, line in enumerate(lines):
            ax.text(x + 0.1, h - 0.78 - j * 0.27, line, ha="left", va="center", fontsize=7.5, color=INK)
        if k < len(boxes) - 1:
            ax.annotate("", xy=(x + w + gap - 0.02, h / 2), xytext=(x + w + 0.02, h / 2),
                        arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.0))
    ax.text(0, -0.28, "Research question 1 compares each memory condition with M0 at the same budget and seed (18 contrasts).\n"
                      "Research question 2 compares B-high with B-low on the same trajectory (12 paired contrasts).",
            fontsize=8, color=GREY, va="top", linespacing=1.5)
    ax.set_xlim(-0.05, 5 * w + 4 * gap + 0.05)
    ax.set_ylim(-0.95, h + 0.1)
    ax.axis("off")
    save(fig, out, "fig_study_design")


if __name__ == "__main__":
    out_dir = pathlib.Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    draw_tree(out_dir)
    draw_hand(out_dir)
    draw_design(out_dir)
    print("ok")
