"""Figure 2: the bot's thinking model drawn as a logic circuit.

    python draw_circuit.py      ->  results/logic_circuit.png

Perception (four yes/no questions) feeds an OR gate and an AND gate
(reasoning), whose output is the verdict (action):
        Spam = K ∧ (L ∨ N ∨ C)
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

OUT = Path(__file__).resolve().parent / "results" / "logic_circuit.png"

INK = "#222222"
BLUE = "#2F4B7C"
ORANGE = "#B5560C"


def bezier(p0, p1, p2, n=40):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * t * (1 - t) * np.array(p1) + t ** 2 * np.array(p2)


def and_gate(ax, x, y, h=2.0):
    """D-shaped AND gate with its flat back at x, centred on y."""
    r = h / 2
    angles = np.linspace(-np.pi / 2, np.pi / 2, 60)
    arc = np.column_stack([x + r + r * np.cos(angles), y + r * np.sin(angles)])
    points = np.vstack([[x, y - r], arc, [x, y + r]])
    ax.add_patch(Polygon(points, closed=True, facecolor="#DCE6F2", edgecolor=INK, linewidth=2))
    ax.text(x + r * 0.9, y, "AND\n∧", ha="center", va="center", fontsize=12, weight="bold")
    return (x + 2 * r, y)  # output point


def or_gate(ax, x, y, h=2.0, length=2.0):
    """Shield-shaped OR gate with its curved back at x, centred on y."""
    r = h / 2
    tip = (x + length, y)
    top = bezier((x, y + r), (x + 0.65 * length, y + r), tip)
    bottom = bezier(tip, (x + 0.65 * length, y - r), (x, y - r))
    back = bezier((x, y - r), (x + 0.5, y), (x, y + r))
    points = np.vstack([top, bottom, back])
    ax.add_patch(Polygon(points, closed=True, facecolor="#FBE3CF", edgecolor=INK, linewidth=2))
    ax.text(x + 0.85, y, "OR\n∨", ha="center", va="center", fontsize=12, weight="bold")
    return tip


def or_back_x(x, y_centre, h, y):
    """Where a horizontal wire at height y meets the OR gate's curved back."""
    t = (y - (y_centre - h / 2)) / h
    return x + t * (1 - t)


def wire(ax, points, color=INK):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=2, solid_capstyle="round")


def main():
    fig, ax = plt.subplots(figsize=(12, 5.6))

    # Stage bands
    for x0, x1, title in ((-7.6, -0.4, "1. PERCEPTION\nencode the message as bits"),
                          (-0.4, 10.8, "2. REASONING\none Boolean expression"),
                          (10.8, 14.4, "3. ACTION\nverdict")):
        ax.add_patch(FancyBboxPatch((x0 + 0.1, -0.35), x1 - x0 - 0.2, 5.6,
                                    boxstyle="round,pad=0,rounding_size=0.25",
                                    facecolor="#F4F4F4", edgecolor="#CCCCCC", linewidth=1))
        ax.text((x0 + x1) / 2, 4.85, title, ha="center", va="center", fontsize=10, color="#555555")

    # Incoming message
    ax.add_patch(FancyBboxPatch((-7.3, 1.75), 1.9, 1.1, boxstyle="round,pad=0.08",
                                facecolor="white", edgecolor=INK, linewidth=1.5))
    ax.text(-6.35, 2.3, "Incoming\nmessage", ha="center", va="center", fontsize=10)

    # The four questions (inputs)
    inputs = {"K": 3.6, "L": 2.6, "N": 1.8, "C": 1.0}
    questions = {"K": "spam keyword?", "L": "web link?", "N": "long number?", "C": "price / currency?"}
    for symbol, y in inputs.items():
        ax.add_patch(FancyArrowPatch((-5.3, 2.3), (-4.55, y), arrowstyle="-|>", mutation_scale=10,
                                     color="#777777", linewidth=1))
        ax.text(-4.45, y, f"{symbol}", ha="left", va="center", fontsize=13, weight="bold", color=BLUE)
        ax.text(-3.95, y, questions[symbol], ha="left", va="center", fontsize=10)
        ax.plot([-0.75], [y], marker="o", color=BLUE, markersize=6)
        ax.text(-0.75, y + 0.22, "0/1", ha="center", fontsize=7, color="#777777")

    # OR gate: L ∨ N ∨ C
    or_x, or_y, or_h = 2.2, 1.8, 2.0
    or_out = or_gate(ax, or_x, or_y, or_h)
    for symbol in ("L", "N", "C"):
        y = inputs[symbol]
        wire(ax, [(-0.75, y), (or_back_x(or_x, or_y, or_h, y), y)])
    ax.text(or_out[0] + 0.15, or_out[1] - 0.35, "L ∨ N ∨ C", fontsize=10, color=ORANGE, weight="bold")

    # AND gate: K ∧ (L ∨ N ∨ C)
    and_x, and_y = 6.4, 3.1
    and_out = and_gate(ax, and_x, and_y)
    wire(ax, [(-0.75, inputs["K"]), (and_x, inputs["K"])])
    wire(ax, [or_out, (5.6, or_out[1]), (5.6, 2.6), (and_x, 2.6)])

    # Output
    ax.add_patch(FancyArrowPatch(and_out, (11.3, and_out[1]), arrowstyle="-|>", mutation_scale=16,
                                 color=INK, linewidth=2))
    ax.text(9.6, and_out[1] + 0.25, "K ∧ (L ∨ N ∨ C)", fontsize=10, color=BLUE, weight="bold", ha="center")
    ax.text(12.6, and_out[1] + 0.35, "1 → SPAM", ha="center", va="center", fontsize=12, weight="bold", color="#B22222")
    ax.text(12.6, and_out[1] - 0.35, "0 → NOT SPAM", ha="center", va="center", fontsize=12, weight="bold", color="#2E7D32")

    ax.text(2.9, 0.05, "Payload: the message wants you to click, call or pay",
            ha="center", fontsize=8.5, style="italic", color="#555555")
    ax.text(2.6, 3.85, "Vocabulary: the message sounds like spam",
            ha="center", fontsize=8.5, style="italic", color="#555555")

    ax.set_xlim(-7.6, 14.4)
    ax.set_ylim(-0.45, 5.35)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Figure 2. The bot's thinking model as a logic circuit:  Spam = K ∧ (L ∨ N ∨ C)",
                 fontsize=12, pad=8)
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", pad_inches=0.15)
    print(f"Wrote {OUT.relative_to(OUT.parent.parent)}")


if __name__ == "__main__":
    main()
