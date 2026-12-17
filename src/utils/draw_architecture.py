"""Generate clean architecture schematic diagrams for Baseline and Multimodal U-Net."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from src.utils.paths import VISUALIZATIONS_DIR, ensure_dirs


def _box(ax, x: float, y: float, w: float, h: float, text: str, facecolor: str, edgecolor: str = "#222222", fontsize: float = 8.0) -> None:
    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.1,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#111111")


def _arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#444444",
    style: str = "->",
    rad: float = 0.0,
) -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=1.2,
            shrinkA=2,
            shrinkB=2,
            connectionstyle=f"arc3,rad={rad}",
        ),
    )


def draw_architecture_diagram(out_path: Path = VISUALIZATIONS_DIR / "architecture_diagram.png") -> Path:
    ensure_dirs()
    fig, (ax_b, ax_m) = plt.subplots(1, 2, figsize=(17, 8))

    # --- Left: Baseline U-Net ---
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 10)
    ax_b.axis("off")
    ax_b.set_title("Model 1: Baseline Single-Branch U-Net\n(Optical Only: 13 -> 13 Bands)", fontsize=12, fontweight="bold")

    _box(ax_b, 0.5, 8.7, 3.0, 0.7, "Input: Cloudy S2\n(13 x 256 x 256)", "#dbeafe")
    _box(ax_b, 0.5, 7.3, 3.0, 0.7, "Enc 1: DoubleConv\n32 x 256 x 256", "#bfdbfe")
    _box(ax_b, 0.5, 5.9, 3.0, 0.7, "Enc 2: MaxPool + Conv\n64 x 128 x 128", "#bfdbfe")
    _box(ax_b, 0.5, 4.5, 3.0, 0.7, "Enc 3: MaxPool + Conv\n128 x 64 x 64", "#bfdbfe")
    _box(ax_b, 0.5, 3.1, 3.0, 0.7, "Enc 4: MaxPool + Conv\n256 x 32 x 32", "#bfdbfe")
    _box(ax_b, 3.5, 1.3, 3.0, 0.8, "Bottleneck\n384 x 16 x 16", "#93c5fd")

    _box(ax_b, 6.5, 3.1, 3.0, 0.7, "Dec 4: Up + Skip + Conv\n256 x 32 x 32", "#dcfce7")
    _box(ax_b, 6.5, 4.5, 3.0, 0.7, "Dec 3: Up + Skip + Conv\n128 x 64 x 64", "#dcfce7")
    _box(ax_b, 6.5, 5.9, 3.0, 0.7, "Dec 2: Up + Skip + Conv\n64 x 128 x 128", "#dcfce7")
    _box(ax_b, 6.5, 7.3, 3.0, 0.7, "Dec 1: Up + Skip + Conv\n32 x 256 x 256", "#dcfce7")
    _box(ax_b, 6.5, 8.7, 3.0, 0.7, "Output: 1x1 Conv\nClear S2 (13 x 256 x 256)", "#bbf7d0")

    for y1, y2 in [(8.7, 8.0), (7.3, 6.6), (5.9, 5.2), (4.5, 3.8)]:
        _arrow(ax_b, 2.0, y1, 2.0, y2)
    _arrow(ax_b, 2.0, 3.1, 4.4, 2.1)
    _arrow(ax_b, 5.6, 2.1, 8.0, 3.1)
    for y1, y2 in [(3.8, 4.5), (5.2, 5.9), (6.6, 7.3), (8.0, 8.7)]:
        _arrow(ax_b, 8.0, y1, 8.0, y2)
    for y in [7.65, 6.25, 4.85, 3.45]:
        _arrow(ax_b, 3.5, y, 6.5, y, color="#2563eb")

    # --- Right: Multimodal Dual-Branch U-Net ---
    ax_m.set_xlim(0, 12)
    ax_m.set_ylim(0, 10)
    ax_m.axis("off")
    ax_m.set_title("Model 2: Proposed Multimodal Dual-Branch U-Net\n(Cloudy S2 [13 ch] + SAR [2 ch] -> Clear S2 [13 ch])", fontsize=12, fontweight="bold")

    _box(ax_m, 0.3, 8.7, 2.6, 0.7, "Optical: Cloudy S2\n(13 x 256 x 256)", "#dbeafe")
    _box(ax_m, 3.2, 8.7, 2.6, 0.7, "SAR: VV + VH (dB)\n(2 x 256 x 256)", "#fef3c7")

    levels = [
        (7.3, "Opt E1 (32)", "SAR E1 (16)", "Fuse 1 + SE\n32 x 256", "Dec 1\n32 x 256"),
        (5.9, "Opt E2 (64)", "SAR E2 (32)", "Fuse 2 + SE\n64 x 128", "Dec 2\n64 x 128"),
        (4.5, "Opt E3 (128)", "SAR E3 (64)", "Fuse 3 + SE\n128 x 64", "Dec 3\n128 x 64"),
        (3.1, "Opt E4 (256)", "SAR E4 (128)", "Fuse 4 + SE\n256 x 32", "Dec 4\n256 x 32"),
    ]
    for y, o_txt, s_txt, f_txt, d_txt in levels:
        _box(ax_m, 0.3, y, 2.2, 0.7, o_txt, "#bfdbfe", fontsize=7.5)
        _box(ax_m, 2.8, y, 2.2, 0.7, s_txt, "#fde68a", fontsize=7.5)
        _box(ax_m, 5.6, y, 2.3, 0.7, f_txt, "#fbcfe8", fontsize=7.5)
        _box(ax_m, 8.9, y, 2.6, 0.7, d_txt, "#dcfce7", fontsize=7.5)
        _arrow(ax_m, 1.4, y + 0.72, 6.75, y + 0.72, color="#1d4ed8", rad=-0.16)
        _arrow(ax_m, 5.0, y + 0.35, 5.6, y + 0.35, color="#b45309")
        _arrow(ax_m, 7.9, y + 0.35, 8.9, y + 0.35, color="#9d174d")

    _box(ax_m, 0.3, 1.3, 2.2, 0.7, "Opt E5 (384)", "#bfdbfe", fontsize=7.5)
    _box(ax_m, 2.8, 1.3, 2.2, 0.7, "SAR E5 (192)", "#fde68a", fontsize=7.5)
    _box(ax_m, 5.6, 1.3, 3.0, 0.7, "Bottleneck Fusion + SE\n384 x 16 x 16", "#f9a8d4", fontsize=7.5)
    _box(ax_m, 8.9, 8.7, 2.6, 0.7, "Output: 1x1 Conv\nClear S2 (13 x 256 x 256)", "#bbf7d0")

    _arrow(ax_m, 1.4, 8.7, 1.4, 8.0)
    _arrow(ax_m, 3.9, 8.7, 3.9, 8.0)
    for y1, y2 in [(7.3, 6.6), (5.9, 5.2), (4.5, 3.8), (3.1, 2.0)]:
        _arrow(ax_m, 1.4, y1, 1.4, y2)
        _arrow(ax_m, 3.9, y1, 3.9, y2)

    _arrow(ax_m, 1.4, 1.28, 7.1, 1.28, color="#1d4ed8", rad=0.18)
    _arrow(ax_m, 5.0, 1.65, 5.6, 1.65, color="#b45309")
    _arrow(ax_m, 8.6, 1.65, 10.2, 3.1, color="#047857")
    for y1, y2 in [(3.8, 4.5), (5.2, 5.9), (6.6, 7.3), (8.0, 8.7)]:
        _arrow(ax_m, 10.2, y1, 10.2, y2, color="#047857")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = draw_architecture_diagram()
    print("Saved architecture diagram to:", p)
