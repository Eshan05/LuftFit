"""Render the 1,537-token chart from the marked-window holdout results."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from boundary import evaluate_boundary

PROMPT = 1537
MIB = 1 << 20
NAMES = {
    "cohere2_moe": "Cohere2 MoE", "gemma4_text": "Gemma 4",
    "glm4_moe_lite": "GLM-4 MoE Lite", "laguna": "Laguna", "lfm3": "LFM3",
    "llama": "Llama", "nemotron_h": "Nemotron H", "qwen3": "Qwen3",
    "qwen3_5": "Qwen3.5", "qwen3_5_moe": "Qwen3.5 MoE",
}
INK = "#182136"
MUTED = "#495971"


def main():
    study = HERE / "marked-window"
    frozen = json.loads((study / "frozen.json").read_bytes())
    observations = json.loads((study / "observations.json").read_bytes())
    comparison = evaluate_boundary(frozen, observations)
    rows = {row["model"]: row for row in comparison["cache_aware"]["rows"] if row["prompt"] == PROMPT}
    forecast = [rows[name]["replay_upper_bytes"] / MIB for name in NAMES]
    measured = [rows[name]["observed_max_bytes"] / MIB for name in NAMES]
    positions = range(len(NAMES))

    fig, (ax, values) = plt.subplots(1, 2, figsize=(8.6, 5.0), sharey=True,
                                     gridspec_kw={"width_ratios": [5.0, 1.65]})
    fig.subplots_adjust(left=.177, right=.965, bottom=.12, top=.80, wspace=.05)
    fig.text(.035, .93, f"{PROMPT:,}-token prefill peak (MiB)", fontsize=17, weight="bold", color=INK)
    fig.text(.035, .87, "Apple M5 · Ollama 0.40.19 / MLX 0.32.5", fontsize=10, color=MUTED)

    ax.barh([y - .17 for y in positions], forecast, height=.26, color="#007c77", label="Forecast")
    ax.barh([y + .17 for y in positions], measured, height=.26, color="#205bb0", label="Measured")
    ax.set_yticks(list(positions), list(NAMES.values()))
    ax.set_ylim(len(NAMES) - .45, -.55)
    ax.set_xlim(0, 200)
    ax.set_xticks(range(0, 201, 50))
    ax.tick_params(axis="both", length=0, pad=7, labelsize=9, colors=INK)
    ax.grid(axis="x", color="#dce4ee", linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False, ncol=2,
              borderaxespad=0, fontsize=9, labelcolor=INK)

    values.set_xlim(0, 1)
    values.axis("off")
    for x, label, series in ((.24, "Forecast", forecast), (.77, "Measured", measured)):
        values.text(x, 1.027, label, transform=values.transAxes, ha="center", color=MUTED, fontsize=9)
        for y, peak in zip(positions, series, strict=True):
            values.text(x, y, f"{peak:.2f}", ha="center", va="center",
                        color=INK, fontsize=9, family="monospace")

    fig.text(.035, .035, "Measured peak is the maximum of three cold runs per architecture.",
             color=MUTED, fontsize=9)
    fig.savefig(HERE / "1537-token-prefill.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
