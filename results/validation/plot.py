"""Draw the SmolLM2 budget chart from saved runner measurements."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

HERE = Path(__file__).resolve().parent
MIB = 2**20
BUDGET_MIB = 1024


def main():
    rows = json.loads((HERE / "process-footprint.json").read_text())["comparison"]["rows"]
    contexts = [row["context"] for row in rows]
    managed = [row["footprint_forecasts"]["managed_without_loaded_residual"] / MIB for row in rows]
    measured = [row["actual"]["lifetime_footprint_peak"] / MIB for row in rows]

    fig, ax = plt.subplots(figsize=(8.6, 4.15))
    fig.subplots_adjust(left=.115, right=.97, bottom=.195, top=.73)
    title = "#182136"
    muted = "#495971"
    fig.text(.115, .92, "SmolLM2 at a 1 GiB runner budget", fontsize=17, weight="bold", color=title)
    fig.text(.115, .85, "Ollama native MLX · one BF16 request · 128 output tokens reserved",
             fontsize=10, color=muted)

    ax.plot(contexts, managed, color="#205bb0", linestyle="--", marker="D", markersize=4,
            label="Active + reusable replay")
    ax.plot(contexts, measured, color="#007c77", marker="o", markersize=4.5, linewidth=2,
            label="Measured runner peak")
    ax.axhline(BUDGET_MIB, color=muted, linewidth=1, linestyle=":")
    ax.annotate("1 GiB budget", (contexts[-1], BUDGET_MIB), xytext=(0, 6),
                textcoords="offset points", ha="right", color=muted, fontsize=9)
    ax.set_xticks(contexts, [f"{value:,}" for value in contexts])
    ax.set_xlabel("Total context (tokens)", color=muted, labelpad=9)
    ax.set_ylabel("Memory (MiB)", color=muted)
    ax.set_ylim(900, 1200)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.tick_params(colors=muted, labelsize=9, length=0, pad=7)
    ax.grid(axis="y", color="#dce4ee")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bcc8d6")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), frameon=False, ncol=2,
              labelcolor=title, fontsize=9, borderaxespad=0)
    fig.savefig(HERE / "smollm2-budget.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
