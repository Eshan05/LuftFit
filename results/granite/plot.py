"""Render the Granite charts from the saved forecast and public readings."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


HERE = Path(__file__).resolve().parent
GIB = 1 << 30
BLUE = "#205bb0"
PURPLE = "#753e9e"
TEAL = "#007c77"
INK = "#182136"
MUTED = "#495971"


def chart(title, subtitle, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    fig.subplots_adjust(left=0.105, right=0.96, bottom=0.16, top=0.73)
    fig.text(0.105, 0.93, title, color=INK, fontsize=17, weight="bold")
    fig.text(0.105, 0.865, subtitle, color=MUTED, fontsize=10)
    ax.set_xlabel(xlabel, color=MUTED, labelpad=10)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.tick_params(colors=MUTED, length=0, pad=7)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#bcc8d6")
    ax.grid(axis="y", color="#dce4ee")
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, ax, name):
    legend = ax.legend(
        loc="lower left", bbox_to_anchor=(0, 1.03), ncols=len(ax.get_legend_handles_labels()[1]),
        frameon=False, borderaxespad=0, handlelength=2.4, columnspacing=1.5,
        labelcolor=INK, fontsize=9,
    )
    legend.set_in_layout(False)
    fig.savefig(HERE / name, dpi=180)
    plt.close(fig)


def plot_prefill(forecast):
    fig, ax = chart(
        "Granite 4.2 8B prefill memory",
        "MLX-LM 0.32.2 · IBM 4-bit MLX weights · one cold request",
        f"Total context, including {forecast['output_tokens_reserved']} output tokens",
        "Modeled active memory (GiB)",
    )
    contexts = sorted(map(int, forecast["cases"]))
    weights = forecast["weights"]["Q4 MLX"]["weights_bytes"]
    for case, label, color, style, marker in (
        ("bf16-step2048", "BF16 KV · 2,048-token chunks", BLUE, "-", "o"),
        ("4-step2048", "4-bit KV · 2,048-token chunks", PURPLE, "--", "s"),
        ("4-step512", "4-bit KV · 512-token chunks", TEAL, "-", "D"),
    ):
        values = [
            (weights + forecast["cases"][str(n)][case]["prefill_increment_scenario_bytes"]) / GIB
            for n in contexts
        ]
        ax.plot(contexts, values, label=label, color=color, linestyle=style,
                marker=marker, markersize=4.5, linewidth=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(contexts, [f"{n // 1024}K" for n in contexts])
    ax.minorticks_off()
    ax.set_ylim(0, 30)
    ax.yaxis.set_major_locator(MultipleLocator(5))
    save(fig, ax, "prefill.png")


def plot_vram(forecast, report):
    fig, ax = chart(
        "Granite 4.2 8B on an RTX 3080 Ti",
        "llama.cpp · IBM Q6_K GGUF · FP16 KV · one slot",
        "Configured context",
        "Device memory (GiB)",
    )
    runs = report["runs"]
    contexts = [row["context"] for row in runs]
    weights = forecast["gguf_file_bytes"]["Q6_K"]
    kv_row = forecast["cases"][str(contexts[0])]["bf16-step2048"]["bf16_per_token_bytes"]
    floor = [(weights + context * kv_row) / GIB for context in contexts]
    positions = list(range(len(runs)))
    width = 0.28
    ax.bar([x - width / 2 for x in positions], floor, width, color=BLUE,
           label="GGUF file size + KV estimate")
    for x, row, estimate in zip(positions, runs, floor, strict=True):
        reported_mib = row["reported_device_memory_mib"]
        if reported_mib is None:
            ax.text(x + width * 0.75, 6, "Out of\nmemory", ha="left", va="center",
                    color="#a3322b", weight="bold", fontsize=10)
            continue
        reported = reported_mib / 1024
        ax.bar(x + width / 2, reported, width, color=TEAL,
               label="Reported VRAM" if x == 0 else None)
        delta = (estimate / reported - 1) * 100
        ax.text(x, reported + 0.22, f"{delta:+.2f}% vs. report",
                ha="center", va="bottom", color=INK, fontsize=9)
    capacity = report["nominal_vram_mib"] / 1024
    ax.axhline(capacity, color=MUTED, linewidth=1, linestyle="--")
    ax.text(-0.44, capacity + 0.15, f"{capacity:g} GiB nominal VRAM", color=MUTED, fontsize=9)
    ax.set_xlim(-0.50, len(runs) - 0.35)
    ax.set_ylim(0, 13.4)
    ax.set_xticks(positions, [f"{n // 1024}K" for n in contexts])
    ax.yaxis.set_major_locator(MultipleLocator(3))
    save(fig, ax, "reported-vram.png")


if __name__ == "__main__":
    forecast = json.loads((HERE / "forecast.json").read_text())
    reports = json.loads((HERE / "reports.json").read_text())
    plot_prefill(forecast)
    plot_vram(forecast, reports["rtx_3080_ti_12g_q6k_fp16_kv"])
