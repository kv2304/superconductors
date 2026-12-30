"""Parity, residual, headline, and calibration plots."""

import matplotlib.pyplot as plt

from superconductors.validation.class_out import family

STYLES = {"other": ("other", "C0"), "cuprate": ("cuprates", "C1"), "iron": ("iron-based", "C2")}


def parity_and_residuals(predictions, title):
    """Return a figure of predicted against measured Tc, and the residuals."""
    families = predictions["formula"].map(family)
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for name, (label, color) in STYLES.items():
        part = predictions[families == name]
        if len(part):
            left.plot(part["measured"], part["predicted"], ".", color=color, markersize=3, alpha=0.4, label=label)
            right.plot(part["predicted"], part["measured"] - part["predicted"], ".",
                       color=color, markersize=3, alpha=0.4)
    top = predictions[["measured", "predicted"]].max().max()
    left.plot([0, top], [0, top], "k--", linewidth=1)
    right.axhline(0, color="k", linestyle="--", linewidth=1)
    left.set(xlabel="measured $T_c$ / K", ylabel="predicted $T_c$ / K")
    right.set(xlabel="predicted $T_c$ / K", ylabel="measured − predicted / K")
    left.legend(markerscale=4)
    fig.suptitle(title)
    return fig


def unseen_families(panels):
    """Return a figure of predicted against measured Tc, one panel for each title and its predictions."""
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 3.9), sharex=True, sharey=True, layout="constrained")
    top = max(predictions[["measured", "predicted"]].max().max() for predictions in panels.values()) + 3
    for ax, (title, predictions) in zip(axes, panels.items()):
        families = predictions["formula"].map(family)
        for name, (label, color) in STYLES.items():
            part = predictions[families == name]
            ax.plot(part["measured"], part["predicted"], ".", color=color, markersize=3, alpha=0.4, label=label)
        ax.plot([0, top], [0, top], "k--", linewidth=1, label="perfect prediction")
        error = (predictions["predicted"] - predictions["measured"]).abs().mean()
        ax.set_title(f"{title}\nerror {error:.1f} K", fontsize=11)
        ax.set(xlabel="measured $T_c$ / K", xlim=(0, top), ylim=(0, top), aspect="equal")
    axes[0].set_ylabel("predicted $T_c$ / K")
    axes[-1].legend(markerscale=4, loc="upper left")
    return fig


def headline(scores, intervals, model="xgboost", level=0.9):
    """Return a figure of the error and the interval coverage of every model on each split."""
    splits = list(scores["split"].unique())
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, table, value in ((left, scores, "mae_K"), (right, intervals, "coverage")):
        for i, split in enumerate(splits):
            here = table[table["split"] == split].set_index("model")
            others = here[value].drop(model)
            ax.plot([i - 0.12] * len(others), others, "o", color="0.65", markersize=6, label="other models" if i == 0 else None)
            row = here.loc[model]
            ends = [[row[value] - row[f"{value}_low"]], [row[f"{value}_high"] - row[value]]]
            ax.errorbar(i + 0.12, row[value], ends, fmt="o", color="C0", capsize=3, markersize=8,
                        label=f"{model}, 95% interval" if i == 0 else None)
        ax.set_xticks(range(len(splits)), splits)
        ax.set_xlim(-0.5, len(splits) - 0.5)
        ax.set_ylim(bottom=0)
    average = scores.groupby("split")["average_mae_K"].first()
    for i, split in enumerate(splits):
        left.plot([i - 0.3, i + 0.3], [average[split]] * 2, "k--", linewidth=1, label="guessing the average" if i == 0 else None)
    right.axhline(level, color="k", linestyle="--", linewidth=1, label=f"target, {level:.0%}")
    left.set_ylabel("mean absolute error / K")
    right.set_ylabel("share of measured $T_c$ inside the interval")
    right.set_ylim(0, 1.05)
    left.legend(loc="upper left")
    right.legend(loc="lower left")
    return fig


def calibration_curve(curves, model="xgboost"):
    """Return a figure of the share of measured Tc inside the interval against the level asked for."""
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="target")
    for split, part in curves[curves["model"] == model].groupby("split", sort=False):
        ax.plot(part["level"], part["coverage"], "o-", markersize=4, label=split)
    ax.set(xlabel="confidence level", ylabel="share of measured $T_c$ inside the interval", title=model)
    ax.legend()
    return fig
