"""Parity and residual plots."""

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
