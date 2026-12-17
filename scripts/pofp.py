#!/usr/bin/env python3
"""Create the figures referenced in posts/pofp.md.

Style follows posts/visual_proof_of_bayesian_updating.ipynb:
simple fill_between panels on a white background.  No credible-interval
shading; dotted vertical lines mark prior and posterior means only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import beta

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "posts" / "figures" / "pofp"

# name, label, alpha, beta, prior-panel cap,
# caps for the update row: (prior, likelihood, posterior)
SCENARIOS = [
    ("missile", "Missile button", 0.001, 0.001, 0.25, (0.25, 1.0, 0.25)),
    ("irregular", "Irregular object", 1.0, 1.0, 1.05, (1.05, 1.0, 2.1)),
    ("coin", "Normal coin", 50.0, 50.0, 8.5, (8.5, 1.0, 8.5)),
]

THETA = np.linspace(0.001, 0.999, 2000)
BLUE = "#4C78A8"
GREY = "#555555"


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def draw(ax: plt.Axes, values: np.ndarray, cap: float, mean: float | None = None,
         ylabel: str = "") -> None:
    ax.fill_between(THETA, np.minimum(values, cap), color=BLUE, alpha=0.45)
    if mean is not None:
        ax.axvline(mean, color=GREY, linestyle=":", linewidth=1.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, cap)
    ax.set_xlabel(r"$\theta$")
    if ylabel:
        ax.set_ylabel(ylabel)


def plot_prior(a: float, b: float, label: str, cap: float, out: Path) -> None:
    fig = plt.figure(figsize=(3.2, 3.0))
    ax = fig.add_subplot(1, 1, 1)
    draw(ax, beta.pdf(THETA, a, b), cap,
         mean=a / (a + b), ylabel="density")
    ax.set_title(rf"{label}" + "\n" + rf"$\theta \sim Beta({a:g},{b:g})$")
    fig.tight_layout()
    save(fig, out)


def plot_update_figure(label: str, a: float, b: float, caps: tuple[float, float, float],
                       out: Path) -> None:
    """One 1x3 prior / likelihood / posterior row, like the notebook figures."""
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.0))
    likelihood = THETA  # P(red | theta) = theta; not a PDF over theta

    prior = beta.pdf(THETA, a, b)
    posterior = beta.pdf(THETA, a + 1, b)
    prior_mean = a / (a + b)
    post_mean = (a + 1) / (a + b + 1)

    panels = [
        (prior, prior_mean, rf"$Beta({a:g},{b:g})$", caps[0], "Prior"),
        (likelihood, None, r"$p(\mathrm{red}\mid\theta)=\theta$", caps[1], "Likelihood"),
        (posterior, post_mean, rf"$Beta({a + 1:g},{b:g})$", caps[2], "Posterior"),
    ]

    for col, (values, mean, subtitle, cap, title) in enumerate(panels):
        ax = axes[col]
        draw(ax, values, cap, mean=mean,
             ylabel="density" if col == 0 else "")
        ax.set_title(title)
        ax.text(0.97, 0.94, subtitle, transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=GREY)

    fig.suptitle(label, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({"savefig.dpi": 180, "font.size": 11})

    for name, label, a, b, prior_cap, caps in SCENARIOS:
        plot_prior(a, b, label, prior_cap, out_dir / f"prior_{name}.png")
        plot_update_figure(label, a, b, caps, out_dir / f"update_{name}.png")

    for path in sorted(out_dir.glob("*.png")):
        print(path.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
