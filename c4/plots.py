"""Optional matplotlib figures.  If matplotlib is not installed, `available()` is
False and every plotting function returns None, so the core code has no plotting
dependency."""
from __future__ import annotations

import os
from typing import Dict, Optional, Sequence

try:  # pragma: no cover - depends on the environment
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # pragma: no cover
    plt = None


def available() -> bool:
    return plt is not None


def _save(fig, out_dir: str, name: str) -> str:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def belief_curves(curves: Dict[str, Sequence[float]], out_dir: str, name: str = "belief_curves.png") -> Optional[str]:
    """Mean posterior of the true type vs number of opponent moves, one line per type."""
    if plt is None:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, ys in curves.items():
        ax.plot(range(1, len(ys) + 1), ys, marker="o", ms=3, label=label)
    ax.axhline(0.2, color="grey", ls=":", lw=1)  # the uniform prior over five types
    ax.set_xlabel("opponent moves observed")
    ax.set_ylabel("mean P(true type)")
    ax.set_ylim(0, 1.02)
    ax.set_title("How quickly the opponent is identified")
    ax.legend(title="true type")
    return _save(fig, out_dir, name)


def confusion_heatmap(counts: Dict[str, Dict[str, float]], out_dir: str, title: str, name: str) -> Optional[str]:
    """Row-normalised confusion matrix (rows = true type, columns = top guess)."""
    if plt is None:
        return None
    labels = list(counts)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    mat = []
    for t in labels:
        total = sum(counts[t].values()) or 1
        mat.append([counts[t][g] / total for g in labels])
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{mat[i][j]:.2f}", ha="center", va="center",
                    color="white" if mat[i][j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("top guess")
    ax.set_ylabel("true type")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return _save(fig, out_dir, name)
