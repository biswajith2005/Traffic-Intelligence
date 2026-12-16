"""Plots for validation severity reports."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from .congestion_severity import CLASSES


def plot_reports(output, scores, checks, matrices, traces, times, sensor_ids):
    def save(fig, name):
        fig.savefig(output / f"{name}.png", dpi=150)
        plt.close(fig)

    for metric, title in (("macro_f1", "Macro F1"), ("high_recall", "High congestion recall")):
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        bars = ax.barh(scores.model, scores[metric], color=["#97a5b2"]+["#267581"]*4+["#493998"])
        ax.bar_label(bars, fmt="%.3f", padding=4)
        ax.set(xlim=(0, 1), title=f"{title} | full validation")
        ax.invert_yaxis()
        save(fig, metric)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    for ax, name in zip(axes.flat, scores.model):
        rows = [r for r in matrices if r["model"] == name and r["group"] == "all"
                and r["minutes"] == 0 and r["requested_pct"] == 0]
        counts = np.array([[r[label] for label in CLASSES] for r in rows])
        rates = counts / np.array([sum(r[k] for k in (*CLASSES, "Invalid")) for r in rows])[:, None]
        ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
        for (i, j), n in np.ndenumerate(counts):
            ax.text(j, i, f"{n:,}\n{rates[i,j]:.1%}", ha="center", va="center", fontsize=9,
                    color="white" if rates[i,j] > .55 else "#173048")
        ax.set_xticks(range(3), CLASSES)
        ax.set_yticks(range(3), CLASSES)
        ax.set_title(name)
    fig.suptitle("Validation counts and row percentages | actual rows, predicted columns")
    save(fig, "confusion_matrices")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained", sharex=True)
    for j, group in enumerate(("all", "visible", "hidden")):
        for i, metric in enumerate(("macro_f1", "high_recall")):
            ax = axes[i, j]
            for name, rows in checks[checks.group == group].groupby("model"):
                x = 100*rows.hidden_sensors / (rows.visible_sensors + rows.hidden_sensors)
                ax.plot(x, rows[metric], "o-", label=name)
            ax.set(ylim=(0, 1), xticks=[0, 25, 50, 75, 100])
            ax.grid(alpha=.2)
        axes[0, j].set_title(group.capitalize()+" locations")
        axes[1, j].set_xlabel("Hidden locations (%)")
    axes[0, 0].set_ylabel("Macro F1")
    axes[1, 0].set_ylabel("High recall")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Preliminary validation | one mask per level, Historical Average at 100%")
    save(fig, "missing_sensors")

    fig, axes = plt.subplots(3, 1, figsize=(13, 8), layout="constrained")
    colors = ["#dee4ec", "#2b887c", "#efb755", "#b63446"]
    for j, ax in enumerate(axes):
        ax.imshow(np.stack([values[:, j] for values in traces.values()]),
                  aspect="auto", interpolation="nearest", cmap=ListedColormap(colors), vmin=-1, vmax=2)
        ax.set_yticks(range(len(traces)), traces.keys())
        ax.set_xticks(np.arange(0, len(times), 36), [str(t)[11:16] for t in times[::36]])
        ax.set_title(f"Sensor {sensor_ids[j]}", loc="left")
    axes[0].legend(handles=[Patch(color=c, label=n) for c,n in zip(colors, ("Unknown", *CLASSES))],
                   loc="lower right", bbox_to_anchor=(1, 1), ncol=4)
    fig.suptitle(f"30-minute severity forecasts | target times {str(times[0])[:10]} to {str(times[-1])[:10]}")
    save(fig, "timelines")
