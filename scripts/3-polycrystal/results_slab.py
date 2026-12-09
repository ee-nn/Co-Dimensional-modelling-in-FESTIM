"""Parallel-slab results for the Harrison diffusion regimes.

Writes ``diffusion_regimes.csv`` and ``diffusion_regimes.pdf`` for the uptake sweep.
Writes ``parallel_slab_fields.npz`` and ``parallel_slab_fields.pdf`` for the snapshots.
Use ``--slabs`` for the sweep alone or ``--slab-fields`` for the concentration panels.
Use ``--plot`` to redraw the selected figures from saved data.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd
from common import *
from matplotlib.collections import LineCollection
from model_slabs import (
    D_LATTICE,
    DELTA,
    DIFFUSIVITY_RATIO,
    REGIME_LIMITS,
    SPACING,
    SWEEP_LENGTHS,
    analytical_uptake,
    build,
    simulate_uptake,
)

HERE = pathlib.Path(__file__).resolve().parent
SLAB_RESULTS = "diffusion_regimes"
SLAB_FIELDS = "parallel_slab_fields"
# Each row gives the lattice diffusion length, plotted depth limit, and depth unit.
SLAB_FIELD_CASES = {
    "A": (4 * SPACING, 12, "µm"),
    "B": (10 * DELTA, 1, "µm"),
    "C": (0.025 * DELTA, 8, "nm"),
}


def run_slabs():
    rows = []
    for length in SWEEP_LENGTHS:
        resolved = simulate_uptake(length, DIFFUSIVITY_RATIO, resolved=True)
        codim = simulate_uptake(length, DIFFUSIVITY_RATIO, resolved=False)
        rows.append(
            {
                "length_m": length,
                "time_s": length**2 / D_LATTICE,
                "uptake_resolved": resolved,
                "uptake_codim": codim,
            }
        )
        print(
            f"ell/delta={length / DELTA:.4g}, normalized uptake "
            f"{resolved:.4g} resolved, {codim:.4g} codim",
            flush=True,
        )
    pd.DataFrame(rows).to_csv(HERE / f"{SLAB_RESULTS}.csv", index=False)
    plot_slabs()


def plot_slabs():
    """Plot the diffusivity inferred by matching uptake to a homogeneous half-space."""
    path = HERE / f"{SLAB_RESULTS}.csv"
    if not path.is_file():
        raise SystemExit(
            f"Missing {path.name}. Run results_slab.py --slabs to generate it."
        )
    df = pd.read_csv(path)
    if not {"length_m", "uptake_codim"} <= set(df.columns):
        raise SystemExit(
            f"Run results_slab.py --slabs to regenerate {path.name} for the time sweep."
        )
    df = df.sort_values("length_m")
    fig, ax = plt.subplots(figsize=(COL1, 2.8))
    # At fixed time and surface concentration, half-space uptake scales as sqrt(D).

    for shorter, longer in (("C", "B"), ("B", "A")):
        start = REGIME_LIMITS[shorter][1] / SPACING
        stop = REGIME_LIMITS[longer][0] / SPACING
        ax.axvspan(start, stop, color="0.94", zorder=0)
        ax.text(
            np.sqrt(start * stop),
            0.06,
            longer + shorter,
            transform=ax.get_xaxis_transform(),
            ha="center",
            color="0.35",
        )

    references = (
        ("C", PALETTE[2], r"C (independent), $\ell\leq 0.1\delta$"),
        (
            "B",
            PALETTE[1],
            r"B (Whipple), $5\delta\leq\ell\leq 0.33L$",
        ),
        ("A", PALETTE[0], r"A (Hart), $\ell\geq 2.5L$"),
    )
    for regime, colour, label in references:
        lower, upper = REGIME_LIMITS[regime]
        lengths = np.geomspace(
            max(lower, df.length_m.min()), min(upper, df.length_m.max()), 80
        )
        uptake = np.array(
            [analytical_uptake(regime, length, DIFFUSIVITY_RATIO) for length in lengths]
        )
        ax.loglog(
            lengths / SPACING,
            uptake**2,
            color=colour,
            label=label,
        )

    ax.plot(
        df.length_m / SPACING,
        df.uptake_codim**2,
        linestyle="none",
        marker="o",
        color="0.15",
        ms=2.7,
        mfc="none",
        mew=0.85,
        label="Co-dimensional",
    )
    scale = SPACING / DELTA
    top = ax.secondary_xaxis(
        "top", functions=(lambda value: value * scale, lambda value: value / scale)
    )
    top.set_xlabel(r"$\ell/\delta$")
    ax.set_xlabel(r"$\ell/L=\sqrt{D_\mathrm{L}t}/L$")
    ax.set_ylabel(r"Uptake-equivalent diffusivity $D_\mathrm{uptake}/D_\mathrm{L}$")
    ticks = [4, 10, 20, 50, 100]
    ax.set_yticks(ticks, labels=ticks)
    ax.tick_params(axis="y", which="minor", labelleft=False)
    ax.legend(
        loc="upper left",
        title=rf"$D_\mathrm{{gb}}/D_\mathrm{{L}}={DIFFUSIVITY_RATIO:g}$",
        title_fontsize=8,
    )
    fig.tight_layout()
    savefig(fig, __file__, SLAB_RESULTS)


def run_slab_fields():
    snapshots = {}
    for regime, (length, _, _) in SLAB_FIELD_CASES.items():
        model = build(length, DIFFUSIVITY_RATIO, resolved=False)
        model.initialise()
        model.run()
        bulk, boundary = model.exports
        concentration = get(bulk.field, bulk.volume)
        coords, triangles = cells(concentration)
        boundary_coords, inventory = sorted_line(get(boundary.field, boundary.volume))
        snapshots[f"{regime}_depth"] = length * coords[:, 0]
        snapshots[f"{regime}_offset"] = (length * coords[:, 1] + DELTA / 2) / SPACING
        snapshots[f"{regime}_triangles"] = triangles
        snapshots[f"{regime}_bulk"] = concentration.x.array.copy()
        snapshots[f"{regime}_boundary_depth"] = length * boundary_coords[:, 0]
        snapshots[f"{regime}_boundary"] = inventory / (DELTA / (2 * length))
    np.savez_compressed(HERE / f"{SLAB_FIELDS}.npz", **snapshots)
    plot_slab_fields()


def plot_slab_fields():
    """Mirror the half-cell and repeat it to show three equally spaced boundaries."""
    path = HERE / f"{SLAB_FIELDS}.npz"
    if not path.is_file():
        raise SystemExit(
            f"Missing {path.name}. Run results_slab.py --slab-fields to generate it."
        )

    levels = np.linspace(0, 1, 11)
    norm = plt.Normalize(0, 1)
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 2.7), layout="constrained")
    with np.load(path) as snapshots:
        for panel, (regime, (_, depth_limit, unit)), ax in zip(
            "abc", SLAB_FIELD_CASES.items(), axes
        ):
            unit_m = 1e-6 if unit == "µm" else 1e-9
            depth = snapshots[f"{regime}_depth"] / unit_m
            offset = snapshots[f"{regime}_offset"]
            triangles = snapshots[f"{regime}_triangles"]
            bulk = np.clip(snapshots[f"{regime}_bulk"], 0, 1)
            boundary_depth = snapshots[f"{regime}_boundary_depth"] / unit_m
            boundary_values = np.clip(snapshots[f"{regime}_boundary"], 0, 1)
            for centre in (0.5, 1.5, 2.5):
                for side in (-1, 1):
                    ax.tricontourf(
                        centre + side * offset,
                        depth,
                        triangles,
                        bulk,
                        levels=levels,
                        cmap=cmap,
                        norm=norm,
                    )
                points = np.column_stack(
                    (np.full_like(boundary_depth, centre), boundary_depth)
                )
                segments = np.stack((points[:-1], points[1:]), axis=1)
                ax.add_collection(
                    LineCollection(segments, colors="white", lw=2.2, capstyle="round")
                )
                ax.add_collection(
                    LineCollection(
                        segments,
                        array=(boundary_values[:-1] + boundary_values[1:]) / 2,
                        cmap=cmap,
                        norm=norm,
                        lw=1.3,
                        capstyle="round",
                    )
                )
            ax.set_xlim(0, 3)
            ax.set_ylim(depth_limit, 0)
            ax.set_xticks([0, 1, 2, 3])
            ax.set_yticks(np.linspace(0, depth_limit, 5))
            ax.yaxis.set_major_formatter("{x:g}")
            ax.set_xlabel(r"$x/L$")
            ax.set_ylabel(f"Depth ({unit})")
            ax.set_title(f"({panel}) Type {regime}", loc="left")
            ax.axhline(0, color="0.25", lw=0.6, clip_on=False)

    fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axes,
        shrink=0.9,
        ticks=[0, 0.5, 1],
        label="Concentration / loaded-face value",
    )
    savefig(fig, __file__, SLAB_FIELDS)


if __name__ == "__main__":
    plot_only = "--plot" in sys.argv
    if "--slab-fields" in sys.argv:
        plot_slab_fields() if plot_only else run_slab_fields()
    else:
        plot_slabs() if plot_only else run_slabs()
        if "--slabs" not in sys.argv:
            plot_slab_fields() if plot_only else run_slab_fields()
