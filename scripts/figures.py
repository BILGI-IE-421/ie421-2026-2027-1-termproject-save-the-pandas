"""
figures.py

Produces every figure used on the site and saves it to visuals/.

    Static (PNG)
      fig1_rq1_income_groups.png            RQ1  comparison   deaths and damage by GDP group
      fig2_rq2_magnitude_human_losses.png   RQ2  relationship heatmap of human and economic losses by magnitude and tsunami association
      fig3_trend_tsunami_share.png          RQ2  trend        yearly share of M6.5+ quakes with a tsunami
      fig4_rq3_damage_per_death.png         RQ3  distribution damage per reported death, poorer vs richer
      
    Interactive (HTML)
      fig5_interactive_rq3_deaths_vs_damage.html RQ3  deaths vs damage with tsunami filter and magnitude slider
    Advanced (HTML)
      fig6_map_damage_per_death.html             RQ1-3 world map: damage per death by country + epicentres

The shared helpers (data loading, groups, bootstrap intervals) also live here.
The EDA notebook (scripts/eda.ipynb) imports them, so the notebook and the
site figures are built from exactly the same code and the same numbers.

Run from the repository root (or anywhere inside the repository):
    python scripts/figures.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MultipleLocator, NullFormatter
from matplotlib.colors import LogNorm, LinearSegmentedColormap
import plotly.graph_objects as go
import plotly.io as pio


# --------------------------------------------------
# 1. PATHS AND CONSTANTS
# --------------------------------------------------

def _find_root():
    """Walk up from this file (or from the current folder, e.g. in a notebook) to the
    folder that holds both scripts/ and data/."""
    try:
        start = Path(__file__).resolve().parent
    except NameError:  # code pasted into a notebook cell
        start = Path.cwd().resolve()
    for folder in [start, *start.parents]:
        if (folder / "scripts").is_dir() and (folder / "data").is_dir():
            return folder
    raise FileNotFoundError("Could not find the repository root (a folder with scripts/ and data/).")


ROOT = _find_root()
DATA_PATH = ROOT / "data" / "cleaned_data.csv"
VISUALS_DIR = ROOT / "visuals"

GDP_COL = "GDP_per_capita_2015USD"
DEATH_COL = "deathsTotal"
DAMAGE_COL = "Total_Damage_2024_USD_Millions"

# Half-unit magnitude bands = "comparable magnitude" in RQ2
MAG_BINS = [0, 6.0, 6.5, 7.0, 7.5, 8.0, 10.0]
MAG_ORDER = ["<6.0", "6.0-6.4", "6.5-6.9", "7.0-7.4", "7.5-7.9", "8.0+"]
GDP_LABELS = ["Q1 (poorest)", "Q2", "Q3", "Q4 (richest)"]

MIN_N = 10  # a band is compared only if both groups have at least this many events

# Colour-blind-safe palette; light -> dark for poorer -> richer
BLUE, ORANGE = "#0072B2", "#E69F00"
BLUES = ["#C6DBEF", "#6BAED6", "#2171B5", "#08306B"]
ORANGES = ["#FDD9A0", "#F5A623", "#D17A00", "#8A4B00"]

SOURCE_NOTE = "Sources: NOAA Significant Earthquakes, World Bank GDP per capita, FRED CPI."

# Interactive and map figures
MAG_COL = "eqMagnitude"
MIN_EVENTS = 3          # map: a country is coloured only with at least this many events
GREY_FEW, GREY_NONE = "#B4B4B4", "#E4E4E4"
# single-hue purple scale (readable with colour-vision deficiency); starts at a visible lavender, not white
PURPLES = [[0.0, "#CBC6E3"], [0.25, "#A39DCC"], [0.5, "#7D6FB5"], [0.75, "#5A3A9A"], [1.0, "#3F007D"]]
# NOAA countries without an ISO3 code in the cleaned data (no World Bank GDP), so they still show on the map
EXTRA_ISO3 = {"TAIWAN": "TWN"}


# --------------------------------------------------
# 2. DATA
# --------------------------------------------------

def load_data(path=DATA_PATH):
    """Read the cleaned data written by scripts/preprocess.py."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Run scripts/download_data.py and "
            "scripts/preprocess.py first."
        )
    return pd.read_csv(path, parse_dates=["date"])


def add_groups(df):
    """Add the derived columns used by the notebook and the figures."""
    df = df.copy()
    df["mag_band"] = pd.cut(df["eqMagnitude"], MAG_BINS, labels=MAG_ORDER, right=False)
    df["decade"] = df["year"] // 10 * 10
    # Income quarters; events without a GDP value stay empty (NaN)
    df["gdp_quartile"] = pd.qcut(df[GDP_COL], 4, labels=GDP_LABELS)
    return df


# --------------------------------------------------
# 3. BOOTSTRAP HELPERS (also imported by the EDA notebook)
# --------------------------------------------------

def median_ci(values, reps=2000, seed=421):
    """Median and 95% bootstrap interval (resampling events with replacement)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(v, (reps, len(v)), replace=True), axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return np.median(v), lo, hi


def spearman_ci(x, y, reps=2000, seed=421):
    """Spearman rho and 95% bootstrap interval."""
    x = pd.Series(np.asarray(x, dtype=float))
    y = pd.Series(np.asarray(y, dtype=float))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(reps):
        k = rng.integers(0, len(x), len(x))
        boots.append(x.iloc[k].reset_index(drop=True).corr(y.iloc[k].reset_index(drop=True), method="spearman"))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return x.corr(y, method="spearman"), lo, hi


def median_diff_ci(a, b, reps=2000, seed=421):
    """Median(a) - median(b) with a 95% bootstrap interval; each group is resampled separately."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    diffs = (np.median(rng.choice(a, (reps, len(a)), replace=True), axis=1)
             - np.median(rng.choice(b, (reps, len(b)), replace=True), axis=1))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return np.median(a) - np.median(b), lo, hi


def spearman_cluster_ci(data, xcol, ycol, cluster="ISO3", reps=2000, seed=421):
    """Spearman rho with a 95% cluster bootstrap: whole countries are resampled, so events
    from the same country stay together."""
    groups = [g for _, g in data.groupby(cluster)]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(reps):
        sample = pd.concat([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        boots.append(sample[xcol].corr(sample[ycol], method="spearman"))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return data[xcol].corr(data[ycol], method="spearman"), lo, hi, len(groups)


# --------------------------------------------------
# 4. FIGURES
# --------------------------------------------------

def _style(ax):
    """Light horizontal grid, no vertical grid, no top/right frame."""
    ax.grid(axis="y", alpha=0.25)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


# Look of figure 1: the seaborn "whitegrid" look, set with plain matplotlib settings
# (applied only inside fig1_rq1, so other plots in the notebook are not affected)
_WHITEGRID = {
    "axes.facecolor": "white", "figure.facecolor": "white",
    "axes.edgecolor": ".8", "axes.linewidth": 1.25,
    "axes.labelcolor": ".15", "text.color": ".15",
    "xtick.color": ".15", "ytick.color": ".15",
    "xtick.bottom": False, "ytick.left": False,
    "axes.grid": True, "grid.color": ".8", "grid.linewidth": 1, "axes.axisbelow": True,
    "font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
}
FIG1_LABELS = ["Q1 (Poorest)", "Q2", "Q3", "Q4 (Richest)"]   # labels shown on the axis


def fig1_rq1(df):
    """RQ1: reported deaths and damage by income group (median, 95% bootstrap interval)."""
    r1 = df[df["gdp_quartile"].notna()]
    panels = [
        (r1[r1[DEATH_COL] > 0], DEATH_COL, BLUES,
         "Median Reported Deaths by GDP Group", "Median Deaths (people)"),
        (r1[r1[DAMAGE_COL] > 0], DAMAGE_COL, ORANGES,
         "Median Reported Economic Damage by GDP Group", "Median Damage (million 2024 USD)"),
    ]

    with plt.rc_context(_WHITEGRID):
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        for ax, (data, col, colors, title, ylabel) in zip(axes, panels):
            stats = []
            for q in GDP_LABELS:
                values = data.loc[data["gdp_quartile"] == q, col]
                m, lo, hi = median_ci(values)
                stats.append((m, lo, hi, len(values)))
            med, lo, hi, n = (np.array(x) for x in zip(*stats))

            x = np.arange(len(GDP_LABELS))
            ax.bar(x, med, color=colors, edgecolor="black", linewidth=0.7,
                   yerr=[med - lo, hi - med], capsize=5, error_kw={"elinewidth": 1.2})
            for i in x:  # median written above the whisker
                ax.text(i, hi[i] + hi.max() * 0.02, f"{med[i]:.1f}",
                        ha="center", va="bottom", fontsize=10, fontweight="bold")

            ax.set_xticks(x, [f"{q}\n(n={int(k)})" for q, k in zip(FIG1_LABELS, n)])
            ax.set_ylim(0, hi.max() * 1.15)
            ax.set_title(title, fontsize=13, fontweight="bold")
            ax.set_xlabel("GDP per Capita Group")
            ax.set_ylabel(ylabel)
            ax.grid(False, axis="x")                 # no vertical grid lines
            ax.grid(axis="y", alpha=0.25)

        fig.suptitle(
            "Higher GDP Groups Show Fewer Reported Deaths but Greater Economic Damage",
            fontsize=15, fontweight="bold", y=1.02
        )
        # 1. Human toll explanation
        fig.text(
    0.02, 0.20,
    "Reported death counts represent the figures available in the earthquake database and may not capture "
    "the full human toll of every event. These figures should be interpreted with caution and do not reflect "
    "the broader human suffering or long-term consequences experienced by affected communities.",
    ha="left", va="top", fontsize=8.2, wrap=True
)

# 2. Notes and sources
        fig.text(
    0.02, 0.15,
    "Note: Bars represent median values. Whiskers indicate 95% bootstrap confidence intervals of the median. "
    "Only earthquake events with available reported values and World Bank GDP data are included. "
    "n represents the number of events in each GDP group.",
    ha="left", va="top", fontsize=8.2, wrap=True
)

# 3. Sample size explanation (added at the end)
        fig.text(
    0.02, 0.12,
    "Median Reported Deaths by GDP Group (n = 1,071): Includes earthquakes for which the reported "
    "number of deaths is greater than zero.\n"
    "Median Reported Economic Damage by GDP Group (n = 525): Includes earthquakes for which the "
    "reported value of economic damage is greater than zero.\n"
    "The use of different sample sizes was adopted because it allows us to include all available "
    "valid observations for each analysis, rather than excluding an earthquake simply because data "
    "for the other outcome are missing.\n"
    "Sources: NOAA Significant Earthquakes, World Bank GDP per Capita, and FRED CPI. "
    "Economic damage values are adjusted to 2024 USD.",
    ha="left", va="top", fontsize=8.2, wrap=True
)

        fig.subplots_adjust(
    left=0.07,
    right=0.98,
    top=0.84,
    bottom=0.38,
    wspace=0.28
)

    return fig


DEATH_COL = "deathsTotal"
DAMAGE_COL = "Total_Damage_2024_USD_Millions"
ROWS = [(1, "Tsunami-associated"), (0, "No recorded tsunami")]
MIN_N = 10

CB_HUMAN_CMAP = LinearSegmentedColormap.from_list(
    "cb_human_losses", ["#EBF3FA", "#9ECAE1", "#3182BD", "#084594"]
)
CB_ECONOMIC_CMAP = LinearSegmentedColormap.from_list(
    "cb_economic_losses", ["#FFF5EB", "#FDD0A2", "#E6550D", "#8C2D04"]
)


def _counts(df, col, edges):
    d = df[df["tsunami"].isin([0, 1]) & (df[col] > 0)].copy()
    labels = [f"{a:.1f}-{b:.1f}" for a, b in zip(edges[:-1], edges[1:])]
    d["band"] = pd.cut(d["eqMagnitude"], edges, labels=labels, right=False)
    return d, labels


def _full_edges():
    e = list(np.round(np.arange(5.5, 9.51, 0.5), 1))
    e[-1] += 0.001
    return e


def cell_counts(df, col):
    d, labels = _counts(df, col, _full_edges())
    n = d.groupby(["band", "tsunami"], observed=False).size().unstack(fill_value=0)
    return n.reindex(index=labels, columns=[0, 1], fill_value=0), labels


def cell_table(df, col, labels_to_show):
    lo, hi = float(labels_to_show[0].split("-")[0]), float(labels_to_show[-1].split("-")[1])
    edges = list(np.round(np.arange(lo, hi + 0.01, 0.5), 1))
    edges[-1] += 0.001
    d, labels = _counts(df, col, edges)
    med = np.full((2, len(labels)), np.nan)
    n = np.zeros((2, len(labels)), dtype=int)
    for i, (flag, _) in enumerate(ROWS):
        for j, b in enumerate(labels):
            v = d.loc[(d["tsunami"] == flag) & (d["band"] == b), col]
            n[i, j] = len(v)
            if len(v):
                med[i, j] = v.median()
    return med, n, labels


def fig2_rq2_relationship(df):
    panels = [
        (DEATH_COL, "A. Human losses", CB_HUMAN_CMAP,
         "Median reported deaths (people; log scale)"),
        (DAMAGE_COL, "B. Economic losses", CB_ECONOMIC_CMAP,
         "Median reported damage (million 2024 USD; log scale)")
    ]

    panel_counts = {col: cell_counts(df, col)[0] for col, *_ in panels}
    all_labels = cell_counts(df, DEATH_COL)[1]
    shown = [
        band for band in all_labels
        if any(
            counts.loc[band, 0] >= MIN_N or counts.loc[band, 1] >= MIN_N
            for counts in panel_counts.values()
        )
    ]

    fig, axes = plt.subplots(1, 2, figsize=(21, 7.6))
    higher = []

    for idx, (ax, (col, title, cmap, cbar_label)) in enumerate(zip(axes, panels)):
        med, n, labels = cell_table(df, col, shown)

        cell_ok = (n >= MIN_N) & np.isfinite(med)
        displayed = med[cell_ok]
        if len(displayed) == 0:
            raise ValueError(f"No {col} cells meet the minimum sample size of {MIN_N}.")

        vmin, vmax = float(displayed.min()), float(displayed.max())
        if vmin == vmax:
            vmin, vmax = vmin * 0.95, vmax * 1.05
        norm = LogNorm(vmin=max(vmin, 1e-12), vmax=max(vmax, vmin * 1.001))

        visible = np.where(cell_ok, med, np.nan)
        im = ax.imshow(
            np.ma.masked_invalid(visible),
            cmap=cmap, norm=norm, aspect="auto",
            interpolation="none"
        )

        paired = (n[0] >= MIN_N) & (n[1] >= MIN_N)
        comparable_count = int(paired.sum())
        higher_count = int(
            ((med[0] > med[1]) & paired &
             np.isfinite(med[0]) & np.isfinite(med[1])).sum()
        )
        higher.append((higher_count, comparable_count))

        for j in range(len(labels)):
            for i in range(2):
                ax.add_patch(plt.Rectangle(
                    (j - 0.5, i - 0.5), 1, 1,
                    fill=False, edgecolor="white", linewidth=1.8
                ))
                if cell_ok[i, j]:
                    text_color = "white" if norm(med[i, j]) > 0.55 else "#1F2421"
                    ax.text(
                        j, i - 0.11, f"{med[i, j]:,.0f}",
                        ha="center", va="center",
                        fontsize=10.5, fontweight="bold", color=text_color
                    )
                    ax.text(
                        j, i + 0.19, f"n={n[i, j]}",
                        ha="center", va="center",
                        fontsize=8.5, color=text_color
                    )
                else:
                    ax.add_patch(plt.Rectangle(
                        (j - 0.5, i - 0.5), 1, 1,
                        facecolor="#F2F2F2", edgecolor="#C8C8C8",
                        linewidth=0.7, hatch="////"
                    ))
                    ax.text(
                        j, i, f"n={n[i, j]}",
                        ha="center", va="center",
                        fontsize=8.5, fontweight="bold", color="#4A4A4A"
                    )

        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_ylim(1.5, -0.5)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(
            [b.replace("-", "–") for b in labels],
            rotation=45, ha="right", rotation_mode="anchor",
            fontsize=9
        )
        ax.set_yticks(range(2))
        if idx == 0:
            ax.set_yticklabels(
                ["Tsunami-associated", "No recorded tsunami\nassociation"],
                fontsize=9.5
            )
        else:
            ax.set_yticklabels(
                ["Tsunami-associated", "No recorded tsunami\nassociation"],
                fontsize=9.5
            )
        ax.set_xlabel("Earthquake magnitude band", fontsize=10, labelpad=10)
        ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=12)
        ax.tick_params(axis="both", length=0, pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)

        cb = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.025)
        cb.set_label(cbar_label, fontsize=9, labelpad=9)
        cb.ax.tick_params(labelsize=8, length=0)
        cb.outline.set_visible(False)

    (hd, kd), (hm, km) = higher

    fig.suptitle(
        "Same Magnitude, Mixed Outcomes: Tsunami Links Don't Always Mean Higher Losses",
        fontsize=16, fontweight="bold", x=0.5, y=0.97
    )
    fig.text(
    0.5, 0.915,
    f"The tsunami-associated group has the higher median in {hd} of {kd} comparable bands "
    f"for deaths and {hm} of {km} for damage.",
    ha="center", fontsize=10.5, color="#444444"
)

# 1. Sample size and magnitude intervals
    fig.text(
    0.07, 0.155,
    "Human losses: n = 883 earthquakes with positive reported death counts. "
    "Economic losses: n = 470 earthquakes with positive reported economic damage values. "
    "Magnitude bands use 0.5-unit intervals.",
    ha="left", va="top", fontsize=8.5, color="#444444"
)

# 2. Interpretation of cell values
    fig.text(
    0.07, 0.105,
    f"Top number: median reported loss (positive values only); bottom number (n): count of events with a reported value. "
    f"Cells with n < {MIN_N} are hatched to indicate insufficient sample size and do not display median values. "
    "Each panel uses its own log colour scale.",
    ha="left", va="top", fontsize=9, color="#333333"
)

# 3. Comparison criteria and data treatment
    fig.text(
    0.07, 0.065,
    f"Direct group comparisons are restricted to magnitude bands where both groups contain at least {MIN_N} events. "
    "Missing/blank loss fields are not treated as zero; economic damage is adjusted to 2024 USD using FRED CPI data.",
    ha="left", va="top", fontsize=8.5, color="#444444"
)

# 4. Limitation and sources
    fig.text(
    0.07, 0.028,
    "'No recorded tsunami association' does not rule out an unrecorded tsunami, and findings reflect recorded associations rather than causation. "
    "Sources: NOAA Significant Earthquakes Database; FRED CPI.",
    ha="left", va="top", fontsize=8.5, color="#444444"
)

    fig.subplots_adjust(
    left=0.16, right=0.94,
    top=0.84, bottom=0.28,
    wspace=0.56
)

    return fig

def fig4_rq3_damage_per_death(df):
    """RQ3 (distribution): economic damage per reported death, poorer vs richer half of events.

    Only events with a reported death toll, a damage figure and a World Bank GDP value.
    Events are split at the median GDP per capita of all events with GDP data.
    The ratio is damage divided by reported deaths. It is NOT a value of a human life.
    """
    split = df[GDP_COL].median()
    d = df[(df[DEATH_COL] > 0) & (df[DAMAGE_COL] > 0) & df[GDP_COL].notna()].copy()
    d["usd_per_death"] = d[DAMAGE_COL] * 1e6 / d[DEATH_COL]
    d["half"] = np.where(d[GDP_COL] >= split, "Richer half", "Poorer half")

    groups = [("Poorer half", BLUE), ("Richer half", ORANGE)]
    bins = np.logspace(3, 10.5, 26)                      # $1 thousand to about $30 billion
    medians = {h: d.loc[d["half"] == h, "usd_per_death"].median() for h, _ in groups}
    ratio = medians["Richer half"] / medians["Poorer half"]

    def money(v):
        return f"${v / 1e9:,.1f}B" if v >= 1e9 else f"${v / 1e6:,.1f}M" if v >= 1e6 else f"${v / 1e3:,.0f}k"

    fig, ax = plt.subplots(figsize=(12, 6))
    ymax = 0
    for half, colour in groups:
        vals = d.loc[d["half"] == half, "usd_per_death"]
        weights = np.full(len(vals), 100 / len(vals))     # percent of the group's events
        counts, _, _ = ax.hist(vals, bins=bins, weights=weights, histtype="stepfilled",
                               color=colour, alpha=0.25, edgecolor=colour, linewidth=2)
        ymax = max(ymax, counts.max())
    for i, (half, colour) in enumerate(groups):
        n = int((d["half"] == half).sum())
        mag = d.loc[d["half"] == half, "eqMagnitude"].median()
        ax.axvline(medians[half], color=colour, linestyle="--", linewidth=2)
        ax.text(medians[half] * (0.8 if i == 0 else 1.25), ymax * 1.08,
                f"{half}\nmedian {money(medians[half])} per death\n(n = {n} events, median M{mag:.1f})",
                color=colour, fontsize=10.5, fontweight="bold",
                ha="right" if i == 0 else "left", va="top")

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: money(v)))
    ax.set_xlim(bins[0], bins[-1])
    ax.set_ylim(0, ymax * 1.15)
    ax.set_xlabel("Economic damage per reported death (2024 US$, log scale)")
    ax.set_ylabel("Share of the group's earthquakes (%)")
    _style(ax)
    ax.set_title("The same shaking, a different cost: where incomes are lower, earthquakes are measured in lives;\n"
                 "where they are higher, in property",
                 fontsize=14, fontweight="bold", loc="left")

    lower_n = int((d["half"] == "Poorer half").sum())
    higher_n = int((d["half"] == "Richer half").sum())
    mag_low = d.loc[d["half"] == "Poorer half", "eqMagnitude"].median()
    mag_high = d.loc[d["half"] == "Richer half", "eqMagnitude"].median()
    fig.text(
        0.015, 0.0,
        "Note: Economic damage per reported death is calculated as total reported economic damage divided by "
        "reported deaths. This ratio describes the relationship between recorded property losses and reported "
        "fatalities; it does not represent the cost, price, or monetary value of a human life.\n"
        "The dashed vertical lines indicate the median values for each group.  "
        "The x-axis uses a logarithmic scale.\n"
        f"Only earthquakes with available reported death counts, economic damage figures and World Bank GDP data "
        f"are included (n = {len(d)}). The groups are divided at the median GDP per capita of ${split:,.0f} "
        f"(constant 2015 USD): lower-GDP group (n = {lower_n}) and higher-GDP group (n = {higher_n}).\n"
        f"Limitation: \"Similar size\" is based only on the median magnitudes of the two groups: M{mag_low:.1f} for "
        f"earthquakes in the lower-income half and M{mag_high:.1f} for those in the higher-income half. We did not match "
        "earthquakes of the same magnitude or compare the full magnitude distributions, and we did not account for depth, "
        "distance to populated areas or population exposure, so earthquakes in the two groups are not similar in every respect.\n"
        "Sources: NOAA Significant Earthquakes, World Bank GDP per Capita, FRED CPI. "
        "Economic damage values are adjusted to 2024 USD.",
        ha="left", va="top", fontsize=8.0, color="#444444", wrap=True
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.82, bottom=0.13)
    return fig


def fig3_trend_tsunami_share(df):
    """RQ2 (trend): yearly share of significant M6.5+ earthquakes with a tsunami association, 1960-2024."""
    d = df[df["year"].between(1960, 2024) & (df["eqMagnitude"] >= 6.5)].copy()
    all_years = pd.Index(range(1960, 2025), name="year")
    annual_pct = (d.groupby("year")["tsunami"].mean() * 100).reindex(all_years)

    with plt.rc_context({"axes.edgecolor": "#333333", "axes.linewidth": 0.8}):
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(all_years, annual_pct, color="#56B4E9", linewidth=1.8, marker="o", markersize=3.8)

        ax.set_title("Roughly Half of Significant Earthquakes Are Associated With a Tsunami Each Year (1960–2024)",
                     fontsize=11.5, fontweight="bold", pad=12, loc="left", color="#111111")
        ax.set_xlabel("Year", fontsize=10.5, fontweight="bold", labelpad=8)
        ax.set_ylabel("Share of Tsunami-Associated Quakes (%)", fontsize=10.5, fontweight="bold", labelpad=8)

        ax.set_xlim(1959, 2025)
        ax.set_ylim(0, 100)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.xaxis.set_minor_locator(MultipleLocator(1))
        ax.grid(True, which="major", linestyle="--", linewidth=0.5, alpha=0.5, color="#CCCCCC")
        ax.spines[["top", "right"]].set_visible(False)

        fig.text(
    0.01, -0.02,
    f"The analysis includes n = {len(d):,} significant earthquake events recorded between 1960 and 2024, "
    "with a magnitude of 6.5 or higher.\n"
    "For each year, the percentage of earthquakes associated with a recorded tsunami is calculated as:\n"
    "Number of tsunami-associated earthquakes / Total earthquakes recorded that year × 100.\n"
    "The annual percentages are calculated using the NOAA tsunami association indicator. "
    f"The overall average yearly share is {annual_pct.mean():.1f}%.\n"
    "Source: NOAA Global Significant Earthquake Database.",
    fontsize=8.5, color="#555555",
    ha="left", va="top", wrap=True
)

        fig.tight_layout()
        return fig


# --------------------------------------------------
# 5. INTERACTIVE FIGURE (plotly HTML page)
# --------------------------------------------------

def _rq3_prepare(df):
    """Keep valid observations and normalize fields for the browser."""
    required = [DEATH_COL, DAMAGE_COL, MAG_COL, "tsunami", "country", "year"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns in cleaned_data.csv: {missing}")

    d = df[required].copy()
    for col in [DEATH_COL, DAMAGE_COL, MAG_COL, "year", "tsunami"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")

    d = d[
        (d[DEATH_COL] > 0)
        & (d[DAMAGE_COL] > 0)
        & d[MAG_COL].notna()
        & d["tsunami"].isin([0, 1])
    ].copy()

    d["country"] = d["country"].fillna("Unknown").astype(str).str.title()
    d["year"] = d["year"].fillna(0).astype(int)
    d["tsunami"] = d["tsunami"].astype(int)

    if d.empty:
        raise ValueError("No valid earthquakes remain after filtering.")

    return d


def interactive_rq3_html(df):
    """Interactive RQ3 figure (HTML page): deaths vs damage, log-log trend line, tsunami filter,
    magnitude range slider, Spearman rho and n recalculated in the browser."""
    d = _rq3_prepare(df)

    points = []
    for row in d.itertuples(index=False, name=None):
        record = dict(zip(d.columns, row))
        points.append({
            "deaths": float(record[DEATH_COL]),
            "damage": float(record[DAMAGE_COL]),
            "magnitude": float(record[MAG_COL]),
            "tsunami": int(record["tsunami"]),
            "country": str(record["country"]),
            "year": int(record["year"]),
        })

    min_mag = float(np.floor(d[MAG_COL].min() * 10) / 10)
    max_mag = float(np.ceil(d[MAG_COL].max() * 10) / 10)
    if min_mag == max_mag:
        max_mag = min_mag + 0.1

    # Initial figure; JavaScript applies the same filtering logic after load.
    initial = d
    initial_rho = initial[DEATH_COL].corr(initial[DAMAGE_COL], method="spearman")

    fig = go.Figure()
    for flag, label, colour in (
        (0, "No recorded tsunami association", ORANGE),
        (1, "Tsunami-associated", BLUE),
    ):
        g = initial[initial["tsunami"] == flag]
        fig.add_trace(go.Scatter(
            x=g[DEATH_COL],
            y=g[DAMAGE_COL],
            mode="markers",
            name=label,
            marker=dict(
                color=colour, size=8, opacity=0.65,
                line=dict(width=0.5, color="white")
            ),
            customdata=np.stack(
                [g["country"], g["year"], g[MAG_COL]], axis=-1
            ) if len(g) else [],
            hovertemplate=(
                "<b>%{customdata[0]}, %{customdata[1]}</b><br>"
                "Magnitude: %{customdata[2]:.1f}<br>"
                "Reported deaths: %{x:,.0f}<br>"
                "Damage: $%{y:,.0f} million (2024 US$)<extra></extra>"
            ),
        ))

    # The third trace is the trend line. It is updated dynamically in JavaScript.
    fig.add_trace(go.Scatter(
        x=[], y=[], mode="lines", name="Log-log trend line",
        line=dict(color="#333333", width=2, dash="dash"),
        hoverinfo="skip",
    ))

    fig.update_layout(
        title=dict(
            text=(
                "Higher reported death tolls tend to be associated with greater "
                "economic damage<br>"
                f"<sup>Spearman's ρ = {initial_rho:.2f} | n = {len(initial)}"
                " | Filter by tsunami association and earthquake magnitude</sup>"
            ),
            x=0.01, y=0.98, yanchor="top"
        ),
        xaxis=dict(type="log", dtick=1, title="Reported deaths (log scale)"),
        yaxis=dict(
            type="log", dtick=1,
            title="Economic damage (million 2024 US$, log scale)"
        ),
        legend=dict(orientation="h", x=0.0, y=-0.12),
        template="simple_white",
        height=750,
        margin=dict(t=125, b=300, l=80, r=35),
        annotations=[dict(
    text=(
        "<b>Data selection:</b> Includes earthquakes with positive reported deaths, "
        "positive economic damage, available magnitude data, and a valid tsunami indicator (0 or 1). "
        "Initial n represents all qualifying events.<br>"

        "<b>Interactive filters:</b> Users can filter by tsunami association "
        "(all, associated, or no recorded association) and magnitude range.<br>"

        "<b>Dynamic results:</b> Sample size (n), Spearman's rank correlation (ρ), "
        "and the log-log trend line update according to the selected filters. "
        "The dashed line shows a linear fit in log-log space, not causation. "
        "Its slope is not Spearman's ρ, which measures the direction<br>"
        "and strength"
        "of the monotonic relationship.<br>"

        "<b>Data notes:</b> Zero and missing loss values are excluded. "
        "Economic damage is adjusted to 2024 USD using US CPI data from FRED.<br>"

        "<b>Sources:</b> NOAA Significant Earthquakes Database; FRED CPI."
    ),
    xref="paper", yref="paper",
    x=0, y=-0.50,
    xanchor="left",
    showarrow=False,
    align="left",
    font=dict(size=10, color="#555555")
)]
    )

    # Controls are ordinary HTML elements in the exported page. The JS callback
    # filters the embedded observations and refreshes points, trend, rho and n.
    plot_div = pio.to_html(
        fig, include_plotlyjs="cdn", full_html=False, div_id="rq3_plot"
    )

    points_json = json.dumps(points, ensure_ascii=False).replace("</", "<\\/")
    post_script = r"""
<script>
(function () {
  const points = __POINTS_JSON__;
  const plot = document.getElementById('rq3_plot');
  const minSlider = document.getElementById('mag-min');
  const maxSlider = document.getElementById('mag-max');
  const minText = document.getElementById('mag-min-value');
  const maxText = document.getElementById('mag-max-value');
  const status = document.getElementById('rq3-stats');
  const tsunamiSelect = document.getElementById('tsunami-filter');

  const globalMin = __MIN_MAG__;
  const globalMax = __MAX_MAG__;
  const step = 0.1;

  minSlider.min = maxSlider.min = globalMin;
  minSlider.max = maxSlider.max = globalMax;
  minSlider.step = maxSlider.step = step;
  minSlider.value = globalMin;
  maxSlider.value = globalMax;

  function rank(values) {
    const sorted = values.map((v, i) => ({v, i})).sort((a, b) => a.v - b.v);
    const ranks = new Array(values.length);
    let i = 0;
    while (i < sorted.length) {
      let j = i + 1;
      while (j < sorted.length && sorted[j].v === sorted[i].v) j++;
      const averageRank = (i + 1 + j) / 2;
      for (let k = i; k < j; k++) ranks[sorted[k].i] = averageRank;
      i = j;
    }
    return ranks;
  }

  function spearman(data) {
    const n = data.length;
    if (n < 2) return NaN;
    const rx = rank(data.map(p => p.deaths));
    const ry = rank(data.map(p => p.damage));
    const mx = rx.reduce((a, b) => a + b, 0) / n;
    const my = ry.reduce((a, b) => a + b, 0) / n;
    let numerator = 0, sx = 0, sy = 0;
    for (let i = 0; i < n; i++) {
      const dx = rx[i] - mx, dy = ry[i] - my;
      numerator += dx * dy;
      sx += dx * dx;
      sy += dy * dy;
    }
    return (sx === 0 || sy === 0) ? NaN : numerator / Math.sqrt(sx * sy);
  }

  function trend(data) {
    if (data.length < 2) return {x: [], y: []};
    const xs = data.map(p => Math.log10(p.deaths));
    const ys = data.map(p => Math.log10(p.damage));
    const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
    const my = ys.reduce((a, b) => a + b, 0) / ys.length;
    let cov = 0, variance = 0;
    for (let i = 0; i < xs.length; i++) {
      cov += (xs[i] - mx) * (ys[i] - my);
      variance += (xs[i] - mx) ** 2;
    }
    if (variance === 0) return {x: [], y: []};
    const slope = cov / variance;
    const intercept = my - slope * mx;
    const low = Math.min(...xs), high = Math.max(...xs);
    const x = [10 ** low, 10 ** high];
    const y = [10 ** (intercept + slope * low), 10 ** (intercept + slope * high)];
    return {x, y};
  }

  function update() {
    let low = Number(minSlider.value);
    let high = Number(maxSlider.value);
    if (low > high) {
      if (document.activeElement === minSlider) {
        high = low; maxSlider.value = high;
      } else {
        low = high; minSlider.value = low;
      }
    }
    minText.textContent = low.toFixed(1);
    maxText.textContent = high.toFixed(1);

    const tsunami = tsunamiSelect.value;
    const filtered = points.filter(p =>
      p.magnitude >= low && p.magnitude <= high &&
      (tsunami === 'all' || String(p.tsunami) === tsunami)
    );

    const noTsunami = filtered.filter(p => p.tsunami === 0);
    const withTsunami = filtered.filter(p => p.tsunami === 1);
    const fit = trend(filtered);
    const rho = spearman(filtered);
    const rhoText = Number.isFinite(rho) ? rho.toFixed(2) : 'not available';

    // Plotly.restyle expects one outer array per trace. Without this
    // wrapping, point values can be interpreted as separate trace values,
    // causing the markers to disappear or update incorrectly.
    const markerTrace = (arr) => ({
      x: [arr.map(p => p.deaths)],
      y: [arr.map(p => p.damage)],
      customdata: [arr.map(p => [p.country, p.year, p.magnitude])],
    });

    Plotly.restyle(plot, markerTrace(noTsunami), [0]);
    Plotly.restyle(plot, markerTrace(withTsunami), [1]);
    Plotly.restyle(plot, {
      x: [fit.x], y: [fit.y]
    }, [2]);

    const visible = [
      tsunami === 'all' || tsunami === '0',
      tsunami === 'all' || tsunami === '1',
      true
    ];
    Plotly.restyle(plot, {visible: visible});

    const title = `Higher reported death tolls tend to be associated with greater economic damage` +
      `<br><sup>Spearman's ρ = ${rhoText} | n = ${filtered.length} | ` +
      `Magnitude: M${low.toFixed(1)}–M${high.toFixed(1)}</sup>`;
    Plotly.relayout(plot, {'title.text': title});
    status.textContent = `${filtered.length} earthquakes selected · Spearman's ρ = ${rhoText}`;
  }

  minSlider.addEventListener('input', update);
  maxSlider.addEventListener('input', update);
  tsunamiSelect.addEventListener('change', update);
  update();
})();
</script>
""".replace("__POINTS_JSON__", points_json).replace(
        "__MIN_MAG__", repr(min_mag)
    ).replace("__MAX_MAG__", repr(max_mag))

    controls = f"""
<div style="font-family:Arial,sans-serif;max-width:1200px;margin:18px auto 4px auto;
            padding:12px 18px;border:1px solid #ddd;border-radius:8px;background:#fafafa;">
  <div style="display:flex;flex-wrap:wrap;gap:24px;align-items:center;">
    <label style="font-weight:600;">Tsunami association:
      <select id="tsunami-filter" style="margin-left:8px;padding:6px;">
        <option value="all">All earthquakes</option>
        <option value="1">Tsunami-associated</option>
        <option value="0">No recorded tsunami association</option>
      </select>
    </label>
    <div style="flex:1;min-width:260px;">
      <div style="font-weight:600;margin-bottom:8px;">Earthquake magnitude range:
        <span id="mag-min-value">{min_mag:.1f}</span> – M<span id="mag-max-value">{max_mag:.1f}</span>
      </div>
      <div style="display:flex;gap:12px;align-items:center;">
        <span>M</span><input id="mag-min" type="range" style="flex:1;">
        <span>to</span><input id="mag-max" type="range" style="flex:1;">
      </div>
    </div>
  </div>
  <div id="rq3-stats" style="margin-top:10px;font-size:13px;color:#444;"></div>
</div>
"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RQ3: Reported deaths and economic damage</title>
<style>
body {{ margin:0; padding:12px; background:#fff; }}
input[type=range] {{ accent-color:#0072B2; }}
</style>
</head>
<body>
{controls}
{plot_div}
{post_script}
</body>
</html>
"""
    return html


# --------------------------------------------------
# 6. ADVANCED FIGURE (plotly world map)
# --------------------------------------------------

def money(v):
    return f"${v / 1e9:,.1f}B" if v >= 1e9 else f"${v / 1e6:,.1f}M" if v >= 1e6 else f"${v / 1e3:,.0f}k"


def _map_prepare(df):
    """Events with a reported death toll, a damage figure and GDP (same 410 events as Fig. 3)."""
    d = df[(df[DEATH_COL] > 0) & (df[DAMAGE_COL] > 0) & df[GDP_COL].notna()].copy()
    d["damage_usd"] = d[DAMAGE_COL] * 1e6
    d["usd_per_death"] = d["damage_usd"] / d[DEATH_COL]
    d["country_name"] = d["country"].str.title().replace({"Usa": "USA", "Uk": "UK"})
    return d


def all_events_table(df):
    """Per country, over every earthquake in the cleaned data (not only the analysed ones)."""
    a = df.copy()
    a["ISO3"] = a["ISO3"].fillna(a["country"].map(EXTRA_ISO3))
    a = a.dropna(subset=["ISO3"])
    analysed = (a[DEATH_COL] > 0) & (a[DAMAGE_COL] > 0) & a[GDP_COL].notna()
    return (a.assign(has_deaths=a[DEATH_COL].notna(), has_damage=a[DAMAGE_COL].notna(),
                     analysed=analysed, has_gdp=a[GDP_COL].notna())
              .groupby("ISO3")
              .agg(country_name=("country", lambda s: s.iloc[0].title().replace("Usa", "USA")),
                   n_all=("id", "size"), n_deaths=("has_deaths", "sum"), n_damage=("has_damage", "sum"),
                   n_analysed=("analysed", "sum"), any_gdp=("has_gdp", "any"))
              .reset_index()
              .assign(blank_deaths=lambda t: t["n_all"] - t["n_deaths"],
                      blank_damage=lambda t: t["n_all"] - t["n_damage"]))


def country_table(d):
    c = (d.groupby("ISO3")
           .agg(country_name=("country_name", "first"), n=("id", "size"),
                median_upd=("usd_per_death", "median"), median_gdp=(GDP_COL, "median"),
                tsunami_share=("tsunami", "mean"))
           .reset_index())
    return c[c["n"] >= MIN_EVENTS]


def country_layer(c):
    ticks = [5, np.log10(3e5), 6, np.log10(3e6), 7, np.log10(3e7), 8]
    tick_text = ["$100k  less damage per death", "$300k", "$1M", "$3M", "$10M", "$30M",
                 "$100M  more damage per death"]

    custom = np.stack([
        c["country_name"], c["n_all"], c["n_deaths"], c["blank_deaths"],
        c["n_damage"], c["blank_damage"], c["n"], c["median_upd"].map(money),
        c["median_gdp"].map(lambda v: f"${v:,.0f}"),
        (100 * c["tsunami_share"]).round(0)
    ], axis=-1)

    return go.Choropleth(
        locations=c["ISO3"], z=np.log10(c["median_upd"]), locationmode="ISO-3",
        colorscale=PURPLES, zmin=5, zmax=8,
        marker_line_color="white", marker_line_width=0.5,
        colorbar=dict(
            title="Median damage per<br>reported death (2024 US$)<br><span style='font-size:8px'> </span>",
            tickvals=ticks, ticktext=tick_text,
            len=0.7, y=0.5, x=1.0, thickness=18
        ),
        customdata=custom, name="Countries",
        hovertemplate=(
            "<b>%{customdata[0]}</b>"
            "<br>Eligible earthquakes: %{customdata[6]}"
            "<br><b>Median damage per reported death: %{customdata[7]}</b>"
            "<br>Median GDP per capita: %{customdata[8]}"
            "<br>Tsunami-associated events: %{customdata[9]}%"
            "<extra></extra>"
        )
    )


def grey_layer(few):
    """Countries with significant earthquakes but fewer than MIN_EVENTS analysable ones."""
    note = np.where(few["any_gdp"], "", "<br>(no World Bank GDP data)")
    custom = np.stack([few["country_name"], few["n_all"], few["n_deaths"], few["blank_deaths"], few["n_damage"],
                       few["blank_damage"], few["n_analysed"], note], axis=-1)
    return go.Choropleth(
        locations=few["ISO3"], z=np.zeros(len(few)), locationmode="ISO-3",
        colorscale=[[0, GREY_FEW], [1, GREY_FEW]], showscale=False,
        marker_line_color="white", marker_line_width=0.5, customdata=custom, name="Too few",
        hovertemplate=(
    "<b>%{customdata[0]}</b>"
    "<br>Eligible earthquakes: %{customdata[6]}"
    "<br><i>Not coloured: fewer than 3 eligible events</i>"
    "%{customdata[7]}"
    "<extra></extra>"
        )
    )



def map_figure(df):
    """Advanced figure: country-level world map.
    Country colour = median damage per reported death."""

    d = _map_prepare(df)
    sample_size = len(d)

    print("Total eligible events:", sample_size)

    allc = all_events_table(df)

    c = country_table(d).merge(
        allc[[
            "ISO3", "n_all", "n_deaths", "blank_deaths",
            "n_damage", "blank_damage"
        ]],
        on="ISO3",
        how="left"
    )

    few = allc[~allc["ISO3"].isin(c["ISO3"])]

    fig = go.Figure([
        grey_layer(few),
        country_layer(c)
    ])

    subtitle = (
        "Country colour = median economic damage per reported death."
    )

    fig.update_layout(
    height=1050,
    margin=dict(t=110, b=380, l=10, r=10),
    title=dict(
        x=0.01,
        font=dict(size=17),
        text=(
            "<b>Each reported death comes with far more economic damage "
            "in richer countries (darker) than in poorer ones</b><br>"
            f"<span style='font-size:13px;color:#555'>{subtitle}</span>"
        )
    ),
    geo=dict(
        projection_type="natural earth",
        showframe=False,
        showcoastlines=False,
        showland=True,
        landcolor=GREY_NONE,
        showcountries=True,
        countrycolor="white",
        showocean=True,
        oceancolor="#F7FBFF",
        lataxis_range=[-58, 85]
    )
   
  )

    fig.add_annotation(
    xref="paper", yref="paper",
    x=0, y=-0.15,
    xanchor="left", yanchor="top",
    showarrow=False,
    align="left",
    font=dict(size=10, color="#555555"),
    text=(
        f"<span style='color:{GREY_FEW};font-size:16px'>■</span> "
"Significant earthquakes recorded, but death or damage information is insufficient in NOAA.<br>"

        f"<span style='color:{GREY_NONE};font-size:16px'>■</span> "
"No significant earthquake recorded in NOAA between 1960 and 2024. "
"Small earthquakes are not included, so this does not mean no earthquakes occurred.<br>"
        

        f"The analysis includes {sample_size:,} earthquake events with positive reported "
        "death counts, positive economic damage values, and available World Bank GDP per capita data.<br>"

        "<b>Country-level analysis:</b> Earthquakes are grouped by country, and the median "
        "economic damage per reported death is calculated for each country.<br>"

        f"<b>Minimum sample size:</b> Only countries with at least {MIN_EVENTS} eligible "
        f"earthquake events are coloured on the map ({len(c)} countries).<br>"

        "<b>Colour scale:</b> Darker purple indicates higher median economic damage per "
        "reported death, while lighter purple indicates lower values.<br>"

        f"<b>Grey countries:</b> {len(few)} countries with fewer than {MIN_EVENTS} eligible "
        "events are shown in grey because their sample sizes are insufficient for reliable "
        "median comparisons. This may also reflect missing GDP information.<br>"

        "<br><b>IMPORTANT NOTES</b><br>"

        "Economic damage per reported death is calculated by dividing total reported "
        "economic damage by reported deaths. This ratio does not represent the monetary "
        "value of human life.<br>"

        "Grey countries do not necessarily have no earthquake activity. They may have "
        "insufficient reported loss data or missing GDP information.<br>"

        "Only significant earthquakes recorded in the NOAA database are considered. "
        "Missing death and economic damage values are not treated as zero.<br>"

        "<br><b>SOURCES</b><br>"
        "NOAA Significant Earthquakes Database · World Bank GDP per Capita · FRED CPI. "
        "Economic damage values are adjusted to constant 2024 USD."
    )
)

    return fig, False

   


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

FIGURES = {
    "fig1_income_groups.png": fig1_rq1,
    "fig2_magnitude_tsunami_loss_relationship.png": fig2_rq2_relationship,
    "fig3_trend_tsunami_share.png": fig3_trend_tsunami_share,
    "fig4_damage_per_death.png": fig4_rq3_damage_per_death,
}


def main():
    df = add_groups(load_data())
    VISUALS_DIR.mkdir(exist_ok=True)

    # 4 static figures
    for filename, make_figure in FIGURES.items():
        fig = make_figure(df)
        path = VISUALS_DIR / filename
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[OK] {path.relative_to(ROOT)}")

    # interactive figure
    path = VISUALS_DIR / "fig5_interactive_deaths_vs_damage.html"
    path.write_text(interactive_rq3_html(df), encoding="utf-8")
    print(f"[OK] {path.relative_to(ROOT)}")

    # advanced figure
    fig, has_points = map_figure(df)
    path = VISUALS_DIR / "fig6_map_damage_per_death.html"
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"[OK] {path.relative_to(ROOT)}")
    


if __name__ == "__main__":
    main()
