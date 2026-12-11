"""The three §6 publication charts, plus the companion tables that make them auditable.

``gate_funnel.png``
    Gates 1 -> 2A -> 2B -> 3 -> 4 -> 5 -> 6, with the count of drafts failing each gate
    **before repair**, **after repair** and **genuinely uncompilable**. Grouped bars, not
    stacked: the three counts are nested (uncompilable ⊆ after-repair ⊆ before-repair), and
    stacking nested quantities triple-counts the hardest cases.

``fix_vs_retention.png``
    Holdout Incident Fix Rate against Control Retention Rate, one labelled point per arm. The
    chart §6 metric 2 exists for: an arm that climbs the x-axis while sliding down the y-axis
    bought its fix rate with over-refusal.

``zero_gpu_pareto.png``
    USD per 100 holdout runs against joint reliability (``incident pass^k * control pass^k``),
    with the Pareto frontier drawn through the non-dominated arms.

Design decisions that are about honesty rather than taste
---------------------------------------------------------

**The oracle is a dashed line and cannot become an arm.** Every chart calls
:func:`bench.oracle.assert_no_oracle_among_arms` on its arm series before drawing a single
mark. The ceiling is rendered as a dashed horizontal rule in muted ink with no marker and no
categorical hue, because the one thing it must never look like is a sixth arm.

**The ceiling is B4's ceiling, not a universal one.** It rescores *Variant B4's* candidate
pool, so another arm scoring above it is not a contradiction and must not read as a bug. The
annotation says so on the chart, where a reader will see it.

**Arms that did not run are drawn, as gaps.** Variant B4 has no judge runtime today
(PREFLIGHT §10.4), and a four-bar chart with no note reads as a four-arm experiment. Missing
arms get a hatched placeholder and a NOT RUN label.

**Fixture renders are watermarked.** A chart built from
:attr:`bench.run_matrix.ProvenanceKind.SYNTHETIC_FIXTURE` data carries a diagonal PROVISIONAL
watermark and a provenance line, and :func:`zero_gpu_pareto` refuses to draw its cost axis
from unmeasured cost -- an arm plotted at ``$0.00`` reads as free, and that is the most
flattering lie a Pareto chart can tell.

**Every number on a chart is also written next to it as a table.** ``*.csv`` beside each
``*.png``. Three of the light-mode categorical slots sit below 3:1 contrast on the chart
surface, which obligates either visible labels or a table view; the audit value is the bigger
reason.

**Every chart states its own methodology.** Denominator policy, named baseline, ``k``,
incident n, and the holdout lock digest go in the subtitle. A §6 number without its
denominator policy is not interpretable, and this is the subsystem that publishes the numbers.

Palette
-------
The validated reference palette (``dataviz`` skill, ``references/palette.md``). Arms use the
**ordinal** blue ramp rather than categorical hues: A -> B4 is an ordered progression, the
scatter forms need the all-pairs CVD gates that only the first three categorical slots clear,
and identity is carried by direct labels on every point. The funnel's three series use
categorical slots 1-3, which pass all-pairs in both modes. Validated with
``scripts/validate_palette.js`` -- ordinal ramp: monotone L, all adjacent gaps >= 0.06,
light end 2.06:1; categorical trio: worst all-pairs CVD dE 9.2, normal-vision dE 24.0.

Owner: Agent 6 (bench).
"""

from __future__ import annotations

import csv
import enum
import textwrap
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bench.metrics import joint_reliability
from bench.oracle import assert_no_oracle_among_arms
from bench.run_matrix import MatrixReport
from bench.taxonomy import illustrate_saturation_compression
from nl2vf.contracts import EXPERIMENTAL_VARIANTS, GateId, VariantId, VariantResult, WorkloadId

__all__ = [
    "ChartTheme",
    "PlotRefusedError",
    "ThemeMode",
    "fix_vs_retention",
    "gate_funnel",
    "render_all",
    "zero_gpu_pareto",
]

ROLLOUTS_PER_COST_UNIT = 100
"""§6 metric 4's cost axis is "USD per 100 holdout runs"."""

_COINCIDENT_TOLERANCE = 1e-9
"""Two arm points closer than this on both axes are the same point, not two points."""


class PlotRefusedError(RuntimeError):
    """Raised when a chart would be misleading rather than merely ugly.

    Every instance is a case where matplotlib would happily draw something: an empty arm
    series, a cost axis with no measured cost, an oracle in the arm list, a funnel whose
    counts are not nested. The library has no opinion about whether the picture means
    anything, so this module does.
    """


class ThemeMode(enum.StrEnum):
    """Light (print/publication default) or dark. Both are selected, not flipped."""

    LIGHT = "light"
    DARK = "dark"


@dataclass(frozen=True, slots=True)
class ChartTheme:
    """Surfaces, ink and the two palettes, for one mode.

    Dark is a separately stepped instance of the same ramps rather than an inverted light
    theme: the ordinal arm ramp runs light-to-dark on a light surface and must run the other
    way on a dark one to keep the same reading order.
    """

    mode: ThemeMode
    surface: str
    ink_primary: str
    ink_secondary: str
    ink_muted: str
    grid: str
    axis: str
    arm_ramp: tuple[str, ...]
    categorical: tuple[str, ...]
    reference: str
    critical: str

    @classmethod
    def for_mode(cls, mode: ThemeMode) -> ChartTheme:
        if mode is ThemeMode.LIGHT:
            return cls(
                mode=mode,
                surface="#fcfcfb",
                ink_primary="#0b0b0b",
                ink_secondary="#52514e",
                ink_muted="#898781",
                grid="#e1e0d9",
                axis="#c3c2b7",
                # Blue ordinal ramp, steps 250/350/450/550/650: monotone L, gaps >= 0.06.
                arm_ramp=("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"),
                categorical=("#2a78d6", "#eb6834", "#1baf7a"),
                reference="#898781",
                critical="#d03b3b",
            )
        return cls(
            mode=mode,
            surface="#1a1a19",
            ink_primary="#f0efec",
            ink_secondary="#c3c2b7",
            ink_muted="#898781",
            grid="#2c2c2a",
            axis="#383835",
            # Dark steps run the other way so the ordinal reading order is preserved.
            arm_ramp=("#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4"),
            categorical=("#3987e5", "#d95926", "#199e70"),
            reference="#898781",
            critical="#d03b3b",
        )

    def arm_color(self, variant: VariantId) -> str:
        """The ordinal ramp step for one arm, assigned by §6 position and never cycled."""
        return self.arm_ramp[EXPERIMENTAL_VARIANTS.index(variant) % len(self.arm_ramp)]


def _pyplot(theme: ChartTheme) -> Any:
    """Import matplotlib with the headless backend and apply the recessive chrome.

    Imported lazily so ``nl2vf report --help`` and ``import bench`` work without a plotting
    stack, and forced to ``Agg`` before ``pyplot`` so CI needs no display.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": theme.surface,
            "axes.facecolor": theme.surface,
            "savefig.facecolor": theme.surface,
            "font.family": "sans-serif",
            "font.size": 9,
            "axes.edgecolor": theme.axis,
            "axes.linewidth": 0.8,
            "axes.labelcolor": theme.ink_secondary,
            "axes.titlecolor": theme.ink_primary,
            "xtick.color": theme.ink_muted,
            "ytick.color": theme.ink_muted,
            "xtick.labelcolor": theme.ink_secondary,
            "ytick.labelcolor": theme.ink_secondary,
            "grid.color": theme.grid,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "legend.frameon": False,
            "legend.labelcolor": theme.ink_secondary,
            "figure.dpi": 160,
        }
    )
    return plt


def _methodology_lines(report: MatrixReport) -> list[str]:
    """The lines without which no §6 number is interpretable. Wrapped to fit the figure."""
    text = (
        f"denominator: {report.denominator_policy.value}  ·  "
        f"baseline: {report.baseline_agent}  ·  k={report.k}  ·  "
        f"incident n={report.selection.incident_count}  ·  "
        f"holdout lock {report.holdout_lock_digest[:12]}…"
    )
    return textwrap.wrap(text, width=96) or [text]


def _draw_header(fig: Any, ax: Any, theme: ChartTheme, report: MatrixReport, title: str) -> None:
    """Title plus the wrapped methodology subtitle, left-aligned above the axes.

    On an unpublishable render the title itself carries the ``PROVISIONAL`` prefix. That is
    deliberate redundancy with :func:`_stamp_provenance`: the realistic failure is somebody
    screenshotting a *region* of the chart, and a crop that keeps the title but loses the
    footer must still say what it is.
    """
    lines = _methodology_lines(report)
    prefix = "" if report.data_provenance.is_publishable else "PROVISIONAL — "
    ax.set_title(
        f"{prefix}{title}",
        fontsize=12.5,
        loc="left",
        pad=12 + 9 * len(lines),
        color=theme.ink_primary if report.data_provenance.is_publishable else theme.critical,
    )
    for index, line in enumerate(lines):
        ax.text(
            0.0,
            1.0 + 0.030 * (len(lines) - index),
            line,
            transform=ax.transAxes,
            fontsize=6.9,
            color=theme.ink_muted,
            va="bottom",
        )


def _stamp_provenance(fig: Any, report: MatrixReport, theme: ChartTheme) -> None:
    """Footer provenance line, and -- on an unpublishable render -- four redundant warnings.

    A plausible-looking ``fix_vs_retention.png`` built from fixtures is exactly the artefact
    somebody screenshots and circulates, and by the time it is in a slide nothing travels with
    it: not the report, not the README, not this docstring. So the warning is made part of the
    image in four independent places, chosen so that **no rectangular crop of the figure can
    remove all of them**:

    1. a solid banner across the top edge, in critical red with white text;
    2. the chart title itself, prefixed and recoloured (:func:`_draw_header`);
    3. a 3x3 tiling of diagonal watermarks, so any sub-region of the plot contains one;
    4. the footer provenance line, naming the exact fixture source.

    Plus PNG metadata, which survives the file even when the pixels are cropped. Redundancy is
    the point: each of these alone is removable, and together they are not.
    """
    provenance = report.data_provenance
    fig.text(
        0.012,
        0.010,
        f"data: {provenance.kind.value} — {provenance.description}",
        fontsize=6.4,
        color=theme.ink_muted,
        ha="left",
        va="bottom",
    )
    if provenance.is_publishable:
        return

    banner = "PROVISIONAL — SYNTHETIC FIXTURE DATA — NO ARM HAS RUN — NOT A RESULT"
    fig.text(
        0.5,
        0.998,
        banner,
        fontsize=9.5,
        color="#ffffff",
        ha="center",
        va="top",
        fontweight="bold",
        zorder=12,
        bbox={
            "boxstyle": "square,pad=0.42",
            "facecolor": theme.critical,
            "edgecolor": "none",
        },
    )
    for x in (0.22, 0.5, 0.78):
        for y in (0.26, 0.5, 0.74):
            fig.text(
                x,
                y,
                "PROVISIONAL\nSYNTHETIC FIXTURE",
                fontsize=11,
                color=theme.critical,
                alpha=0.16,
                ha="center",
                va="center",
                rotation=24,
                fontweight="bold",
                zorder=10,
            )


def _write_table(path: Path, header: Sequence[str], rows: Iterable[Sequence[Any]]) -> Path:
    """Write the chart's own numbers beside it as CSV. The audit trail and the a11y table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _arm_series(report: MatrixReport, workload: WorkloadId | None) -> list[VariantResult]:
    """Arm rows for one slice, refusing an empty series or a disguised oracle."""
    results = report.results_for(workload)
    if not results:
        raise PlotRefusedError(
            f"no arm results for workload {workload!r}. An empty series renders as an empty "
            f"chart, which reads as 'measured, nothing there' rather than 'never measured'."
        )
    assert_no_oracle_among_arms(results, context="bench.plots arm series")
    return results


def _coincident_groups(
    points: Sequence[tuple[VariantResult, float, float]],
) -> list[tuple[float, float, list[VariantResult]]]:
    """Group arms that landed on the same point, in §6 order.

    Two arms with identical coordinates are a fact about the result, not a rendering problem,
    and the two wrong ways to handle it are both tempting: jittering invents a difference that
    is not there, and drawing one on top of the other silently deletes an arm from the chart.
    So coincident arms are drawn as concentric rings -- every arm's colour stays visible --
    under one combined label.
    """
    groups: list[tuple[float, float, list[VariantResult]]] = []
    for result, x, y in points:
        for index, (gx, gy, members) in enumerate(groups):
            if abs(gx - x) <= _COINCIDENT_TOLERANCE and abs(gy - y) <= _COINCIDENT_TOLERANCE:
                members.append(result)
                groups[index] = (gx, gy, members)
                break
        else:
            groups.append((x, y, [result]))
    return groups


def _scatter_arms(
    ax: Any,
    theme: ChartTheme,
    points: Sequence[tuple[VariantResult, float, float]],
) -> list[tuple[float, float, list[VariantResult]]]:
    """Draw one marker per arm and return the marker locations for later labelling.

    Labelling is deliberately **not** done here. Label placement is computed in
    axes-fraction space, so it is only correct once the axis limits are final -- and a label
    positioned against provisional autoscaled limits lands outside the plot box, which is how
    an arm's name ends up floating above the frame. The caller sets limits, then calls
    :func:`_label_groups` with what this returns.

    Three rendering problems, all of which silently delete information if ignored:

    * **Exactly coincident arms.** Drawn as concentric rings under one combined label, so no
      arm disappears under another and nothing is jittered into a difference that the data
      does not contain.
    * **Near-coincident arms.** Distinct points whose *labels* would overlap. The markers stay
      at their true positions and the labels are staggered vertically with a leader line, so
      position still encodes the number and the text stays readable.
    * **Marker sizes leaking into the legend.** The concentric rings use varying sizes, which
      a legend would otherwise inherit and present as if size meant something.
    """
    ring_sizes = (190.0, 120.0, 70.0, 38.0, 16.0)
    groups = _coincident_groups(points)

    for x, y, members in groups:
        ordered = sorted(members, key=lambda r: EXPERIMENTAL_VARIANTS.index(r.variant))
        for depth, result in enumerate(ordered):
            ax.scatter(
                [x],
                [y],
                s=ring_sizes[min(depth, len(ring_sizes) - 1)] if len(ordered) > 1 else 110.0,
                color=theme.arm_color(result.variant),
                edgecolors=theme.surface,  # 2px surface ring, never a border
                linewidths=1.8,
                zorder=3 + depth,
                label=result.variant.value,
            )

    return groups


def _label_groups(
    ax: Any,
    theme: ChartTheme,
    groups: Sequence[tuple[float, float, list[VariantResult]]],
) -> None:
    """Place one label per marker location, staggering those that would overlap.

    Collision is judged in **axes-fraction** space rather than data space, because "too close
    to read" is a property of the rendered figure and not of the units on the axis. Labels are
    placed left to right so the stagger is deterministic: the same report always produces the
    same picture, which matters for a chart that goes into a paper and gets regenerated.
    """
    x_lo, x_hi = ax.get_xlim()
    y_lo, y_hi = ax.get_ylim()
    x_span = (x_hi - x_lo) or 1.0
    y_span = (y_hi - y_lo) or 1.0

    placed: list[tuple[float, float]] = []
    ordered_groups = sorted(groups, key=lambda item: (item[0], item[1]))
    for x, y, members in ordered_groups:
        ordered = sorted(members, key=lambda r: EXPERIMENTAL_VARIANTS.index(r.variant))
        names = " · ".join(r.variant.value for r in ordered)
        fx = (x - x_lo) / x_span
        fy = (y - y_lo) / y_span
        offset_y = 0.030
        # Each label occupies roughly this much of the axes; bump upward until clear.
        while any(
            abs(fx - px) < 0.075 + 0.012 * len(names) and abs(fy + offset_y - py) < 0.045
            for px, py in placed
        ):
            offset_y += 0.050
        placed.append((fx, fy + offset_y))
        staggered = offset_y > 0.031
        ax.annotate(
            names,
            xy=(x, y),
            xycoords="data",
            xytext=(fx + 0.012, fy + offset_y),
            textcoords="axes fraction",
            fontsize=8.4,
            fontweight="bold",
            color=theme.ink_primary,
            zorder=9,
            arrowprops=(
                {
                    "arrowstyle": "-",
                    "color": theme.axis,
                    "linewidth": 0.7,
                    "shrinkA": 1.0,
                    "shrinkB": 5.0,
                }
                if staggered
                else None
            ),
        )


def _legend_below(ax: Any, theme: ChartTheme, *, columns: int) -> None:
    """Horizontal legend under the axes, with uniform swatches, so nothing collides or lies."""
    handles, labels = ax.get_legend_handles_labels()
    seen: dict[str, Any] = {}
    for handle, label in zip(handles, labels, strict=True):
        seen.setdefault(label, handle)
    for handle in seen.values():
        # The concentric rings vary marker size to stay visible; a legend that inherited
        # those sizes would imply size carries meaning. It does not.
        if hasattr(handle, "set_sizes"):
            handle.set_sizes([46.0])
    ax.legend(
        seen.values(),
        seen.keys(),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncols=columns,
        fontsize=7.4,
        handletextpad=0.5,
        columnspacing=1.4,
    )


def _draw_missing_arms(ax: Any, report: MatrixReport, theme: ChartTheme) -> None:
    """Annotate the arms §6 requires that did not run. Drawn, never omitted."""
    if not report.missing_arms:
        return
    names = ", ".join(m.variant.value for m in report.missing_arms)
    ax.annotate(
        f"NOT RUN: {names}",
        xy=(0.985, 0.025),
        xycoords="axes fraction",
        fontsize=7,
        color=theme.critical,
        ha="right",
        va="bottom",
        zorder=9,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": theme.surface,
            "edgecolor": theme.critical,
            "linewidth": 0.7,
        },
    )


def _save(
    fig: Any, plt: Any, out_path: Path | str, *, bottom: float, report: MatrixReport
) -> Path:
    """Write the PNG, embedding the methodology and provenance as file metadata.

    Metadata survives the file when the pixels are cropped, so `exiftool`/`PIL` on a
    circulated screenshot still answers "which denominator produced this, and was it real".
    ``Title`` carries the warning first on an unpublishable render, because that is the field
    most viewers surface.
    """
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    provenance = report.data_provenance
    # Reserve the top band for the PROVISIONAL banner, so it cannot land on the title.
    top = 1.0 if provenance.is_publishable else 0.955
    fig.tight_layout(rect=(0.0, bottom, 1.0, top))
    prefix = "" if provenance.is_publishable else "PROVISIONAL SYNTHETIC FIXTURE DATA — "
    fig.savefig(
        target,
        metadata={
            "Title": f"{prefix}nl2vf SPEC.md §6 — {target.stem}",
            "Description": (
                f"provenance={provenance.kind.value}; "
                f"denominator={report.denominator_policy.value}; "
                f"baseline={report.baseline_agent}; k={report.k}; "
                f"incident_n={report.selection.incident_count}; "
                f"holdout_lock={report.holdout_lock_digest}; "
                f"publishable={provenance.is_publishable}"
            ),
            "Software": "nl2vf bench.plots",
        },
    )
    plt.close(fig)
    return target


# --------------------------------------------------------------------------------------
# Chart 1: the compiler gate survival funnel (§6 metric 3)
# --------------------------------------------------------------------------------------


def _gate6_footnote(report: MatrixReport) -> str:
    """Gate 6's saturated bucket, with the arithmetic that justifies the §9.25 exclusion.

    When nothing is saturated the footnote says so and stops. It does **not** compute the
    compression figure from a substituted ``saturated=1``: a number with no underlying data
    is worse than a blank, because a reader has no way to tell it apart from a measurement,
    and this particular number is the stated justification for a denominator rule.
    """
    bands = report.band_report.get("bands", {}) if isinstance(report.band_report, dict) else {}
    saturated = bands.get("saturated_chaos", [])
    unstable = bands.get("unstable_discriminator", [])
    broken = len(bands.get("reliable_incident", [])) + len(unstable)
    rates = [r.pass_pow_k for r in report.results_for(None)]

    if not saturated:
        return (
            "Gate 6 saturated bucket: EMPTY — no chaos scenario was passed by the baseline on "
            "all k seeds, so the SPEC.md §9.25 exclusion applies to nothing on this split and "
            "the Incident Fix Rate denominator is unaffected. Compression figure not "
            "applicable: there is nothing to compress."
        )
    if broken == 0 or len(rates) < 2:
        return (
            f"Gate 6 saturated bucket: {len(saturated)} chaos scenario(s) the baseline passes "
            f"on all k seeds — excluded from the Incident Fix Rate denominator, kept as "
            f"chaos-resilience regression checks (SPEC.md §9.25). Compression figure not "
            f"applicable: it needs a non-empty denominator and at least two arms to compare "
            f"({broken} non-saturated scenario(s), {len(rates)} arm(s) present)."
        )

    demo = illustrate_saturation_compression(
        broken=broken, saturated=len(saturated), arm_fix_rates=rates
    )
    text = (
        f"Gate 6 saturated bucket: {len(saturated)} chaos scenario(s) the baseline passes on "
        f"all k seeds — excluded from the Incident Fix Rate denominator, kept as "
        f"chaos-resilience regression checks (SPEC.md §9.25). Including them would raise "
        f"every arm equally and shrink the spread between arms by "
        f"{1 - demo['compression_factor']:.0%} "
        f"({demo['honest_spread']:.3f} → {demo['inflated_spread']:.3f}): hiding signal, not "
        f"adding error bars."
    )
    return "\n".join(textwrap.wrap(text, width=118))


def gate_funnel(
    gate_rows: Sequence[Mapping[str, Any]],
    report: MatrixReport,
    *,
    out_path: Path | str,
    mode: ThemeMode = ThemeMode.LIGHT,
) -> Path:
    """Render the Gate 1 -> 6 survival funnel (§6 metric 3).

    Args:
        gate_rows: one mapping per gate with ``gate``, ``failed_before_repair``,
            ``failed_after_repair`` and ``uncompilable``. Agent 4's gauntlet owns producing
            these; bench owns drawing them.
        report: for the methodology subtitle, the Gate 6 footnote and the provenance stamp.
        out_path: PNG destination. A ``.csv`` companion is written beside it.
        mode: light (default) or dark.

    Raises:
        PlotRefusedError: if ``gate_rows`` is empty, if a gate is unknown or missing, or if
            the nesting is violated (uncompilable > after-repair, or after-repair >
            before-repair). Each would draw a plausible chart that misstates the funnel: a
            non-nested funnel is not a funnel, and a silently absent gate reads as a gate
            nothing failed.
    """
    if not gate_rows:
        raise PlotRefusedError(
            "no gate rows supplied. An empty funnel is indistinguishable from a funnel "
            "nothing failed, and this project has already shipped an `audit` that exited 0 "
            "on an empty directory."
        )
    by_gate = {str(row["gate"]): row for row in gate_rows}
    expected = [gate.value for gate in GateId]
    missing = [gate for gate in expected if gate not in by_gate]
    if missing:
        raise PlotRefusedError(
            f"gate rows are missing gate(s) {missing}. §6 metric 3 is the survival funnel "
            f"across all seven gates; an absent gate draws as a gate nothing failed."
        )
    unknown = sorted(set(by_gate) - set(expected))
    if unknown:
        raise PlotRefusedError(f"unknown gate id(s) {unknown}; expected {expected}")


    series = ("failed_before_repair", "failed_after_repair", "uncompilable")
    labels = ("Failed before repair", "Failed after repair", "Genuinely uncompilable")
    for gate in expected:
        before, after, hard = (int(by_gate[gate][key]) for key in series)
        if not (hard <= after <= before):
            raise PlotRefusedError(
                f"gate {gate} reports uncompilable={hard}, after_repair={after}, "
                f"before_repair={before}. The three counts are NESTED (uncompilable ⊆ "
                f"after-repair ⊆ before-repair); a violation means they are not the funnel "
                f"they are labelled as."
            )
    if not any(int(by_gate[gate][key]) for gate in expected for key in series):
        raise PlotRefusedError(
            "every gate reports zero failures at every stage. A funnel in which nothing "
            "failed anywhere is the single most flattering artefact this chart can produce, "
            "and the overwhelmingly likelier cause is that the gauntlet did not run, did not "
            "discriminate, or was handed an empty taskset -- the same shape as an `audit` "
            "that exits 0 on an empty directory. If the gates genuinely passed everything, "
            "that is a finding to state in words, not a chart of seven empty groups."
        )

    theme = ChartTheme.for_mode(mode)
    plt = _pyplot(theme)
    fig, ax = plt.subplots(figsize=(9.0, 5.2))

    positions = range(len(expected))
    width = 0.26
    gap = 0.015  # ~2px of surface between adjacent bars at this figure scale
    for offset, (key, label, color) in enumerate(
        zip(series, labels, theme.categorical, strict=True)
    ):
        values = [int(by_gate[gate][key]) for gate in expected]
        xs = [pos + (offset - 1) * (width + gap) for pos in positions]
        bars = ax.bar(xs, values, width=width, color=color, label=label, linewidth=0)
        # Relief rule: the aqua slot sits below 3:1 on the light surface, so every bar is
        # directly labelled. Twenty-one marks is few enough that this reads rather than clutters.
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                str(value),
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 2.5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.6,
                color=theme.ink_secondary,
            )

    ax.set_xticks(list(positions))
    ax.set_xticklabels([f"Gate {gate}" for gate in expected])
    ax.set_ylabel("Compiled drafts")
    ax.set_ylim(0, max(int(by_gate[g][series[0]]) for g in expected) * 1.22 + 0.5)
    _draw_header(fig, ax, theme, report, "Compiler gate survival funnel")
    ax.yaxis.grid(visible=True)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    _legend_below(ax, theme, columns=3)

    fig.text(
        0.012,
        0.045,
        _gate6_footnote(report),
        fontsize=6.6,
        color=theme.ink_muted,
        va="bottom",
        ha="left",
    )
    _stamp_provenance(fig, report, theme)
    target = _save(fig, plt, out_path, bottom=0.20, report=report)

    _write_table(
        target.with_suffix(".csv"),
        ["gate", *series],
        [[gate, *(int(by_gate[gate][key]) for key in series)] for gate in expected],
    )
    return target


# --------------------------------------------------------------------------------------
# Chart 2: incident fix rate vs control retention (§6 metrics 1 and 2)
# --------------------------------------------------------------------------------------


def fix_vs_retention(
    report: MatrixReport,
    *,
    out_path: Path | str,
    workload: WorkloadId | None = None,
    mode: ThemeMode = ThemeMode.LIGHT,
) -> Path:
    """Render Incident Fix Rate against Control Retention Rate (§6 metrics 1 and 2).

    Both axes are strict ``pass^k``: the fix rate over the denominator the report's policy
    selected, and the retention rate over the healthy controls. The oracle ceiling is a dashed
    vertical rule on the fix-rate axis.

    Raises:
        PlotRefusedError: if the arm series is empty, if the oracle is among the arms, or if
            any arm has no measured control retention. The last one matters most: a point
            drawn at retention 1.0 because retention was never measured renders the
            over-refusal blind spot §6 metric 2 exists to close as a perfect score.
    """
    results = _arm_series(report, workload)
    unmeasured = [r.variant.value for r in results if r.control_retention_pass_pow_k is None]
    if unmeasured:
        raise PlotRefusedError(
            f"arm(s) {unmeasured} have no control_retention_pass_pow_k, so they cannot be "
            f"placed on the retention axis. Plotting them at 1.0 would show 'no silent "
            f"regression' for an arm whose regression check never ran."
        )

    theme = ChartTheme.for_mode(mode)
    plt = _pyplot(theme)
    fig, ax = plt.subplots(figsize=(7.4, 6.2))

    points = [(r, r.pass_pow_k, r.control_retention_pass_pow_k or 0.0) for r in results]
    arm_groups = _scatter_arms(ax, theme, points)

    if report.oracle is not None:
        ceiling = report.oracle.result.pass_pow_k
        ax.axvline(ceiling, color=theme.reference, linestyle=(0, (5, 3)), linewidth=1.4, zorder=2)
        ax.annotate(
            f"oracle pass@{report.oracle.candidates_per_unit} ceiling = {ceiling:.2f}\n"
            f"rescores B4's candidate pool only — analysis-only,\n"
            f"never an arm; another arm above it is not a bug",
            xy=(ceiling, 0.0),
            xytext=(6, 2),
            textcoords="offset points",
            fontsize=6.5,
            color=theme.ink_muted,
            va="bottom",
            zorder=9,
        )

    ax.set_xlabel("Holdout Incident Fix Rate  (strict pass^k)")
    ax.set_ylabel("Holdout Control Retention Rate  (strict pass^k)")
    _draw_header(fig, ax, theme, report, "Incident fix vs control retention")
    ax.set_xlim(-0.06, 1.12)
    ax.set_ylim(-0.06, 1.12)
    _label_groups(ax, theme, arm_groups)
    ax.grid(visible=True)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    _legend_below(ax, theme, columns=5)
    _draw_missing_arms(ax, report, theme)

    _stamp_provenance(fig, report, theme)
    target = _save(fig, plt, out_path, bottom=0.11, report=report)

    _write_table(
        target.with_suffix(".csv"),
        ["variant", "incident_pass_pow_k", "control_retention_pass_pow_k", "incident_task_count"],
        [
            [r.variant.value, r.pass_pow_k, r.control_retention_pass_pow_k, r.task_count]
            for r in results
        ],
    )
    return target


# --------------------------------------------------------------------------------------
# Chart 3: the zero-GPU cost / reliability Pareto (§6 metric 4)
# --------------------------------------------------------------------------------------


def zero_gpu_pareto(
    report: MatrixReport,
    *,
    out_path: Path | str,
    workload: WorkloadId | None = None,
    mode: ThemeMode = ThemeMode.LIGHT,
    frontier_model_reference: Mapping[str, Any] | None = None,
    acknowledge_unmeasured_cost: bool = False,
) -> Path:
    """Render USD per 100 holdout runs against joint reliability (§6 metric 4).

    Args:
        report: the matrix report.
        out_path: PNG destination; a ``.csv`` companion is written beside it.
        workload: ``None`` for the combined figure.
        mode: light (default) or dark.
        frontier_model_reference: optional ``{"label":…, "usd_per_100":…, "joint":…}`` for the
            single-shot frontier-model comparison §6 asks for. Drawn in muted ink with an open
            diamond, because it is a reference and not an arm.
        acknowledge_unmeasured_cost: required to draw the cost axis when
            ``DataProvenance.cost_measured`` is ``False``.

    Raises:
        PlotRefusedError: if cost was never measured and the caller did not acknowledge it.
            An arm plotted at ``$0.00`` per 100 runs reads as free, which is the most
            flattering thing this chart could say and the easiest to say by accident.
    """
    results = _arm_series(report, workload)
    if not report.data_provenance.cost_measured and not acknowledge_unmeasured_cost:
        raise PlotRefusedError(
            "the cost axis of the zero-GPU Pareto chart requires measured cost: this report's "
            "DataProvenance has cost_measured=False, so every arm would plot at or near $0 "
            "per 100 runs and read as free. Pass acknowledge_unmeasured_cost=True to render "
            "it anyway (it is then labelled COST NOT MEASURED), or supply a report built from "
            "rollouts whose cost_usd is real spend."
        )

    def usd_per_100(result: VariantResult) -> float:
        """Spend per 100 executed rollouts, from the recorded cost basis.

        Divides by the rollouts that were **actually executed**, never by the scored task
        count. The scored count depends on ``--denominator``, so using it here would let a
        methodology decision about fix-rate attribution silently reposition this axis -- and
        this is the evidence for the project's central zero-GPU cost claim.
        """
        basis = report.cost_basis_for(result.variant, workload)
        if basis is None:
            raise PlotRefusedError(
                f"no cost basis recorded for variant {result.variant.value} / workload "
                f"{workload!r}, so USD per {ROLLOUTS_PER_COST_UNIT} runs cannot be computed "
                f"from the rollouts that were executed. Refusing to fall back to "
                f"task_count * k: that divisor is the SCORED population, which moves with "
                f"the --denominator choice, so the cost axis would silently depend on a "
                f"decision about fix-rate attribution. Re-run bench.run_matrix to produce a "
                f"report carrying cost_basis."
            )
        per_rollout = basis.usd_per_rollout
        if per_rollout is None:
            raise PlotRefusedError(
                f"variant {result.variant.value} has a cost basis of zero rollouts, so it "
                f"cannot be placed on the cost axis. An arm at $0 reads as free."
            )
        return per_rollout * ROLLOUTS_PER_COST_UNIT

    points = [(result, usd_per_100(result), joint_reliability(result)) for result in results]

    theme = ChartTheme.for_mode(mode)
    plt = _pyplot(theme)
    fig, ax = plt.subplots(figsize=(7.8, 6.2))

    # Pareto frontier: cheaper and more reliable dominates. Drawn as a staircase through the
    # non-dominated arms, because a straight segment between two arms reads as interpolation
    # -- as if intermediate cost bought intermediate reliability, which nothing measured.
    frontier = [
        (result, cost, joint)
        for result, cost, joint in points
        if not any(
            other is not result
            and other_cost <= cost
            and other_joint >= joint
            and (other_cost < cost or other_joint > joint)
            for other, other_cost, other_joint in points
        )
    ]
    if len(frontier) > 1:
        ordered = sorted(frontier, key=lambda item: item[1])
        ax.step(
            [cost for _r, cost, _j in ordered],
            [joint for _r, _c, joint in ordered],
            where="post",
            color=theme.reference,
            linewidth=1.0,
            zorder=2,
            label="Pareto frontier (staircase)",
        )

    arm_groups = _scatter_arms(ax, theme, points)

    if frontier_model_reference:
        ax.scatter(
            [float(frontier_model_reference["usd_per_100"])],
            [float(frontier_model_reference["joint"])],
            s=96,
            facecolors="none",
            edgecolors=theme.reference,
            linewidths=1.4,
            marker="D",
            zorder=4,
            label=str(frontier_model_reference.get("label", "frontier model (single shot)")),
        )

    if report.oracle is not None:
        oracle_result = report.oracle.result
        ceiling = (
            joint_reliability(oracle_result)
            if oracle_result.control_retention_pass_pow_k is not None
            else oracle_result.pass_pow_k
        )
        ax.axhline(ceiling, color=theme.reference, linestyle=(0, (5, 3)), linewidth=1.4, zorder=2)
        ax.annotate(
            f"oracle pass@{report.oracle.candidates_per_unit} ceiling = {ceiling:.2f}"
            f"  (B4's pool, analysis only — never an arm)",
            xy=(0.012, ceiling),
            xycoords=("axes fraction", "data"),
            xytext=(0, 4),
            textcoords="offset points",
            fontsize=6.5,
            color=theme.ink_muted,
            zorder=9,
        )

    ax.set_xlabel(
        f"USD per {ROLLOUTS_PER_COST_UNIT} holdout runs"
        + ("" if report.data_provenance.cost_measured else "   — COST NOT MEASURED")
    )
    ax.set_ylabel("Joint reliability  (incident pass^k × control pass^k)")
    _draw_header(fig, ax, theme, report, "Zero-GPU cost / reliability Pareto")
    ax.set_ylim(-0.06, 1.12)
    ax.set_xlim(left=0.0)
    _label_groups(ax, theme, arm_groups)
    ax.grid(visible=True)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    _legend_below(ax, theme, columns=7)
    _draw_missing_arms(ax, report, theme)

    _stamp_provenance(fig, report, theme)
    target = _save(fig, plt, out_path, bottom=0.14, report=report)

    _write_table(
        target.with_suffix(".csv"),
        ["variant", f"usd_per_{ROLLOUTS_PER_COST_UNIT}_runs", "joint_reliability", "cost_measured"],
        [
            [result.variant.value, cost, joint, report.data_provenance.cost_measured]
            for result, cost, joint in points
        ],
    )
    return target


def render_all(
    report: MatrixReport,
    gate_rows: Sequence[Mapping[str, Any]],
    *,
    out_dir: Path | str,
    workload: WorkloadId | None = None,
    mode: ThemeMode = ThemeMode.LIGHT,
    frontier_model_reference: Mapping[str, Any] | None = None,
    acknowledge_unmeasured_cost: bool = False,
) -> dict[str, Path]:
    """Render all three §6 charts into ``out_dir`` and return their paths by name."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    return {
        "gate_funnel": gate_funnel(
            gate_rows, report, out_path=target / "gate_funnel.png", mode=mode
        ),
        "fix_vs_retention": fix_vs_retention(
            report, out_path=target / "fix_vs_retention.png", workload=workload, mode=mode
        ),
        "zero_gpu_pareto": zero_gpu_pareto(
            report,
            out_path=target / "zero_gpu_pareto.png",
            workload=workload,
            mode=mode,
            frontier_model_reference=frontier_model_reference,
            acknowledge_unmeasured_cost=acknowledge_unmeasured_cost,
        ),
    }
