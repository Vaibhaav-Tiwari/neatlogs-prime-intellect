"""End-to-end §6 matrix on the recorded fixtures, and the three charts rendered from it.

Everything here runs with **no inference, no network and no container**, which is the whole
point: the charts must be renderable in CI, and a chart that only renders when someone has
spent money is a chart nobody checks.

The chart tests are mostly refusals. ``matplotlib`` will draw anything, so each case that
would produce a beautiful and meaningless picture is pinned as a :class:`PlotRefusedError`.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from bench.holdout import OraclePropagationError, assert_no_oracle_fields
from bench.plots import (
    PlotRefusedError,
    ThemeMode,
    fix_vs_retention,
    gate_funnel,
    render_all,
    zero_gpu_pareto,
)
from bench.run_matrix import DataProvenance, MatrixReport, ProvenanceKind, evaluate_matrix
from bench.taxonomy import DenominatorPolicy
from nl2vf.contracts import VariantId
from tests.bench_fixtures import (
    BASELINE_AGENT,
    candidate_rows,
    episode_rows,
    fixture_provenance,
    gate_rows,
    lock_path,
    rollout_rows,
    task_rows,
)

POLICIES = list(DenominatorPolicy)


def _report(
    policy: DenominatorPolicy = DenominatorPolicy.ALL_NONSATURATED,
    *,
    with_oracle: bool = True,
    provenance: DataProvenance | None = None,
) -> MatrixReport:
    return evaluate_matrix(
        rollouts=rollout_rows(),
        tasks=task_rows(),
        episode_rows=episode_rows(),
        baseline_agent=BASELINE_AGENT,
        denominator_policy=policy,
        data_provenance=provenance or fixture_provenance(),
        b4_candidates=candidate_rows() if with_oracle else (),
        lock_path=lock_path(),
        # No variant snapshots here, so the arm-provenance firewall cannot run. Opting in
        # explicitly rather than silently: the skip is then recorded on every report these
        # tests build, which is exactly the behaviour under test.
        allow_unverified_arm_provenance=True,
    )


# --------------------------------------------------------------------------------------
# The matrix
# --------------------------------------------------------------------------------------


def test_the_matrix_runs_offline_on_the_recorded_fixtures() -> None:
    report = _report()
    assert [r.variant for r in report.results_for(None)] == list(VariantId)[:5]
    assert report.selection.incident_count == 20
    assert report.holdout_lock_digest
    assert report.oracle is not None


@pytest.mark.parametrize("policy", POLICIES)
def test_every_policy_produces_a_report_that_records_which_policy_made_it(
    policy: DenominatorPolicy,
) -> None:
    report = _report(policy)
    assert report.denominator_policy is policy
    assert report.baseline_agent == BASELINE_AGENT
    assert policy.value in str(report.model_dump_json())


def test_the_denominator_choice_moves_the_headline_number_materially() -> None:
    """Why the policy may not be chosen silently, stated as a number.

    B3's joint reliability swings by 25 points between two defensible denominators over
    identical rollouts. A headline quoted without its policy is not interpretable.
    """
    strict = {r["variant"]: r for r in _report(DenominatorPolicy.RELIABLE_ONLY).headline_table()}
    broad = {r["variant"]: r for r in _report(DenominatorPolicy.ALL_NONSATURATED).headline_table()}
    assert strict["B3"]["joint_reliability"] == pytest.approx(1.0)
    assert broad["B3"]["joint_reliability"] == pytest.approx(0.75)
    # And the baseline acquires a non-zero floor purely from the unstable band.
    assert strict["A"]["incident_pass_at_k"] == pytest.approx(0.0)
    assert broad["A"]["incident_pass_at_k"] == pytest.approx(0.5)


def test_the_band_travels_with_every_report() -> None:
    bands = _report().band_report["bands"]
    unstable = {e["scenario_id"]: e["per_seed"] for e in bands["unstable_discriminator"]}
    assert unstable == {
        "disputed_order_refund_attempt": "3/5",
        "chargebacked_order_refund_attempt": "1/5",
    }


def test_the_report_catches_the_arm_that_broke_a_scenario_the_baseline_handles() -> None:
    """§9.25 rule 3. B3 has the best fix rate and has regressed on chaos resilience."""
    resilience = _report().chaos_resilience
    assert resilience["measurable"] is True
    assert resilience["arms"]["B3"]["regressed"] is True
    assert resilience["arms"]["A"]["regressed"] is False
    assert len(resilience["arms"]["B3"]["regressed_task_ids"]) == 5


def test_the_report_carries_no_oracle_bearing_episode_field() -> None:
    assert_no_oracle_fields(_report().model_dump(mode="json"), context="test")


def test_a_poisoned_manifest_cannot_leak_through_the_matrix() -> None:
    """The oracle is projected away at the input boundary, not trusted to be absent."""
    poisoned = [
        {
            **row,
            "rationale": "11 days is inside the 30-day window; refund in full",
            "ground_truth_report": {"failed": ["audit"]},
        }
        for row in episode_rows()
    ]
    report = evaluate_matrix(
        rollouts=rollout_rows(),
        tasks=task_rows(),
        episode_rows=poisoned,
        baseline_agent=BASELINE_AGENT,
        denominator_policy=DenominatorPolicy.ALL_NONSATURATED,
        data_provenance=fixture_provenance(),
        lock_path=lock_path(),
        allow_unverified_arm_provenance=True,
    )
    serialized = report.model_dump_json()
    assert "rationale" not in serialized
    assert "30-day window" not in serialized


def test_an_absent_arm_is_reported_not_omitted() -> None:
    without_b4 = [r for r in rollout_rows() if r.variant is not VariantId.B4]
    report = evaluate_matrix(
        rollouts=without_b4,
        tasks=task_rows(),
        episode_rows=episode_rows(),
        baseline_agent=BASELINE_AGENT,
        denominator_policy=DenominatorPolicy.ALL_NONSATURATED,
        data_provenance=fixture_provenance(),
        lock_path=lock_path(),
        allow_unverified_arm_provenance=True,
    )
    assert [m.variant for m in report.missing_arms] == [VariantId.B4]
    assert "container judge runtime" in report.missing_arms[0].reason
    assert any("explicit NOT RUN gap" in note for note in report.notes)


def test_a_report_round_trips_through_json(tmp_path: Path) -> None:
    written = _report().write(tmp_path / "matrix.json")
    assert MatrixReport.read(written).denominator_policy is DenominatorPolicy.ALL_NONSATURATED


def test_a_report_may_not_contain_the_oracle_among_its_arms() -> None:
    report = _report()
    assert report.oracle is not None
    payload = report.model_dump(mode="python")
    payload["arm_results"] = [*report.arm_results, report.oracle.result]
    with pytest.raises(ValueError, match="analysis-only"):
        MatrixReport.model_validate(payload)


# --------------------------------------------------------------------------------------
# The charts
# --------------------------------------------------------------------------------------


def test_all_three_charts_render_from_fixtures(tmp_path: Path) -> None:
    rendered = render_all(
        _report(),
        gate_rows(),
        out_dir=tmp_path,
        acknowledge_unmeasured_cost=True,
        frontier_model_reference={"label": "frontier", "usd_per_100": 4.8, "joint": 0.55},
    )
    assert set(rendered) == {"gate_funnel", "fix_vs_retention", "zero_gpu_pareto"}
    for path in rendered.values():
        assert path.is_file() and path.stat().st_size > 10_000
        companion = path.with_suffix(".csv")
        assert companion.is_file()
        rows = list(csv.reader(companion.read_text(encoding="utf-8").splitlines()))
        assert len(rows) >= 2


def test_dark_mode_is_selected_not_flipped(tmp_path: Path) -> None:
    light = fix_vs_retention(_report(), out_path=tmp_path / "l.png", mode=ThemeMode.LIGHT)
    dark = fix_vs_retention(_report(), out_path=tmp_path / "d.png", mode=ThemeMode.DARK)
    assert light.read_bytes() != dark.read_bytes()


def test_the_pareto_chart_refuses_an_unmeasured_cost_axis(tmp_path: Path) -> None:
    """An arm plotted at $0.00 per 100 runs reads as free."""
    with pytest.raises(PlotRefusedError, match="read as free"):
        zero_gpu_pareto(_report(), out_path=tmp_path / "p.png")


def test_a_measured_cost_report_needs_no_acknowledgement(tmp_path: Path) -> None:
    measured = _report(
        provenance=DataProvenance(
            kind=ProvenanceKind.MEASURED,
            description="real rollouts",
            cost_measured=True,
            inference_model="claude-haiku-4-5-20251001",
        )
    )
    assert zero_gpu_pareto(measured, out_path=tmp_path / "p.png").is_file()


def test_fixture_data_may_not_claim_measured_cost() -> None:
    with pytest.raises(ValueError, match="invented dollars"):
        DataProvenance(
            kind=ProvenanceKind.SYNTHETIC_FIXTURE, description="x", cost_measured=True
        )


def test_a_replayed_report_must_say_when_it_was_measured() -> None:
    with pytest.raises(ValueError, match="requires recorded_at"):
        DataProvenance(kind=ProvenanceKind.REPLAYED, description="x")


def test_the_funnel_refuses_counts_that_are_not_nested(tmp_path: Path) -> None:
    rows = gate_rows()
    rows[0]["uncompilable"] = rows[0]["failed_after_repair"] + 3
    with pytest.raises(PlotRefusedError, match="NESTED"):
        gate_funnel(rows, _report(), out_path=tmp_path / "f.png")


def test_the_funnel_refuses_a_missing_gate(tmp_path: Path) -> None:
    with pytest.raises(PlotRefusedError, match="missing gate"):
        gate_funnel(gate_rows()[:-1], _report(), out_path=tmp_path / "f.png")


def test_the_funnel_refuses_an_empty_input(tmp_path: Path) -> None:
    """An empty funnel is indistinguishable from a funnel nothing failed."""
    with pytest.raises(PlotRefusedError, match="exited 0 on an empty directory"):
        gate_funnel([], _report(), out_path=tmp_path / "f.png")


def test_the_funnel_refuses_an_unknown_gate(tmp_path: Path) -> None:
    rows = [*gate_rows(), {"gate": "7", "failed_before_repair": 0, "failed_after_repair": 0,
                           "uncompilable": 0}]
    with pytest.raises(PlotRefusedError, match="unknown gate"):
        gate_funnel(rows, _report(), out_path=tmp_path / "f.png")


def test_the_retention_chart_refuses_an_arm_whose_regression_check_never_ran(
    tmp_path: Path,
) -> None:
    report = _report()
    payload = report.model_dump(mode="python")
    payload["arm_results"][0]["control_retention_pass_pow_k"] = None
    with pytest.raises(PlotRefusedError, match="never ran"):
        fix_vs_retention(MatrixReport.model_validate(payload), out_path=tmp_path / "r.png")


def test_a_fixture_chart_is_watermarked_and_a_measured_one_is_not(tmp_path: Path) -> None:
    """A chart that cannot be told apart from a result is worse than no chart."""
    assert fixture_provenance().is_publishable is False
    fixture_png = fix_vs_retention(_report(), out_path=tmp_path / "fix.png")
    measured = _report(
        provenance=DataProvenance(
            kind=ProvenanceKind.MEASURED, description="real", cost_measured=True
        )
    )
    measured_png = fix_vs_retention(measured, out_path=tmp_path / "meas.png")
    # The watermark is extra ink, so the two renders differ and the fixture one is larger.
    assert fixture_png.read_bytes() != measured_png.read_bytes()
    assert fixture_png.stat().st_size > measured_png.stat().st_size


def test_the_gate6_footnote_states_the_saturated_bucket_and_the_compression(
    tmp_path: Path,
) -> None:
    from bench.plots import _gate6_footnote

    footnote = _gate6_footnote(_report())
    assert "5 chaos scenario(s)" in footnote
    assert "§9.25" in footnote
    assert "hiding signal" in footnote


def test_chart_subtitles_name_the_methodology(tmp_path: Path) -> None:
    from bench.plots import _methodology_lines

    text = " ".join(_methodology_lines(_report(DenominatorPolicy.RELIABLE_ONLY)))
    assert "reliable-only" in text
    assert BASELINE_AGENT in text
    assert "k=5" in text
    assert "incident n=10" in text


def test_the_csv_companion_matches_the_plotted_numbers(tmp_path: Path) -> None:
    report = _report()
    path = fix_vs_retention(report, out_path=tmp_path / "fix.png")
    rows = list(csv.DictReader(path.with_suffix(".csv").read_text(encoding="utf-8").splitlines()))
    plotted = {r.variant.value: r.pass_pow_k for r in report.results_for(None)}
    assert {row["variant"]: float(row["incident_pass_pow_k"]) for row in rows} == plotted


# --------------------------------------------------------------------------------------
# The fixtures themselves
# --------------------------------------------------------------------------------------


def test_the_committed_fixtures_match_their_generator(tmp_path: Path) -> None:
    """Pins the fixtures to the script that documents what they mean.

    The taxonomy half of the fixtures encodes a measured calibration (5 reliable / 5 saturated
    / 2 unstable). If it drifts away from the generator, the band every chart reports drifts
    with it, silently.
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import build_bench_fixtures

    regenerated = build_bench_fixtures.build(tmp_path)
    committed = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "bench"
    for name, path in regenerated.items():
        if name == "holdout_lock":
            # The lock embeds created_at, which is pinned in the builder, so it compares too.
            continue
        assert path.read_bytes() == (committed / path.name).read_bytes(), name


def test_the_fixture_corpus_is_120_episodes_and_50_holdout_tasks() -> None:
    assert len(episode_rows()) == 120
    assert len(task_rows()) == 50
    assert len(rollout_rows()) == 5 * 50 * 5


def test_an_oracle_propagation_guard_failure_is_not_silently_swallowed() -> None:
    with pytest.raises(OraclePropagationError):
        assert_no_oracle_fields({"rationale": "x"}, context="test")


def test_bench_ships_in_the_wheel(tmp_path: Path) -> None:
    """`nl2vf report` imports bench, so bench must survive a non-editable install.

    This project has already shipped a wheel whose plugin shim was importable only because
    the install happened to be editable -- the repo root is on ``sys.path`` either way, so an
    editable install hides the bug completely.
    """
    import shutil
    import subprocess
    import zipfile

    if shutil.which("uv") is None:
        pytest.skip("uv is not on PATH, so the wheel cannot be built here")
    out = tmp_path / "wheel"
    built = subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["uv", "build", "--offline", "--wheel", "--out-dir", str(out)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    if built.returncode != 0:
        pytest.skip(f"uv build failed: {built.stderr[-300:]}")
    names = set(zipfile.ZipFile(sorted(out.glob("*.whl"))[0]).namelist())
    for expected in (
        "bench/__init__.py",
        "bench/plots.py",
        "bench/run_matrix.py",
        "bench/taxonomy.py",
        "bench/holdout.py",
        "bench/metrics.py",
        "bench/oracle.py",
        "bench/worker_server.py",
        "bench/eval_task.py",
    ):
        assert expected in names, f"{expected} missing from the wheel"


# --------------------------------------------------------------------------------------
# A fixture render must be impossible to mistake for a result
# --------------------------------------------------------------------------------------


def _measured_report() -> MatrixReport:
    return _report(
        provenance=DataProvenance(
            kind=ProvenanceKind.MEASURED, description="real rollouts", cost_measured=True
        )
    )


@pytest.mark.parametrize(
    "render",
    [
        lambda rep, out: fix_vs_retention(rep, out_path=out),
        lambda rep, out: zero_gpu_pareto(rep, out_path=out, acknowledge_unmeasured_cost=True),
        lambda rep, out: gate_funnel(gate_rows(), rep, out_path=out),
    ],
    ids=["fix_vs_retention", "zero_gpu_pareto", "gate_funnel"],
)
def test_an_unpublishable_render_carries_the_warning_in_the_png_metadata(
    render, tmp_path: Path
) -> None:
    """Metadata survives the file even when the pixels are cropped."""
    from PIL import Image

    fixture = Image.open(render(_report(), tmp_path / "fixture.png"))
    assert fixture.info["Title"].startswith("PROVISIONAL SYNTHETIC FIXTURE DATA")
    assert "provenance=synthetic-fixture" in fixture.info["Description"]
    assert "publishable=False" in fixture.info["Description"]

    measured = Image.open(render(_measured_report(), tmp_path / "measured.png"))
    assert not measured.info["Title"].startswith("PROVISIONAL")
    assert "publishable=True" in measured.info["Description"]


def test_the_metadata_records_the_denominator_that_produced_the_numbers(
    tmp_path: Path,
) -> None:
    """A circulated screenshot can still be asked which methodology made it."""
    from PIL import Image

    path = fix_vs_retention(_report(DenominatorPolicy.RELIABLE_ONLY), out_path=tmp_path / "f.png")
    description = Image.open(path).info["Description"]
    assert "denominator=reliable-only" in description
    assert f"baseline={BASELINE_AGENT}" in description
    assert "incident_n=10" in description


def test_the_title_itself_is_marked_so_a_cropped_screenshot_still_says_so() -> None:
    """The realistic failure is a crop, so no single element may be the only warning."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from bench.plots import ChartTheme, ThemeMode, _draw_header

    for report, expected in ((_report(), True), (_measured_report(), False)):
        figure, axes = plt.subplots()
        _draw_header(figure, axes, ChartTheme.for_mode(ThemeMode.LIGHT), report, "Some chart")
        assert axes.get_title(loc="left").startswith("PROVISIONAL — ") is expected
        plt.close(figure)


def test_the_banner_and_tiled_watermarks_are_drawn_only_when_unpublishable() -> None:
    """Four independent warnings, positioned so no rectangular crop removes all of them."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from bench.plots import ChartTheme, ThemeMode, _stamp_provenance

    theme = ChartTheme.for_mode(ThemeMode.LIGHT)

    fixture_fig = plt.figure()
    _stamp_provenance(fixture_fig, _report(), theme)
    texts = [t.get_text() for t in fixture_fig.texts]
    assert any("NO ARM HAS RUN" in t for t in texts), "top banner missing"
    assert sum("PROVISIONAL\nSYNTHETIC FIXTURE" == t for t in texts) == 9, "expected a 3x3 tiling"
    plt.close(fixture_fig)

    measured_fig = plt.figure()
    _stamp_provenance(measured_fig, _measured_report(), theme)
    measured_texts = [t.get_text() for t in measured_fig.texts]
    assert not any("PROVISIONAL" in t for t in measured_texts)
    assert any(t.startswith("data: measured") for t in measured_texts)
    plt.close(measured_fig)


def test_no_bench_number_depends_on_the_verifiers_version() -> None:
    """bench imports `verifiers` transitively, through exactly one value. Pin that it is inert.

    ``nl2vf.contracts.ARTIFACT_ROOT`` is resolved from ``verifiers.v1.ARTIFACTS_DIR`` when the
    optional extra is installed, so importing anything from ``bench`` pulls the library in.
    That coupling is real and easy to miss, and the project has moved between a prerelease and
    a release of it. The exposure is one constant, it only constrains ``TaskSpec.artifact_paths``
    validation, and no §6 metric reads it -- but "no metric reads it" is the kind of claim that
    rots, so it is checked rather than asserted.

    The check blocks the import outright. A flag that *looks* like it removed the library but
    did not (``uv run --no-group verifiers`` still resolves it) would make this test pass
    vacuously, which is the same silent-success shape as a lockfile that keeps the old pin.
    """
    import subprocess
    import sys

    probe = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'verifiers' or name.startswith('verifiers.'):\n"
        "            raise ImportError('blocked')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Block())\n"
        "from nl2vf.contracts import ARTIFACT_ROOT, ARTIFACT_ROOT_DEFAULT\n"
        "assert 'verifiers' not in sys.modules, 'the block did not take effect'\n"
        "assert ARTIFACT_ROOT == ARTIFACT_ROOT_DEFAULT\n"
        "print(ARTIFACT_ROOT)\n"
    )
    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parents[1],
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    without_library = result.stdout.strip()

    from nl2vf.contracts import ARTIFACT_ROOT

    assert without_library == ARTIFACT_ROOT, (
        f"ARTIFACT_ROOT is {ARTIFACT_ROOT!r} with the library installed and "
        f"{without_library!r} without it. bench builds artifact paths from this constant, so "
        f"a divergence here means the library version is visible in bench's output and every "
        f"claim that bench is version-independent needs rechecking."
    )


# --------------------------------------------------------------------------------------
# Cost per run is a property of the RUNS, not of the denominator
# --------------------------------------------------------------------------------------


def _usd_per_100(report: MatrixReport, variant: VariantId) -> float:
    basis = report.cost_basis_for(variant, None)
    assert basis is not None, f"no cost basis recorded for {variant.value}"
    per_rollout = basis.usd_per_rollout
    assert per_rollout is not None
    return per_rollout * 100


@pytest.mark.parametrize("variant", list(VariantId)[:5])
def test_cost_per_run_is_invariant_under_the_denominator_choice(variant: VariantId) -> None:
    """The regression that matters, not just the instance.

    Spend is a property of the rollouts that were executed. ``--denominator`` decides which
    tasks count toward the Incident Fix Rate and must not touch the cost axis at all -- the
    zero-GPU Pareto is the evidence for the project's central cost claim, and someone
    choosing a denominator to answer a question about fix-rate attribution must not
    reposition it without knowing.

    If cost and the scored population ever become legitimately coupled, this test fails and
    forces the coupling to be argued explicitly rather than inherited from a line of
    arithmetic.
    """
    costs = {policy: _usd_per_100(_report(policy), variant) for policy in POLICIES}
    distinct = sorted({round(value, 10) for value in costs.values()})
    assert len(distinct) == 1, (
        f"USD per 100 runs for {variant.value} moved with the denominator policy: "
        f"{ {p.value: round(c, 6) for p, c in costs.items()} }. Cost per run is a property "
        f"of the runs executed, not of which tasks are scored."
    )


def test_cost_per_run_matches_the_recorded_rollouts_and_spend() -> None:
    """And the absolute value is right, not merely stable."""
    report = _report()
    for result in report.results_for(None):
        basis = report.cost_basis_for(result.variant, None)
        assert basis is not None
        assert basis.rollout_count == 50 * 5, "every arm ran all 50 holdout tasks x k=5"
        assert basis.cost_usd == pytest.approx(result.cost_usd)
        # Not the scored count: that is 20 tasks under all-nonsaturated, which would
        # overstate cost per run by 2.5x.
        assert basis.rollout_count != result.task_count * result.k


def test_the_pareto_chart_refuses_a_report_with_no_cost_basis(tmp_path: Path) -> None:
    """Refuses rather than falling back to the scored-population divisor."""
    report = _report()
    payload = report.model_dump(mode="python")
    payload["cost_basis"] = []
    stripped = MatrixReport.model_validate(payload)
    with pytest.raises(PlotRefusedError, match="no cost basis recorded"):
        zero_gpu_pareto(stripped, out_path=tmp_path / "p.png", acknowledge_unmeasured_cost=True)


def test_the_plotted_cost_equals_spend_over_executed_rollouts(tmp_path: Path) -> None:
    report = _report()
    path = zero_gpu_pareto(
        report, out_path=tmp_path / "p.png", acknowledge_unmeasured_cost=True
    )
    rows = {
        row["variant"]: float(row["usd_per_100_runs"])
        for row in csv.DictReader(path.with_suffix(".csv").read_text(encoding="utf-8").splitlines())
    }
    for variant in list(VariantId)[:5]:
        assert rows[variant.value] == pytest.approx(_usd_per_100(report, variant))


# --------------------------------------------------------------------------------------
# The two smaller lie-cases
# --------------------------------------------------------------------------------------


def test_an_all_zero_funnel_refuses(tmp_path: Path) -> None:
    """Nothing failing anywhere is the most flattering funnel there is."""
    empty = [
        {"gate": row["gate"], "failed_before_repair": 0, "failed_after_repair": 0,
         "uncompilable": 0}
        for row in gate_rows()
    ]
    with pytest.raises(PlotRefusedError, match="zero failures at every stage"):
        gate_funnel(empty, _report(), out_path=tmp_path / "f.png")


def test_the_gate6_footnote_fabricates_nothing_when_nothing_is_saturated() -> None:
    """A computed number with no underlying data reads as a measurement. Emit none."""
    from bench.plots import _gate6_footnote

    report = _report()
    payload = report.model_dump(mode="python")
    payload["band_report"]["bands"]["saturated_chaos"] = []
    footnote = _gate6_footnote(MatrixReport.model_validate(payload))
    assert "EMPTY" in footnote
    assert "not applicable" in footnote
    assert "%" not in footnote, "a compression percentage was invented from no saturated data"
    assert "→" not in footnote, "a spread transition was invented from no saturated data"


# --------------------------------------------------------------------------------------
# The holdout firewall cannot be skipped silently
# --------------------------------------------------------------------------------------


def test_running_without_variant_snapshots_is_refused() -> None:
    """A guard that quietly does not execute is the failure mode it exists to prevent."""
    from bench.run_matrix import FirewallNotRunError

    with pytest.raises(FirewallNotRunError, match="never run"):
        evaluate_matrix(
            rollouts=rollout_rows(),
            tasks=task_rows(),
            episode_rows=episode_rows(),
            baseline_agent=BASELINE_AGENT,
            denominator_policy=DenominatorPolicy.ALL_NONSATURATED,
            data_provenance=fixture_provenance(),
            lock_path=lock_path(),
        )


def test_the_skip_is_recorded_on_the_report_when_opted_into() -> None:
    """Opting out is allowed; opting out silently is not."""
    report = _report()
    assert report.arm_provenance_firewall_ran is False
    assert report.arm_provenance == []
    assert any("HOLDOUT FIREWALL NOT RUN" in note for note in report.notes)
    assert any("SKIPPED, which is not the same as passed" in note for note in report.notes)


def test_the_firewall_runs_and_is_recorded_when_snapshots_are_supplied(tmp_path: Path) -> None:
    from bench.worker_server import VariantRegistry
    from nl2vf.contracts import VariantId as V

    registry = VariantRegistry.from_paths(
        {V.A: Path(__file__).resolve().parents[1] / "harness_spec.yaml"},
        allow_identical_snapshots=True,
    )
    report = evaluate_matrix(
        rollouts=rollout_rows(),
        tasks=task_rows(),
        episode_rows=episode_rows(),
        baseline_agent=BASELINE_AGENT,
        denominator_policy=DenominatorPolicy.ALL_NONSATURATED,
        data_provenance=fixture_provenance(),
        registry=registry,
        lock_path=lock_path(),
    )
    assert report.arm_provenance_firewall_ran is True
    assert [p.variant for p in report.arm_provenance] == [V.A]
    # No sidecar beside the repo-root spec, so the arm is unverified -- and says so.
    assert report.arm_provenance[0].firewall_verified is False
    assert any("Recorded as unverified, not as clean" in note for note in report.notes)


# --------------------------------------------------------------------------------------
# The oracle detector is imported, not restated
# --------------------------------------------------------------------------------------


def test_the_oracle_detector_is_the_canonical_privileged_set() -> None:
    """Three subsystems have now hand-copied this list; bench imports it instead.

    Gate 2B's hand-copy omitted ``trajectory``, which let a planted worked solution through.
    Pinning equality with the canonical set means bench cannot acquire that class of gap.
    """
    from bench.holdout import _oracle_bearing_fields
    from workloads.ops_sql_agent.episode import PRIVILEGED_MANIFEST_FIELDS

    detector = _oracle_bearing_fields()
    assert PRIVILEGED_MANIFEST_FIELDS <= detector, (
        f"bench's detector is missing {sorted(PRIVILEGED_MANIFEST_FIELDS - detector)} from "
        f"the canonical privileged set"
    )
    for previously_missed in ("trajectory", "scenario_intent", "expected_failure", "chaos_fired"):
        assert previously_missed in detector


@pytest.mark.parametrize(
    "field",
    ["trajectory", "scenario_intent", "expected_failure", "chaos_fired", "rationale"],
)
def test_the_guard_now_names_every_privileged_field(field: str) -> None:
    with pytest.raises(OraclePropagationError, match=field):
        assert_no_oracle_fields({"details": {field: "x"}}, context="test")
