"""``nl2vf extract`` command wiring.

The command surface is tested without a network: the MCP client is constructed inside the
command body, so the test substitutes a transport-backed client. What matters here is that the
flags reach the pipeline, that sealing is refused when a lock already exists, and that the
Dataset freeze is *printed* rather than executed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parent))

from test_extract_pipeline import build_server, recorded_population  # noqa: E402

from nl2vf.cli import app  # noqa: E402
from nl2vf.extract import mcp as mcp_module  # noqa: E402

runner = CliRunner()


@pytest.fixture
def offline_mcp(monkeypatch: pytest.MonkeyPatch):
    """Point ``NeatlogsMcpClient()`` at the recorded corpus instead of the network."""
    results, traces = recorded_population()
    server = build_server(results=results, traces=traces)
    real = mcp_module.NeatlogsMcpClient

    def factory(*_args, **_kwargs):
        return real(
            "test-key",
            url="https://x.test/mcp",
            client=httpx.Client(transport=server.transport()),
            min_interval_s=0.0,
            sleeper=lambda _s: None,
        )

    monkeypatch.setattr(mcp_module, "NeatlogsMcpClient", factory)
    return server


def test_extract_writes_bundles_lock_and_report(offline_mcp, tmp_path: Path):
    out = tmp_path / "incidents"
    lock = tmp_path / "holdout_lock.json"
    result = runner.invoke(
        app,
        [
            "extract",
            "--workload",
            "ops_sql_agent",
            "--out",
            str(out),
            "--holdout-lock",
            str(lock),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "extracted 12 incident(s)" in result.output
    assert lock.is_file()
    sealed = json.loads(lock.read_text())
    assert sealed["digest"]
    assert set(sealed["holdout_trace_ids"]).isdisjoint(sealed["compile_trace_ids"])
    report = json.loads((out / "extraction_report.json").read_text())
    assert report["totals"]["incidents"] == 12
    assert len(list(out.glob("scenario__*.json"))) == 12


def test_no_seal_plans_without_writing(offline_mcp, tmp_path: Path):
    lock = tmp_path / "holdout_lock.json"
    result = runner.invoke(
        app,
        [
            "extract",
            "-w",
            "ops_sql_agent",
            "--out",
            str(tmp_path / "i"),
            "--holdout-lock",
            str(lock),
            "--no-seal",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "holdout_lock.json NOT written" in result.output
    assert not lock.exists()


def test_resealing_without_the_flag_exits_nonzero(offline_mcp, tmp_path: Path):
    """The run-once protection has to hold at the CLI boundary, not just in the library."""
    lock = tmp_path / "holdout_lock.json"
    args = [
        "extract",
        "-w",
        "ops_sql_agent",
        "--out",
        str(tmp_path / "i"),
        "--holdout-lock",
        str(lock),
    ]
    assert runner.invoke(app, args).exit_code == 0
    before = lock.read_text()
    second = runner.invoke(app, args)
    assert second.exit_code == 2
    assert "indistinguishable from leaking" in second.output
    assert lock.read_text() == before, "a refused reseal must not touch the lock"


def test_reseal_flag_allows_a_deliberate_overwrite(offline_mcp, tmp_path: Path):
    lock = tmp_path / "holdout_lock.json"
    args = [
        "extract",
        "-w",
        "ops_sql_agent",
        "--out",
        str(tmp_path / "i"),
        "--holdout-lock",
        str(lock),
    ]
    runner.invoke(app, args)
    result = runner.invoke(app, [*args, "--reseal"])
    assert result.exit_code == 0, result.output
    assert "RESEALED" in json.loads(lock.read_text())["note"]


def test_dataset_freeze_is_printed_not_run(offline_mcp, tmp_path: Path):
    result = runner.invoke(
        app,
        [
            "extract",
            "-w",
            "ops_sql_agent",
            "--out",
            str(tmp_path / "i"),
            "--holdout-lock",
            str(tmp_path / "lock.json"),
            "--freeze-dataset",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "HUMAN OAuth CLI login" in result.output
    assert "neatlogs local connect" in result.output
    assert "neatlogs datasets from-traces" in result.output


def test_seed_flag_changes_the_split(offline_mcp, tmp_path: Path):
    holdouts = []
    for seed in ("1", "2"):
        lock = tmp_path / f"lock-{seed}.json"
        result = runner.invoke(
            app,
            [
                "extract",
                "-w",
                "ops_sql_agent",
                "--out",
                str(tmp_path / f"i{seed}"),
                "--holdout-lock",
                str(lock),
                "--seed",
                seed,
            ],
        )
        assert result.exit_code == 0, result.output
        holdouts.append(json.loads(lock.read_text())["holdout_trace_ids"])
    assert holdouts[0] != holdouts[1]


def test_controls_flag_caps_pairing(offline_mcp, tmp_path: Path):
    out = tmp_path / "i"
    result = runner.invoke(
        app,
        [
            "extract",
            "-w",
            "ops_sql_agent",
            "--out",
            str(out),
            "--holdout-lock",
            str(tmp_path / "lock.json"),
            "--controls",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output
    for path in out.glob("scenario__*.json"):
        assert len(json.loads(path.read_text())["control_traces"]) == 1


def test_empty_corpus_exits_nonzero_rather_than_sealing_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    server = build_server()
    real = mcp_module.NeatlogsMcpClient
    monkeypatch.setattr(
        mcp_module,
        "NeatlogsMcpClient",
        lambda *_a, **_k: real(
            "k",
            url="https://x.test/mcp",
            client=httpx.Client(transport=server.transport()),
            min_interval_s=0.0,
            sleeper=lambda _s: None,
        ),
    )
    result = runner.invoke(
        app,
        [
            "extract",
            "-w",
            "ops_sql_agent",
            "--out",
            str(tmp_path / "i"),
            "--holdout-lock",
            str(tmp_path / "lock.json"),
        ],
    )
    assert result.exit_code == 1
    assert "no holdout lock was written" in result.output


def test_extract_help_still_works_without_credentials():
    """Help must render, exit 0, and touch neither the network nor a credential."""
    result = runner.invoke(app, ["extract", "--help"])
    assert result.exit_code == 0, result.output
    assert "Usage" in result.output


def test_extract_declares_the_flags_the_runbooks_depend_on():
    """Asserted against the declared parameters, not the rendered help.

    An earlier version of this test grepped ``--help`` output and was green locally but red in
    CI: rich elides long option names to fit the terminal, and the panel got wider when
    ``--seed``/``--seal``/``--reseal``/``--manifest``/``--workflow-name`` were added. Widening
    ``COLUMNS`` did not fix it, because the elision depends on how rich resolves the console
    size rather than on that variable alone.

    Introspecting the Click command tests the actual contract -- that these flags exist and are
    spelled this way -- and cannot be perturbed by a renderer or a terminal width. The test
    above still covers "help renders and exits 0".
    """
    import typer.main

    command = typer.main.get_command(app).commands["extract"]
    declared = {opt for param in command.params for opt in param.opts}
    for flag in (
        "--workload",
        "--out",
        "--controls",
        "--holdout-fraction",
        "--holdout-lock",
        "--limit",
        "--seed",
        "--seal",
        "--reseal",
        "--manifest",
        "--workflow-name",
        "--allow-scenario-clusters",
        "--freeze-dataset",
    ):
        assert flag in declared, f"{flag} is referenced by the runbooks but not declared"


def test_cli_refuses_to_seal_an_incomplete_corpus(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A rate-limited run must exit non-zero and write NO lock.

    This is the CLI half of the measured hazard: the library knows the corpus is incomplete,
    and the command must not turn that into a sealed lock.
    """
    from conftest_extract import rpc_error
    from test_extract_pipeline import build_server, recorded_population

    results, traces = recorded_population()
    server = build_server(results=results, traces=traces)
    victim = sorted(traces)[0]
    real = server.handlers["get_trace_context"]
    server.handlers["get_trace_context"] = lambda a: (
        rpc_error("Too many requests, please try again later")
        if a.get("trace_id") == victim
        else real(a)
    )
    real_client = mcp_module.NeatlogsMcpClient
    monkeypatch.setattr(
        mcp_module,
        "NeatlogsMcpClient",
        lambda *_a, **_k: real_client(
            "k",
            url="https://x.test/mcp",
            client=httpx.Client(transport=server.transport()),
            min_interval_s=0.0,
            sleeper=lambda _s: None,
        ),
    )
    lock = tmp_path / "holdout_lock.json"
    result = runner.invoke(
        app,
        ["extract", "-w", "ops_sql_agent", "--out", str(tmp_path / "i"),
         "--holdout-lock", str(lock)],
    )
    assert result.exit_code == 3, result.output
    assert "REFUSING TO SEAL" in result.output
    assert not lock.exists(), "no lock may be written from an incomplete corpus"
    # The bundles and report are still written, so the run is inspectable.
    assert (tmp_path / "i" / "extraction_report.json").is_file()
