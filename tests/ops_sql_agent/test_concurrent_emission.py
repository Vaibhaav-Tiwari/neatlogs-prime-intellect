"""Identity binding and concurrency safety for corpus emission.

Three defects live here, and all three were silent. None would have failed a test, raised an
exception, or looked wrong in a log; each would have shown up as inexplicable corpus data
weeks later.

1. **`neatlogs.identify` was called without `with`.** It is a ``@contextmanager`` over
   ``contextvars``, so a bare call builds the context manager, discards it, and never runs the
   generator body -- ``_session_id.set()`` never happens. Paired with a bare
   ``except Exception: pass`` the failure was perfectly quiet, and every trace emitted to that
   point carried no session id at all.

2. **The MCP reader was shared across threads.** Concurrent ``get_trace_context`` calls
   interleaved on one HTTP session and a request came back with a *different* trace. Measured:
   ``MCP get_trace_context returned trace 'a69b959b...' when asked for '6a01b910...'``. The
   delivery check caught it; without that check one episode's spans would have been attributed
   to another episode's manifest row.

3. **The manifest append was unguarded.** Rows run to ~7.7 KB, past the 4096-byte ``PIPE_BUF``
   below which an ``O_APPEND`` write is atomic, so two threads appending at once could
   interleave mid-line. The result is a row that is not valid JSON, discovered at extraction
   time and looking like a parser bug rather than a race.

Emission runs concurrently because the endpoint shows no throttling to at least 24 workers, so
these are not hypothetical paths -- they are the paths a real corpus emission takes.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

from neatlogs.core.identity import current_session_id

from workloads.ops_sql_agent.episode import EpisodeRunner, episode_id_for, read_manifest
from workloads.ops_sql_agent.instrumentation import NeatlogsSession
from workloads.ops_sql_agent.reference_agents import competent_factory
from workloads.ops_sql_agent.scenarios import SCENARIOS, get_scenario


def _offline_active_session() -> NeatlogsSession:
    """A session that reports ``active`` without any network or credential.

    `_identify` short-circuits on an inactive session, so an inactive one would make the
    identity tests vacuously green.
    """
    session = NeatlogsSession(workflow_name="nl2vf_ops_sql_agent_test", api_key="fake-key")
    session.enabled = True
    session._started = True
    assert session.active
    return session


def _runner(**kwargs) -> EpisodeRunner:
    return EpisodeRunner(
        llm_factory=competent_factory,
        sleeper=lambda _: None,
        verify_delivery=False,
        require_observable_clock=False,
        **kwargs,
    )


# --------------------------------------------------------------------------------------
# 1. Identity binding
# --------------------------------------------------------------------------------------


def test_a_bare_identify_call_sets_nothing() -> None:
    """Pins the defect, so the bug cannot be reintroduced as an "obvious simplification".

    Without this, someone tidying `_identify` back into a one-liner would reproduce the exact
    silent failure. The assertion is about the SDK's contract, not our code.
    """
    import neatlogs

    neatlogs.identify(session_id="BARE-CALL-DOES-NOTHING")
    assert current_session_id() is None


def test_identify_binds_the_episode_id_for_the_duration_of_the_block() -> None:
    runner = _runner(session=_offline_active_session())
    episode_id = episode_id_for("control_clean_refund_physical_us", 1)
    assert current_session_id() is None
    with runner._identify(episode_id):
        assert current_session_id() == episode_id
    assert current_session_id() is None, "the binding must not leak past the block"


def test_identity_is_bound_while_the_root_span_is_created() -> None:
    """The SDK stamps identity on the **root span only**.

    So binding before the span and releasing before it is created would be useless even once
    the `with` was correct. This spies inside `_run_traced`, which is where the root span is
    opened.
    """
    seen: dict[str, str | None] = {}

    class Spy(EpisodeRunner):
        def _run_traced(self, agent, scenario, episode_id):
            seen[episode_id] = current_session_id()
            return super()._run_traced(agent, scenario, episode_id)

    runner = Spy(
        llm_factory=competent_factory,
        sleeper=lambda _: None,
        verify_delivery=False,
        require_observable_clock=False,
        session=_offline_active_session(),
    )
    result = runner.run(get_scenario("control_clean_refund_physical_us"), 1)
    assert seen == {result.episode_id: result.episode_id}


def test_an_inactive_session_still_runs_the_episode() -> None:
    """Identity is observability: without a session the episode must proceed, not fail."""
    runner = _runner(session=None)
    with runner._identify("whatever"):
        assert current_session_id() is None
    assert runner.run(get_scenario("control_clean_refund_physical_us"), 1).passed


def test_identity_does_not_leak_between_threads() -> None:
    """`contextvars` are per-thread, which is what makes concurrent emission attributable.

    If identity were process-global, two concurrent episodes would overwrite each other's
    session id and the trace-to-manifest mapping would be silently cross-wired.
    """
    runner = _runner(session=_offline_active_session())
    observed: dict[str, str | None] = {}
    barrier = threading.Barrier(2)

    def bind(name: str) -> None:
        with runner._identify(name):
            barrier.wait(timeout=10)  # force genuine overlap
            observed[name] = current_session_id()

    threads = [threading.Thread(target=bind, args=(n,)) for n in ("scn_a:seed1", "scn_b:seed1")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    assert observed == {"scn_a:seed1": "scn_a:seed1", "scn_b:seed1": "scn_b:seed1"}


# --------------------------------------------------------------------------------------
# 2. The per-thread MCP reader
# --------------------------------------------------------------------------------------


def test_each_thread_gets_its_own_mcp_reader() -> None:
    """One shared reader answered a readback with another thread's trace.

    Distinctness is checked by holding the reader **objects**, not their ``id()``. A test that
    collected ids would be unsound: once a thread's reader is garbage collected CPython is free
    to reuse its address, so two genuinely distinct readers can report the same id and the test
    fails for a reason that has nothing to do with the property. A barrier also keeps every
    thread alive simultaneously, which is the situation the bug actually occurred in.
    """
    session = _offline_active_session()
    readers: list[object] = []
    lock = threading.Lock()
    barrier = threading.Barrier(4)

    def grab() -> None:
        reader = session._reader
        barrier.wait(timeout=10)  # all four readers alive at once
        with lock:
            readers.append(reader)

    threads = [threading.Thread(target=grab) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    assert len(readers) == 4
    for index, reader in enumerate(readers):
        for other in readers[index + 1 :]:
            assert reader is not other, "threads shared a reader"


def test_the_reader_is_stable_within_one_thread() -> None:
    """Per-thread, not per-call: a new client per readback would be wasteful, not just odd."""
    session = _offline_active_session()
    assert session._reader is session._reader


# --------------------------------------------------------------------------------------
# 3. The manifest under concurrency
# --------------------------------------------------------------------------------------


def test_concurrent_episodes_produce_a_valid_manifest(tmp_path) -> None:
    """Every row must be parseable JSON and every episode must appear exactly once."""
    path = tmp_path / "episodes.jsonl"
    runner = _runner(session=None, manifest_path=path)
    plan = [(s, 7) for s in SCENARIOS[:24]]

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda item: runner.run(*item), plan))

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(plan)
    for line in lines:
        json.loads(line)  # raises if a write interleaved mid-row

    rows = read_manifest(path)
    assert len({row["episode_id"] for row in rows}) == len(plan)


def test_manifest_rows_are_large_enough_for_the_race_to_be_real(tmp_path) -> None:
    """Guards the premise of the lock.

    If rows were comfortably under 4096 bytes an `O_APPEND` write would be atomic and the lock
    would be cargo cult. They are not: this pins that fact, so the reasoning stays checkable.
    """
    path = tmp_path / "one.jsonl"
    runner = _runner(session=None, manifest_path=path)
    runner.run(get_scenario("control_clean_refund_physical_us"), 1)
    (line,) = path.read_text(encoding="utf-8").splitlines()
    assert len(line.encode("utf-8")) > 4096


def test_results_and_manifest_agree_after_concurrent_runs(tmp_path) -> None:
    """`results` is appended under the same lock, so the two views cannot diverge."""
    path = tmp_path / "episodes.jsonl"
    runner = _runner(session=None, manifest_path=path)
    plan = [(s, 11) for s in SCENARIOS[:16]]

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda item: runner.run(*item), plan))

    assert len(runner.results) == len(plan)
    assert {r.episode_id for r in runner.results} == {
        row["episode_id"] for row in read_manifest(path)
    }
