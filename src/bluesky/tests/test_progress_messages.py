import io
import itertools
import sys
import time

import pytest

import bluesky.plan_stubs as bps
import bluesky.plans as bp
from bluesky import Msg
from bluesky.utils import IllegalMessageSequence, PlanProgress, ProgressBarManager, RunEngineInterrupted


def test_declare_progress_returns_status(RE):
    statuses = []

    def plan():
        status = yield Msg("declare_progress", name="scan")
        statuses.append(status)
        yield Msg("update_progress", name="scan", done=True)

    RE(plan())
    assert len(statuses) == 1
    assert isinstance(statuses[0], PlanProgress)
    assert statuses[0].name == "scan"
    assert statuses[0].done is True


def test_update_progress_notifies_watchers(RE):
    updates = []

    def plan():
        status = yield Msg("declare_progress", name="moving")
        status.watch(lambda **kw: updates.append(kw))
        yield Msg("update_progress", name="moving", current=3, initial=0, target=10, unit="mm")
        yield Msg("update_progress", name="moving", fraction=0.8)
        yield Msg("update_progress", name="moving", done=True)

    RE(plan())
    assert len(updates) == 3
    assert updates[0]["current"] == 3
    assert updates[0]["target"] == 10
    assert updates[0]["unit"] == "mm"
    assert updates[1]["fraction"] == 0.8
    # The earlier initial/target/unit carry over, so the fraction is shown in mm.
    assert (updates[1]["current"], updates[1]["target"], updates[1]["unit"]) == (8.0, 10, "mm")
    # finish() replays the last state at 100% (current == target)
    assert updates[2]["current"] == updates[2]["target"] == 10


def test_declare_progress_defaults_fill_updates(RE):
    updates = []

    def plan():
        status = yield from bps.declare_progress("scan", initial=0, target=10, unit="step", precision=2)
        status.watch(lambda **kw: updates.append(kw))
        yield from bps.update_progress("scan", current=4)
        yield from bps.update_progress("scan", current=5, target=20, unit="point")
        yield from bps.update_progress("scan", current=6)
        yield from bps.update_progress("scan", done=True)

    RE(plan())
    keys = ("current", "initial", "target", "unit", "precision")
    # The first entry is the declaration's own update, replayed on ``watch``.
    assert [tuple(u[k] for k in keys) for u in updates[:4]] == [
        (0, 0, 10, "step", 2),
        (4, 0, 10, "step", 2),
        (5, 0, 20, "point", 2),
        # Values given in an update carry over to later ones.
        (6, 0, 20, "point", 2),
    ]


@pytest.mark.parametrize(
    "declared, update, expected",
    [
        # Converted using the declared scale, or the update's own.
        ({"initial": 0, "target": 10}, {}, (4.0, 0, 10)),
        ({}, {"initial": 10, "target": 20}, (14.0, 10, 20)),
        ({"initial": (0, 0), "target": (2, 4)}, {}, ((0.8, 1.6), (0, 0), (2, 4))),
        # No numeric scale to convert to: drawn as a 0-1 bar.
        ({}, {}, (0.4, 0, 1)),
        ({"initial": "start", "target": "end"}, {}, (0.4, 0, 1)),
    ],
)
def test_update_progress_fraction_converted_to_position(RE, declared, update, expected):
    updates = []

    def plan():
        status = yield from bps.declare_progress("scan", **declared)
        status.watch(lambda **kw: updates.append(kw))
        yield from bps.update_progress("scan", fraction=0.4, **update)
        yield from bps.update_progress("scan", done=True)

    RE(plan())
    last = next(u for u in updates if u["fraction"] == 0.4)
    assert (last["current"], last["initial"], last["target"]) == expected


def test_declare_progress_without_defaults_keeps_behaviour(RE):
    updates = []

    def plan():
        status = yield from bps.declare_progress("scan")
        status.watch(lambda **kw: updates.append(kw))
        yield from bps.update_progress("scan", current=4)
        yield from bps.update_progress("scan", done=True)

    RE(plan())
    # No update until the plan sends one, and nothing is filled in for it.
    assert (updates[0]["current"], updates[0]["initial"], updates[0]["target"], updates[0]["unit"]) == (
        4,
        None,
        None,
        "unit",
    )


def test_update_progress_invalid_name(RE):
    def plan():
        yield Msg("update_progress", name="nonexistent", fraction=0.5)

    with pytest.raises(IllegalMessageSequence, match="No progress scope named 'nonexistent'"):
        RE(plan())


def test_declare_progress_duplicate_name(RE):
    def plan():
        yield Msg("declare_progress", name="scan")
        yield Msg("declare_progress", name="scan")

    with pytest.raises(IllegalMessageSequence, match="already open"):
        RE(plan())


def test_declare_progress_invalid_parent(RE):
    def plan():
        yield Msg("declare_progress", name="child", parent="nonexistent")

    with pytest.raises(IllegalMessageSequence, match="does not exist"):
        RE(plan())


def test_declare_progress_with_parent(RE):
    statuses = []

    def plan():
        yield Msg("declare_progress", name="outer")
        inner = yield Msg("declare_progress", name="inner", parent="outer")
        statuses.append(inner)
        yield Msg("update_progress", name="inner", done=True)
        yield Msg("update_progress", name="outer", done=True)

    RE(plan())
    assert statuses[0].parent is not None
    assert statuses[0].parent.name == "outer"


def test_progress_hook_called(RE):
    hook_calls = []
    RE.progress_hook = lambda x: hook_calls.append(x)

    def plan():
        yield Msg("declare_progress", name="scan")
        yield Msg("update_progress", name="scan", done=True)

    RE(plan())
    # declare: [status] (first, no prior to clear); done: None (clear), no active
    assert len(hook_calls) == 2
    assert isinstance(hook_calls[0], list)
    (status,) = hook_calls[0]
    assert isinstance(status, PlanProgress)
    assert hook_calls[1] is None


def test_progress_hook_lists_children_under_their_parent(RE):
    hook_calls = []
    RE.progress_hook = hook_calls.append

    def plan():
        yield Msg("declare_progress", name="p1")
        yield Msg("declare_progress", name="p2")
        yield Msg("declare_progress", name="c1", parent="p1")
        yield Msg("declare_progress", name="c2", parent="p2")

    RE(plan())
    # The last list sent before the end-of-plan cleanup (which sends None).
    assert [s.name for s in hook_calls[-2]] == ["p1", "c1", "p2", "c2"]
    assert hook_calls[-1] is None


def test_progress_hidden_while_paused(RE):
    hook_calls = []
    RE.progress_hook = hook_calls.append

    def plan():
        yield Msg("declare_progress", name="scan")
        yield Msg("checkpoint")
        yield Msg("pause")
        yield Msg("update_progress", name="scan", done=True)

    with pytest.raises(RunEngineInterrupted):
        RE(plan())
    assert hook_calls[-1] is None
    calls_while_paused = len(hook_calls)

    RE.resume()
    assert [s.name for s in hook_calls[calls_while_paused]] == ["scan"]
    assert hook_calls[-1] is None


def test_progress_manager_does_not_accumulate_watchers_on_open_scopes(RE, monkeypatch):
    """Declaring and finishing child scopes does not add watchers to their open parent."""
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    RE.progress_hook = ProgressBarManager().new_stream()
    watcher_counts = []

    def plan():
        parent = yield Msg("declare_progress", name="experiment")
        for i in range(5):
            yield Msg("declare_progress", name=f"scan_{i}", parent="experiment")
            yield Msg("update_progress", name=f"scan_{i}", done=True)
        watcher_counts.append(len(parent._watchers))
        yield Msg("update_progress", name="experiment", done=True)

    RE(plan())
    assert watcher_counts == [1]


def test_progress_hook_orders_parents_before_children(RE):
    hook_calls = []
    RE.progress_hook = lambda x: hook_calls.append(x)

    def plan():
        yield Msg("declare_progress", name="outer")
        yield Msg("declare_progress", name="child_a", parent="outer")
        yield Msg("update_progress", name="child_a", done=True)
        yield Msg("declare_progress", name="child_b", parent="outer")
        yield Msg("update_progress", name="child_b", done=True)
        yield Msg("update_progress", name="outer", done=True)

    RE(plan())
    # Every non-None rebuild must list the parent before any of its children.
    for call in hook_calls:
        if call:
            names = [s.name for s in call]
            assert names[0] == "outer"
            for child in ("child_a", "child_b"):
                if child in names:
                    assert names.index("outer") < names.index(child)


def test_progress_auto_cleanup_on_run_end(RE):
    hook_calls = []
    RE.progress_hook = lambda x: hook_calls.append(x)

    def plan():
        yield Msg("declare_progress", name="scan")
        yield Msg("update_progress", name="scan", fraction=0.5)
        # Plan ends without done=True — cleanup should finish it

    RE(plan())
    # declare -> {status}, auto-cleanup -> None
    assert hook_calls[-1] is None


def test_reuse_name_after_done(RE):
    """After closing a progress scope, the same name can be reused."""

    def plan():
        yield Msg("declare_progress", name="step")
        yield Msg("update_progress", name="step", done=True)
        yield Msg("declare_progress", name="step")
        yield Msg("update_progress", name="step", done=True)

    RE(plan())  # should not raise


def test_plan_stub_progress_wrappers(RE):
    """The declare_progress/update_progress plan stubs emit the right messages."""
    updates = []

    def plan():
        status = yield from bps.declare_progress("scope")
        status.watch(lambda **kw: updates.append(kw))
        yield from bps.update_progress("scope", current=1, initial=0, target=2, unit="mm")
        yield from bps.update_progress("scope", done=True)

    RE(plan())
    assert len(updates) == 2
    assert updates[0]["current"] == 1
    assert updates[0]["target"] == 2
    assert updates[0]["unit"] == "mm"
    # finish() replays the last state at 100% (current == target)
    assert updates[1]["current"] == updates[1]["target"] == 2
    assert updates[1]["unit"] == "mm"


def test_scan_emits_progress_messages(RE, hw):
    """bp.scan threads progress_scope through scan_nd."""
    msgs = []
    RE.msg_hook = lambda msg: msgs.append(msg)
    RE(bp.scan([hw.det], hw.motor, -1, 1, 5, progress_scope="scan"))

    declares = [m for m in msgs if m.command == "declare_progress"]
    updates = [m for m in msgs if m.command == "update_progress"]
    assert len(declares) == 1
    assert declares[0].kwargs["name"] == "scan"
    assert declares[0].kwargs["parent"] is None
    # The scale is declared once; the declaration reports the initial 0%.
    assert (declares[0].kwargs["initial"], declares[0].kwargs["target"]) == (0, 5)

    steps = [m for m in updates if not m.kwargs.get("done")]
    assert [m.kwargs["current"] for m in steps] == [1, 2, 3, 4, 5]
    assert all(m.kwargs["target"] is None for m in steps)
    assert updates[-1].kwargs["done"] is True


def test_grid_scan_emits_progress_messages(RE, hw):
    """bp.grid_scan threads progress_scope through scan_nd with a 2D cycler."""
    msgs = []
    RE.msg_hook = lambda msg: msgs.append(msg)
    RE(
        bp.grid_scan(
            [hw.det],
            hw.motor1,
            -1,
            1,
            2,
            hw.motor2,
            -1,
            1,
            3,
            progress_scope="grid",
        )
    )

    declares = [m for m in msgs if m.command == "declare_progress"]
    updates = [m for m in msgs if m.command == "update_progress"]
    assert len(declares) == 1
    assert declares[0].kwargs["name"] == "grid"
    assert (declares[0].kwargs["initial"], declares[0].kwargs["target"]) == (0, 6)

    steps = [m for m in updates if not m.kwargs.get("done")]
    assert [m.kwargs["current"] for m in steps] == [1, 2, 3, 4, 5, 6]  # 2 x 3 grid
    assert updates[-1].kwargs["done"] is True


def test_grid_scan_per_dim_progress_positions(RE, hw):
    """per_dim_progress reports each axis position zero-based-decoded from a 1-based count."""
    msgs = []
    RE.msg_hook = lambda msg: msgs.append(msg)
    RE(
        bp.grid_scan(
            [hw.det],
            hw.motor1,
            -1,
            1,
            2,
            hw.motor2,
            -1,
            1,
            3,
            progress_scope="grid",
            per_dim_progress=True,
        )
    )

    updates = [m for m in msgs if m.command == "update_progress" and not m.kwargs.get("done")]
    outer = [m.kwargs["current"] for m in updates if m.kwargs["name"] == f"grid/{hw.motor1.name}"]
    inner = [m.kwargs["current"] for m in updates if m.kwargs["name"] == f"grid/{hw.motor2.name}"]

    # Each axis starts at 0 through its declaration, so updates begin at the first point.
    # Inner axis cycles 1,2,3 per outer step; outer axis ticks over after each
    # full inner sweep. A one-based decomposition would shift the inner sequence.
    assert inner == [1, 2, 3, 1, 2, 3]
    assert outer == [0, 0, 1, 1, 1, 2]


@pytest.mark.parametrize("snake_axes", [False, True])
def test_list_grid_scan_per_dim_progress_positions(RE, hw, snake_axes):
    """list_grid_scan reports per-axis progress like grid_scan, with or without snaking."""
    msgs = []
    RE.msg_hook = lambda msg: msgs.append(msg)
    RE(
        bp.list_grid_scan(
            [hw.det],
            hw.motor1,
            [-1, 1],
            hw.motor2,
            [-1, 0, 1],
            snake_axes=snake_axes,
            progress_scope="grid",
            per_dim_progress=True,
        )
    )

    updates = [m for m in msgs if m.command == "update_progress" and not m.kwargs.get("done")]
    outer = [m.kwargs["current"] for m in updates if m.kwargs["name"] == f"grid/{hw.motor1.name}"]
    inner = [m.kwargs["current"] for m in updates if m.kwargs["name"] == f"grid/{hw.motor2.name}"]
    assert inner == [1, 2, 3, 1, 2, 3]
    assert outer == [0, 0, 1, 1, 1, 2]


def test_grid_scan_per_dim_progress_1d_per_step(RE, hw):
    """A 1-D per_step(detectors, motor, step) receives the motor and scalar step."""
    calls = []

    def per_step(detectors, motor, step):
        calls.append((motor, step))
        yield from bps.one_1d_step(detectors, motor, step)

    RE(
        bp.grid_scan(
            [hw.det],
            hw.motor1,
            -1,
            1,
            3,
            per_step=per_step,
            progress_scope="grid",
            per_dim_progress=True,
        )
    )

    assert calls == [(hw.motor1, -1.0), (hw.motor1, 0.0), (hw.motor1, 1.0)]


def test_grid_scan_per_dim_progress_validates_per_step(RE, hw):
    """per_step signatures are still validated when wrapped for per-dimension progress."""

    def bad_per_step(a, b, c): ...

    with pytest.raises(TypeError, match="per_step must be a callable"):
        RE(
            bp.grid_scan(
                [hw.det],
                hw.motor1,
                -1,
                1,
                3,
                per_step=bad_per_step,
                progress_scope="grid",
                per_dim_progress=True,
            )
        )

    def per_step_1d(detectors, motor, step): ...

    with pytest.raises(TypeError, match="assumes 1D trajectory"):
        RE(
            bp.grid_scan(
                [hw.det],
                hw.motor1,
                -1,
                1,
                2,
                hw.motor2,
                -1,
                1,
                3,
                per_step=per_step_1d,
                progress_scope="grid",
                per_dim_progress=True,
            )
        )


@pytest.mark.parametrize("per_dim_progress", [False, True])
def test_grid_scan_per_dim_progress_keeps_predeclare(RE, hw, monkeypatch, per_dim_progress):
    """Per-dimension progress does not change whether the primary stream is predeclared."""
    monkeypatch.setattr(bp, "BLUESKY_PREDECLARE", True)
    msgs = []
    RE.msg_hook = lambda msg: msgs.append(msg)
    RE(
        bp.grid_scan(
            [hw.det],
            hw.motor1,
            -1,
            1,
            2,
            hw.motor2,
            -1,
            1,
            3,
            progress_scope="grid",
            per_dim_progress=per_dim_progress,
        )
    )

    commands = [m.command for m in msgs]
    assert commands[commands.index("open_run") + 1] == "declare_stream"


def test_scan_nd_progress_dims_validation(RE, hw):
    from cycler import cycler

    cy = cycler(hw.motor1, [1, 2]) * cycler(hw.motor2, [1, 2, 3])
    with pytest.raises(ValueError, match="requires progress_scope"):
        RE(bp.scan_nd([hw.det], cy, progress_dims=[("motor1", 2), ("motor2", 3)]))
    with pytest.raises(ValueError, match="does not match"):
        RE(bp.scan_nd([hw.det], cy, progress_scope="s", progress_dims=[("motor1", 2), ("motor2", 2)]))


def test_count_emits_progress_messages(RE, hw):
    """bp.count threads progress_scope through repeat."""
    msgs = []
    RE.msg_hook = lambda msg: msgs.append(msg)
    RE(bp.count([hw.det], num=3, progress_scope="count"))

    declares = [m for m in msgs if m.command == "declare_progress"]
    updates = [m for m in msgs if m.command == "update_progress"]
    assert len(declares) == 1
    assert declares[0].kwargs["name"] == "count"
    assert (declares[0].kwargs["initial"], declares[0].kwargs["target"]) == (0, 3)

    assert [m.kwargs["current"] for m in updates] == [1, 2, 3]
    assert updates[-1].kwargs["done"] is True


def test_tune_centroid_emits_progress_messages(RE, hw):
    msgs = []
    RE.msg_hook = lambda msg: msgs.append(msg)
    RE(bp.tune_centroid([hw.det], "det", hw.motor, -1.5, 1.5, 0.05, num=10, progress_scope="tune"))

    declares = [m for m in msgs if m.command == "declare_progress"]
    updates = [m for m in msgs if m.command == "update_progress"]
    assert len(declares) == 1
    assert declares[0].kwargs["name"] == "tune"
    assert declares[0].kwargs["parent"] is None

    steps = [m for m in updates if not m.kwargs.get("done")]
    # The adaptive plan has no fixed point count, so progress is a fraction.
    fractions = [m.kwargs["fraction"] for m in steps]
    assert fractions[0] == 0.0
    assert all(0.0 <= f <= 1.0 for f in fractions)
    assert all(b >= a for a, b in zip(fractions, fractions[1:]))
    assert fractions[-1] == pytest.approx(1.0)
    # The unit is declared once rather than repeated on every update.
    assert declares[0].kwargs["unit"] == "step"
    assert all(m.kwargs["unit"] is None for m in steps)

    dones = [m for m in updates if m.kwargs.get("done")]
    assert len(dones) == 1
    assert updates[-1].kwargs["done"] is True


def test_progress_elapsed_measured_on_status():
    """time_elapsed is measured on the status so rate/ETA survive bar rebuilds."""
    status = PlanProgress("scan")
    time.sleep(0.05)
    states = []
    status.watch(lambda **kw: states.append(kw))
    status._notify(current=1, initial=0, target=10, unit="step")

    # Elapsed reflects the status age, not a per-notification reset to ~0.
    assert states[-1]["time_elapsed"] is not None
    assert states[-1]["time_elapsed"] >= 0.05


def test_finish_preserves_scale_and_unit():
    """finish() completes the bar at the last-known scale/unit, not a bare fraction."""
    status = PlanProgress("scan")
    states = []
    status.watch(lambda **kw: states.append(kw))
    status._notify(current=3, initial=0, target=10, unit="step")
    status.finish()

    assert status.done is True
    assert states[-1]["current"] == states[-1]["target"] == 10
    assert states[-1]["unit"] == "step"


def test_declare_progress_not_replayed_on_resume(RE):
    """A scope declared after a checkpoint is not re-declared when the plan is rewound."""
    statuses = []

    def plan():
        yield Msg("checkpoint")
        status = yield Msg("declare_progress", name="scan")
        statuses.append(status)
        yield Msg("pause")
        yield Msg("update_progress", name="scan", done=True)

    with pytest.raises(RunEngineInterrupted):
        RE(plan())
    RE.resume()

    assert len(statuses) == 1
    assert statuses[0].done
    assert RE._progress_scopes == {}


def test_update_progress_replayed_on_resume(RE):
    """Replayed updates reach their original scope; a replayed done=True is a no-op."""
    updates = []

    def plan():
        status = yield Msg("declare_progress", name="scan")
        status.watch(lambda **kw: updates.append(kw["current"]))
        yield Msg("checkpoint")
        yield Msg("update_progress", name="scan", current=1, initial=0, target=2)
        yield Msg("update_progress", name="scan", done=True)
        yield Msg("pause")

    with pytest.raises(RunEngineInterrupted):
        RE(plan())
    RE.resume()

    # The scope finished before the pause, so neither replayed message reaches it.
    assert updates == [1, 2]
    assert RE._progress_scopes == {}


def test_builtin_plans_progress_units(RE, hw):
    """progress_units sets the unit of every update; count defaults to count, scans to step."""
    seen: set[str] = set()

    def progress_hook(statuses):
        for status in statuses or []:
            status.watch(lambda **kw: seen.add(kw["unit"]))

    RE.progress_hook = progress_hook

    def units():
        found = set(seen)
        seen.clear()
        return found

    RE(bp.count([hw.det], num=2, progress_scope="count"))
    assert units() == {"count"}
    RE(bp.scan([hw.det], hw.motor, -1, 1, 3, progress_scope="scan"))
    assert units() == {"step"}
    RE(
        bp.grid_scan(
            [hw.det],
            hw.motor1,
            -1,
            1,
            2,
            hw.motor2,
            -1,
            1,
            2,
            progress_scope="grid",
            per_dim_progress=True,
            progress_units="point",
        )
    )
    assert units() == {"point"}
    RE(bp.adaptive_scan([hw.det], "det", hw.motor, -1, 1, 0.5, 1, 0.1, True, progress_scope="adaptive"))
    assert units() == {"step"}


def test_update_progress_replay_shows_rewind(RE):
    """A replayed update to a still-open scope moves the bar back to its earlier value."""
    updates = []

    def plan():
        status = yield Msg("declare_progress", name="scan")
        status.watch(lambda **kw: updates.append(kw["current"]))
        yield Msg("checkpoint")
        yield Msg("update_progress", name="scan", current=1, initial=0, target=3)
        yield Msg("update_progress", name="scan", current=2, initial=0, target=3)
        yield Msg("pause")
        yield Msg("update_progress", name="scan", done=True)

    with pytest.raises(RunEngineInterrupted):
        RE(plan())
    RE.resume()

    assert updates == [1, 2, 1, 2, 3]


def test_replayed_done_does_not_close_reused_scope_name(RE):
    """A replayed done=True for a finished scope leaves a new scope with the same name open."""
    statuses = []

    def plan():
        yield Msg("checkpoint")
        statuses.append((yield Msg("declare_progress", name="scan")))
        yield Msg("update_progress", name="scan", done=True)
        statuses.append((yield Msg("declare_progress", name="scan")))
        yield Msg("pause")
        assert not statuses[1].done
        yield Msg("update_progress", name="scan", done=True)

    with pytest.raises(RunEngineInterrupted):
        RE(plan())
    RE.resume()

    assert all(st.done for st in statuses)
    assert RE._progress_scopes == {}


def test_repeat_nests_parentless_scopes_under_its_scope(RE, hw):
    """Scopes declared without a parent inside repeat() are nested under the repeat's scope."""
    msgs = []
    RE.msg_hook = lambda msg: msgs.append(msg)

    def inner():
        yield from bps.declare_progress("other")
        yield from bp.scan([hw.det], hw.motor, -1, 1, 2, progress_scope="scan", parent_progress_scope="other")
        yield from bps.update_progress("other", done=True)

    def plan():
        yield from bps.declare_progress("experiment")
        yield from bps.repeat(inner, num=2, progress_scope="repeats", parent_progress_scope="experiment")
        yield from bps.update_progress("experiment", done=True)

    RE(plan())

    parents = {(m.kwargs["name"], m.kwargs["parent"]) for m in msgs if m.command == "declare_progress"}
    assert parents == {("experiment", None), ("repeats", "experiment"), ("other", "repeats"), ("scan", "other")}
    assert RE._progress_scopes == {}


def test_repeat_until_canceled_declares_no_scope():
    """With num=None there is no target, so repeat() declares no scope of its own
    and nests the repeated plan's scopes under parent_progress_scope instead."""

    def inner():
        yield from bps.declare_progress("inner")
        yield from bps.update_progress("inner", done=True)

    plan = bps.repeat(inner, num=None, progress_scope="repeats", parent_progress_scope="experiment")
    msgs = list(itertools.islice(plan, 20))
    plan.close()

    declares = [m for m in msgs if m.command == "declare_progress"]
    assert len(declares) > 1  # several repetitions were generated
    assert all((m.kwargs["name"], m.kwargs["parent"]) == ("inner", "experiment") for m in declares)
    assert not any(m.kwargs.get("name") == "repeats" for m in msgs if m.command == "update_progress")


def test_repeat_without_scope_leaves_declarations_alone(RE):
    msgs = []
    RE.msg_hook = lambda msg: msgs.append(msg)

    def inner():
        yield from bps.declare_progress("inner")
        yield from bps.update_progress("inner", done=True)

    RE(bps.repeat(inner, num=2))
    assert [m.kwargs["parent"] for m in msgs if m.command == "declare_progress"] == [None, None]


def test_nest_progress_decorator(RE):
    """Parentless scopes are nested under the given parent; others keep their parent."""
    import bluesky.preprocessors as bpp

    msgs = []
    RE.msg_hook = lambda msg: msgs.append(msg)

    @bpp.nest_progress_decorator("outer")
    def inner():
        yield from bps.declare_progress("a")
        yield from bps.declare_progress("b", parent="a")
        yield from bps.update_progress("b", done=True)
        yield from bps.update_progress("a", done=True)

    def plan():
        yield from bps.declare_progress("outer")
        yield from inner()
        yield from bps.update_progress("outer", done=True)

    RE(plan())
    parents = [(m.kwargs["name"], m.kwargs["parent"]) for m in msgs if m.command == "declare_progress"]
    assert parents == [("outer", None), ("a", "outer"), ("b", "a")]
