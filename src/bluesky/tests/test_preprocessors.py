import asyncio
import logging
from unittest.mock import MagicMock

import pytest

import bluesky.plan_stubs as bps
from bluesky.preprocessors import (
    contingency_decorator,
    contingency_wrapper,
    lazily_stage_decorator,
    msg_mutator,
    stage_wrapper,
)
from bluesky.protocols import HasHints, HasParent, Movable, Stageable
from bluesky.run_engine import RequestStop


def test_given_a_plan_that_raises_contigency_will_call_except_plan_with_exception_and_run_engine_errors(
    single_RE,
):
    expected_exception = Exception()

    def except_plan(exception: Exception):
        assert exception == expected_exception
        yield from bps.null()

    # Mock so we can assert called
    except_plan = MagicMock(side_effect=except_plan)

    @contingency_decorator(except_plan=except_plan)
    def raising_plan():
        yield from bps.null()
        raise expected_exception

    RE = single_RE

    with pytest.raises(Exception) as exception:
        RE(raising_plan())
        assert exception == expected_exception

    except_plan.assert_called_once()


def test_given_a_plan_that_raises_contigency_with_no_auto_raise_will_call_except_plan_and_RE_does_not_raise(
    single_RE,
):
    expected_exception = Exception()
    expected_return_value = "test"

    def except_plan(exception: Exception):
        assert exception == expected_exception
        yield from bps.null()
        return expected_return_value

    # Mock so we can assert called
    except_plan = MagicMock(side_effect=except_plan)

    @contingency_decorator(except_plan=except_plan, auto_raise=False)
    def raising_plan():
        yield from bps.null()
        raise expected_exception

    RE = single_RE

    returned_value = RE(raising_plan())

    except_plan.assert_called_once()
    assert returned_value.plan_result == expected_return_value


def test_given_a_plan_that_raises_contigency_with_no_auto_raise_and_except_plan_that_reraises_run_engine_errors(
    single_RE,
):
    expected_exception = Exception()

    def except_plan(exception: Exception):
        assert exception == expected_exception
        yield from bps.null()
        raise exception

    # Mock so we can assert called
    except_plan = MagicMock(side_effect=except_plan)

    @contingency_decorator(except_plan=except_plan, auto_raise=False)
    def raising_plan():
        yield from bps.null()
        raise expected_exception

    RE = single_RE

    with pytest.raises(Exception) as exception:
        RE(raising_plan())
        assert exception == expected_exception

    except_plan.assert_called_once()


def test_exceptions_through_msg_mutator():
    from bluesky import Msg

    def outer():
        for j in range(50):
            yield Msg(f"step {j}")

    def attach(msg):
        cmd = msg.command
        return msg._replace(command=f"{cmd}+")

    def except_plan(e):
        yield Msg("handle it")

    gen = msg_mutator(contingency_wrapper(outer(), except_plan=except_plan), attach)

    msgs = []

    msgs.append(next(gen))
    msgs.append(next(gen))
    msgs.append(next(gen))
    msgs.append(next(gen))
    msgs.append(gen.throw(RequestStop))
    try:
        while True:
            msgs.append(next(gen))
    except RequestStop:
        pass
    else:
        raise False  # noqa: B016
    assert ["step 0+", "step 1+", "step 2+", "step 3+", "handle it+"] == [m.command for m in msgs]


def test_lazily_stage_decorator():
    class Device(Stageable, HasParent, HasHints, Movable): ...

    device1 = MagicMock(spec=Device)
    device2 = MagicMock(spec=Device)
    device1.name = "device1"
    device2.name = "device2"
    device1.parent = None
    device2.parent = None

    @lazily_stage_decorator()
    def plan():
        yield from bps.mv(device1, 1)
        yield from bps.mv(device2, 2)

    commands = [m.command for m in plan()]
    assert commands == ["stage", "set", "wait", "stage", "set", "wait", "unstage", "unstage"]


def test_lazily_stage_decorator_with_nested_devices():
    class Device(Stageable, HasParent, HasHints, Movable): ...

    root_device = MagicMock(spec=Device)
    root_device.name = "root_device"
    root_device.parent = None
    child1 = MagicMock(spec=Device)
    child1.name = "child1"
    child1.parent = root_device
    child2 = MagicMock(spec=Device)
    child2.name = "child2"
    child2.parent = root_device

    @lazily_stage_decorator()
    def plan():
        yield from bps.mv(child1, 1)
        yield from bps.mv(child2, 2)
        yield from bps.mv(root_device, 3)

    commands = [m.command for m in plan()]
    assert commands == ["stage", "set", "wait", "set", "wait", "set", "wait", "unstage"]


def test_stage_wrapper_preserves_plan_exception_when_unstage_fails_pending_status(single_RE, caplog):
    class MiniStatus:
        def __init__(self):
            self._exc = None
            self._done = False
            self._callbacks = []

        def add_callback(self, cb):
            if self._done:
                cb(self)
            else:
                self._callbacks.append(cb)

        def fail(self, exc):
            self._exc, self._done = exc, True
            for cb in self._callbacks:
                cb(self)

        def exception(self, timeout=0.0):
            return self._exc

        @property
        def done(self):
            return self._done

        @property
        def success(self):
            return self._done and self._exc is None

    class CancelOnUnstage:
        name = "dev"
        parent = None

        def __init__(self):
            self._status = None

        def stage(self):
            return []

        def unstage(self):
            if self._status is not None:
                self._status.fail(asyncio.CancelledError())
            return []

        def kickoff(self):
            s = MiniStatus()
            s._done = True
            return s

        def complete(self):
            self._status = MiniStatus()
            return self._status

    def failing_plan(dev):
        yield from bps.complete(dev, group="g")
        yield from bps.null()
        raise RuntimeError("the real error")

    dev = CancelOnUnstage()
    with (
        caplog.at_level(logging.ERROR, logger="bluesky"),
        pytest.raises(RuntimeError, match="the real error") as exc_info,
    ):
        single_RE(stage_wrapper(failing_plan(dev), [dev]))

    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    assert "FailedStatus" in caplog.text
    assert "CancelledError" in caplog.text
