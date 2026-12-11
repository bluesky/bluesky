import asyncio
import gc
import weakref
from unittest.mock import MagicMock

import pytest

import bluesky.plan_stubs as bps
from bluesky import Msg
from bluesky.run_engine import (
    RunEngineInterrupted,
    _call_in_loop,
    autoawait_in_bluesky_event_loop,
    call_in_bluesky_event_loop,
    in_bluesky_event_loop,
)
from bluesky.suspenders import SuspendBoolHigh


def test_in_bluesky_event_loop(RE):
    def plan():
        yield from bps.null()
        assert in_bluesky_event_loop()

    assert not in_bluesky_event_loop()
    RE(plan())
    assert not in_bluesky_event_loop()


def test_call_in_bluesky_event_loop(RE):
    event_loop = None

    async def check():
        nonlocal event_loop
        event_loop = asyncio.get_running_loop()

    asyncio.run(check())
    assert event_loop and event_loop != RE._loop

    call_in_bluesky_event_loop(check())
    assert event_loop == RE._loop


def test_call_in_loop_uses_given_loop(make_RE):
    async def get_loop():
        return asyncio.get_running_loop()

    first = make_RE()
    # The newest RunEngine's loop becomes the global bluesky event loop.
    second = make_RE()
    assert call_in_bluesky_event_loop(get_loop()) is second.loop
    # RunEngine methods and suspenders must still reach their own, older loop.
    assert _call_in_loop(get_loop(), first.loop) is first.loop


def _assert_frees_caller_locals(call, exc_type):
    """Check that ``call`` raising ``exc_type`` does not keep the caller's locals alive."""

    class Thing:
        pass

    def call_and_catch():
        thing = Thing()
        try:
            call()
        except exc_type:
            pass
        return weakref.ref(thing)

    # With the cycle collector off, only reference counting can free ``thing``,
    # so a future -> exception -> traceback -> frame cycle would keep it alive.
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        ref = call_and_catch()
        assert ref() is None
    finally:
        if gc_was_enabled:
            gc.enable()


def test_call_in_bluesky_event_loop_exception_frees_caller_locals(RE):
    async def fails():
        raise ValueError("boom")

    _assert_frees_caller_locals(lambda: call_in_bluesky_event_loop(fails()), ValueError)


def test_request_pause_exception_frees_caller_locals(RE, monkeypatch):
    async def fails(defer=False):
        raise ValueError("boom")

    monkeypatch.setattr(RE, "_request_pause_coro", fails)
    _assert_frees_caller_locals(RE.request_pause, ValueError)


def test_resume_exception_frees_caller_locals(RE):
    class FailsToResume:
        name = "fails_to_resume"

        def pause(self):
            pass

        async def resume(self):
            # Async, so it raises on the event loop rather than in ``RE.resume`` itself.
            raise ValueError("boom")

    def plan():
        yield Msg("checkpoint")
        yield Msg("null", FailsToResume())
        yield Msg("pause")

    with pytest.raises(RunEngineInterrupted):
        RE(plan())
    try:
        _assert_frees_caller_locals(RE.resume, ValueError)
    finally:
        RE.abort()


def test_suspender_on_loop_exception_frees_caller_locals(RE):
    suspender = SuspendBoolHigh(MagicMock())

    def fails():
        raise ValueError("boom")

    _assert_frees_caller_locals(lambda: suspender._SuspenderBase__on_loop(RE, fails), ValueError)


def test_autoawait_in_bluesky_event_loop(RE, request):
    event_loop = None

    async def check():
        nonlocal event_loop
        event_loop = asyncio.get_running_loop()

    IPython = pytest.importorskip("IPython")

    # IPython's default autoawait machinery creates its own asyncio event loop
    # (cached in ``IPython.core.async_helpers``).  Close it on teardown so it is
    # not leaked (ResourceWarning: unclosed event loop / socket) at shutdown.
    def close_ipython_loop():
        from IPython.core.async_helpers import get_asyncio_loop

        loop = get_asyncio_loop()
        if loop is not None and not loop.is_closed():
            loop.close()

    request.addfinalizer(close_ipython_loop)

    ip = IPython.core.interactiveshell.InteractiveShell(user_ns=locals())
    # Check that without the autoawait we get the wrong event loop
    ip.run_cell("await check()")
    assert event_loop and event_loop != RE._loop
    # Then with it we get the right one
    autoawait_in_bluesky_event_loop(ip)
    ip.run_cell("await check()")
    assert event_loop == RE._loop
