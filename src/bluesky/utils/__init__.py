import abc
import asyncio
import collections.abc
import dataclasses
import datetime
import inspect
import itertools
import math
import operator
import os
import signal
import sys
import threading
import time
import traceback
import types
import uuid
import warnings
from collections import namedtuple
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Generator, Iterable, Sequence
from collections.abc import Iterable as TypingIterable
from enum import Enum
from functools import partial, reduce, wraps
from typing import (
    Any,
    ParamSpec,
    TextIO,
    TypeAlias,
    TypedDict,
    TypeVar,
    cast,
    overload,
)
from weakref import WeakKeyDictionary, ref

import msgpack
import msgpack_numpy
import numpy as np
from cycler import Cycler, cycler
from event_model.documents import Document, Event, EventDescriptor, RunStart, RunStop
from tqdm import tqdm
from tqdm.utils import _screen_shape_wrapper, _term_move_up, _unicode
from typing_extensions import TypeIs, Unpack

from bluesky._vendor.super_state_machine.errors import TransitionError
from bluesky.env_vars import BLUESKY_HISTORY_PATH
from bluesky.protocols import (
    Asset,
    HasHints,
    HasParent,
    Hints,
    Movable,
    Readable,
    StreamAsset,
    SyncOrAsync,
    SyncOrAsyncIterator,
    T,
    Watchable,
    Watcher,
    WatcherUpdate,
    WritesExternalAssets,
    WritesStreamAssets,
    check_supports,
)

try:
    # cytools is a drop-in replacement for toolz, implemented in Cython
    from cytools import groupby
except ImportError:
    from toolz import groupby


class Msg(namedtuple("Msg_base", ["command", "obj", "args", "kwargs", "run"])):
    """Namedtuple sub-class to encapsulate a message from the plan to the RE.

    This class provides 3 key features:

    1. dot access to the contents
    2. default values and a variadic signature for args / kwargs
    3. a nice repr
    """

    __slots__ = ()

    def __new__(cls, command, obj=None, *args, run=None, **kwargs):
        return super(Msg, cls).__new__(  # noqa: UP008
            cls, command, obj, args, kwargs, run
        )

    def __repr__(self):
        return f"Msg({self.command!r}, obj={self.obj!r}, args={self.args}, kwargs={self.kwargs}, run={self.run!r})"


def _to_json_safe(value: Any) -> list | dict | str | float | int | bool | None:
    """Recursively convert a value into a json-safe structure."""

    match value:
        case Enum():
            return _to_json_safe(value.value)
        case None | bool() | int() | str():
            return value
        case float():
            if math.isnan(value):
                return None
            if math.isinf(value):
                return "Infinity" if value > 0 else "-Infinity"
            return float(value)
        case np.generic():
            return _to_json_safe(value.item())
        case np.ndarray():
            return _to_json_safe(value.tolist())
        case list() | tuple() | set():
            return [_to_json_safe(v) for v in value]
        case dict():
            return {str(k): _to_json_safe(v) for k, v in value.items()}
        case _ if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return _to_json_safe(dataclasses.asdict(value))
        case _:
            try:
                return str(value)
            except Exception:
                return None


def msg_to_json_safe_dict(msg: Msg) -> dict[str, Any]:
    """Return a JSON-safe dictionary representation of this message.

    Devices, enums, numpy scalars and other values in ``obj``/``args``/``kwargs``/
    ``run`` that are not natively JSON-serializable are coerced to JSON-safe forms.

    Parameters
    ----------
    msg : Msg
        The message to be converted to a JSON-safe dictionary.

    Returns
    -------
    dict[str, Any]
        A JSON-safe dictionary representation of the message.
    """

    return {
        "command": msg.command,
        "obj": _to_json_safe(msg.obj),
        "args": [_to_json_safe(a) for a in msg.args],
        "kwargs": {str(k): _to_json_safe(v) for k, v in msg.kwargs.items()},
        "run": _to_json_safe(msg.run),
    }


#: Return type of a plan, usually None. Always optional for dry-runs.
P = TypeVar("P")
PlanArgs = ParamSpec("PlanArgs")

#: Object usually returned from plan functions that is fed to the RunEngine
MsgGenerator = Generator[Msg, Any, P]

#: Metadata passed from a plan to the RunEngine for embedding in a start document
CustomPlanMetadata = collections.abc.MutableMapping[str, Any]

#: Scalar or iterable of values, one to be applied to each point in a scan
ScalarOrIterableFloat: TypeAlias = float | TypingIterable[float]

# Single function to be used as an event listener
Subscriber = Callable[[str, P], Any]

OneOrMany: TypeAlias = P | Sequence[P]


# Mapping from event type to listener or list of listeners
class SubscriberMap(TypedDict, total=False):
    all: OneOrMany[Subscriber[Document]]
    start: OneOrMany[Subscriber[RunStart]]
    stop: OneOrMany[Subscriber[RunStop]]
    event: OneOrMany[Subscriber[Event]]
    descriptor: OneOrMany[Subscriber[EventDescriptor]]


# Single listener, multiple listeners or mapping of listeners by event type
Subscribers: TypeAlias = OneOrMany[Subscriber[Document]] | SubscriberMap


class RunEngineControlException(Exception):
    """Exception for signaling within the RunEngine."""


class RequestAbort(RunEngineControlException):
    """Request that the current run be aborted."""

    exit_status = "abort"


class RequestStop(RunEngineControlException):
    """Request that the current run be stopped and marked successful."""

    exit_status = "success"


class RunEngineInterrupted(Exception):
    pass


class NoReplayAllowed(Exception):
    pass


class IllegalMessageSequence(Exception):
    pass


class FailedPause(Exception):
    pass


class FailedStatus(Exception):
    """Exception to be raised if a SatusBase object reports done but failed"""


class InvalidCommand(KeyError):
    pass


class PlanHalt(GeneratorExit):
    pass


class RampFail(RuntimeError): ...


PLAN_TYPES: tuple[type, ...] = (types.GeneratorType, types.CoroutineType)


def ensure_generator(plan):
    """
    Ensure that the input is a generator.

    Parameters
    ----------
    plan : iterable or iterator

    Returns
    -------
    gen : coroutine
    """
    if isinstance(plan, Msg):
        return single_gen(plan)
    gen = iter(plan)  # no-op on generators; needed for classes
    if not isinstance(gen, PLAN_TYPES):
        # If plan does not support .send, we must wrap it in a generator.
        gen = (msg for msg in gen)

    return gen


def single_gen(msg):
    """Turn a single message into a plan

    If ``lambda x: yield x`` were valid Python, this would be equivalent.
    In Python 3.6 or 3.7 we might get lambda generators.

    Parameters
    ----------
    msg : Msg
        a single message

    Yields
    ------
    msg : Msg
        the input message
    """
    return (yield msg)


class SignalHandler:
    """Context manager for signal handing

    If multiple signals come in quickly, they may not all be seen, quoting
    the libc manual:

      Remember that if there is a particular signal pending for your
      process, additional signals of that same type that arrive in the
      meantime might be discarded. For example, if a SIGINT signal is
      pending when another SIGINT signal arrives, your program will
      probably only see one of them when you unblock this signal.

    https://www.gnu.org/software/libc/manual/html_node/Checking-for-Pending-Signals.html

    .. deprecated:

        This class is deprecated and will be removed in a future version of Bluesky.
        See :ref:`SigintHandler` for an example on how to build a custom one.

    """

    def __init__(self, sig, log=None):
        warnings.warn(
            f"{SignalHandler.__name__} is deprecated and will be removed in a future version of Bluesky. "
            f"See {SigintHandler.__name__} for an example on how to build a custom one.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.sig = sig
        self.interrupted = False
        self.count = 0
        self.log = log

    def __enter__(self):
        self.interrupted = False
        self.released = False
        self.count = 0

        self.original_handler = signal.getsignal(self.sig)

        def handler(signum, frame):
            self.interrupted = True
            self.count += 1
            if self.log is not None:
                self.log.debug("SignalHandler caught SIGINT; count is %r", self.count)
            if self.count > 10:
                orig_func = self.original_handler
                self.release()
                orig_func(signum, frame)

            self.handle_signals()

        signal.signal(self.sig, handler)
        return self

    def __exit__(self, type, value, tb):
        self.release()

    def release(self):
        if self.released:
            return False
        signal.signal(self.sig, self.original_handler)
        self.released = True
        return True

    def handle_signals(self): ...


class PauseRequest(Enum):
    NONE = 0
    SOFT = 1
    HARD = 2


class SigintHandler:
    """
    Context manager that replaces a `KeyboardInterrupt` with a mechanism to
    pause the Bluesky RunEngine. This allows you to press `Ctrl + C` during
    a running plan and have the RunEngine pause.

    On the first SIGINT, it will request a 'deferred pause' or 'soft pause'. The RunEngine will
    pause at the next checkpoint.

    On each subsequent SIGINT within 10 seconds, it will request a 'hard pause'. The RunEngine
    will pause immediately.

    However, if more than 10 SIGINTs are processed within 10 seconds, it will restore
    and execute the original signal handler (typically `KeyboardInterrupt`).

    Each SIGINT must be spaced by at least 100ms to count (to represent intentional human input).

    The count will reset after 10 seconds since the last SIGINT processed.
    """

    def __init__(self, RE):
        self._RE = RE
        self._last_sigint_time = time.monotonic()
        self._request = PauseRequest.NONE
        self._released = True
        self._request_event = threading.Event()

    def _restore_and_reraise(self, signum, frame) -> None:
        """Hand SIGINT back to the disposition installed before ``__enter__``.

        Re-install ``self._original_handler`` and re-deliver the signal so
        that disposition handles it. This works uniformly whether
        ``_original_handler`` is a callable, ``signal.SIG_DFL``,
        ``signal.SIG_IGN``, or ``None`` (a handler installed from C that is
        not representable in Python), avoiding the ``TypeError`` that calling
        a non-callable disposition directly would raise.

        Swap is performed *before* the re-raise so the re-delivered signal is
        dispatched to the original disposition rather than back into this
        closure. Re-installing the same handler is idempotent, so a later
        ``signal.signal`` in ``__exit__`` is harmless.
        """
        signal.signal(signal.SIGINT, self._original_handler)
        signal.raise_signal(signal.SIGINT)

    def _watch_request(self) -> None:
        while not self._released:
            if self._request == PauseRequest.SOFT:
                print(
                    "A 'deferred pause' has been requested. The "
                    "RunEngine will pause at the next checkpoint. "
                    "To pause immediately, hit Ctrl+C again in the "
                    "next 10 seconds."
                )
                try:
                    self._RE.request_pause(defer=True)
                except TransitionError:
                    ...
            elif self._request == PauseRequest.HARD:
                print("A 'hard pause' has been requested.")
                try:
                    self._RE.request_pause(defer=False)
                except TransitionError:
                    ...

            # Block until next request
            self._request_event.wait()
            self._request_event.clear()

    def __enter__(self):
        # Setup internal state tracking
        self._count = 0
        self._last_sigint_time = time.monotonic()
        self._released = False
        self._request = PauseRequest.NONE
        self._original_handler = signal.getsignal(signal.SIGINT)

        # Spawn request thread
        self._request_thread = threading.Thread(target=self._watch_request, daemon=True)
        self._request_thread.start()

        def handler(signum, frame):
            """
            Assumptions:
            - `self._last_sigint_time` is initialized on __enter__ with timestamp
            - `self._count` is initialized on __enter__ with 0
            This callback must run very fast and avoid heavy work (no threads, prints,
            substantial I/O, etc.). Lightweight lock operations like Event.set() are
            acceptable.
            """
            if self._released:
                self._restore_and_reraise(signum, frame)
                return
            now = time.monotonic()
            time_diff = now - self._last_sigint_time

            if time_diff > 10 or self._count == 0:
                # First pause request
                self._last_sigint_time = now
                self._count = 1
                self._request = PauseRequest.SOFT
                self._request_event.set()
            elif time_diff > 0.1 and self._count > 0:
                # Second or more pause requests
                self._last_sigint_time = now
                self._count += 1
                if self._count < 11:
                    self._request = PauseRequest.HARD
                    self._request_event.set()
                else:
                    self._released = True
                    self._request_event.set()
                    self._restore_and_reraise(signum, frame)

        # Install handler callback
        signal.signal(signal.SIGINT, handler)
        return self

    def __exit__(self, type, value, tb) -> None:
        signal.signal(signal.SIGINT, self._original_handler)
        self._released = True
        self._request_event.set()


class CallbackRegistry:
    """
    See matplotlib.cbook.CallbackRegistry. This is a simplified since
    ``bluesky`` is python3.4+ only!
    """

    def __init__(self, ignore_exceptions=False, allowed_sigs=None):
        self.ignore_exceptions = ignore_exceptions
        self.allowed_sigs = allowed_sigs
        self.callbacks = dict()  # noqa: C408
        self._cid = 0
        self._func_cid_map = {}

    def __getstate__(self):
        # We cannot currently pickle the callables in the registry, so
        # return an empty dictionary.
        return {}

    def __setstate__(self, state):
        # re-initialise an empty callback registry
        self.__init__()

    def connect(self, sig, func):
        """Register ``func`` to be called when ``sig`` is generated

        Parameters
        ----------
        sig
        func

        Returns
        -------
        cid : int
            The callback index. To be used with ``disconnect`` to deregister
            ``func`` so that it will no longer be called when ``sig`` is
            generated
        """
        if self.allowed_sigs is not None:
            if sig not in self.allowed_sigs:
                raise ValueError(f"Allowed signals are {self.allowed_sigs}")
        self._func_cid_map.setdefault(sig, WeakKeyDictionary())
        # Note proxy not needed in python 3.
        # TODO rewrite this when support for python2.x gets dropped.
        # Following discussion with TC: weakref.WeakMethod can not be used to
        #   replace the custom 'BoundMethodProxy', because it does not accept
        #   the 'destroy callback' as a parameter. The 'destroy callback' is
        #   necessary to automatically unsubscribe CB registry from the callback
        #   when the class object is destroyed and this is the main purpose of
        #   BoundMethodProxy.
        proxy = _BoundMethodProxy(func)
        if proxy in self._func_cid_map[sig]:
            return self._func_cid_map[sig][proxy]

        proxy.add_destroy_callback(self._remove_proxy)
        self._cid += 1
        cid = self._cid
        self._func_cid_map[sig][proxy] = cid
        self.callbacks.setdefault(sig, dict())  # noqa: C408
        self.callbacks[sig][cid] = proxy
        return cid

    def _remove_proxy(self, proxy):
        # need the list because `del self._func_cid_map[sig]` mutates the dict
        for sig, proxies in list(self._func_cid_map.items()):
            try:
                # Here we need to delete the last reference to proxy (in 'self.callbacks[sig]')
                #   The respective entries in 'self._func_cid_map' are deleted automatically,
                #   since 'self._func_cid_map[sig]' entries are WeakKeyDictionary objects.
                del self.callbacks[sig][proxies[proxy]]
            except KeyError:
                pass

            # Remove dictionary items for signals with no assigned callbacks
            if len(self.callbacks[sig]) == 0:
                del self.callbacks[sig]
                del self._func_cid_map[sig]

    def disconnect(self, cid):
        """Disconnect the callback registered with callback id *cid*

        Parameters
        ----------
        cid : int
            The callback index and return value from ``connect``
        """
        for eventname, callbackd in self.callbacks.items():  # noqa: B007
            try:
                # This may or may not remove entries in 'self._func_cid_map'.
                del callbackd[cid]
            except KeyError:
                continue
            else:
                # Look for cid in 'self._func_cid_map' as well. It may still be there.
                for sig, functions in self._func_cid_map.items():  # noqa: B007
                    for function, value in list(functions.items()):
                        if value == cid:
                            del functions[function]
                return

    def process(self, sig, *args, **kwargs):
        """Process ``sig``

        All of the functions registered to receive callbacks on ``sig``
        will be called with ``args`` and ``kwargs``

        Parameters
        ----------
        sig
        args
        kwargs
        """
        if self.allowed_sigs is not None:
            if sig not in self.allowed_sigs:
                raise ValueError(f"Allowed signals are {self.allowed_sigs}")
        exceptions = []
        if sig in self.callbacks:
            for cid, func in list(self.callbacks[sig].items()):  # noqa: B007
                try:
                    func(*args, **kwargs)
                except ReferenceError:
                    self._remove_proxy(func)
                except Exception as e:
                    if self.ignore_exceptions:
                        exceptions.append((e, sys.exc_info()[2]))
                    else:
                        raise
        return exceptions


class _BoundMethodProxy:
    """
    Our own proxy object which enables weak references to bound and unbound
    methods and arbitrary callables. Pulls information about the function,
    class, and instance out of a bound method. Stores a weak reference to the
    instance to support garbage collection.
    @organization: IBM Corporation
    @copyright: Copyright (c) 2005, 2006 IBM Corporation
    @license: The BSD License
    Minor bugfixes by Michael Droettboom
    """

    def __init__(self, cb):
        self._hash = hash(cb)
        self._destroy_callbacks = []
        cb_self = getattr(cb, "__self__", None)

        if cb_self is None:
            # 'cb' is a function, callable object or static method.
            # No weak reference is created, strong reference is stored instead.
            self.inst = None
            self.func = cb
            self.klass = None
        elif isinstance(cb_self, type):
            # 'cb' is a class method, so __self__ is the class rather than an
            # instance of it. A class is weakly referenceable, so the branch below
            # would succeed and then silently unsubscribe the callback when the
            # class was collected -- and there is no instance whose death was
            # supposed to mean anything. Hold it strongly, as for a plain function.
            self.inst = None
            self.func = cb
            self.klass = cb_self
        else:
            try:
                self.inst = ref(cb_self, self._destroy)
            except TypeError:
                # 'obj' cannot be weakly referenced, e.g. it uses __slots__ without
                # __weakref__. Hold the bound method strongly rather than an unbound
                # function that we would later call without its instance.
                self.inst = None
                self.func = cb
            else:
                self.func = cb.__func__
            self.klass = cb_self.__class__

    def add_destroy_callback(self, callback):
        self._destroy_callbacks.append(_BoundMethodProxy(callback))

    def _destroy(self, wk):
        for callback in self._destroy_callbacks:
            try:
                callback(self)
            except ReferenceError:
                pass

    def __getstate__(self):
        d = self.__dict__.copy()
        # de-weak reference inst
        inst = d["inst"]
        if inst is not None:
            d["inst"] = inst()
        return d

    def __setstate__(self, statedict):
        self.__dict__ = statedict
        inst = statedict["inst"]
        # turn inst back into a weakref
        if inst is not None:
            self.inst = ref(inst)

    def __call__(self, *args, **kwargs):
        """
        Proxy for a call to the weak referenced object. Take
        arbitrary params to pass to the callable.
        Raises `ReferenceError`: When the weak reference refers to
        a dead object
        """
        if self.inst is not None and self.inst() is None:
            raise ReferenceError
        elif self.inst is not None:
            # build a new instance method with a strong reference to the
            # instance

            mtd = types.MethodType(self.func, self.inst())

        else:
            # not a bound method, just return the func
            mtd = self.func
        # invoke the callable and return the result
        return mtd(*args, **kwargs)

    def __eq__(self, other):
        """
        Compare the held function and instance with that held by
        another proxy.
        """
        try:
            if self.inst is None:
                return self.func == other.func and other.inst is None
            else:
                return self.func == other.func and self.inst() == other.inst()
        except Exception:
            return False

    def __ne__(self, other):
        """
        Inverse of __eq__.
        """
        return not self.__eq__(other)

    def __hash__(self):
        return self._hash


SUBS_NAMES = ["all", "start", "stop", "event", "descriptor"]


def normalize_subs_input(subs):
    "Accept a callable, a list, or a dict. Normalize to a dict of lists."
    normalized = {name: [] for name in SUBS_NAMES}
    if subs is None:
        pass
    elif callable(subs):
        normalized["all"].append(subs)
    elif hasattr(subs, "items"):
        for key, funcs in list(subs.items()):
            if key not in SUBS_NAMES:
                raise KeyError(f"Keys must be one of {SUBS_NAMES!r}")
            if callable(funcs):
                normalized[key].append(funcs)
            else:
                normalized[key].extend(funcs)
    elif isinstance(subs, Iterable):
        normalized["all"].extend(subs)
    else:
        raise ValueError(
            "Subscriptions should be a callable, a list of "
            "callables, or a dictionary mapping subscription "
            "names to lists of callables."
        )
    # Validates that all entries are callables.
    for name, funcs in normalized.items():  # noqa: B007
        for func in funcs:
            if not callable(func):
                raise ValueError(
                    f"subs values must be functions or lists of functions. The offending entry is\n {func}"
                )
    return normalized


class DefaultSubs:
    """a class-level descriptor"""

    def __init__(self, default=None):
        self._value = normalize_subs_input(default)

    def __get__(self, instance, owner):
        return self._value

    def __set__(self, instance, value):
        self._value = normalize_subs_input(value)


class Subs:
    """a 'reusable' property"""

    def __init__(self, default=None):
        self.default = normalize_subs_input(default)
        self.data = WeakKeyDictionary()

    def __get__(self, instance, owner):
        return self.data.get(instance, self.default)

    def __set__(self, instance, value):
        self.data[instance] = normalize_subs_input(value)


def snake_cyclers(cyclers: list[Cycler], snake_booleans: list[bool]) -> Cycler:
    """
    Combine cyclers with a 'snaking' back-and-forth order.
    If none of the cyclers are "snaked" this is equivalent to taking the product of all the cyclers.

    Parameters
    ----------
    cyclers : List[Cycler]
        A list of cycles to be "snaked".
    snake_booleans : List[bool]
        A list of the same length as cyclers indicating whether each cycler
        should 'snake' (True) or not (False). Note that the first boolean
        does not make a difference because the first (slowest) dimension
        does not repeat.

    Returns
    -------
    result : Cycler
    """
    if len(cyclers) != len(snake_booleans):
        raise ValueError("number of cyclers does not match number of booleans")

    # If no 'snaking', return the product of all cyclers
    if not any(snake_booleans[1:]):
        return reduce(operator.mul, cyclers)

    lengths = [len(c) for c in cyclers]
    total_length = np.prod(lengths)
    new_cyclers = []

    for i, (c, snake) in enumerate(zip(cyclers, snake_booleans)):
        num_tiles = np.prod(lengths[:i])
        num_repeats = np.prod(lengths[i + 1 :])

        for k, v in c._transpose().items():
            # Ensure the value is a NumPy array before using np.tile
            v_ndarray = np.array(v)

            if snake:
                v_ndarray = np.concatenate([v_ndarray, v_ndarray[::-1]])  # Snake back-and-forth

            # Use np.tile and np.repeat
            v2 = np.tile(np.repeat(v_ndarray, num_repeats), int(num_tiles))
            expanded = v2[:total_length]
            new_cyclers.append(cycler(k, expanded))

    # Reduce by adding all the new cyclers
    return reduce(operator.add, new_cyclers)


def first_key_heuristic(device):
    """
    Get the fully-qualified data key for the first entry in describe().

    This will raise is that entry's `describe()` method does not return a
    dictionary with exactly one key.
    """
    return next(iter(device.describe()))


def ancestry(obj):
    """
    List self, parent, grandparent, ... back to ultimate ancestor.

    Parameters
    ----------
    obj : object
        must have a `parent` attribute

    Returns
    -------
    ancestry : list
        list of objects, starting with obj and tracing parents recursively
    """
    ancestry = []
    ancestor = obj
    while True:
        ancestry.append(ancestor)
        if ancestor.parent is None:
            return ancestry
        ancestor = ancestor.parent


def root_ancestor(obj):
    """
    Traverse ancestry to obtain root ancestor.

    Parameters
    ----------
    obj : object
        must have a `parent` attribute

    Returns
    -------
    root : object
    """
    return ancestry(obj)[-1]


def share_ancestor(obj1, obj2):
    """
    Check whether obj1 and obj2 have a common ancestor.

    Parameters
    ----------
    obj1 : object
        must have a `parent` attribute
    obj2 : object
        must have a `parent` attribute

    Returns
    -------
    result : boolean
    """
    return ancestry(obj1)[-1] is ancestry(obj2)[-1]


def separate_devices(devices):
    """
    Filter out elements that have other elements as their ancestors.

    If A is an ancestor of B, [A, B, C] -> [A, C].

    Paremeters
    ----------
    devices : list
        All elements must have a `parent` attribute.

    Returns
    -------
    result : list
        subset of input, with order retained
    """
    result = []
    for det in devices:
        for existing_det in result[:]:
            if existing_det in ancestry(det):
                # known issue: here we assume that det is in the read_attrs
                # of existing_det -- to be addressed after plans.py refactor
                break
            elif det in ancestry(existing_det):
                # existing_det is redundant; use det in its place
                result.remove(existing_det)
        else:
            result.append(det)
    return result


def all_safe_rewind(devices):
    """If all devices can have their trigger method re-run on resume.

    Parameters
    ----------
    devices : list
        List of devices

    Returns
    -------
    safe_rewind : bool
       If all the device can safely re-triggered
    """
    for d in devices:
        if hasattr(d, "rewindable"):
            rewindable = d.rewindable.get()
            if not rewindable:
                return False
    return True


class PersistentDict(collections.abc.MutableMapping):
    """
    A MutableMapping which syncs it contents to disk.

    The contents are stored as msgpack-serialized files, with one file per item
    in the mapping.

    Note that when an item is *mutated* it is not immediately synced:

    >>> d['sample'] = {"color": "red"}  # immediately synced
    >>> d['sample']['shape'] = 'bar'  # not immediately synced

    but that the full contents are synced to disk when the PersistentDict
    instance is garbage collected.
    """

    def __init__(self, directory):
        try:
            import zict
        except ImportError as e:
            raise RuntimeError(
                "In order to use PersistentDict you must install zict. "
                "zict v3 has the limitation that only one Python process "
                "can reliably work with the data files at a time."
            ) from e
        self._directory = directory
        self._file = zict.File(directory)
        self._func = zict.Func(self._dump, self._load, self._file)
        self._cache = {}
        self.reload()

        # Similar to flush() or _do_update(), but without reference to self
        # to avoid circular reference preventing collection.
        # NOTE: This still doesn't guarantee call on delete or gc.collect()!
        #       Explicitly call flush() if immediate write to disk required.
        def finalize(zfile, cache, dump):
            zfile.update((k, dump(v)) for k, v in cache.items())

        import weakref

        self._finalizer = weakref.finalize(self, finalize, self._file, self._cache, PersistentDict._dump)

    @property
    def directory(self):
        return self._directory

    def __setitem__(self, key, value):
        self._cache[key] = value
        self._func[key] = value

    def __getitem__(self, key):
        return self._cache[key]

    def __delitem__(self, key):
        del self._cache[key]
        del self._func[key]

    def __len__(self):
        return len(self._cache)

    def __repr__(self):
        return f"<{self.__class__.__name__} {dict(self)!r}>"

    def __iter__(self):
        yield from self._cache

    def popitem(self):
        key, value = self._cache.popitem()
        del self._func[key]
        return key, value

    @staticmethod
    def _dump(obj):
        "Encode as msgpack using numpy-aware encoder."
        # See https://github.com/msgpack/msgpack-python#string-and-binary-type
        # for more on use_bin_type.
        return msgpack.packb(obj, default=msgpack_numpy.encode, use_bin_type=True)

    @staticmethod
    def _load(file):
        return msgpack.unpackb(file, object_hook=msgpack_numpy.decode, raw=False)

    def flush(self):
        """Force a write of the current state to disk"""
        for k, v in self.items():
            self._func[k] = v

    def reload(self):
        """Force a reload from disk, overwriting current cache"""
        self._cache = dict(self._func.items())


SEARCH_PATH = []
if BLUESKY_HISTORY_PATH:
    SEARCH_PATH.append(BLUESKY_HISTORY_PATH)
SEARCH_PATH.extend(
    [
        os.path.expanduser("~/.config/bluesky/bluesky_history.db"),
        "/etc/bluesky/bluesky_history.db",
    ]
)


def get_history():
    """
    DEPRECATED: Return a dict-like object for stashing metadata.

    If historydict is not installed, return a dict.

    If historydict is installed, look for a sqlite file in:
      - $BLUESKY_HISTORY_PATH, if defined
      - ~/.config/bluesky/bluesky_history.db
      - /etc/bluesky/bluesky_history.db

    If no existing file is found, create a new sqlite file in:
      - $BLUESKY_HISTORY_PATH, if defined
      - ~/.config/bluesky/bluesky_history.db, otherwise
    """
    try:
        import historydict
    except ImportError:
        print(
            "You do not have historydict installed, your metadata "
            "will not be persistent or have any history of the "
            "values."
        )
        return dict()  # noqa: C408
    else:
        for path in SEARCH_PATH:
            if os.path.isfile(path):
                print(f"Loading metadata history from {path}")
                return historydict.HistoryDict(path)
        # No existing file was found. Try creating one.
        path = SEARCH_PATH[0]
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            print(f"Storing metadata history in a new file at {path}.")
            return historydict.HistoryDict(path)
        except OSError as exc:
            print(exc)
            print(f"Failed to create metadata history file at {path}")
            print("Storing HistoryDict in memory; it will not persist when session is ended.")
            return historydict.HistoryDict(":memory:")


_QT_KICKER_INSTALLED: Any = {}
_NB_KICKER_INSTALLED: Any = {}


def install_kicker(loop=None, update_rate=0.03):
    """
    Install a periodic callback to integrate drawing and asyncio event loops.

    This dispatches to :func:`install_qt_kicker` or :func:`install_nb_kicker`
    depending on the current matplotlib backend.

    Parameters
    ----------
    loop : event loop, optional
    update_rate : number
        Seconds between periodic updates. Default is 0.03.
    """
    import matplotlib

    backend = matplotlib.get_backend()
    if backend == "nbAgg":
        install_nb_kicker(loop=loop, update_rate=update_rate)
    elif backend in ("Qt4Agg", "Qt5Agg"):
        install_qt_kicker(loop=loop, update_rate=update_rate)
    else:
        raise NotImplementedError(f"The matplotlib backend {backend} is not yet supported.")


def install_qt_kicker(loop=None, update_rate=0.03):
    """Install a periodic callback to integrate Qt and asyncio event loops.

    DEPRECATED: This functionality is now handled automatically by default and
    is configurable via the RunEngine's new ``during_task`` parameter. Calling
    this function now has no effect. It will be removed in a future release of
    bluesky.

    Parameters
    ----------
    loop : event loop, optional
    update_rate : number
        Seconds between periodic updates. Default is 0.03.
    """
    warnings.warn(  # noqa: B028
        "bluesky.utils.install_qt_kicker is no longer necessary and "
        "has no effect. Please remove your use of it. It may be "
        "removed in a future release of bluesky."
    )


def install_remote_qt_kicker(loop=None, update_rate=0.03):
    """Install a periodic callback to integrate Qt and asyncio event loops.

    If a version of the Qt bindings are not already imported, this function
    will do nothing.

    It is safe to call this function multiple times.

    This is used when a Qt event loop is required and the process that needs
    it is different that the process that created the RunEngine,
    (see docstring for deprecated install_qt_kicker above)

    Parameters
    ----------
    loop : event loop, optional
    update_rate : number
        Seconds between periodic updates. Default is 0.03.
    """
    if loop is None:
        loop = asyncio.get_event_loop()
    global _QT_KICKER_INSTALLED
    if loop in _QT_KICKER_INSTALLED:
        return
    if not any(p in sys.modules for p in ["PyQt4", "pyside", "PyQt5"]):
        return

    import matplotlib.backends.backend_qt
    from matplotlib._pylab_helpers import Gcf

    qApp = matplotlib.backends.backend_qt._create_qApp()

    try:
        _draw_all = Gcf.draw_all  # mpl version >= 1.5
    except AttributeError:
        # slower, but backward-compatible
        def _draw_all():
            for f_mgr in Gcf.get_all_fig_managers():
                f_mgr.canvas.draw_idle()

    def _qt_kicker():
        # The RunEngine Event Loop interferes with the qt event loop. Here we
        # kick it to keep it going.
        _draw_all()

        qApp.processEvents()
        loop.call_later(update_rate, _qt_kicker)

    _QT_KICKER_INSTALLED[loop] = loop.call_soon(_qt_kicker)


def install_nb_kicker(loop=None, update_rate=0.03):
    """
    Install a periodic callback to integrate ipykernel and asyncio event loops.

    It is safe to call this function multiple times.

    Parameters
    ----------
    loop : event loop, optional
    update_rate : number
        Seconds between periodic updates. Default is 0.03.
    """
    import matplotlib

    if loop is None:
        loop = asyncio.get_event_loop()
    global _NB_KICKER_INSTALLED
    if loop in _NB_KICKER_INSTALLED:
        return

    def _nbagg_kicker():
        # This is more brute-force variant of the _qt_kicker function used
        # inside install_qt_kicker.
        for f_mgr in matplotlib._pylab_helpers.Gcf.get_all_fig_managers():
            if f_mgr.canvas.figure.stale:
                f_mgr.canvas.draw()

        loop.call_later(update_rate, _nbagg_kicker)

    _NB_KICKER_INSTALLED[loop] = loop.call_soon(_nbagg_kicker)


def apply_sub_factories(factories, plan):
    """Run sub factory functions for a plan

    Factory functions should return lists, which will be added onto the
    subscription key (e.g., 'all' or 'start') specified in the factory
    definition.

    If the factory function returns None, the list will not be modified.
    """
    factories = normalize_subs_input(factories)
    out = {
        k: list(itertools.filterfalse(lambda x: x is None, (sf(plan) for sf in v))) for k, v in factories.items()
    }
    return out


def update_sub_lists(out, inp):
    """Extends dictionary `out` lists with those in `inp`

    Assumes dictionaries where all values are lists
    """
    for k, v in inp.items():
        try:
            out[k].extend(v)
        except KeyError:
            out[k] = list(v)


def register_transform(RE, *, prefix="<", ip=None):
    """Register RunEngine IPython magic convenience transform
    Assuming the default parameters
    This maps `< stuff(*args, **kwargs)` -> `RE(stuff(*args, **kwargs))`
    RE is assumed to be available in the global namespace
    Parameters
    ----------
    RE : str
        The name of a valid RunEngine instance in the global IPython namespace
    prefix : str, optional
        The prefix to trigger this transform on.  If this collides with
        valid python syntax or an existing transform you are on your own.
    ip : IPython shell, optional
        If not passed, uses `IPython.get_ipython()` to get the current shell
    """
    import IPython

    if ip is None:
        ip = IPython.get_ipython()

    if IPython.__version__ >= "7":

        def tr_re(lines):
            if len(lines) != 1:
                return lines
            (line,) = lines
            head, split, tail = line.partition(prefix)
            if split == prefix and head.strip() == "":
                line = f"{RE}({tail.strip()})\n"

            return [line]

        ip.input_transformers_post.append(tr_re)

    else:
        from IPython.core.inputtransformer import StatelessInputTransformer

        @StatelessInputTransformer.wrap
        def tr_re(line):
            if line.startswith(prefix):
                line = line[len(prefix) :].strip()
                return f"{RE}({line})"
            return line

        ip.input_splitter.logical_line_transforms.append(tr_re())
        ip.input_transformer_manager.logical_line_transforms.append(tr_re())


class AsyncInput:
    def __init__(self, loop=None):
        self.loop = loop or asyncio.get_event_loop()

    async def __call__(self, prompt, end="\n", flush=False):
        print(prompt, end=end, flush=flush)
        return (await self.loop.run_in_executor(None, sys.stdin.readline)).rstrip("\n")


def new_uid():
    return str(uuid.uuid4())


def sanitize_np(val):
    "Convert any numpy objects into built-in Python types."
    if isinstance(val, (np.generic, np.ndarray)):
        if np.isscalar(val):
            return val.item()
        return val.tolist()
    if type(val) in (list, tuple):
        return type(val)(sanitize_np(v) for v in val)
    return val


def expiring_function(func, loop, *args, **kwargs):
    """
    If timeout has not occurred, call func(*args, **kwargs).

    This is meant to used with the event loop's run_in_executor
    method. Outside that context, it doesn't make any sense.
    """

    def dummy(start_time, timeout):
        if loop.time() > start_time + timeout:
            return
        func(*args, **kwargs)
        return

    return dummy


def short_uid(label=None, truncate=6):
    "Return a readable but unique id like 'label-fjfi5a'"
    if label:
        return "-".join([label, new_uid()[:truncate]])
    else:
        return new_uid()[:truncate]


def ensure_uid(doc_or_uid):
    """
    Accept a uid or a dict with a 'uid' key. Return the uid.
    """
    try:
        return doc_or_uid["uid"]
    except TypeError:
        return doc_or_uid


def ts_msg_hook(msg, file=sys.stdout):
    t = f"{datetime.datetime.now():%H:%M:%S.%f}"
    msg_fmt = "{: <17s} -> {!s: <15s} args: {}, kwargs: {}, run: {}".format(
        msg.command,
        msg.obj.name if hasattr(msg.obj, "name") else msg.obj,
        msg.args,
        msg.kwargs,
        f"'{msg.run}'" if isinstance(msg.run, str) else msg.run,
    )
    print(f"{t} {msg_fmt}", file=file)


def make_decorator(wrapper):
    """
    Turn a generator instance wrapper into a generator function decorator.

    The functions named <something>_wrapper accept a generator instance and
    return a mutated generator instance.

    Example of a 'wrapper':
    >>> plan = count([det])  # returns a generator instance
    >>> revised_plan = some_wrapper(plan)  # returns a new instance

    Example of a decorator:
    >>> some_decorator = make_decorator(some_wrapper)  # returns decorator
    >>> customized_count = some_decorator()(count)  # returns generator func
    >>> plan = customized_count([det])  # returns a generator instance

    This turns a 'wrapper' into a decorator, which accepts a generator
    function and returns a generator function. Additional arguments
    given to ``some_decorator(arg0, kwarg0=...)(count)`` will be
    passed to the wrapper as ``some_wrapper(plan, arg0, kwarg0=...)``.

    """

    @wraps(wrapper)
    def dec_outer(*args, **kwargs):
        def dec(gen_func):
            @wraps(gen_func)
            def dec_inner(*inner_args, **inner_kwargs):
                plan = gen_func(*inner_args, **inner_kwargs)
                plan = wrapper(plan, *args, **kwargs)
                return (yield from plan)

            return dec_inner

        return dec

    return dec_outer


def apply_to_dict_recursively(d, f):
    """Recursively apply function to a document

    This modifies the dict in place and returns it.

    Parameters
    ----------
    d: dict
        e.g. event_model Document
    f: function
       any func to be performed on d recursively
    """
    for key, val in d.items():
        if hasattr(val, "items"):
            d[key] = apply_to_dict_recursively(d=val, f=f)
        d[key] = f(val)
    return d


def _interpolate_progress(initial: T | None, target: T | None, fraction: float) -> T | None:
    """Return the position ``fraction`` of the way from ``initial`` to ``target``.

    The result has the same type as ``initial`` and ``target`` (an int position
    becomes a float).  Returns None if they are missing or not numeric (e.g.
    strings).
    """
    if initial is None or target is None or isinstance(initial, str | bool) or isinstance(target, str | bool):
        return None
    try:
        start, end = np.asarray(initial, dtype=float), np.asarray(target, dtype=float)
    except (TypeError, ValueError):
        return None
    if start.shape != end.shape:
        return None
    position = start + fraction * (end - start)
    if isinstance(initial, np.ndarray):
        return cast(T, position)
    if isinstance(initial, tuple | list):
        return cast(T, type(initial)(position.tolist()))
    return cast(T, float(position))


class PlanProgress(Watchable[T]):
    """A Watchable object for plan-driven progress reporting.

    Implements ``watch()`` so it can be used with the existing
    ``ProgressBarManager`` / ``TerminalProgressBar`` infrastructure.
    Created by the ``declare_progress`` message and updated by
    ``update_progress``. Generic in the type of ``current``, ``initial`` and
    ``target``.

    ``initial``, ``target``, ``unit`` and ``precision`` given here are used for
    any update that does not set them itself, and an update that does set one
    replaces it for all later updates.  If ``initial`` is given here, the status
    immediately reports ``current=initial``.
    """

    def __init__(
        self,
        name: str,
        *,
        parent: "PlanProgress[Any] | None" = None,
        initial: T | None = None,
        target: T | None = None,
        unit: str | None = None,
        precision: int | None = None,
    ):
        self.name = name
        self.parent = parent
        self._done = False
        self._watchers: list[Watcher[T]] = []
        self._last_state: WatcherUpdate[T] | None = None
        self._initial = initial
        self._target = target
        self._unit = unit
        self._precision = precision
        # Measured on the status, not the transient TerminalProgressBar, so the
        # rate/ETA survive progress-bar rebuilds instead of resetting to ~0.
        self._start_time = time.time()
        if initial is not None:
            self._notify(current=initial)

    @property
    def done(self) -> bool:
        return self._done

    def watch(self, func: Watcher[T]) -> None:
        self._watchers.append(func)
        # Replay last known state so the watcher can display immediately.
        if self._last_state is not None:
            func(**self._last_state)

    def _notify(
        self,
        *,
        current: T | None = None,
        initial: T | None = None,
        target: T | None = None,
        unit: str | None = None,
        precision: int | None = None,
        fraction: float | None = None,
        time_elapsed: float | None = None,
        time_remaining: float | None = None,
    ) -> None:
        # Values given in an update replace the defaults for later updates.
        if initial is not None:
            self._initial = initial
        if target is not None:
            self._target = target
        if unit is not None:
            self._unit = unit
        if precision is not None:
            self._precision = precision
        initial, target, precision = self._initial, self._target, self._precision
        unit = "unit" if self._unit is None else self._unit
        # TerminalProgressBar needs current/initial/target to show a bar, so
        # convert a fraction into a position between initial and target, or
        # draw a 0-1 bar if there is no numeric scale to convert to.
        if fraction is not None and current is None:
            current = _interpolate_progress(initial, target, fraction)
            if current is None:
                current, initial, target = cast(T, fraction), cast(T, 0), cast(T, 1)
        if time_elapsed is None:
            time_elapsed = time.time() - self._start_time
        self._last_state = {
            "name": self.name,
            "current": current,
            "initial": initial,
            "target": target,
            "unit": unit,
            "precision": precision,
            "fraction": fraction,
            "time_elapsed": time_elapsed,
            "time_remaining": time_remaining,
        }
        for watcher in self._watchers:
            watcher(**self._last_state)

    def finish(self) -> None:
        self._done = True
        # Preserve the last-known scale/unit so the completed bar reports the
        # real rate (e.g. steps/s) instead of collapsing to a 1.0/1.0 fraction.
        ls = self._last_state
        if ls is not None and ls.get("target") is not None:
            self._notify(
                current=ls["target"],
                initial=ls["initial"],
                target=ls["target"],
                unit=ls["unit"],
                precision=ls["precision"],
            )
        else:
            self._notify(fraction=1.0)


class ProgressBarBase(abc.ABC):  # noqa: B024
    def update(  # noqa: B027
        self,
        pos: Any,
        *,
        name: str | None = None,
        current: Any = None,
        initial: Any = None,
        target: Any = None,
        unit: str = "units",
        precision: Any = None,
        fraction: Any = None,
        time_elapsed: float | None = None,
        time_remaining: float | None = None,
    ): ...

    def clear(self): ...  # noqa: B027


class TerminalProgressBar(ProgressBarBase):
    def __init__(self, status_objs, delay_draw=0.2):
        """
        Represent status objects with text-based progress bars in a terminal.

        Parameters
        ----------
        status_objs: list
            Status objects
        delay_draw: float, optional
            To avoid flashing progress bars that will complete quickly after
            they are displayed, delay drawing until the progress bar has been
            around for awhile. Default is 0.2 seconds.
        """
        self.meters = []
        self.status_objs = []
        # Determine terminal width.
        self.ncols = _screen_shape_wrapper()(sys.stdout)[0] or 79
        self.fp = sys.stdout
        self.creation_time = time.time()
        self.delay_draw = delay_draw
        self.drawn = False
        self.done = False
        # Bypasses the delay_draw suppression for a display that is a
        # continuation of one already on screen (see below).
        self._force_draw = False
        self.lock = threading.RLock()

        # If the ProgressBar is not finished before the delay_draw time but
        # never again updated after the delay_draw time, we need to draw it
        # once.
        if delay_draw:
            threading.Thread(target=self._ensure_draw, daemon=True).start()

        # Create a closure over self.update for each status object that
        # implemets the 'watch' method.
        for st in status_objs:
            with self.lock:
                if hasattr(st, "watch") and not st.done:
                    pos = len(self.meters)
                    self.meters.append("")
                    self.status_objs.append(st)
                    st.watch(partial(self.update, pos))

        # A status that replayed previously-shown state on watch() populated its
        # meter during construction, meaning this display continues one already
        # on screen (e.g. a parent bar persisting as child bars come and go).
        # Draw it right away so it does not blank out during delay_draw.
        with self.lock:
            if any(self.meters):
                self._force_draw = True
                self.draw()

    def update(
        self,
        pos,
        *,
        name=None,
        current=None,
        initial=None,
        target=None,
        unit="units",
        precision=None,
        fraction=None,
        time_elapsed=None,
        time_remaining=None,
    ):
        """
        This method is registered with Status.watch() to receive updates.
        """
        if all(x is not None for x in (current, initial, target)):
            # Display a proper progress bar.
            total = round(_L2norm(target, initial), precision or 3)
            # make sure we ignore overshoot to prevent tqdm from exploding.
            n = np.clip(round(_L2norm(current, initial), precision or 3), 0, total)
            # Compute this only if the status object did not provide it.
            if time_elapsed is None:
                time_elapsed = time.time() - self.creation_time
            # TODO Account for 'fraction', which might in some special cases
            # differ from the naive computation above.
            # TODO Account for 'time_remaining' which might in some special
            # cases differ from the naive computaiton performed by
            # format_meter.
            meter = tqdm.format_meter(
                n=n,
                total=total,
                elapsed=time_elapsed,
                unit=unit,
                prefix=name,
                ncols=self.ncols,
            )
        else:
            # Simply display completeness.
            if name is None:
                name = ""
            if self.status_objs[pos].done:
                meter = name + " [Complete.]"
            else:
                meter = name + " [In progress. No progress bar available.]"
            meter += " " * (self.ncols - len(meter))
            meter = meter[: self.ncols]

        self.meters[pos] = meter
        self.draw()

    def draw(self):
        """
        Clear the display
        """
        with self.lock:
            if not self._force_draw and (time.time() - self.creation_time) < self.delay_draw:
                return
            if self.done:
                return
            for meter in self.meters:
                tqdm.status_printer(self.fp)(meter)
                self.fp.write("\n")
            self.fp.write(_unicode(_term_move_up() * len(self.meters)))
            # Flush the cursor-up too, so it reaches the terminal before any
            # output that does not go through this stream object.
            self.fp.flush()
            self.drawn = True

    def _ensure_draw(self):
        # Ensure that the progress bar is drawn at least once after the delay.
        time.sleep(self.delay_draw)
        with self.lock:
            if (not self.done) and (not self.drawn):
                self.draw()

    def _erase(self):
        # Blank the drawn meter lines and return the cursor to the top of the
        # block, without marking the bar done so it can be redrawn afterwards.
        with self.lock:
            if not self.drawn:
                return
            for meter in self.meters:  # noqa: B007
                self.fp.write("\r")
                self.fp.write(" " * self.ncols)
                self.fp.write("\r")
                self.fp.write("\n")
            self.fp.write(_unicode(_term_move_up() * len(self.meters)))
            self.fp.flush()

    def clear(self):
        with self.lock:
            self.done = True
            self._erase()


class ProgressBar(TerminalProgressBar):
    """
    Alias for backwards compatibility
    """

    ...


def default_progress_bar(status_objs_or_none) -> ProgressBarBase:
    return TerminalProgressBar(status_objs_or_none, delay_draw=0.2)


class _BottomAnchorProxy:
    """A ``sys.stdout`` wrapper that keeps terminal progress bars pinned below.

    While a :class:`TerminalProgressBar` is on screen it parks the cursor at the
    top of its block so it can redraw in place. Any other writer (e.g. a
    ``LiveTable`` printing rows) would print into that block and leave torn
    fragments of the bars behind. This proxy intercepts those external writes,
    erases the bars, prints the text above them, then redraws the bars so they
    stay anchored at the bottom.
    """

    _is_bluesky_pbar_proxy = True

    def __init__(self, real: TextIO, manager: "ProgressBarManager") -> None:
        self.real = real
        self._manager = manager
        self._buffer = ""

    def write(self, s: str) -> int:
        manager = self._manager
        with manager._lock:
            pbar = manager.pbar
            if not isinstance(pbar, TerminalProgressBar) or pbar.done:
                return self.real.write(s)
            # Buffer partial lines and only emit complete ones, so a bar drawn
            # from another thread can never land in the middle of a line.
            self._buffer += s
            split = self._buffer.rfind("\n")
            if split == -1:
                return len(s)
            text = self._buffer[: split + 1]
            self._buffer = self._buffer[split + 1 :]
            self._emit(pbar, text)
            return len(s)

    def _emit(self, pbar: "TerminalProgressBar", text: str) -> None:
        # Hold the bar's lock for the whole check-and-write, so its first draw
        # (e.g. from its delayed-draw thread) cannot interleave with the text.
        with pbar.lock:
            if pbar.drawn and not pbar.done:
                pbar._erase()
                self.real.write(text)
                pbar.draw()
            else:
                self.real.write(text)
            self.real.flush()

    def _drain(self) -> None:
        """Emit any buffered partial line, reflowing around an active bar."""
        manager = self._manager
        with manager._lock:
            if not self._buffer:
                return
            text = self._buffer
            self._buffer = ""
            pbar = manager.pbar
            if not isinstance(pbar, TerminalProgressBar) or pbar.done:
                self.real.write(text)
                return
            self._emit(pbar, text)

    def detach(self) -> None:
        """Flush pending text before this proxy is removed from ``sys.stdout``."""
        self._drain()
        self.real.flush()

    def flush(self) -> None:
        self._drain()
        self.real.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)


class _WatchedStatus(Watchable[T]):
    """Stand-in for a status that `ProgressBarManager` passes to its progress bars.

    The manager watches the real status once and forwards updates to whichever
    bar currently watches this wrapper, so rebuilding the bar does not pile up
    callbacks on long-lived statuses. The real status is available as ``status``;
    other attributes are looked up on it.
    """

    def __init__(self, status: Watchable[T], lock: "threading.RLock"):
        self.status = status
        # The manager's lock: updates may arrive on a device's thread, and
        # holding it keeps their draws from interleaving with the manager's
        # rebuilds and the stdout proxy's writes.
        self._lock = lock
        self._watchers: list[Watcher[T]] = []
        self._last_state: WatcherUpdate[T] | None = None

    @property
    def done(self) -> bool:
        return self.status.done

    def watch(self, func: Watcher[T]) -> None:
        self._watchers.append(func)
        # Replay the last update so a rebuilt bar can display immediately.
        if self._last_state is not None:
            func(**self._last_state)

    def _forward(self, **kwargs: Unpack[WatcherUpdate[T]]) -> None:
        with self._lock:
            self._last_state = kwargs
            for watcher in list(self._watchers):
                watcher(**kwargs)

    def _reset(self) -> None:
        self._watchers = []

    def __getattr__(self, name: str) -> Any:
        if name == "status":
            raise AttributeError(name)
        return getattr(self.status, name)


class ProgressBarManager:
    pbar_factory: Callable[[Any], ProgressBarBase]
    pbar: ProgressBarBase | None

    def __init__(self, pbar_factory: Callable[[Any], ProgressBarBase] = default_progress_bar):
        """
        Manages creation and tearing down of progress bars.

        A single instance can drive more than one RunEngine hook (e.g. both
        ``waiting_hook`` and ``progress_hook``) so their status objects stack
        into one display instead of overpainting each other. Give each hook its
        own stream via :meth:`new_stream` so that one stream ending (its hook
        called with ``None``) removes only that stream's statuses -- even if
        they are still pending -- while the other stream keeps rendering::

            manager = ProgressBarManager()
            RE.waiting_hook = manager.new_stream()
            RE.progress_hook = manager.new_stream()

        Calling the instance directly uses a single default stream, which is
        all that is needed when registering on just one hook.

        Parameters
        ----------
        pbar_factory : Callable[[Any], ProgressBar], optional
            A function that creates a progress bar given an optional list of status objects,
            by default default_progress_bar
        """

        self.pbar_factory = pbar_factory
        self.pbar = None
        # Each hook stream keeps its own list of statuses so that a stream
        # ending (None) removes exactly that stream's statuses, pending or not.
        self._streams: dict[int, list[Watchable]] = {}
        self._stream_counter = 0
        self._current_key: tuple = ()
        self._lock = threading.RLock()
        self._proxy: _BottomAnchorProxy | None = None
        # Wrappers for the live statuses, keyed by id(status), reused across
        # rebuilds so each status is watched only once by the manager.
        self._wrappers: dict[int, _WatchedStatus[Any]] = {}
        # Only warn once about another manager drawing in the same terminal.
        self._warned_other_manager = False

    @property
    def _statuses(self) -> list[Watchable]:
        """All live statuses across every stream, in stream order, deduplicated."""
        merged: list[Watchable] = []
        for statuses in self._streams.values():
            for st in statuses:
                if not any(st is m for m in merged):
                    merged.append(st)
        return merged

    def new_stream(self) -> "Callable[[Iterable[Watchable] | None], None]":
        """Return a hook callable that owns an independent progress stream.

        Register a distinct stream on each RunEngine hook so that one hook
        signalling completion with ``None`` clears only its own statuses while
        any other stream keeps rendering.
        """
        self._stream_counter += 1
        token = self._stream_counter

        def hook(status_objs_or_none: "Iterable[Watchable] | None") -> None:
            self._update_stream(token, status_objs_or_none)

        return hook

    def __call__(self, status_objs_or_none: Iterable[Watchable] | None) -> None:
        """
        Update the default stream's status objects.

        This is registered with RunEngine.waiting_hook and/or
        RunEngine.progress_hook. To drive more than one hook from a single
        manager, use :meth:`new_stream` for each hook instead.

        Parameters
        ----------
        status_objs_or_none : Iterable[Watchable], optional
            Status objects that are now active for this stream, or ``None`` to
            signal that this stream's statuses have finished.
        """
        self._update_stream(0, status_objs_or_none)

    def _update_stream(self, token: int, status_objs_or_none: "Iterable[Watchable] | None") -> None:
        with self._lock:
            if status_objs_or_none is None:
                # The stream ended: drop all of its statuses, pending or not.
                self._streams.pop(token, None)
            else:
                live: list[Watchable] = []
                for st in status_objs_or_none:
                    if not st.done and not any(st is known for known in live):
                        live.append(st)
                if live:
                    self._streams[token] = live
                else:
                    self._streams.pop(token, None)
            self._rebuild()

    def _rebuild(self):
        with self._lock:
            key = tuple(id(st) for st in self._statuses)
            if key == self._current_key and (self.pbar is not None) == bool(self._statuses):
                return
            self._current_key = key
            if self.pbar is not None:
                self.pbar.clear()
                self.pbar = None
            # Detach the old bar from every wrapper so it stops receiving updates.
            for wrapper in self._wrappers.values():
                wrapper._reset()
            statuses = self._statuses
            live_ids = {id(st) for st in statuses}
            # Keep wrappers for statuses that are still running even after they
            # leave every stream (e.g. a hook called with None and then the same
            # statuses again), so they are not watched a second time if they
            # come back. A kept wrapper holds its status, so its id stays unique.
            self._wrappers = {
                key_id: wrapper
                for key_id, wrapper in self._wrappers.items()
                if key_id in live_ids or not wrapper.status.done
            }
            for st in statuses:
                if hasattr(st, "watch"):
                    self._wrappers[id(st)] = self._wrapper_for(st)
            if statuses:
                # Build the bar while sys.stdout is the real terminal so it
                # captures the real stream, then anchor external output beneath.
                self._remove_proxy()
                self.pbar = self.pbar_factory([self._wrappers.get(id(st), st) for st in statuses])
                self._install_proxy()
            else:
                self._remove_proxy()

    def _wrapper_for(self, status: Watchable[T]) -> "_WatchedStatus[T]":
        wrapper = self._wrappers.get(id(status))
        if wrapper is None or wrapper.status is not status:
            wrapper = _WatchedStatus(status, self._lock)
            # The only watcher the manager ever registers on this status;
            # successive bars watch the wrapper instead.
            status.watch(wrapper._forward)
        return wrapper

    def _install_proxy(self):
        if self._proxy is not None or not isinstance(self.pbar, TerminalProgressBar):
            return
        self._warn_if_other_manager_active()
        self._proxy = _BottomAnchorProxy(sys.stdout, self)
        sys.stdout = self._proxy

    def _warn_if_other_manager_active(self):
        # Each manager assumes its bars are the only ones at the bottom of the
        # terminal, so two managers drawing at once overwrite each other.
        if self._warned_other_manager:
            return
        stream = sys.stdout
        while isinstance(stream, _BottomAnchorProxy):
            if stream._manager is not self and stream._manager.pbar is not None:
                warnings.warn(
                    "Another ProgressBarManager is already displaying progress bars in this "
                    "terminal, so their displays will overwrite each other. To show progress "
                    "for several RunEngine hooks, use one ProgressBarManager and give each "
                    "hook its own stream with ProgressBarManager.new_stream().",
                    stacklevel=2,
                )
                self._warned_other_manager = True
                return
            stream = stream.real

    def _remove_proxy(self):
        if self._proxy is None:
            return
        # Drain any buffered partial line so it is not lost on teardown/rebuild.
        self._proxy.detach()
        if sys.stdout is self._proxy:
            sys.stdout = self._proxy.real
        self._proxy = None


def _L2norm(x, y):
    "works on (3, 5) and ((0, 3), (4, 0))"
    return np.sqrt(np.sum((np.asarray(x) - np.asarray(y)) ** 2))


def merge_axis(objs):
    """Merge possibly related axis

    This function will take a list of objects and separate it into

     - list of completely independent objects (most settable things and
       detectors) that do not have coupled motion.
     - list of devices who have children who are coupled (PseudoPositioner
       ducked by looking for 'RealPosition' as an attribute)

    Both of these lists will only contain objects directly passed in
    in objs

     - map between parents and objects passed in.  Each value
       of the map is a map between the strings
       {'real', 'pseudo', 'independent'} and a list of objects.  All
       of the objects in the (doubly nested) map are in the input.

    Parameters
    ----------
    objs : Iterable[OphydObj]
        The input devices

    Returns
    -------
    independent_objs : List[OphydObj]
        Independent 'simple' axis

    complex_objs : List[PseudoPositioner]
        Independent objects which have interdependent children

    coupled : Dict[PseudoPositioner, Dict[str, List[OphydObj]]]
        Mapping of interdependent axis passed in.
    """

    def get_parent(o):
        return check_supports(o, HasParent).parent

    independent_objs = set()
    maybe_coupled = set()
    complex_objs = set()
    for o in objs:
        parent = o.parent
        if hasattr(o, "RealPosition"):
            complex_objs.add(o)
        elif parent is not None and hasattr(parent, "RealPosition"):
            maybe_coupled.add(o)
        else:
            independent_objs.add(o)
    coupled = {}

    for parent, children in groupby(get_parent, maybe_coupled).items():
        real_p = set(parent.real_positioners)
        pseudo_p = set(parent.pseudo_positioners)
        type_map = {"real": [], "pseudo": [], "unrelated": []}
        for c in children:
            if c in real_p:
                type_map["real"].append(c)
            elif c in pseudo_p:
                type_map["pseudo"].append(c)
            else:
                type_map["unrelated"].append(c)
        coupled[parent] = type_map

    return (independent_objs, complex_objs, coupled)


def merge_cycler(cyc):
    """Specify movements of sets of interdependent axes atomically.

    Inspect the keys of ``cyc`` (which are Devices) to indentify those
    which are interdependent (part of the same
    PseudoPositioner) and merge those independent entries into
    a single entry.

    This also validates that the user has not passed conflicting
    interdependent axis (such as a real and pseudo axis from the same
    PseudoPositioner)

    Parameters
    ----------
    cyc : Cycler[OphydObj, Sequence]
       A cycler as would be passed to :func:`scan_nd`

    Returns
    -------
    Cycler[OphydObj, Sequence]
       A cycler as would be passed to :func:`scan_nd` with the same
       or fewer keys than the input.

    """

    def my_name(obj):
        """Get the attribute name of this device on its parent Device"""
        parent = obj.parent
        return next(iter([nm for nm in parent.component_names if getattr(parent, nm) is obj]))

    io, co, gb = merge_axis(cyc.keys)

    # only simple non-coupled objects, declare victory and bail!
    if len(co) == len(gb) == 0:
        return cyc

    input_data = cyc.by_key()
    output_data = [cycler(i, input_data[i]) for i in io | co]

    for parent, type_map in gb.items():
        if parent in co and (type_map["pseudo"] or type_map["real"]):
            raise ValueError(
                "A PseudoPostiioner and its children were both "
                "passed in.  We do not yet know how to merge "
                "these inputs, failing."
            )

        if type_map["real"] and type_map["pseudo"]:
            raise ValueError("Passed in a mix of real and pseudo axis. Can not cope, failing")
        pseudo_axes = type_map["pseudo"]
        if len(pseudo_axes) > 1:
            p_cyc = reduce(
                operator.add,
                (cycler(my_name(c), input_data[c]) for c in type_map["pseudo"]),
            )
            output_data.append(cycler(parent, list(p_cyc)))
        elif len(pseudo_axes) == 1:
            (c,) = pseudo_axes
            output_data.append(cycler(c, input_data[c]))

        for c in type_map["real"] + type_map["unrelated"]:
            output_data.append(cycler(c, input_data[c]))

    return reduce(operator.add, output_data)


_qapp = None


class DuringTask:
    """This class waits on the event (which fully blocks the thread)."""

    def __init__(self):
        pass

    def block(self, blocking_event):
        """
        Wait plan to finish.

        Parameters
        ----------
        blocking_event : threading.Event

        """
        blocking_event.wait()


class DefaultDuringTask(DuringTask):
    """This class run the Qt main loop while waiting for the plan to finish.

    The default setting for the RunEngine's during_task parameter.

    This makes it possible for plots that use Matplotlib's Qt backend to update
    live during data acquisition.

    It solves the problem that Qt must be run from the main thread.
    If Matplotlib and a known Qt binding are already imported, run
    Matplotlib qApp until the task completes. If not, there is no need to
    handle qApp: just wait on the task.

    """

    def __init__(self):
        """
        Initialize backend.

        Currently only the Qt backend is supported. The function is
        initializing the 'teleporter' if Qt backend is used.

        """
        if "matplotlib" in sys.modules:
            import matplotlib

            backend = matplotlib.get_backend().lower()
            if "qt" in backend:
                from bluesky.callbacks.mpl_plotting import initialize_qt_teleporter

                initialize_qt_teleporter()

    def block(self, blocking_event):
        # docstring inherited
        global _qapp
        if "matplotlib" not in sys.modules:
            # We are not using matplotlib + Qt. Just wait on the Event.
            blocking_event.wait()
        # Figure out if we are using matplotlib with which backend
        # without importing anything that is not already imported.
        else:
            import matplotlib

            backend = matplotlib.get_backend().lower()
            # if with a Qt backend, do the scary thing
            if "qt" in backend:
                import functools

                from matplotlib.backends.qt_compat import QT_API, QtCore, QtWidgets

                @functools.lru_cache(None)
                def _enum(name):
                    """
                    Between PyQt5 and PyQt6 how the various enums were accessed changed from
                    all of the various names being in the module namespace to being nested under
                    the Enum name.  Thus in PyQt5 we access the QSocketNotifier Type enum values as ::

                        QtCore.QSocketNotifier.Read

                    but in PyQt6 we use::

                         QtCore.QSocketNotifier.Type.Read

                    rather than have this checking inline where we use it, this function lets us do::

                        _enum('QtCore.QSocketNotifier.Type').Read

                    and well get the right namespace to get the Enum member from.

                    We use the extra layer of indirection of `operator.attrgetter` so that
                    multi-level names work and we can rely on the Qt compat layer to get the
                    correct PyQt5 vs PyQt6

                    This is copied from Matplotlib.
                    """
                    # foo.bar.Enum.Entry (PyQt6) <=> foo.bar.Entry (non-PyQt6).
                    return operator.attrgetter(name if QT_API == "PyQt6" else name.rpartition(".")[0])(
                        sys.modules[QtCore.__package__]
                    )

                app = QtWidgets.QApplication.instance()
                if app is None:
                    _qapp = app = QtWidgets.QApplication(["bluesky"])
                assert app is not None
                event_loop = QtCore.QEventLoop()

                def start_killer_thread():
                    def exit_loop():
                        blocking_event.wait()
                        # If the above wait ends quickly, we need to avoid the race
                        # condition where this thread might try to exit the qApp
                        # before it even starts.  Therefore, we use QTimer, below,
                        # which will not start running until the qApp event loop is
                        # running.
                        event_loop.exit()

                    threading.Thread(target=exit_loop).start()

                # https://www.riverbankcomputing.com/pipermail/pyqt/2015-March/035674.html
                # adapted from code at
                # https://bitbucket.org/tortoisehg/thg/commits/550e1df5fbad
                if (
                    os.name == "posix"
                    and hasattr(signal, "set_wakeup_fd")
                    and
                    # TODO also check if main interpreter
                    threading.current_thread() is threading.main_thread()
                ):
                    # Wake up Python interpreter via pipe so that SIGINT
                    # can be handled immediately.
                    # (http://qt-project.org/doc/qt-4.8/unix-signals.html)
                    # Updated docs:
                    # https://doc.qt.io/qt-5/unix-signals.html
                    import fcntl

                    rfd, wfd = os.pipe()
                    for fd in (rfd, wfd):
                        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
                        fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
                    wakeupsn = QtCore.QSocketNotifier(rfd, _enum("QtCore.QSocketNotifier.Type").Read)
                    origwakeupfd = signal.set_wakeup_fd(wfd)

                    def cleanup():
                        wakeupsn.setEnabled(False)
                        rfd = wakeupsn.socket()
                        wfd = signal.set_wakeup_fd(origwakeupfd)
                        os.close(int(rfd))
                        os.close(wfd)

                    def handleWakeup(inp):
                        # here Python signal handler will be invoked
                        # this book-keeping is to drain the pipe
                        wakeupsn.setEnabled(False)
                        rfd = wakeupsn.socket()
                        try:
                            os.read(int(rfd), 4096)
                        except OSError as inst:
                            print(f"failed to read wakeup fd: {inst}\n")

                        wakeupsn.setEnabled(True)

                    wakeupsn.activated.connect(handleWakeup)

                else:
                    # On Windows, non-blocking anonymous pipe or socket is
                    # not available.

                    def null(): ...

                    # we need to 'kick' the python interpreter so it sees
                    # system signals
                    # https://stackoverflow.com/a/4939113/380231
                    kick_timer = QtCore.QTimer()
                    kick_timer.timeout.connect(null)
                    kick_timer.start(50)

                    cleanup = kick_timer.stop

                # we also need to make sure that the qApp never sees
                # exceptions raised by python inside of a c++ callback (as
                # it will segfault itself because due to the way the
                # code is called there is no clear way to propagate that
                # back to the python code.
                vals = (None, None, None)

                old_sys_handler = sys.excepthook

                def my_exception_hook(exctype, value, traceback):
                    nonlocal vals
                    vals = (exctype, value, traceback)
                    event_loop.exit()
                    old_sys_handler(exctype, value, traceback)

                # this kill the Qt event loop when the plan is finished
                killer_timer = QtCore.QTimer()
                killer_timer.setSingleShot(True)
                killer_timer.timeout.connect(start_killer_thread)
                killer_timer.start(0)

                try:
                    sys.excepthook = my_exception_hook
                    (event_loop.exec() if hasattr(event_loop, "exec") else event_loop.exec_())
                    # make sure any pending signals are processed
                    event_loop.processEvents()
                    if vals[1] is not None:
                        raise vals[1]
                finally:
                    try:
                        cleanup()
                    finally:
                        sys.excepthook = old_sys_handler
            elif "ipympl" in backend or "nbagg" in backend:
                Gcf = matplotlib._pylab_helpers.Gcf
                while True:
                    done = blocking_event.wait(0.1)
                    for f_mgr in Gcf.get_all_fig_managers():
                        if f_mgr.canvas.figure.stale:
                            f_mgr.canvas.draw()
                    if done:
                        return
            else:
                # We are not using matplotlib + Qt. Just wait on the Event.
                blocking_event.wait()


def _rearrange_into_parallel_dicts(readings):
    data = {}
    timestamps = {}
    for key, payload in readings.items():
        data[key] = payload["value"]
        timestamps[key] = payload["timestamp"]
    return data, timestamps


def is_movable(obj):
    """Check if object satisfies bluesky 'Movable' and `Readable` interfaces.

    Parameters
    ----------
    obj : Object
        Object to test.

    Returns
    -------
    boolean
        True if movable, False otherwise.
    """
    return isinstance(obj, Movable) and isinstance(obj, Readable)


def get_hinted_fields(obj) -> list[str]:
    if isinstance(obj, HasHints):
        return obj.hints.get("fields", [])
    else:
        return []


already_warned: dict[Any, bool] = {}


def warn_if_msg_args_or_kwargs(msg, meth, args, kwargs):
    if (args or kwargs) and not already_warned.get(msg.command):
        already_warned[msg.command] = True
        error_msg = f"""\
About to call {meth.__name__}() with args {args} and kwargs {kwargs}.
In the future the passing of Msg.args and Msg.kwargs down to hardware from
Msg("{msg.command}") may be deprecated. If you have a use case for these,
we would like to know about it, so please open an issue at
https://github.com/bluesky/bluesky/issues"""
        warnings.warn(error_msg, stacklevel=4)


def maybe_update_hints(hints: dict[str, Hints], obj):
    if isinstance(obj, HasHints):
        hints[obj.name] = obj.hints


def _isasyncgen(iterator: SyncOrAsyncIterator[T]) -> TypeIs[AsyncIterator[T]]:
    return inspect.isasyncgen(iterator)


async def iterate_maybe_async(iterator: SyncOrAsyncIterator[T]) -> AsyncIterator[T]:
    if _isasyncgen(iterator):
        async for v in iterator:
            yield v
    else:
        for v in iterator:
            yield v


async def maybe_collect_asset_docs(
    msg, obj, index: int | None = None, *args, **kwargs
) -> AsyncIterable[Asset | StreamAsset]:
    # The if/elif statement must be done in this order because isinstance for protocol
    # doesn't check for exclusive signatures, and WritesExternalAssets will also
    # return true for a WritesStreamAsset as they both contain collect_asset_docs
    if isinstance(obj, WritesStreamAssets):
        warn_if_msg_args_or_kwargs(msg, obj.collect_asset_docs, args, kwargs)
        async for stream_doc in iterate_maybe_async(obj.collect_asset_docs(index, *args, **kwargs)):
            yield stream_doc
    elif isinstance(obj, WritesExternalAssets):
        warn_if_msg_args_or_kwargs(msg, obj.collect_asset_docs, args, kwargs)
        async for doc in iterate_maybe_async(obj.collect_asset_docs(*args, **kwargs)):
            yield doc


def _isawaitable(value: SyncOrAsync[T]) -> TypeIs[Awaitable[T]]:
    return inspect.isawaitable(value)


async def maybe_await(ret: SyncOrAsync[T]) -> T:
    if _isawaitable(ret):
        return await ret
    else:
        return ret


class Plan(MsgGenerator[P]):
    __slots__ = ("_iter", "_stack")

    def __init__(
        self, f: Callable[PlanArgs, MsgGenerator[P]], /, *args: PlanArgs.args, **kwargs: PlanArgs.kwargs
    ) -> None:
        self._iter = f(*args, **kwargs)
        self._stack: list[str] | None = traceback.format_stack()[:-2]
        self._stack += [
            f"RuntimeWarning: plan `{f.__name__}` was never iterated, did you mean to use `yield from`?"
        ]

    def __iter__(self) -> MsgGenerator[P]:
        self._stack = None
        return (yield from self._iter)

    def __next__(self) -> Msg:
        self._stack = None
        return next(self._iter)

    def __del__(self) -> None:
        if self._stack:
            warning_message = "\n" + "".join(self._stack)
            warnings.warn(warning_message, RuntimeWarning, stacklevel=1)

    def send(self, value: Any) -> Msg:
        self._stack = None
        return self._iter.send(value)

    @overload
    def throw(
        self, typ: type[BaseException], val: object = None, tb: types.TracebackType | None = None, /
    ) -> Msg: ...
    @overload
    def throw(self, typ: BaseException, val: None = None, tb: types.TracebackType | None = None, /) -> Msg: ...
    def throw(self, typ, val=None, tb=None):
        self._stack = None
        return self._iter.throw(typ, val, tb)

    def close(self) -> None:
        self._stack = None
        self._iter.close()


def plan(bs_plan: Callable[PlanArgs, MsgGenerator[P]]) -> Callable[PlanArgs, MsgGenerator[P]]:
    """Decorator that warns user if a `yield from` is not called

    Parameters
    ----------
    bs_plan : Generator
        Generator coroutine usually a Bluesky plan

    Returns
    -------
    Plan
        Wrapped plans
    """

    @wraps(bs_plan)
    def wrapper(*args: PlanArgs.args, **kwargs: PlanArgs.kwargs) -> Plan[P]:
        return Plan(bs_plan, *args, **kwargs)

    wrapper._is_plan_ = True  # type: ignore[attr-defined]

    return wrapper


def is_plan(bs_plan):
    """Function that checks if function is a generator, or has been marked as plan

    Parameters
    ----------
    bs_plan : Function
        Typically generator coroutine function / Bluesky plan

    Returns
    -------
    boolean
        True if bs_plan arg is a generator, or the __is_plan__ attribute exists and is True.
    """

    return inspect.isgeneratorfunction(bs_plan) or getattr(bs_plan, "_is_plan_", False)
