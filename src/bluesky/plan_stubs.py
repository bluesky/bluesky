import asyncio
import itertools
import logging
import operator
import time
import uuid
import warnings
from collections.abc import Awaitable, Callable, Hashable, Iterable, Mapping, Sequence
from functools import reduce
from typing import Any, TypeVar, cast

import numpy.typing as npt
from cycler import cycler

from bluesky.env_vars import BLUESKY_FORCE_READ_ALL_ONE_MSG_PER_DEVICE
from bluesky.suspenders import SuspenderBase

try:
    # cytools is a drop-in replacement for toolz, implemented in Cython
    from cytools import partition
except ImportError:
    from toolz import partition

from event_model import ComposeEvent
from event_model.documents import EventDescriptor

from .protocols import (
    Checkable,
    Collectable,
    Configurable,
    Executable,
    Flyable,
    HasName,
    Locatable,
    Location,
    Movable,
    P,
    PartialEvent,
    Preparable,
    Readable,
    Reading,
    Stageable,
    Status,
    StatusWithResult,
    Stoppable,
    T,
    T_co,
    Triggerable,
    WritesStreamAssets,
    check_supports,
)
from .utils import (
    CustomPlanMetadata,
    Msg,
    MsgGenerator,
    PlanProgress,
    ScalarOrIterableFloat,
    all_safe_rewind,
    ensure_generator,
    get_hinted_fields,
    merge_cycler,
    plan,
    separate_devices,
    short_uid,
)
from .utils import (
    short_uid as _short_uid,
)

logger = logging.getLogger(__name__)

#: Any plan function that takes a reading given a list of Readables
TakeReading = Callable[[Sequence[Readable]], MsgGenerator[Mapping[str, Reading]]]

#: Progress position type; constrained so ``current``, ``initial`` and ``target``
#: of a single `update_progress` call must all share one of these types
ProgressT = TypeVar("ProgressT", float, str, tuple[float, ...], list[float], npt.NDArray[Any])


@plan
def declare_stream(
    *objs: Readable[Any] | Collectable, name: str, collect: bool = False
) -> MsgGenerator[tuple[EventDescriptor, ComposeEvent]]:
    """
    Declare an event stream and emit its EventDescriptor.

    Parameters
    ----------
    *objs : Readable[Any] | Collectable
        Objects whose data keys make up the stream.
    name : str
        Name of the event stream.
    collect : bool, optional
        If True, take the data keys from ``describe_collect()`` instead of
        ``describe()``. Default is False.

    Yields
    ------
    msg : Msg
        ``Msg('declare_stream', None, *objs, name=name, collect=collect)``

    Returns
    -------
    descriptor : tuple[EventDescriptor, ComposeEvent]
        The EventDescriptor of the stream and the factory for its Events.

    See Also
    --------
    :func:`bluesky.plan_stubs.save`
    """
    return (yield Msg("declare_stream", None, *separate_devices(objs), name=name, collect=collect))


@plan
def create(name: str = "primary") -> MsgGenerator[None]:
    """
    Bundle future readings into a new Event document.

    Parameters
    ----------
    name : string, optional
        name given to event stream, used for convenient identification
        default is 'primary'

    Yields
    ------
    msg : Msg
        Msg('create', name=name)

    See Also
    --------
    :func:`bluesky.plan_stubs.save`
    """
    return (yield Msg("create", name=name))


@plan
def save() -> MsgGenerator[None]:
    """
    Close a bundle of readings and emit a completed Event document.

    Yields
    ------
    msg : Msg
        Msg('save')

    See Also
    --------
    :func:`bluesky.plan_stubs.create`
    """
    return (yield Msg("save"))


@plan
def drop() -> MsgGenerator[None]:
    """
    Drop a bundle of readings without emitting a completed Event document.

    Yields
    ------
    msg : Msg
        Msg('drop')

    See Also
    --------
    :func:`bluesky.plan_stubs.save`
    :func:`bluesky.plan_stubs.create`
    """
    return (yield Msg("drop"))


@plan
def read(*objs: Readable[Any]) -> MsgGenerator[Mapping[str, Reading[Any]]]:
    """
    Read from devices and add to the current bundle of readings.

    Parameters
    ----------
    *objs : Readable[Any]
        Objects to read.

    Yields
    ------
    msg : Msg
        ``Msg('read', *objs)``

    Returns
    -------
    reading : Mapping[str, Reading[Any]]
        The reading of each data key, keyed by its name.
    """

    # If ``True`` then there will be one Msg per device, which means that
    # asynchronous devices will not be gathered.;
    if BLUESKY_FORCE_READ_ALL_ONE_MSG_PER_DEVICE:
        reading = {}
        for obj in objs:
            partial_reading = yield Msg("read", obj)
            reading.update(partial_reading)
        return reading
    else:
        return (yield Msg("read", *objs))


@plan
def locate(*objs: Locatable[Any], squeeze: bool | None = None) -> MsgGenerator[Mapping[str, Location[Any]]]:
    """
    Locate some Movables in parallel and return their locations by name.

    Parameters
    ----------
    *objs : Locatable[Any]
        One or more objects implementing the locate() method.
        They must also have a ``name`` property.
    squeeze : bool, optional
        Ignored, with a warning. Use ``loc`` to get a single location.

    Yields
    ------
    msg : Msg
        ``Msg('locate', obj1, ..., objn)``

    Returns
    -------
    locations : Mapping[str, Location]
        The location of each object, keyed by its name.

    Raises
    ------
    TypeError
        If an object has no ``name``.
    ValueError
        If two objects have the same name.
    """
    if squeeze is not None:
        warnings.warn(
            "locate() ignores squeeze and always returns a mapping from name to location; "
            "use loc() for a single location. squeeze will be removed in a future version.",
            stacklevel=2,
        )
    locations = yield Msg("locate", *objs)
    if locations is None:
        # list-ify mode
        return {}
    if len(objs) == 1:
        locations = [locations]
    names = []
    for obj in objs:
        if not isinstance(obj, HasName):
            raise TypeError(f"{obj!r} has no name to key its location by")
        names.append(obj.name)
    if len(set(names)) != len(names):
        raise ValueError(f"Objects to locate must have unique names, got {names}")
    return dict(zip(names, locations, strict=True))


@plan
def loc(obj: Locatable[T]) -> MsgGenerator[Location[T]]:
    """
    Locate a Movable and return its location.

    Yields
    ------
    msg : Msg
        ``Msg('locate', obj)``

    Returns
    -------
    location : Location
        Where the Movable was asked to move to and where it is now.
    """
    return (yield Msg("locate", obj))


@plan
def monitor(obj: Readable, *, name: str | None = None, **kwargs: Any) -> MsgGenerator[None]:
    """
    Asynchronously monitor for new values and emit Event documents.

    Parameters
    ----------
    obj : Device or Signal
    args :
        passed through to ``obj.subscribe()``
    name : string, optional
        name of event stream; default is None
    kwargs :
        passed through to ``obj.subscribe()``

    Yields
    ------
    msg : Msg
        ``Msg('monitor', obj, *args, **kwargs)``

    See Also
    --------
    :func:`bluesky.plan_stubs.unmonitor`
    """
    return (yield Msg("monitor", obj, name=name, **kwargs))


@plan
def unmonitor(obj: Readable) -> MsgGenerator[None]:
    """
    Stop monitoring.

    Parameters
    ----------
    obj : Device or Signal

    Yields
    ------
    msg : Msg
        Msg('unmonitor', obj)

    See Also
    --------
    :func:`bluesky.plan_stubs.monitor`
    """
    return (yield Msg("unmonitor", obj))


@plan
def null() -> MsgGenerator[None]:
    """
    Yield a no-op Message. (Primarily for debugging and testing.)

    Yields
    ------
    msg : Msg
        Msg('null')
    """
    return (yield Msg("null"))


@plan
def abs_set(
    obj: Movable[Any],
    *args: Any,
    group: Hashable | None = None,
    wait: bool = False,
    **kwargs: Any,
) -> MsgGenerator[Status]:
    """
    Set a value. Optionally, wait for it to complete before continuing.

    Parameters
    ----------
    obj : Device
    args :
        passed to obj.set()
    group : string (or any hashable object), optional
        identifier used by 'wait'
    wait : boolean, optional
        If True, wait for completion before processing any more messages.
        False by default.
    kwargs :
        passed to obj.set()

    Yields
    ------
    msg : Msg

    Returns
    -------
    status :
        Status that completes when the value is set. If `wait` is True,
        this will always be complete by the time it is returned.

    See Also
    --------
    :func:`bluesky.plan_stubs.rel_set`
    :func:`bluesky.plan_stubs.wait`
    :func:`bluesky.plan_stubs.mv`
    """
    if wait and group is None:
        group = str(uuid.uuid4())
    ret = yield Msg("set", obj, *args, group=group, **kwargs)
    if wait:
        yield Msg("wait", None, group=group)
    return ret


@plan
def rel_set(
    obj: Movable[Any],
    *args: Any,
    group: Hashable | None = None,
    wait: bool = False,
    **kwargs: Any,
) -> MsgGenerator[Status]:
    """
    Set a value relative to current value. Optionally, wait before continuing.

    Parameters
    ----------
    obj : Device
    args :
        passed to obj.set()
    group : string (or any hashable object), optional
        identifier used by 'wait'; None by default
    wait : boolean, optional
        If True, wait for completion before processing any more messages.
        False by default.
    kwargs :
        passed to obj.set()

    Yields
    ------
    msg : Msg

    Returns
    -------
    status :
        Status that completes when the value is set. If `wait` is True,
        this will always be complete by the time it is returned.

    See Also
    --------
    :func:`bluesky.plan_stubs.abs_set`
    :func:`bluesky.plan_stubs.wait`
    """
    from .preprocessors import relative_set_wrapper

    return (yield from relative_set_wrapper(abs_set(obj, *args, group=group, wait=wait, **kwargs)))


# The format (device1, value1, device2, value2, ...)
# is not currently able to be represented in python's type system
@plan
def mv(
    *args: Movable[Any] | Any,
    group: Hashable | None = None,
    timeout: float | None = None,
    **kwargs: Any,
) -> MsgGenerator[tuple[Status, ...]]:
    """
    Move one or more devices to a setpoint. Wait for all to complete.

    If more than one device is specified, the movements are done in parallel.

    Parameters
    ----------
    args :
        device1, value1, device2, value2, ...
    group : string, optional
        Used to mark these as a unit to be waited on.
    timeout : float, optional
        Specify a maximum time that the move(s) can be waited for.
    kwargs :
        passed to obj.set()

    Yields
    ------
    msg : Msg

    Returns
    -------
    statuses :
        Tuple of n statuses, one for each move operation

    See Also
    --------
    :func:`bluesky.plan_stubs.abs_set`
    :func:`bluesky.plan_stubs.mvr`
    """
    group = group or str(uuid.uuid4())
    status_objects = []

    cyl = reduce(operator.add, [cycler(obj, [val]) for obj, val in partition(2, args)])
    (step,) = merge_cycler(cyl)
    for obj, val in step.items():
        ret = yield Msg("set", obj, val, group=group, **kwargs)
        status_objects.append(ret)
    yield Msg("wait", None, group=group, timeout=timeout)
    return tuple(status_objects)


mov = mv  # synonym


@plan
def mvr(
    *args: Movable[Any] | Any, group: Hashable | None = None, timeout: float | None = None, **kwargs: Any
) -> MsgGenerator[tuple[Status, ...]]:
    """
    Move one or more devices to a relative setpoint. Wait for all to complete.

    If more than one device is specified, the movements are done in parallel.

    Parameters
    ----------
    args :
        device1, value1, device2, value2, ...
    group : string, optional
        Used to mark these as a unit to be waited on.
    timeout : float, optional
        Specify a maximum time that the move(s) can be waited for.
    kwargs :
        passed to obj.set()

    Yields
    ------
    msg : Msg

    Returns
    -------
    statuses :
        Tuple of n statuses, one for each move operation

    See Also
    --------
    :func:`bluesky.plan_stubs.rel_set`
    :func:`bluesky.plan_stubs.mv`
    """
    objs = []
    for obj, val in partition(2, args):  # noqa: B007
        objs.append(obj)

    from .preprocessors import relative_set_decorator

    @relative_set_decorator(objs)
    def inner_mvr():
        return (yield from mv(*args, group=group, timeout=timeout, **kwargs))

    return (yield from inner_mvr())


movr = mvr  # synonym


@plan
def rd(obj: Readable, *, default_value: Any = 0) -> MsgGenerator[Any]:
    """Reads a single-value non-triggered object

    This is a helper plan to get the scalar value out of a Device
    (such as an EpicsMotor or a single EpicsSignal).

    For devices that implement the Locatable protocol, the location is canonical
    and is returned without parsing the read keys.

    For devices that have more than one read key the following rules are used:

    - if exactly 1 field is hinted that value is used
    - if no fields are hinted and there is exactly 1 value in the
      reading that value is used
    - if more than one field is hinted an Exception is raised
    - if no fields are hinted and there is more than one key in the reading an
      Exception is raised

    The devices is not triggered and this plan does not create any Events

    Parameters
    ----------
    obj : Device
        The device to be read

    default_value : Any
        The value to return when not running in a "live" RunEngine.
        This come ups when ::

           ret = yield Msg('read', obj)
           assert ret is None

        the plan is passed to `list` or some other iterator that
        repeatedly sends `None` into the plan to advance the
        generator.

    Returns
    -------
    val : Any or None
        The "single" value of the device

    """
    # Location is canonical if it exists
    if isinstance(obj, Locatable):
        location = yield Msg("locate", obj)
        if location is None:
            # list-ify mode
            return default_value
        else:
            return location["readback"]

    hints = get_hinted_fields(obj)
    if len(hints) > 1:
        msg = (
            f"Your object {obj} ({obj.name}.{getattr(obj, 'dotted_name', '')}) "
            f"has {len(hints)} items hinted ({hints}).  We do not know how to "
            "pick out a single value.  Please adjust the hinting by setting the "
            "kind of the components of this device or by reading one of its components"
        )
        raise ValueError(msg)
    elif len(hints) == 0:
        hint = None
        if hasattr(obj, "read_attrs"):
            if len(obj.read_attrs) != 1:
                msg = (
                    f"Your object {obj} ({obj.name}.{getattr(obj, 'dotted_name', '')}) "
                    f"and has {len(obj.read_attrs)} read attrs.  We do not know how to "
                    "pick out a single value.  Please adjust the hinting/read_attrs by "
                    "setting the kind of the components of this device or by reading one "
                    "of its components"
                )

                raise ValueError(msg)
    # len(hints) == 1
    else:
        (hint,) = hints

    ret = yield from read(obj)

    # list-ify mode
    if ret is None:
        return default_value

    if hint is not None:
        return ret[hint]["value"]

    # handle the no hint 1 field case
    try:
        (data,) = ret.values()
    except ValueError as er:
        msg = (
            f"Your object {obj} ({obj.name}.{getattr(obj, 'dotted_name', '')}) "
            f"and has {len(ret)} read values.  We do not know how to pick out a "
            "single value.  Please adjust the hinting/read_attrs by setting the "
            "kind of the components of this device or by reading one of its components"
        )

        raise ValueError(msg) from er
    else:
        return data["value"]


@plan
def stop(obj: Stoppable) -> MsgGenerator:
    """
    Stop a device.

    Parameters
    ----------
    obj : Device

    Yields
    ------
    msg : Msg
    """
    return (yield Msg("stop", obj))


@plan
def trigger(
    obj: Triggerable,
    *,
    group: Hashable | None = None,
    wait: bool = False,
) -> MsgGenerator[Status]:
    """
    Trigger an acquisition. Optionally, wait for it to complete.

    Parameters
    ----------
    obj : Device
    group : string (or any hashable object), optional
        identifier used by 'wait'; None by default
    wait : boolean, optional
        If True, wait for completion before processing any more messages.
        False by default.

    Yields
    ------
    msg : Msg

    Returns
    -------
    status :
        Status that completes when trigger is complete. If `wait` is True,
        this will always be complete by the time it is returned.

    """
    ret = yield Msg("trigger", obj, group=group)
    if wait:
        yield Msg("wait", None, group=group)
    return ret


@plan
def execute(
    obj: Executable[P, T],
    group: Hashable | None = None,
    wait: bool = False,
    *args: P.args,
    **kwargs: P.kwargs,
) -> MsgGenerator[StatusWithResult[T]]:
    """
    Execute a remote procedural call on a device. Optionally, wait for it to complete.

    Parameters
    ----------
    obj : Device
    group : string (or any hashable object), optional
        identifier used by 'wait'; None by default
    wait : boolean, optional
        If True, wait for completion before processing any more messages.
        False by default.
    args :
        passed to obj.execute()
    kwargs :
        passed to obj.execute()

    Yields
    ------
    msg : Msg

    Returns
    -------
    status :
        StatusWithResult that completes when execution is done. If `wait` is True,
        this will always be complete by the time it is returned.
    """
    ret = yield Msg("execute", obj, group=group, execute_args=args, execute_kwargs=kwargs)
    if wait:
        yield Msg("wait", None, group=group)
    return ret


@plan
def sleep(time: float) -> MsgGenerator:
    """
    Tell the RunEngine to sleep, while asynchronously doing other processing.

    This is not the same as ``import time; time.sleep()`` because it allows
    other actions, like interruptions, to be processed during the sleep.

    Parameters
    ----------
    time : float
        seconds

    Yields
    ------
    msg : Msg
        Msg('sleep', None, time)
    """
    return (yield Msg("sleep", None, time))


@plan
def wait(
    group: Hashable | None = None,
    *,
    timeout: float | None = None,
    error_on_timeout: bool = True,
    watch: Sequence[str] = (),
) -> MsgGenerator[bool]:
    """
    Wait for all statuses in a group to report being finished.

    Parameters
    ----------
    group : string (or any hashable object), optional
        Identifier given to `abs_set`, `rel_set`, `trigger`; None by default
    timeout : float, optional
        The maximum duration, in seconds, to wait for all objects in the group to complete.
        If the timeout expires and `error_on_timeout` is set to True, a TimeoutError is raised.

    error_on_timeout : bool, Defaults to True
        Specifies the behavior when the timeout is reached:
        - If True, a TimeoutError is raised if the operations do not complete within the specified timeout.
        - If False, the method returns once all objects are done.
    watch : set of watch groups, optional
        Additional groups to monitor while waiting for the primary group. Raises an exception if any watched group
        fails.
    Yields
    ------
    msg : Msg
        Msg('wait', None, group=group, error_on_timeout=error_on_timeout, timeout=timeout)
    """
    return (yield Msg("wait", None, group=group, error_on_timeout=error_on_timeout, timeout=timeout, watch=watch))


_wait = wait  # for internal references to avoid collision with 'wait' kwarg


@plan
def checkpoint() -> MsgGenerator:
    """
    If interrupted, rewind to this point.

    Yields
    ------
    msg : Msg
        Msg('checkpoint')

    See Also
    --------
    :func:`bluesky.plan_stubs.clear_checkpoint`
    """
    return (yield Msg("checkpoint"))


@plan
def clear_checkpoint() -> MsgGenerator:
    """
    Designate that it is not safe to resume. If interrupted or paused, abort.

    Yields
    ------
    msg : Msg
        Msg('clear_checkpoint')

    See Also
    --------
    :func:`bluesky.plan_stubs.checkpoint`
    """
    return (yield Msg("clear_checkpoint"))


@plan
def pause() -> MsgGenerator[None]:
    """
    Pause and wait for the user to resume.

    Yields
    ------
    msg : Msg
        Msg('pause')

    See Also
    --------
    :func:`bluesky.plan_stubs.deferred_pause`
    :func:`bluesky.plan_stubs.sleep`
    """
    return (yield Msg("pause", None, defer=False))


@plan
def deferred_pause() -> MsgGenerator[None]:
    """
    Pause at the next checkpoint.

    Yields
    ------
    msg : Msg
        Msg('pause', defer=True)

    See Also
    --------
    :func:`bluesky.plan_stubs.pause`
    :func:`bluesky.plan_stubs.sleep`
    """
    return (yield Msg("pause", None, defer=True))


@plan
def input_plan(prompt: str = "") -> MsgGenerator[str]:
    """
    Prompt the user for text input.

    Parameters
    ----------
    prompt : str
        prompt string, e.g., 'enter user name' or 'enter next position'

    Yields
    ------
    msg : Msg
        Msg('input', prompt=prompt)

    Returns
    -------
    input :
    """
    return (yield Msg("input", prompt=prompt))


@plan
def prepare(
    obj: Preparable[Any], *args: Any, group: Hashable | None = None, wait: bool = False, **kwargs: Any
) -> MsgGenerator[Status]:
    """
    Prepare a device ready for trigger or kickoff.

    Parameters
    ----------
    obj : Preparable
        Device with 'prepare' method
    group : string (or any hashable object), optional
        identifier used by 'wait'
    wait : boolean, optional
        If True, wait for completion before processing any more messages.
        False by default.
    kwargs
        passed through to ``obj.prepare()``

    Yields
    ------
    msg : Msg
        Msg('kickoff', obj)

    See Also
    --------
    :func:`bluesky.plan_stubs.complete`
    :func:`bluesky.plan_stubs.collect`
    :func:`bluesky.plan_stubs.wait`
    """
    ret = yield Msg("prepare", obj, *args, group=group, **kwargs)
    if wait:
        yield from _wait(group=group)
    return ret


@plan
def kickoff(
    obj: Flyable,
    *,
    group: Hashable | None = None,
    wait: bool = False,
    **kwargs: Any,
) -> MsgGenerator[Status]:
    """
    Kickoff one fly-scanning device.

    Parameters
    ----------
    obj : fly-able Device with 'kickoff', and 'complete' methods.
    group : string (or any hashable object), optional
        identifier used by 'wait'.
    wait : boolean, optional
        If True, wait for completion before processing any more messages.
        False by default.
    kwargs
        passed through to ``obj.kickoff()``

    Yields
    ------
    msg : Msg
        Msg('kickoff', obj)

    Returns
    -------
    status :
        Status of kickoff operation. If `wait` is True,
        this will always be complete by the time it is returned.

    See Also
    --------
    :func:`bluesky.plan_stubs.complete`
    :func:`bluesky.plan_stubs.collect`
    :func:`bluesky.plan_stubs.wait`
    """
    ret = yield Msg("kickoff", obj, group=group, **kwargs)
    if wait:
        yield from _wait(group=group)
    return ret


@plan
def kickoff_all(
    *args: Flyable, group: Hashable | None = None, wait: bool = True, **kwargs: Any
) -> MsgGenerator[tuple[Status, ...]]:
    """
    Kickoff one or more fly-scanning devices.

    Parameters
    ----------
    *args : Any fly-able
        Device with 'kickoff', and 'complete' methods.
    group : string (or any hashable object), optional
        identifier used by 'wait'.
    wait : boolean, optional
        If True, wait for completion before processing any more messages.
        True by default.
    kwargs
        passed through to 'kickoff' for each device

    Yields
    ------
    msg : Msg
        Msg('kickoff', obj)

    See Also
    --------
    :func:`bluesky.plan_stubs.complete`
    :func:`bluesky.plan_stubs.collect`
    :func:`bluesky.plan_stubs.wait`
    """
    group = group or str(uuid.uuid4())
    statuses: list[Status] = []

    for flyable in args:
        ret = yield Msg("kickoff", flyable, group=group, **kwargs)
        statuses.append(ret)
    if wait:
        yield from _wait(group=group)

    return tuple(statuses)


@plan
def complete(
    obj: Flyable,
    *,
    group: Hashable | None = None,
    wait: bool = False,
    **kwargs: Any,
) -> MsgGenerator[Status]:
    """
    Tell a flyable, 'stop collecting, whenever you are ready'.

    A flyable returns a status object. Some flyers respond to this
    command by stopping collection and returning a finished status
    object immediately. Other flyers finish their given course and
    finish whenever they finish, irrespective of when this command is
    issued.

    Parameters
    ----------
    obj : fly-able
        Device with 'kickoff' and 'complete' methods.
    group : string (or any hashable object), optional
        identifier used by 'wait'
    wait : boolean, optional
        If True, wait for completion before processing any more messages.
        False by default.
    kwargs
        passed through to ``obj.complete()``

    Yields
    ------
    msg : Msg
        a 'complete' Msg and maybe a 'wait' message

    Returns
    -------
    status :
        Status of complete operation. If `wait` is True,
        this will always be complete by the time it is returned.

    See Also
    --------
    :func:`bluesky.plan_stubs.kickoff`
    :func:`bluesky.plan_stubs.collect`
    :func:`bluesky.plan_stubs.wait`
    """
    ret = yield Msg("complete", obj, group=group, **kwargs)
    if wait:
        yield from _wait(group=group)
    return ret


@plan
def complete_all(
    *args: Flyable, group: Hashable | None = None, wait: bool = False, **kwargs: Any
) -> MsgGenerator[tuple[Status, ...]]:
    """
    Tell one or more flyable objects, 'stop collecting, whenever you are ready'.

    A flyable returns a status object. Some flyers respond to this
    command by stopping collection and returning a finished status
    object immediately. Other flyers finish their given course and
    finish whenever they finish, irrespective of when this command is
    issued.

    Parameters
    ----------
    *args : Any fly-able
        Device with 'kickoff' and 'complete' methods.
    group : string (or any hashable object), optional
        identifier used by 'wait'
    wait : boolean, optional
        If True, wait for completion before processing any more messages.
        False by default.
    kwargs
        passed through to 'complete' for each device

    Yields
    ------
    msg : Msg
        a 'complete' Msg and maybe a 'wait' message

    See Also
    --------
    :func:`bluesky.plan_stubs.kickoff`
    :func:`bluesky.plan_stubs.collect`
    :func:`bluesky.plan_stubs.wait`
    """
    group = group or str(uuid.uuid4())
    statuses: list[Status] = []

    for flyable in args:
        ret = yield Msg("complete", flyable, group=group, **kwargs)
        statuses.append(ret)
    if wait:
        yield from _wait(group=group)

    return tuple(statuses)


@plan
def collect(
    obj: Collectable, *args: Any, stream: bool = False, return_payload: bool = True, name: str | None = None
) -> MsgGenerator[list[PartialEvent] | None]:
    """
    Collect data cached by one or more fly-scanning devices and emit documents.

    Parameters
    ----------
    obj : A device with a 'collect' method.
    stream : boolean, optional
        If False (default), emit Event documents in one bulk dump. If True,
        emit events one at time.
    return_payload: boolean, optional
        If True (default), return the collected Events. If False, return None.
        Using ``stream=True`` and ``return_payload=False`` together avoids
        accumulating the documents in memory: they are emitted as they are
        collected, and they are not accumulated.
    name: str, optional
        If not None, will collect for the named string specifically, else collect will be performed
        on all streams.

    Yields
    ------
    msg : Msg
        Msg('collect', obj)

    See Also
    --------
    :func:`bluesky.plan_stubs.kickoff`
    :func:`bluesky.plan_stubs.complete`
    :func:`bluesky.plan_stubs.wait`
    """
    return (yield Msg("collect", obj, *args, stream=stream, return_payload=return_payload, name=name))


@plan
def collect_all(
    *args, stream: bool = False, return_payload: bool = True, name: str | None = None
) -> MsgGenerator[list[PartialEvent] | None]:
    """
    Collect data cached by one or more fly-scanning devices and emit documents.

    Parameters
    ----------
    *args : Device(s) with a 'collect' method.
    stream : boolean, optional
        If False (default), emit Event documents in one bulk dump. If True,
        emit events one at time.
    return_payload: boolean, optional
        If True (default), return the collected Events. If False, return None.
        Using ``stream=True`` and ``return_payload=False`` together avoids
        accumulating the documents in memory: they are emitted as they are
        collected, and they are not accumulated.
    name: str, optional
        If not None, will collect for the named string specifically, else collect will be performed
        on all streams.
    """

    # Only collectable objects should be passed in
    objs = [check_supports(arg, Collectable) for arg in args]

    # If we provide a stream name, attempt to collect all objects with that stream name.
    # This is only supported if all the objects support the WritesStreamAssets protocol,
    # so check for that. If not all objects support the protocol, fall back to collecting
    # from each object separately.
    if name is not None and (all(isinstance(obj, WritesStreamAssets) for obj in objs)):
        return (yield from collect(*objs, stream=stream, return_payload=return_payload, name=name))
    else:
        # Otherwise, we need to collect from each object separately and combine the results.
        collections = []
        for obj in objs:
            ret = yield from collect(obj, stream=stream, return_payload=return_payload, name=name)
            if ret is not None:
                collections.extend(ret)
        return collections if collections else None


@plan
def collect_while_completing(
    flyers: Sequence[Flyable],
    dets: Sequence[Collectable],
    flush_period: float | None = None,
    stream_name: str | None = None,
    watch: Sequence[str] = (),
) -> MsgGenerator[None]:
    """
    Collect data from one or more fly-scanning devices and emit documents, then collect and emit
    data from one or more Collectable detectors until all are done.

    Parameters
    ----------
    flyers: An iterable sequence of fly-able devices with 'kickoff', 'complete' and
        'collect' methods.
    dets: An iterable sequence of collectable devices with 'describe_collect' method.
    flush_period: float, int
        Time period in seconds between each yield from collect while waiting for triggered
        objects to be done
    stream_name: str, optional
        If not None, will collect for the named string specifically, else collect will be performed
        on all streams.
    watch: set of watch groups, optional
        Additional groups to monitor while collecting from flyers.
    Yields
    ------
    msg : Msg
        A 'complete' message or 'collect' message

    See Also
    --------
    :func:`bluesky.plan_stubs.complete`
    :func:`bluesky.plan_stubs.collect`
    """
    group = short_uid(label="complete")
    yield from complete_all(*flyers, group=group, wait=False)
    done = False
    while not done:
        done = yield from wait(group=group, timeout=flush_period, error_on_timeout=False, watch=watch)
        yield from collect_all(*dets, name=stream_name)


@plan
def check_value(obj: Checkable[T_co], value: T_co) -> MsgGenerator[None]:
    """Check that a valid setpoint has been given.

    Calls ``obj.check_value(value)``, routing the check
    to the device implementation.

    This plan should be used before calling ``set(value)``
    to ensure that the value is acceptable for the device.

    Parameters
    ----------
    obj : Checkable[T_co]
        The object to check.
    value : T_co
        The value to check.
    """
    yield Msg("check_value", obj, value)


@plan
def configure(
    obj: Configurable,
    *args: Any,
    **kwargs: Any,
) -> MsgGenerator[Mapping[str, Reading]]:
    """
    Change Device configuration and emit an updated Event Descriptor document.

    Parameters
    ----------
    obj : Device
    args
        passed through to ``obj.configure()``
    kwargs
        passed through to ``obj.configure()``

    Yields
    ------
    msg : Msg
        ``Msg('configure', obj, *args, **kwargs)``

    Returns
    -------
    configuration:
        Tuple of old and new configuration as returned by
        obj.read_configuration()
    """
    return (yield Msg("configure", obj, *args, **kwargs))


@plan
def stage(
    obj: Stageable,
    *,
    group: Hashable | None = None,
    wait: bool | None = None,
) -> MsgGenerator[Status | list[Any]]:
    """
    'Stage' a device (i.e., prepare it for use, 'arm' it).

    Parameters
    ----------
    obj : Device
    group : string (or any hashable object), optional
        identifier used by 'wait'; None by default
    wait : boolean, optional
        If True, wait for completion before processing any more messages.
        False by default.

    Yields
    ------
    msg : Msg

    Returns
    -------
    stage :
        Either a status representing the stage operation or a list of
        staged values for backward compatibility.

    See Also
    --------
    :func:`bluesky.plan_stubs.unstage`
    :func:`bluesky.plan_stubs.stage_all`
    """
    ret = yield Msg("stage", obj, group=group)
    old_style = not isinstance(ret, Status)
    if old_style:
        if (wait is None) or wait:
            # Old-style devices will just block. We do not need to explicitly wait.
            pass
        else:  # wait is False-y
            # No way to tell old-style devices not to wait
            raise RuntimeError(f"{obj}: Is an old style device and cannot be told not to wait")
    else:
        if wait:
            yield Msg("wait", None, group=group)
    return ret


@plan
def stage_all(
    *args: Stageable,
    group: Hashable | None = None,
) -> MsgGenerator[None]:
    """
    'Stage' one or more devices (i.e., prepare them for use, 'arm' them).

    Parameters
    ----------
    args :
        device1, device2, device3, ...
    group : string (or any hashable object), optional
        identifier used by 'wait'; None by default

    Yields
    ------
    msg : Msg

    See Also
    --------
    :func:`bluesky.plan_stubs.stage`
    :func:`bluesky.plan_stubs.unstage_all`
    """
    group = group or str(uuid.uuid4())
    status_objects = []

    for obj in args:
        ret = yield Msg("stage", obj, group=group)
        if isinstance(ret, Status):
            status_objects.append(ret)

    if status_objects:
        yield Msg("wait", None, group=group)


@plan
def unstage(
    obj: Stageable,
    *,
    group: Hashable | None = None,
    wait: bool | None = None,
) -> MsgGenerator[Status | list[Any]]:
    """
    'Unstage' a device (i.e., put it in standby, 'disarm' it).

    Parameters
    ----------
    obj : Device
    group : string (or any hashable object), optional
        identifier used by 'wait'; None by default
    wait : boolean, optional
        If True, wait for completion before processing any more messages.
        False by default.

    Yields
    ------
    msg : Msg

    Returns
    -------
    unstage :
        Either a status representing the stage operation or a list of
        staged values for backward compatibility.

    See Also
    --------
    :func:`bluesky.plan_stubs.stage`
    :func:`bluesky.plan_stubs.unstage_all`
    """
    ret = yield Msg("unstage", obj, group=group)
    old_style = not isinstance(ret, Status)
    if old_style:
        if (wait is None) or wait:
            # Old-style devices will just block. We do not need to explicitly wait.
            pass
        else:
            # No way to tell old-style devices not to wait
            raise RuntimeError(f"{obj}: Is an old style device and cannot be told not to wait")
    else:
        if wait:
            yield Msg("wait", None, group=group)
    return ret


@plan
def unstage_all(*args: Stageable, group: Hashable | None = None) -> MsgGenerator[None]:
    """
    'Unstage' one or more devices (i.e., put them in standby, 'disarm' them).

    Parameters
    ----------
    args :
        device1, device2, device3, ...
    group : string (or any hashable object), optional
        identifier used by 'wait'; None by default

    Yields
    ------
    msg : Msg

    See Also
    --------
    :func:`bluesky.plan_stubs.unstage`
    :func:`bluesky.plan_stubs.stage_all`
    """
    group = group or str(uuid.uuid4())
    status_objects = []

    for obj in args:
        ret = yield Msg("unstage", obj, group=group)
        if isinstance(ret, Status):
            status_objects.append(ret)

    if status_objects:
        yield Msg("wait", None, group=group)


@plan
def subscribe(name: str, func: Callable[[str, Mapping[str, Any]], None]) -> MsgGenerator[int]:
    """
    Subscribe the stream of emitted documents.

    Parameters
    ----------
    name : {'all', 'start', 'descriptor', 'event', 'stop'}
    func : callable
        Expected signature: ``f(name, doc)`` where ``name`` is one of the
        strings above ('all, 'start', ...) and ``doc`` is a dict

    Yields
    ------
    msg : Msg
        Msg('subscribe', None, func, name)

    Returns
    -------
    token :
        Unique identifier for a subscription

    See Also
    --------
    :func:`bluesky.plan_stubs.unsubscribe`
    """
    return (yield Msg("subscribe", None, func, name))


@plan
def unsubscribe(token: int) -> MsgGenerator[None]:
    """
    Remove a subscription.

    Parameters
    ----------
    token : int
        token returned by processing a 'subscribe' message

    Yields
    ------
    msg : Msg
        Msg('unsubscribe', token=token)

    See Also
    --------
    :func:`bluesky.plan_stubs.subscribe`
    """
    return (yield Msg("unsubscribe", token=token))


@plan
def install_suspender(suspender: SuspenderBase) -> MsgGenerator[None]:
    """
    Install a suspender during a plan.

    Parameters
    ----------
    suspender : :class:`bluesky.suspenders.SuspenderBase`
        The suspender to install

    Yields
    ------
    msg : Msg
        Msg('install_suspender', None, suspender)

    See Also
    --------
    :func:`bluesky.plan_stubs.remove_suspender`
    """
    return (yield Msg("install_suspender", None, suspender))


@plan
def remove_suspender(suspender: SuspenderBase) -> MsgGenerator[None]:
    """
    Remove a suspender during a plan.

    Parameters
    ----------
    suspender : :class:`bluesky.suspenders.SuspenderBase`
        The suspender to remove

    Yields
    ------
    msg : Msg
        Msg('remove_suspender', None, suspender)

    See Also
    --------
    :func:`bluesky.plan_stubs.install_suspender`
    """
    return (yield Msg("remove_suspender", None, suspender))


@plan
def open_run(md: CustomPlanMetadata | None = None) -> MsgGenerator[str]:
    """
    Mark the beginning of a new 'run'. Emit a RunStart document.

    Parameters
    ----------
    md : dict, optional
        metadata

    Yields
    ------
    msg : Msg
        ``Msg('open_run', **md)``

    Returns
    -------
    uuid :
        Unique ID for the run

    See Also
    --------
    :func:`bluesky.plans_stubs.close_run`
    """
    return (yield Msg("open_run", **(md or {})))


@plan
def close_run(exit_status: str | None = None, reason: str | None = None) -> MsgGenerator[str]:
    """
    Mark the end of the current 'run'. Emit a RunStop document.

    Parameters
    ----------
    exit_status : {None, 'success', 'abort', 'fail'}
        The exit status to report in the Stop document
    reason : str, optional
        Long-form description of why the run ended

    Yields
    ------
    msg : Msg
        Msg('close_run')

    Returns
    -------
    uuid :
        Unique ID for the run

    See Also
    --------
    :func:`bluesky.plans_stubs.open_run`
    """
    return (yield Msg("close_run", exit_status=exit_status, reason=reason))


@plan
def wait_for(
    futures: Iterable[Callable[[], Awaitable[Any]]], **kwargs: Any
) -> MsgGenerator[list[asyncio.Future[Any]]]:
    """
    Low-level: wait for a list of ``asyncio.Future`` objects to set (complete).

    Parameters
    ----------
    futures : iterable
        iterable collection of coroutine functions that take no arguments
    kwargs
        passed through to ``asyncio.wait()``

    Yields
    ------
    msg : Msg
        ``Msg('wait_for', None, futures, **kwargs)``

    See Also
    --------
    :func:`bluesky.plan_stubs.wait`
    """
    return (yield Msg("wait_for", None, futures, **kwargs))


@plan
def call_in_thread(func: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> MsgGenerator[T]:
    """
    Call a blocking function in a worker thread and return its result.

    Unlike calling ``func`` directly in a plan, this keeps the RunEngine's event
    loop free while ``func`` runs. An exception raised by ``func`` is raised in
    the plan.

    ``func`` is called exactly once. If the plan is paused or suspended while
    ``func`` runs, ``func`` keeps running, and on resume the plan waits for it
    instead of calling it again. If the plan is aborted, stopped or halted,
    ``func`` is not interrupted: it runs to completion in the background, and
    the Python process cannot exit until it returns. Give long-running
    functions their own timeout.

    ``func`` runs outside the RunEngine's message stream: devices it moves are
    not stopped on pause, abort or halt, statuses it creates are not tracked by
    ``wait``, and values it reads are not recorded in documents.

    Parameters
    ----------
    func : callable
        blocking function to call
    args :
        passed to ``func``
    kwargs :
        passed to ``func``

    Yields
    ------
    msg : Msg
        ``Msg('wait_for', ...)``. The RunEngine starts ``func`` the first time it
        processes this message; if a pause interrupts the wait, the message is
        yielded again until ``func`` returns.

    Returns
    -------
    result :
        the return value of ``func``. If no RunEngine runs the plan (for example
        ``list(plan)``), ``func`` is not called and this is ``None``.
    """
    task: asyncio.Task[T] | None = None

    def call() -> T:
        try:
            return func(*args, **kwargs)
        except StopIteration as exc:
            # An asyncio future cannot hold StopIteration: before Python 3.12 the
            # task never finishes, and from 3.12 asyncio raises this instead.
            raise RuntimeError(f"{func!r} raised StopIteration") from exc

    def start_or_wait() -> Awaitable[Any]:
        # Called each time the RunEngine processes the wait_for below, including
        # replays after a pause: start func only the first time.
        nonlocal task
        if task is None:
            task = asyncio.create_task(asyncio.to_thread(call))
        return asyncio.wait([task])

    def log_failure(done: asyncio.Task[T]) -> None:
        if not done.cancelled() and (exc := done.exception()) is not None:
            logger.error("call_in_thread: %r failed after its plan ended", func, exc_info=exc)

    try:
        yield from wait_for([start_or_wait])
        if task is None:  # list-ify mode: no RunEngine processed the message
            return cast(T, None)
        while not task.done():  # a pause interrupted the wait; wait again on resume
            yield from wait_for([start_or_wait])
        return task.result()
    finally:
        if task is not None and not task.done():
            # The plan ended while func runs; nothing else will see it fail.
            task.add_done_callback(log_failure)


@plan
def trigger_and_read(devices: Sequence[Readable], name: str = "primary") -> MsgGenerator[Mapping[str, Reading]]:
    """
    Trigger and read a list of detectors and bundle readings into one Event.

    Parameters
    ----------
    devices : list
        devices to trigger (if they have a trigger method) and then read
    name : string, optional
        event stream name, a convenient human-friendly identifier; default
        name is 'primary'

    Returns
    -------
    readings:
        dict of device name to recorded information

    Yields
    ------
    msg : Msg
        messages to 'trigger', 'wait' and 'read'
    """
    from .preprocessors import contingency_wrapper

    # If devices is empty, don't emit 'create'/'save' messages.
    if not devices:
        yield from null()
    devices = separate_devices(devices)  # remove redundant entries
    rewindable = all_safe_rewind(devices)  # if devices can be re-triggered

    def inner_trigger_and_read():
        grp = _short_uid("trigger")
        no_wait = True
        for obj in devices:
            if isinstance(obj, Triggerable):
                no_wait = False
                yield from trigger(obj, group=grp)
        # Skip 'wait' if none of the devices implemented a trigger method.
        if not no_wait:
            yield from wait(group=grp)

        yield from create(name)

        def standard_path():
            yield from save()

        def exception_path(exp):
            yield from drop()
            raise exp

        return (
            yield from contingency_wrapper(read(*devices), except_plan=exception_path, else_plan=standard_path)
        )

    from .preprocessors import rewindable_wrapper

    return (yield from rewindable_wrapper(inner_trigger_and_read(), rewindable))


@plan
def declare_progress(
    name: str,
    *,
    parent: str | None = None,
    initial: ProgressT | None = None,
    target: ProgressT | None = None,
    unit: str | None = None,
    precision: int | None = None,
) -> MsgGenerator[PlanProgress[Any]]:
    """Declare a new plan-driven progress status.

    ``initial``, ``target``, ``unit`` and ``precision`` are optional defaults
    for this status: any :func:`update_progress` call that does not set one of
    them uses the value given here, so later updates only need ``current``.
    An :func:`update_progress` call that does set one replaces it for all
    later updates.

    Parameters
    ----------
    name : str
        Display name for the progress indicator.
    parent : str, optional
        Name of an already-declared progress status to nest under.
    initial, target : optional
        Default position values at the start and end of the operation. Both
        must be the same type, as for :func:`update_progress`. If ``initial``
        is given, the status immediately reports ``current=initial``.
    unit : str, optional
        Default unit label. If neither this nor the update sets one,
        ``'unit'`` is used.
    precision : int, optional
        Default decimal precision for progress display.

    Yields
    ------
    msg : Msg
        A message with command ``declare_progress``.

    Returns
    -------
    status : PlanProgress
        A status-like object compatible with ``ProgressBarManager``.

    See Also
    --------
    :func:`bluesky.plan_stubs.update_progress`

    Examples
    --------
    >>> def my_plan():
    ...     yield from declare_progress("scan", initial=0, target=10, unit="step")
    ...     for i in range(10):
    ...         yield from update_progress("scan", current=i + 1)
    ...     yield from update_progress("scan", done=True)
    """
    return (
        yield Msg(
            "declare_progress",
            name=name,
            parent=parent,
            initial=initial,
            target=target,
            unit=unit,
            precision=precision,
        )
    )


@plan
def update_progress(
    name: str,
    *,
    current: ProgressT | None = None,
    initial: ProgressT | None = None,
    target: ProgressT | None = None,
    unit: str | None = None,
    precision: int | None = None,
    fraction: float | None = None,
    time_elapsed: float | None = None,
    time_remaining: float | None = None,
    done: bool = False,
) -> MsgGenerator[None]:
    """Update a plan-driven progress status.

    Parameters
    ----------
    name : str
        Name of the progress status to update (must already be declared).
    current, initial, target :
        Position values for computing progress. All three must be the same
        type: ``float``/``int``, ``str``, ``tuple[float, ...]``,
        ``list[float]`` or a numpy array. ``initial`` and ``target`` default to
        the most recent values given to :func:`declare_progress` or an earlier
        update, and a value given here is used for later updates too.
    unit : str, optional
        Unit label. Defaults, and carries over, like ``initial`` and
        ``target``; ``'unit'`` if none has been given.
    precision : int, optional
        Decimal precision for progress display. Defaults, and carries over,
        like ``initial`` and ``target``.
    fraction : float, optional
        Explicit 0-1 progress fraction. If ``current`` is not given and
        ``initial`` and ``target`` are numeric, it is converted to the
        matching ``current`` position.
    time_elapsed, time_remaining : float, optional
        Timing information for display.
    done : bool
        If True, mark this progress status as finished.

    Yields
    ------
    msg : Msg
        A message with command ``update_progress``.

    See Also
    --------
    :func:`bluesky.plan_stubs.declare_progress`
    """
    return (
        yield Msg(
            "update_progress",
            name=name,
            current=current,
            initial=initial,
            target=target,
            unit=unit,
            precision=precision,
            fraction=fraction,
            time_elapsed=time_elapsed,
            time_remaining=time_remaining,
            done=done,
        )
    )


@plan
def broadcast_msg(
    command: str,
    objs: Iterable[Any],
    *args: Any,
    **kwargs: Any,
) -> MsgGenerator[Any]:
    """
    Generate many copies of a message, applying it to a list of devices.

    Parameters
    ----------
    command : string
    objs : iterable
    ``*args``
        args for message
    ``**kwargs``
        kwargs for message

    Yields
    ------
    msg : Msg

    Returns
    -------
    any : out from RunEngine, if any
    """
    return_vals = []
    for o in objs:
        ret = yield Msg(command, o, *args, **kwargs)
        return_vals.append(ret)

    return return_vals


@plan
def repeater(
    n: int | None,
    gen_func: Callable[..., MsgGenerator],
    *args: Any,
    **kwargs: Any,
) -> MsgGenerator[None]:
    """
    Generate n chained copies of the messages from gen_func

    Parameters
    ----------
    n : int or None
        total number of repetitions; if None, infinite
    gen_func : callable
        returns generator instance
    ``*args``
        args for gen_func
    ``**kwargs``
        kwargs for gen_func

    Yields
    ------
    msg : Msg

    See Also
    --------
    :func:`bluesky.plan_stubs.caching_repeater`
    """
    it: Any
    it = range
    if n is None:
        n = 0
        it = itertools.count

    for j in it(n):  # noqa: B007
        yield from gen_func(*args, **kwargs)


@plan
def caching_repeater(n: int | None, plan: MsgGenerator) -> MsgGenerator[None]:
    """
    Generate n chained copies of the messages in a plan.

    This is different from ``repeater`` above because it takes in a
    generator or iterator, not a function that returns one.

    Parameters
    ----------
    n : int or None
        total number of repetitions; if None, infinite
    plan : iterable

    Yields
    ------
    msg : Msg

    See Also
    --------
    :func:`bluesky.plan_stubs.repeater`
    """
    warnings.warn("The caching_repeater will be removed in a future version of bluesky.", stacklevel=2)
    gen: Any
    if n is None:
        gen = itertools.count(0)
    else:
        gen = range(n)

    lst_plan = list(plan)
    for _ in gen:
        yield from (m for m in lst_plan)


@plan
def one_shot(detectors: Sequence[Readable], take_reading: TakeReading | None = None) -> MsgGenerator[None]:
    """Inner loop of a count.

    This is the default function for ``per_shot`` in count plans.

    Parameters
    ----------
    detectors : Sequence[OphydObj]
        devices to read

    take_reading : plan, optional
        function to do the actual acquisition ::

           def take_reading(dets, name='primary'):
                yield from ...

        Callable[List[OphydObj], Optional[str]] -> Generator[Msg], optional

        Defaults to `trigger_and_read`

    Yields
    ------
    msg : Msg
    """
    take_reading = trigger_and_read if take_reading is None else take_reading
    yield Msg("checkpoint")
    yield from take_reading(list(detectors))  # type: ignore  # Movable issue


@plan
def one_1d_step(
    detectors: Sequence[Readable],
    motor: Movable,
    step: Any,
    take_reading: TakeReading | None = None,
) -> MsgGenerator[Mapping[str, Reading]]:
    """
    Inner loop of a 1D step scan

    This is the default function for ``per_step`` param in 1D plans.

    Parameters
    ----------
    detectors : list or tuple
        devices to read
    motor : Settable
        The motor to move
    step : Any
        Where to move the motor to
    take_reading : plan, optional
        function to do the actual acquisition ::

           def take_reading(dets, name='primary'):
                yield from ...

        Callable[List[OphydObj], Optional[str]] -> Generator[Msg], optional

        Defaults to `trigger_and_read`

    Yields
    ------
    msg : Msg

    Returns
    -------
    readings :
        dict of device names to recorded information
    """
    take_reading = trigger_and_read if take_reading is None else take_reading

    def move():
        grp = _short_uid("set")
        yield Msg("checkpoint")
        yield Msg("set", motor, step, group=grp)
        yield Msg("wait", None, group=grp)

    yield from move()
    return (yield from take_reading(list(detectors) + [motor]))  # type: ignore


@plan
def move_per_step(step: Mapping[Movable, Any], pos_cache: dict[Movable, Any]) -> MsgGenerator[None]:
    """
    Inner loop of an N-dimensional step scan without any readings

    This can be used as a building block for custom ``per_step`` stubs.

    Parameters
    ----------
    step : dict
        mapping motors to positions in this step
    pos_cache : dict
        mapping motors to their last-set positions

    Yields
    ------
    msg : Msg
    """
    yield Msg("checkpoint")
    grp = _short_uid("set")
    for motor, pos in step.items():
        if pos == pos_cache[motor]:
            # This step does not move this motor.
            continue
        yield Msg("set", motor, pos, group=grp)
        pos_cache[motor] = pos
    yield Msg("wait", None, group=grp)


@plan
def one_nd_step(
    detectors: Sequence[Readable],
    step: Mapping[Movable, Any],
    pos_cache: dict[Movable, Any],
    take_reading: TakeReading | None = None,
) -> MsgGenerator[None]:
    """
    Inner loop of an N-dimensional step scan

    This is the default function for ``per_step`` param`` in ND plans.

    Parameters
    ----------
    detectors : list or tuple
        devices to read
    step : dict
        mapping motors to positions in this step
    pos_cache : dict
        mapping motors to their last-set positions
    take_reading : plan, optional
        function to do the actual acquisition ::

           def take_reading(dets, name='primary'):
                yield from ...

        Callable[List[OphydObj], Optional[str]] -> Generator[Msg], optional

        Defaults to `trigger_and_read`

    Yields
    ------
    msg : Msg
    """
    take_reading = trigger_and_read if take_reading is None else take_reading
    motors = step.keys()
    yield from move_per_step(step, pos_cache)
    yield from take_reading(list(detectors) + list(motors))  # type: ignore  # Movable issue


@plan
def repeat(
    plan: Callable[[], MsgGenerator],
    num: int | None = 1,
    delay: ScalarOrIterableFloat = 0.0,
    *,
    progress_scope: str | None = None,
    parent_progress_scope: str | None = None,
    progress_units: str = "repeat",
    delay_after_completion: bool = False,
) -> MsgGenerator[Any]:
    """
    Repeat a plan num times with delay and checkpoint between each repeat.

    This is different from ``repeater`` and ``caching_repeater`` in that it
    adds ``checkpoint`` and optionally ``sleep`` messages if delay is provided.
    This is intended for users who need the structure of ``count`` but do not
    want to reimplement the control flow.

    Parameters
    ----------
    plan: callable
        Callable that returns an iterable of Msg objects
    num : integer, optional
        number of readings to take; default is 1

        If None, capture data until canceled
    delay : iterable or scalar, optional
        time delay between successive readings; default is 0
    progress_scope : str, optional
        Name of a progress scope to declare and update after each repetition.
        If None, no progress is reported. Progress scopes that the repeated
        plan declares without a parent are nested under it. Ignored if ``num``
        is None, since repeating until canceled has no target to report
        progress towards.
    parent_progress_scope : str, optional
        Name of an existing progress scope to nest ``progress_scope`` under.
        If ``num`` is None, the repeated plan's own scopes are nested directly
        under it instead.
    progress_units : str, optional
        Unit label for the progress updates; default is ``"repeat"``.
    delay_after_completion : bool, optional
        If False (default), ``delay`` is the time from the start of one
        repetition to the start of the next, so the time each repetition takes
        is subtracted from it. If True, the full ``delay`` is slept after each
        repetition, regardless of how long it took.

    Yields
    ------
    msg : Msg

    Returns
    -------
    any : output of original plan

    Notes
    -----
    If ``delay`` is an iterable, it must have at least ``num - 1`` entries or
    the plan will raise a ``ValueError`` during iteration.
    """
    # Create finite or infinite counter
    iterator: Iterable
    if num is None:
        iterator = itertools.count()
    else:
        iterator = range(num)

    # If delay is a scalar, repeat it forever. If it is an iterable, leave it.
    if not isinstance(delay, Iterable):
        delay = itertools.repeat(delay)
    else:
        try:
            num_delays = len(delay)  # type: ignore
        except TypeError:
            # No way to tell in advance if we have enough delays.
            pass
        else:
            if num and num - 1 > num_delays:
                raise ValueError("num=%r but delays only provides %r entries" % (num, num_delays))  # noqa: UP031
        delay = iter(delay)

    from .preprocessors import nest_progress_wrapper

    # Repeating until canceled has no target to show progress towards, so no
    # scope is declared and the plan's own scopes go under the parent instead.
    scope = progress_scope if num is not None else None
    nest_under = scope if scope is not None else parent_progress_scope

    def repeated_plan():
        if scope is not None:
            yield from declare_progress(
                scope,
                parent=parent_progress_scope,
                initial=0,
                target=num,
                precision=0,
                unit=progress_units,
            )
        for i in iterator:
            now = time.time()  # Intercept the flow in its earliest moment.
            yield Msg("checkpoint")
            yield from nest_progress_wrapper(ensure_generator(plan()), nest_under)
            if scope is not None:
                yield from update_progress(name=scope, current=i + 1, done=i + 1 == num)
            try:
                d = next(delay)
            except StopIteration as stop:
                if i + 1 == num:
                    break
                elif num is None:
                    break
                else:
                    # num specifies a number of iterations less than delay
                    raise ValueError("num=%r but delays only provides %r entries" % (num, i)) from stop  # noqa: UP031
            if d is not None:
                if not delay_after_completion:
                    d = d - (time.time() - now)
                if d > 0:  # Sleep if and only if time is left to do it.
                    yield Msg("sleep", None, d)

    return (yield from repeated_plan())


@plan
def fly_stub(
    flyers: Sequence[Flyable],
    *,
    collect_flush_period: float | None = None,
    stream_name: str | None = None,
    collect: bool = False,
    watch: Sequence[str] = (),
) -> MsgGenerator[None]:
    """
    Perform a fly scan with one or more 'flyers'. A run must be open before calling this stub.

    Parameters
    ----------
    flyers : collection
        objects that support the flyer interface
    collect_flush_period : float, optional
        If set, will use `collect_while_completing` with the given flush period
    stream_name : str, optional
        If set, will declare a stream with the given name for all flyers
    collect : bool, optional
        If set, declare the stream from the flyers' `describe_collect`
        rather than `describe`. Only used if `stream_name` is set.
        Default is `False`.
    watch: set of watch groups, optional
        Additional groups to monitor while collecting from flyers.
        Will only be used if `collect_flush_period` is set.

    Yields
    ------
    msg : Msg
        'kickoff', 'wait', 'complete, 'wait', 'collect' messages

    See Also
    --------
    :func:`bluesky.preprocessors.fly_during_wrapper`
    :func:`bluesky.preprocessors.fly_during_decorator`
    """

    # Extract list of collectable detectors from flyers
    dets = [flyer for flyer in flyers if isinstance(flyer, Collectable)]

    # If provided, attempt to declare single stream for all collectable detectors
    # note that if set, all detectors must produce the same number of events.
    if stream_name is not None:
        yield from declare_stream(*dets, name=stream_name, collect=collect)

    # Kickoff all flyers
    yield from kickoff_all(*flyers, wait=True)

    # If flush period given, collect while completing.
    if collect_flush_period is not None:
        yield from collect_while_completing(
            flyers, dets, flush_period=collect_flush_period, stream_name=stream_name, watch=watch
        )
    else:
        # Otherwise, wait for all flyers to complete before collecting.
        yield from complete_all(*flyers, wait=True)
        yield from collect_all(*dets, name=stream_name)
