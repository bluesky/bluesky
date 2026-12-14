import functools
import threading
from collections import defaultdict

import pytest
from event_model import EventModelValueError
from event_model.documents.event_descriptor import DataKey, EventDescriptor
from event_model.documents.stream_datum import StreamDatum
from event_model.documents.stream_resource import StreamResource
from ophyd.sim import StatusBase

from bluesky.plan_stubs import sleep
from bluesky.plans import fly
from bluesky.run_engine import RunEngine


def call_counter(func):
    @functools.wraps(func)
    def inner(self, *args, **kwargs):
        ret = func(self, *args, **kwargs)
        self.call_counts[func.__name__] += 1
        return ret

    return inner


class AlwaysSucceedsStatus(StatusBase):
    @property
    def success(self):
        return True


class StreamDatumFlyer:
    """A flyer writing StreamDatum that may optionally emit ``extra`` more indices than requested."""

    parent = None

    def __init__(self, name, extra=0):
        self.name = name
        self.extra = extra
        self.counter = 0
        self.call_counts = defaultdict(int)
        self.complete_timeout = 0.5

    def kickoff(self):
        return AlwaysSucceedsStatus(timeout=self.complete_timeout)

    @call_counter
    def complete(self):
        return AlwaysSucceedsStatus(timeout=self.complete_timeout)

    def get_index(self):
        return self.call_counts["collect_asset_docs"] + 1

    def describe(self):
        return {f"{self.name}-sd": DataKey(source="file", dtype="number", shape=[], external="STREAM:")}

    describe_collect = describe

    def read(self):
        return {}

    @call_counter
    def collect_asset_docs(self, index=None):
        index = (index or self.get_index()) + self.extra
        data_key = f"{self.name}-sd"
        uid = f"{data_key}-uid"
        if self.counter == 0:
            yield (
                "stream_resource",
                StreamResource(  # type: ignore[typeddict-item]
                    resource_kwargs={"dataset": f"/{data_key}/data"},
                    data_key=data_key,
                    root="/root",
                    resource_path="/path.h5",
                    spec="AD_HDF5_SWMR_STREAM",
                    uid=uid,
                ),
            )
        yield (
            "stream_datum",
            StreamDatum(
                stream_resource=uid,
                descriptor="",
                uid=f"{uid}/{self.counter}",
                indices={"start": self.counter, "stop": self.counter + index},
                seq_nums={"start": 0, "stop": 0},
            ),
        )
        self.counter += index


def test_fly_plan_no_flush_period(RE):
    slow_flyer = StreamDatumFlyer(name="slow_flyer")

    RE(fly([slow_flyer], stream_name="stream_name"))

    assert slow_flyer.call_counts["complete"] == 1
    assert slow_flyer.call_counts["collect_asset_docs"] == 1


def test_fly_plan_with_flush_period_set(RE):
    slow_flyer = StreamDatumFlyer(name="slow_flyer")

    RE(fly([slow_flyer], collect_flush_period=0.1, stream_name="stream_name"))

    assert slow_flyer.call_counts["complete"] == 1
    assert slow_flyer.call_counts["collect_asset_docs"] == pytest.approx(slow_flyer.complete_timeout / 0.1, rel=2)


def test_fly_disparate_event_counts_into_one_stream_fails(RE):
    """Flying two detectors with a stream name creates one stream, so detectors
    producing different numbers of StreamDatum indices cannot be forced into it."""
    det1 = StreamDatumFlyer(name="det1", extra=0)
    det2 = StreamDatumFlyer(name="det2", extra=2)  # det2 produces 2 more indices than det1
    with pytest.raises(
        EventModelValueError,
        match=r"are of a different width `\d+` than other detectors in the same collect\(\) or save\(\)",
    ):
        RE(fly([det1, det2], stream_name="main"))


class StreamDatumFlyerWithReading(StreamDatumFlyer):
    """A StreamDatumFlyer whose describe also has a key that only read produces."""

    def describe(self) -> dict[str, DataKey]:
        return {
            **super().describe(),
            f"{self.name}-total": DataKey(source="sim", dtype="number", shape=[]),
        }

    def describe_collect(self) -> dict[str, DataKey]:
        return super().describe()


@pytest.mark.parametrize(
    "collect, data_keys",
    [(False, {"flyer-sd", "flyer-total"}), (True, {"flyer-sd"})],
)
def test_fly_plan_declares_stream_from_describe_or_describe_collect(
    RE: RunEngine, collect: bool, data_keys: set[str]
) -> None:
    """Declare the fly stream from describe by default and from describe_collect with collect=True."""
    flyer = StreamDatumFlyerWithReading(name="flyer")
    descriptors: list[EventDescriptor] = []

    def record(name: str, doc: EventDescriptor) -> None:
        descriptors.append(doc)

    RE.subscribe(record, "descriptor")

    RE(fly([flyer], stream_name="primary", collect=collect))

    assert [set(d["data_keys"]) for d in descriptors] == [data_keys]


def test_fly_plan_without_stream_name_says_how_to_declare(RE: RunEngine) -> None:
    """Name the stream_name argument in the error when fly collects an undeclared stream."""
    with pytest.raises(AssertionError, match="stream_name and collect=True arguments of fly"):
        RE(fly([StreamDatumFlyer(name="flyer")]))


class DelayedAlwaysSucceedsStatus(StatusBase):
    """Status that finishes after a little time."""

    def __init__(self, on_finish):
        super().__init__(timeout=1.0)

        self._on_finish = on_finish

        self._done_thread = threading.Timer(0.25, self._on_finished)
        self._done_thread.start()

    def _on_finished(self):
        self._on_finish()
        self.set_finished()


class Flyer:
    name: str
    done_kickoff: bool


class FlyerDependentOnOther(Flyer):
    def __init__(self, name: str, other_flyer: Flyer | None = None):
        self.name = name

        self._other_flyer: Flyer | None = other_flyer
        self.done_kickoff: bool = False

    def _on_kickoff_done(self):
        self.done_kickoff = True

    def kickoff(self):
        self.done_kickoff = False

        if self._other_flyer is not None:
            assert self._other_flyer.done_kickoff, f"Flyer '{self._other_flyer.name}' didn't yet kickoff."

        return DelayedAlwaysSucceedsStatus(self._on_kickoff_done)

    def complete(self):
        return AlwaysSucceedsStatus(timeout=1.0)


def test_fly_plan_with_ordering(RE):
    flyer_1 = FlyerDependentOnOther(name="flyer_1")
    flyer_2 = FlyerDependentOnOther(name="flyer_2", other_flyer=flyer_1)

    RE(fly([flyer_1, flyer_2], stream_name="stream_name_1", ensure_flyer_ordering=True))
    with pytest.raises(AssertionError):
        RE(fly([flyer_1, flyer_2], stream_name="stream_name_2"))

    RE(sleep(0.5))  # Ensure all status callbacks run before closing the event loop
