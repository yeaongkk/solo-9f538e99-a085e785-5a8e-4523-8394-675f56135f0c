"""Real-process tests for write attribution sampling.

They fork the demo writer, unlink a log it holds, and ask the running app to
sample how many bytes each process actually appended to that inode during a
shared window.  Linux-only, like the other integration tests.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest

from test_integration import Fleet, make_controller, send_reopen

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not os.path.isdir("/proc"),
    reason="requires Linux /proc",
)


@pytest.fixture()
def fleet(tmp_path):
    f = Fleet(str(tmp_path))
    yield f
    f.stop()


def seed_deleted_shared(fleet, controller, writers: int):
    fleet.wait_registered(writers)
    time.sleep(0.5)
    controller.demo_rotate()
    controller.demo_delete_old()
    view = controller.scan()
    shared = [log for log in view.logs if log.path.endswith("shared.log.rot")
              or "shared.log." in log.path]
    assert len(shared) == 1, view.logs
    return view, shared[0]


def test_sampler_ranks_larger_writer_first(fleet):
    # Same inode, very different write rates.
    fleet.start("fast", "shared", extra=("--chunk", "16384"))
    fleet.start("slow", "shared", extra=("--chunk", "512"))
    controller = make_controller(fleet)
    view, log = seed_deleted_shared(fleet, controller, 2)

    round_ = controller.sampler.sample(view, log.key, 1.2, path=log.path)

    assert len(round_.samples) == 2
    assert all(s.measured for s in round_.samples), round_.samples
    assert all(s.bytes_written > 0 for s in round_.samples)
    ranked = round_.ranked()
    assert "fast" in ranked[0].name
    assert ranked[0].bytes_written > ranked[1].bytes_written
    # All samples share the exact same window.
    assert round_.until > round_.since


def test_reopen_midround_keeps_bytes_written_to_old_inode(fleet):
    fleet.start("solo", "single", extra=("--chunk", "8192", "--interval", "0.05"))
    fleet.wait_registered(1)
    controller = make_controller(fleet)
    time.sleep(0.5)
    controller.demo_rotate()
    controller.demo_delete_old()
    view = controller.scan()
    log = view.logs[0]
    old_key = log.key

    agent = view.agent_for(sorted(log.holders)[0])

    result = {}

    def run_sample():
        result["round"] = controller.sampler.sample(view, old_key, 1.5,
                                                   path=log.path)

    thread = threading.Thread(target=run_sample)
    thread.start()
    # While the round is in flight, the writer reopens and moves to a new
    # inode.  Bytes it already appended to the old inode must still count.
    time.sleep(0.6)
    reply = send_reopen(fleet, agent.info.socket, agent.info.paths)
    assert all(item["reopened"] for item in reply["results"])
    thread.join(timeout=10)
    assert not thread.is_alive()

    round_ = result["round"]
    sample = round_.samples[0]
    assert sample.measured
    assert sample.bytes_written > 0, sample
    # And the writer really is on a new inode now.
    assert controller.scan().logs == []
    current = os.stat(os.path.join(fleet.log_root, "solo.log"))
    assert (current.st_dev, current.st_ino) != (old_key.dev, old_key.ino)


def test_measured_zero_is_not_missing(fleet):
    # Both writers fill their cap and then sit idle on the deleted inode.
    fleet.start("idle-a", "shared", extra=("--max-mb", "0.0001"))
    fleet.start("idle-b", "shared", extra=("--max-mb", "0.0001"))
    controller = make_controller(fleet)
    view, log = seed_deleted_shared(fleet, controller, 2)
    time.sleep(0.3)

    # Pretend one holder is not controllable: remove it from the live agents.
    victim = sorted(log.holders, key=lambda p: view.display(p))[0]
    view.agents_live = [v for v in view.agents_live if v.ident != victim]

    round_ = controller.sampler.sample(view, log.key, 1.0, path=log.path)
    by_pid = {s.process.pid: s for s in round_.samples}
    assert len(by_pid) == 2

    missing = [s for s in round_.samples if s.missing]
    measured = [s for s in round_.samples if s.measured]
    assert len(missing) == 1
    assert len(measured) == 1
    assert measured[0].bytes_written == 0
    assert "无法" in missing[0].reason or "不受控" in missing[0].reason
    # Missing is ranked after the measured zero, never conflated with it.
    assert round_.ranked()[-1].missing


def test_only_one_round_at_a_time(fleet):
    from logreclaim.sampler import RoundBusy

    fleet.start("a", "shared")
    fleet.start("b", "shared")
    controller = make_controller(fleet)
    view, log = seed_deleted_shared(fleet, controller, 2)

    def first():
        controller.sampler.sample(view, log.key, 1.5, path=log.path)

    thread = threading.Thread(target=first)
    thread.start()
    time.sleep(0.3)
    with pytest.raises(RoundBusy):
        controller.sampler.sample(view, log.key, 0.5, path=log.path)
    thread.join(timeout=10)
    assert not thread.is_alive()


def test_reclaim_can_run_while_a_round_is_sampling(fleet):
    """The page stays usable during a 5-second sample: a reclaim plan can be
    confirmed concurrently, and the round still reports the bytes written to
    the old inode before the reopen."""
    fleet.start("r-a", "shared", extra=("--chunk", "8192", "--interval", "0.05"))
    fleet.start("r-b", "shared", extra=("--chunk", "8192", "--interval", "0.05"))
    controller = make_controller(fleet)
    view, log = seed_deleted_shared(fleet, controller, 2)

    target = max(1, log.allocated // 2)
    plan = controller.make_plan(view, target)
    assert plan.feasible and len(plan.selected) == 2
    snap = controller.snapshot(view, plan, target / (1024 * 1024))
    assert controller.sampler._running.acquire(blocking=False)
    controller.sampler._running.release()

    result = {}

    def run_sample():
        try:
            result["sample"] = controller.sampler.sample(
                view, log.key, 2.0, path=log.path
            )
        except Exception as exc:            # pragma: no cover
            result["error"] = exc

    thread = threading.Thread(target=run_sample)
    thread.start()
    time.sleep(0.4)
    report = controller.execute(snap)       # reclaim during the sample
    thread.join(timeout=15)
    assert not thread.is_alive(), result
    assert "error" not in result, result

    assert report.executed, report.reasons
    assert report.freed_bytes >= target
    sample = result["sample"]
    assert sample.samples and all(s.measured for s in sample.samples)
    # Bytes appended to the old inode before the concurrent reopen count.
    assert sample.measured_bytes > 0


def test_web_flow_sample(fleet):
    from logreclaim.app import create_app

    fleet.start("web-a", "shared", extra=("--chunk", "8192"))
    fleet.start("web-b", "shared", extra=("--chunk", "512"))
    controller = make_controller(fleet)
    app = create_app(controller.config)
    app.extensions["logreclaim"] = controller
    client = app.test_client()

    view, log = seed_deleted_shared(fleet, controller, 2)

    index = client.get("/")
    body = index.get_data(as_text=True)
    assert log.key.label in body
    assert "谁写得最多" in body

    # An invalid selection is rejected without starting a round.
    resp = client.post("/sample", data={"key": "nonsense", "seconds": "1"})
    assert resp.status_code == 302

    resp = client.post(
        "/sample", data={"key": log.key.label, "seconds": "1"}
    )
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    assert "写入量采样结果" in text
    assert "缺测" in text
    # Both writers were measured and at least one is ranked above the other.
    assert text.count("实测") >= 2
