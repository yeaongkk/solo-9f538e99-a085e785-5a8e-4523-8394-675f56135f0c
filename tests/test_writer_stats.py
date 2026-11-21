"""Unit tests for the writer's completion-log accounting (no live /proc)."""

from __future__ import annotations

import argparse
import time

from demo.writer import Writer
from logreclaim.procfs import FileKey


def make_writer(started: float = 0.0) -> Writer:
    args = argparse.Namespace(mode="single", log_root="/tmp", control=None)
    writer = Writer("unit", args)
    writer.started_monotonic = started
    return writer


def test_stats_counts_only_events_inside_the_window():
    w = make_writer(started=0.0)
    base = time.monotonic()
    w._record_event(1, 7, 100, base + 0.1)
    w._record_event(1, 7, 200, base + 0.2)
    w._record_event(1, 7, 300, base + 9.0)      # after the window
    w._record_event(1, 8, 999, base + 0.15)     # other inode

    reply = w.stats(base, base + 1.0, [1, 7])
    assert reply["ok"] and reply["covered"]
    assert reply["bytes"] == [{"dev": 1, "ino": 7, "bytes": 300}]


def test_idle_writer_reports_a_complete_measured_zero():
    w = make_writer(started=0.0)
    now = time.monotonic()
    reply = w.stats(now, now + 1, [1, 7])
    assert reply["covered"]
    assert reply["bytes"] == []


def test_writer_started_after_window_is_not_covered():
    now = time.monotonic()
    w = make_writer(started=now + 0.5)
    reply = w.stats(now, now + 1, [1, 7])
    assert not reply["covered"]


def test_pruned_history_marks_the_window_incomplete():
    w = make_writer(started=0.0)
    now = time.monotonic()
    # Simulate an event discarded *inside* the requested window.
    w.write_events.append((1, 7, 10, now + 0.5))
    w._discard_oldest()
    assert w.history_start == now + 0.5
    reply = w.stats(now, now + 1, [1, 7])
    assert not reply["covered"]


def test_reopen_keeps_old_inode_attribution():
    w = make_writer(started=0.0)
    base = time.monotonic()
    # Before a reopen the writer appends to inode 7; after it, to inode 9.
    w._record_event(1, 7, 4096, base + 0.1)
    w._record_event(1, 9, 4096, base + 0.6)
    reply = w.stats(base, base + 1.0, [1, 7])
    assert reply["covered"]
    assert reply["bytes"] == [{"dev": 1, "ino": 7, "bytes": 4096}]


def test_file_key_label_round_trip():
    key = FileKey(dev=0x1234, ino=987654)
    assert FileKey.parse(key.label) == key
    assert FileKey.parse("garbage") is None
