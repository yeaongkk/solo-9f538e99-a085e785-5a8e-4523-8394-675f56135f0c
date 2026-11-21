"""Attribute recent log writes to individual processes.

A round asks every controllable writer "how many bytes did you actually append
to this inode between *these* two completion timestamps?"  All writers in one
round receive the exact same ``since``/``until`` pair, and each writer answers
from its own completion log (``dev, ino, bytes, completed_at``), so:

* bytes are counted when the ``write()`` call *completed*, not when it began;
* a writer that reopens its log mid-round keeps the bytes it already wrote to
  the old inode: events are keyed by inode, so the reopen cannot reattribute
  them;
* a writer that cannot vouch for the whole interval (it started late, its
  history was pruned, or the socket failed) is reported as *missing*, never as
  a measured zero.  A writer that answered "0 bytes" for the whole interval is
  a genuine measured zero and stays distinguishable from missing.

Only one round may run at a time; a second request while a round is in flight
is rejected instead of joining or starting a parallel round.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

from . import agents, procfs
from .config import Config

try:                                  # POSIX only; the app targets Linux.
    import fcntl
except ImportError:                   # pragma: no cover
    fcntl = None


class RoundBusy(RuntimeError):
    """Another sampling round is already running."""


@dataclass
class ProcessSample:
    process: procfs.ProcId
    name: str
    measured: bool                  # False => 缺测 (missing), not zero
    bytes_written: Optional[int]    # None when missing
    events: int = 0                 # number of completed writes observed
    reason: str = ""                # why a sample is missing

    @property
    def missing(self) -> bool:
        return not self.measured


@dataclass
class SampleRound:
    started_at: float               # wall clock, for display
    since: float                    # monotonic window start
    until: float                    # monotonic window end
    duration: float
    key: procfs.FileKey
    path: str
    samples: List[ProcessSample] = field(default_factory=list)

    @property
    def measured_bytes(self) -> int:
        return sum(
            s.bytes_written or 0 for s in self.samples if s.measured
        )

    @property
    def ended_at(self) -> float:
        """Wall-clock end of the shared window, for display only."""
        return self.started_at + self.duration

    @property
    def missing_count(self) -> int:
        return sum(1 for s in self.samples if s.missing)

    def ranked(self) -> List[ProcessSample]:
        """Largest writer first; missing samples last, then by name."""
        return sorted(
            self.samples,
            key=lambda s: (
                0 if s.measured else 1,
                -(s.bytes_written or 0),
                s.name,
            ),
        )


class Sampler:
    """Runs one write-attribution round at a time."""

    def __init__(self, config: Config):
        self.config = config
        self._running = threading.Lock()
        self._lock_path = os.path.join(config.state_dir, "sample.lock")
        self._lock_fd: Optional[int] = None

    def sample(
        self,
        view,
        key: procfs.FileKey,
        seconds: float,
        path: str = "",
    ) -> SampleRound:
        if seconds <= 0:
            raise ValueError("采样时长必须大于 0")
        if not self._running.acquire(blocking=False):
            raise RoundBusy("已有一轮采样在进行，请稍后再试。")
        try:
            self._acquire_file_lock()
            return self._run(view, key, seconds, path)
        finally:
            self._release_file_lock()
            self._running.release()

    # The in-process flag serialises threads; the file lock also covers the
    # case of more than one app worker, so "one round at a time" holds no
    # matter how the page is deployed.
    def _acquire_file_lock(self) -> None:
        if fcntl is None:
            return
        os.makedirs(self.config.state_dir, exist_ok=True)
        fd = os.open(self._lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise RoundBusy("已有一轮采样在进行，请稍后再试。")
        self._lock_fd = fd

    def _release_file_lock(self) -> None:
        fd = self._lock_fd
        self._lock_fd = None
        if fd is None:
            return
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _run(self, view, key: procfs.FileKey, seconds: float, path: str) -> SampleRound:
        # The window is taken *before* the sleep and the same pair is sent to
        # every writer, so all processes are measured over one shared interval.
        since = time.monotonic()
        started_at = time.time()
        time.sleep(seconds)
        until = time.monotonic()

        round_ = SampleRound(
            started_at=started_at,
            since=since,
            until=until,
            duration=until - since,
            key=key,
            path=path,
        )

        # Every process holding the selected inode is a candidate writer.
        holders: List[procfs.ProcId] = []
        for log in view.logs:
            if log.key == key:
                holders = sorted(log.holders)
                if not round_.path:
                    round_.path = log.path
                break

        controllable = {v.ident: v for v in view.agents_live}
        for proc_id in holders:
            agent = controllable.get(proc_id)
            display = view.display(proc_id)
            if agent is None:
                round_.samples.append(
                    ProcessSample(
                        process=proc_id,
                        name=display,
                        measured=False,
                        bytes_written=None,
                        reason="进程不受控，无法读取写入统计",
                    )
                )
                continue
            round_.samples.append(
                self._ask(agent, proc_id, display, key, since, until)
            )
        return round_

    def _ask(self, agent, proc_id, display, key, since, until) -> ProcessSample:
        try:
            reply = agents.fetch_write_stats(
                self.config.state_dir,
                agent.info.socket,
                since,
                until,
                key=(key.dev, key.ino),
                # Local Unix-socket call; the writer answers from memory.  A
                # stuck writer is marked missing rather than stalling the page.
                timeout=3.0,
            )
        except agents.AgentError as exc:
            return ProcessSample(
                process=proc_id,
                name=display,
                measured=False,
                bytes_written=None,
                reason=str(exc),
            )
        if not reply.get("ok"):
            return ProcessSample(
                process=proc_id,
                name=display,
                measured=False,
                bytes_written=None,
                reason=reply.get("error") or "写入进程拒绝统计",
            )
        # The writer must confirm the same identity: a PID reused between the
        # scan and the request must not be credited with its predecessor's I/O.
        if reply.get("pid") not in (None, proc_id.pid):
            return ProcessSample(
                process=proc_id,
                name=display,
                measured=False,
                bytes_written=None,
                reason="进程身份已变化",
            )
        if not reply.get("covered", False):
            return ProcessSample(
                process=proc_id,
                name=display,
                measured=False,
                bytes_written=None,
                reason="进程未能覆盖完整区间（启动较晚或历史被截断）",
            )
        total = 0
        count = 0
        for item in reply.get("bytes") or []:
            try:
                dev = int(item["dev"])
                ino = int(item["ino"])
                nbytes = int(item["bytes"])
            except (KeyError, TypeError, ValueError):
                return ProcessSample(
                    process=proc_id,
                    name=display,
                    measured=False,
                    bytes_written=None,
                    reason="写入进程返回了无法解析的统计",
                )
            if (dev, ino) != (key.dev, key.ino):
                continue
            total += nbytes
            count += 1
        return ProcessSample(
            process=proc_id,
            name=display,
            measured=True,
            bytes_written=total,
            events=count,
        )
