"""SSH link to the ephys rig (the MaxWell PC on the local network).

Uses the system OpenSSH client (`ssh`, also on Windows 10+), so the user's
~/.ssh/config applies: host aliases, user, keys, ports. Logins must not need a password
(keys or an agent); BatchMode is on, so a password prompt fails instead of hanging.

Start: the recording command runs on the ephys PC in a new session (`setsid`), so the
script and anything it starts share one process group, and it keeps recording even if
the network drops. The wrapper prints the group id first.
Stop: a second ssh call sends SIGINT (like Ctrl+C) to that group. Then we wait for the
script to finish writing and exit, and escalate to SIGTERM / SIGKILL if it doesn't.
"""
from __future__ import annotations

import collections
import os
import re
import shlex
import subprocess
import sys
import threading
import time

from .serial_port import DeviceError

PID_TAG = "__DSTIM_PGID__"


def quote_path(path: str) -> str:
    """Shell-quote a path but keep a leading ~/ unquoted, so the remote shell expands it."""
    if path.startswith("~/"):
        return "~/" + shlex.quote(path[2:])
    return shlex.quote(path)


def _no_window():
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


class Recording:
    """One running recording (a local ssh process attached to the remote script)."""

    def __init__(self, filename: str, command: str, proc: subprocess.Popen):
        self.filename, self.command, self.proc = filename, command, proc
        self.pgid: int | None = None
        self.lines: collections.deque[str] = collections.deque(maxlen=200)
        self.started_unix = time.time()
        self.ready_unix: float | None = None
        self.stopped_unix: float | None = None
        self.exit_code: int | None = None
        self._got_pid = threading.Event()
        self._new_line = threading.Condition()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for raw in iter(self.proc.stdout.readline, ""):
            line = raw.rstrip("\r\n")
            if self.pgid is None and line.startswith(PID_TAG):
                try:
                    self.pgid = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
                self._got_pid.set()
                continue
            with self._new_line:
                self.lines.append(line)
                self._new_line.notify_all()
        with self._new_line:
            self._new_line.notify_all()

    @property
    def running(self) -> bool:
        return self.proc.poll() is None

    def output_tail(self, n: int = 20) -> str:
        return "\n".join(list(self.lines)[-n:])

    def wait_for(self, pattern: str, timeout: float) -> bool:
        """Wait until an output line matches the regex. False on timeout or exit."""
        rx = re.compile(pattern)
        end = time.monotonic() + timeout
        seen = 0
        with self._new_line:
            while True:
                lines = list(self.lines)
                if any(rx.search(line) for line in lines[seen:]):
                    return True
                seen = len(lines)
                left = end - time.monotonic()
                if left <= 0 or not self.running:
                    lines = list(self.lines)
                    return any(rx.search(line) for line in lines[seen:])
                self._new_line.wait(min(left, 0.2))


class EphysRig:
    """The ephys PC, reached over SSH."""

    def __init__(self, settings):
        self.s = settings
        if not settings.ephys_host.strip():
            raise DeviceError("No ephys host set (Hardware tab): use the host name or "
                              "the alias from your ssh config")
        self.host = settings.ephys_host.strip()
        self.active: list[Recording] = []
        r = self.run("echo __ok__; hostname; (setsid -w true && echo __setsid_w__) "
                     "2>/dev/null; command -v setsid >/dev/null && echo __setsid__",
                     timeout=20)
        out = r.stdout.splitlines()
        if r.returncode != 0 or "__ok__" not in out:
            raise DeviceError(f"ssh {self.host} failed (exit {r.returncode}): "
                              f"{(r.stderr or r.stdout).strip()[-300:]}")
        if "__setsid__" not in out:
            raise DeviceError(f"{self.host}: 'setsid' not found on the ephys PC "
                              "(util-linux); it is needed to stop recordings cleanly")
        self._setsid = "setsid -w" if "__setsid_w__" in out else "setsid"
        name = next((line for line in out if line and not line.startswith("__")), self.host)
        self.description = f"{self.host} ({name})" if name != self.host else self.host

    # ---------------------------------------------------------------- ssh plumbing
    def _ssh(self) -> list[str]:
        return [self.s.ephys_ssh or "ssh", "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5",
                "-o", "ServerAliveCountMax=3", self.host]

    def run(self, remote_cmd: str, input: str | None = None,
            timeout: float = 20) -> subprocess.CompletedProcess:
        try:
            return subprocess.run(self._ssh() + [remote_cmd], input=input,
                                  capture_output=True, text=True, timeout=timeout,
                                  stdin=None if input is not None else subprocess.DEVNULL,
                                  **_no_window())
        except FileNotFoundError:
            raise DeviceError(f"ssh client '{self.s.ephys_ssh}' not found") from None
        except subprocess.TimeoutExpired:
            raise DeviceError(f"ssh {self.host}: no answer within {timeout:g} s") from None

    # ---------------------------------------------------------------- recordings
    def command_for(self, filename: str) -> str:
        tpl = self.s.ephys_command
        if "{filename}" not in tpl:
            raise DeviceError("The recording command has no {filename} placeholder")
        return tpl.replace("{filename}", quote_path(filename))

    def start(self, filename: str) -> Recording:
        """Start the recording script; return once it is running (and, if a ready
        pattern is set, once it printed it)."""
        cmd = self.command_for(filename)
        parent = filename.rsplit("/", 1)[0] if "/" in filename.strip("/") else ""
        if parent and filename.startswith(("/", "~/")):
            # absolute paths: make sure the directory exists (relative paths depend on
            # where the command cd's to, so the script has to handle those)
            r = self.run(f"mkdir -p -- {quote_path(parent)}", timeout=15)
            if r.returncode != 0:
                raise DeviceError(f"Could not create {parent} on {self.host}: "
                                  f"{r.stderr.strip()[-300:]}")
        inner = f'echo {PID_TAG} $$; export PYTHONUNBUFFERED=1; exec sh -c "$0" 2>&1'
        remote = f"{self._setsid} sh -c {shlex.quote(inner)} {shlex.quote(cmd)}"
        try:
            proc = subprocess.Popen(self._ssh() + [remote], stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1, **_no_window())
        except FileNotFoundError:
            raise DeviceError(f"ssh client '{self.s.ephys_ssh}' not found") from None
        rec = Recording(filename, cmd, proc)
        self.active.append(rec)
        if not rec._got_pid.wait(15) or rec.pgid is None:
            self._kill_local(rec)
            raise DeviceError(f"Recording did not start on {self.host}: "
                              f"{rec.output_tail(5) or 'no output'}")
        pattern = self.s.ephys_ready_pattern.strip()
        if pattern:
            if not rec.wait_for(pattern, self.s.ephys_ready_timeout_s):
                why = "exited" if not rec.running else \
                    f"did not print /{pattern}/ within {self.s.ephys_ready_timeout_s:g} s"
                self.stop(rec)
                raise DeviceError(f"Recording script {why}. Output:\n{rec.output_tail(8)}")
        else:
            time.sleep(0.5)                    # catch scripts that fail straight away
        if not rec.running:
            self.active.remove(rec)
            rec.exit_code = rec.proc.returncode
            raise DeviceError(f"Recording script exited (code {rec.exit_code}). "
                              f"Output:\n{rec.output_tail(8)}")
        rec.ready_unix = time.time()
        return rec

    def _signal(self, rec: Recording, sig: str) -> None:
        if rec.pgid:
            self.run(f"kill -{sig} -- -{rec.pgid} 2>/dev/null || kill -{sig} {rec.pgid}",
                     timeout=15)

    def stop(self, rec: Recording) -> int | None:
        """Stop a recording and wait for the script to exit. Returns its exit code."""
        if rec.running:
            sig = (self.s.ephys_stop_signal or "INT").upper().removeprefix("SIG")
            self._signal(rec, sig)
            if not self._wait(rec, self.s.ephys_stop_timeout_s):
                self._signal(rec, "TERM")
                if not self._wait(rec, 5):
                    self._signal(rec, "KILL")
                    self._wait(rec, 5)
            self._kill_local(rec)
        rec.stopped_unix = rec.stopped_unix or time.time()
        rec.exit_code = rec.proc.returncode
        if rec in self.active:
            self.active.remove(rec)
        return rec.exit_code

    @staticmethod
    def _wait(rec, timeout) -> bool:
        try:
            rec.proc.wait(timeout)
            return True
        except subprocess.TimeoutExpired:
            return False

    @staticmethod
    def _kill_local(rec):
        if rec.proc.poll() is None:
            rec.proc.kill()
            rec.proc.wait(5)

    def write_file(self, remote_path: str, text: str) -> None:
        """Write a text file on the ephys PC (via a temp file, then rename)."""
        q = shlex.quote(remote_path)
        cmd = (f'p={q}; case "$p" in "~/"*) p="$HOME/${{p#\\~/}}";; esac; '
               f'mkdir -p "$(dirname "$p")" && cat > "$p.tmp" && mv -f "$p.tmp" "$p"')
        r = self.run(cmd, input=text, timeout=30)
        if r.returncode != 0:
            raise DeviceError(f"Could not write {remote_path} on {self.host}: "
                              f"{r.stderr.strip()[-300:]}")

    def close(self):
        for rec in list(self.active):
            try:
                self.stop(rec)
            except Exception:
                self._kill_local(rec)


class _SimProc:
    def __init__(self):
        self.returncode = None

    def poll(self):
        return self.returncode


class SimEphysRig:
    """No ephys PC: recordings are only noted (metadata is still written locally)."""

    def __init__(self, settings=None, *_, **__):
        self.s = settings
        self.host = "simulated"
        self.description = "simulated"
        self.active: list[Recording] = []
        self.files: dict[str, str] = {}

    def command_for(self, filename):
        tpl = self.s.ephys_command if self.s else "{filename}"
        return tpl.replace("{filename}", quote_path(filename))

    def start(self, filename):
        rec = Recording.__new__(Recording)
        rec.filename, rec.command, rec.proc = filename, self.command_for(filename), _SimProc()
        rec.pgid, rec.lines = os.getpid(), collections.deque(["(simulated recording)"])
        rec.started_unix = rec.ready_unix = time.time()
        rec.stopped_unix = rec.exit_code = None
        self.active.append(rec)
        return rec

    def stop(self, rec):
        rec.proc.returncode = 0
        rec.stopped_unix, rec.exit_code = time.time(), 0
        if rec in self.active:
            self.active.remove(rec)
        return 0

    def write_file(self, remote_path, text):
        self.files[remote_path] = text

    def close(self):
        for rec in list(self.active):
            self.stop(rec)
