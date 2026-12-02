"""Live installer output with native terminal progress and bounded log tails."""

from __future__ import annotations

import codecs
import errno
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import BinaryIO, Callable, Sequence

OutputSink = Callable[[str, str], None]
_OUTPUT_LIMIT = 16384


def _terminate(process: subprocess.Popen[bytes]) -> None:
    """Stop the installer and its subprocesses, then reap the installer."""
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    elif process.poll() is None:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
    if process.poll() is None:
        process.kill()
    process.wait()


def _start(
    command: Sequence[str], interactive: bool,
) -> tuple[subprocess.Popen[bytes], BinaryIO | None]:
    """Keep stderr a terminal for native progress; pipes suppress uv's bars.

    POSIX uses a pseudo-terminal so stderr can also be retained in the result.
    Windows inherits the console for stderr; that stream is displayed directly
    and is not captured. Redirected output uses pipes on either platform.
    """
    master = slave = None
    try:
        if interactive and os.name == "posix":
            import termios

            master, slave = os.openpty()
            attrs = termios.tcgetattr(slave)
            attrs[1] &= ~termios.OPOST  # Forward newlines unchanged.
            termios.tcsetattr(slave, termios.TCSANOW, attrs)
            size = shutil.get_terminal_size()
            termios.tcsetwinsize(slave, (size.lines, size.columns))
        target = slave if slave is not None else sys.stderr if interactive else subprocess.PIPE
        process = subprocess.Popen(
            list(command), stdout=subprocess.PIPE, stderr=target,
            start_new_session=os.name == "posix",
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )
        source = os.fdopen(master, "rb", buffering=0) if master is not None else process.stderr
        return process, source
    except BaseException:
        if master is not None:
            os.close(master)
        raise
    finally:
        if slave is not None:
            os.close(slave)


def run_streaming(
    command: Sequence[str],
    *,
    timeout: float | None,
    on_output: OutputSink,
    interactive: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Forward output immediately, preserving a package manager's own progress.

    Interactive POSIX stderr is a PTY, interactive Windows stderr is the inherited
    console, and noninteractive streams are pipes. No timer-generated progress is
    added. Captured streams retain bounded tails; a timeout or interruption stops
    the process tree. Callers opt into interactive output only for a terminal.
    """
    process, stderr = _start(command, interactive)
    events: queue.Queue[tuple[str, str | BaseException | None]] = queue.Queue()
    tails = {"stdout": "", "stderr": ""}
    streams = [("stdout", process.stdout), ("stderr", stderr)]

    def read_stream(name: str, pipe: BinaryIO) -> None:
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            while True:
                try:
                    chunk = os.read(pipe.fileno(), 4096)
                except OSError as exc:
                    # Linux PTYs report EIO when their last slave closes.
                    if interactive and os.name == "posix" and name == "stderr" and exc.errno == errno.EIO:
                        break
                    raise
                if not chunk:
                    break
                text = decoder.decode(chunk)
                if text:
                    events.put((name, text))
            final = decoder.decode(b"", final=True)
            if final:
                events.put((name, final))
        except Exception as exc:
            events.put((name, exc))
        finally:
            pipe.close()
            events.put((name, None))

    readers = [
        threading.Thread(target=read_stream, args=(name, pipe), daemon=True)
        for name, pipe in streams if pipe is not None
    ]
    started = time.monotonic()
    open_streams = len(readers)

    def record(name: str, text: str, *, emit: bool = True) -> None:
        tails[name] = (tails[name] + text)[-_OUTPUT_LIMIT:]
        if emit:
            on_output(name, text)

    try:
        for reader in readers:
            reader.start()
        while open_streams or process.poll() is None:
            elapsed = time.monotonic() - started
            if timeout is not None and elapsed >= timeout:
                raise subprocess.TimeoutExpired(command, timeout)
            wait = 0.1 if timeout is None else min(0.1, max(0.001, timeout - elapsed))
            try:
                name, text = events.get(timeout=wait)
            except queue.Empty:
                continue
            if text is None:
                open_streams -= 1
            elif isinstance(text, BaseException):
                raise text
            else:
                record(name, text)
        process.wait()
    except BaseException as exc:
        _terminate(process)
        for reader in readers:
            if reader.ident is not None:
                reader.join()
        while not events.empty():
            name, text = events.get_nowait()
            if isinstance(text, str):
                record(name, text, emit=False)
        if interactive:
            on_output("stderr", "\x1b[?25h")  # A killed progress renderer may leave the cursor hidden.
        if isinstance(exc, subprocess.TimeoutExpired):
            exc.output = tails["stdout"]
            exc.stderr = tails["stderr"]
        raise
    finally:
        for reader in readers:
            if reader.ident is not None:
                reader.join()
        for _, pipe in streams:
            if pipe is not None:
                pipe.close()
    return subprocess.CompletedProcess(list(command), process.returncode, tails["stdout"], tails["stderr"])
