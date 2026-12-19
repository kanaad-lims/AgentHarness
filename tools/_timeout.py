"""Portable wall-clock timeout for tool calls.

signal.alarm is POSIX-only, so use a daemon thread: run the callable in a
worker and stop waiting after `seconds`. On timeout the CALLER returns
immediately with a TimeoutError the tool converts into a normal
{"error": ...} result, so the existing failure/retry machinery treats
timeouts like any other tool failure.

The worker cannot be killed (Python has no way to cancel a thread), but it
is a daemon: it never blocks interpreter exit, and the harness is not held
hostage by a hung network request.
"""

from __future__ import annotations

import concurrent.futures
import threading


def run_with_timeout(fn, seconds: int, *args, **kwargs):
    """Run `fn(*args, **kwargs)` with a hard wall-clock wait limit.

    Raises concurrent.futures.TimeoutError if exceeded. The worker keeps
    running in the background until the call itself ends.
    """
    if seconds <= 0:
        return fn(*args, **kwargs)

    done = threading.Event()
    outcome: dict = {}

    def worker() -> None:
        try:
            outcome["value"] = fn(*args, **kwargs)
        except BaseException as error:  # re-raised in the caller thread
            outcome["error"] = error
        finally:
            done.set()

    thread = threading.Thread(target=worker, name="tool-timeout", daemon=True)
    thread.start()

    if not done.wait(seconds):
        raise concurrent.futures.TimeoutError(f"Timed out after {seconds} seconds.")

    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]