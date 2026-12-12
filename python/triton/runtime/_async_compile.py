from __future__ import annotations

import threading
from typing import Callable, Optional
from concurrent.futures import Executor, as_completed, Future
from contextvars import ContextVar

active_mode: ContextVar[Optional[AsyncCompileMode]] = ContextVar("async_compile_active_mode", default=None)


class FutureKernel:

    def __init__(self, finalize_compile: Callable, cleanup_compile: Callable, future: Future):
        self.finalize_compile = finalize_compile
        self.cleanup_compile = cleanup_compile
        self.kernel = None
        self.future = future
        self._error: BaseException | None = None
        self._lock = threading.RLock()

    def result(self, ignore_errors: bool = False):
        # Resolving the same FutureKernel from two threads must finalize
        # it exactly once: serialize the whole read, including the wait
        # on the future and the finalize call. An RLock (not a Lock) so
        # a post-compile hook that re-resolves this kernel cannot
        # deadlock on its own lock.
        with self._lock:
            if self.kernel is not None:
                return self.kernel
            if self._error is not None:
                if ignore_errors:
                    return None
                raise self._error

            try:
                kernel = self.future.result()
            except Exception:
                self.cleanup_compile(self)
                self.future = None
                if ignore_errors:
                    return
                else:
                    raise
            try:
                self.finalize_compile(kernel)
            except Exception as e:
                # A failure in a post-compile hook must not leave the kernel
                # half-finalized: run cleanup once and drop the future so the
                # kernel is never finalized a second time (e.g. by __exit__).
                # Keep the error so a repeated read re-raises it instead of
                # failing with an unrelated AttributeError on the cleared future.
                self._error = e
                self.cleanup_compile(self)
                self.future = None
                if ignore_errors:
                    return
                else:
                    raise
            self.future = None
            self.kernel = kernel
            return kernel

    def __getattr__(self, name):
        # Defer to the compiled kernel so users can interact with this object
        # like a normal CompiledKernel without needing to call result() first.
        return getattr(self.result(), name)


class AsyncCompileMode:

    def __init__(self, executor: Executor, *, ignore_errors=False):
        self.executor = executor
        self.ignore_errors = ignore_errors
        self.raw_futures = []
        self.future_kernels = {}

    def submit(self, key, compile_fn, finalize_fn, cleanup_fn):
        future = self.future_kernels.get(key)
        if future is not None:
            return future

        future = self.executor.submit(compile_fn)
        future._key = key
        self.raw_futures.append(future)
        future_kernel = FutureKernel(finalize_fn, cleanup_fn, future)
        self.future_kernels[key] = future_kernel
        return future_kernel

    def __enter__(self):
        if active_mode.get() is not None:
            raise RuntimeError("Another AsyncCompileMode is already active")
        active_mode.set(self)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        active_mode.set(None)
        # Finalize any outstanding compiles. Every future is drained even if
        # an earlier one fails, so no FutureKernel is left stranded in a
        # caller's cache; the first error is re-raised afterwards, unless the
        # with body already raised (in which case that exception propagates).
        first_error = None
        try:
            for future in as_completed(self.raw_futures):
                future_kernel = self.future_kernels[future._key]
                if future_kernel.future is not None:
                    try:
                        future_kernel.result(self.ignore_errors)
                    except Exception as e:  # noqa: BLE001
                        # Record the first error and keep draining: every
                        # remaining future still needs finalizing/cleanup.
                        if first_error is None:
                            first_error = e
        finally:
            # Completed futures can still point back to compile frames so need
            # to drop them to avoid resource leakage.
            self.raw_futures = []
            self.future_kernels = {}
        if first_error is not None and exc_type is None:
            raise first_error
        return False
