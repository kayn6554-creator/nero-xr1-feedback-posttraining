"""Execution-indexed RTC queue for XR1's native future-action prefix.

No ROS publishers or robot commands live here. The executor must call
mark_executed once per actually executed 100 ms control step, not when a whole
JointTrajectory is merely published. Inference runs on one background worker.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np


def actions14(value):
    value = np.asarray(value, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != 14 or not np.isfinite(value).all():
        raise ValueError("actions must be finite [T,14] absolute joints; grippers in model units")
    return value.copy()


class RTCActionQueue:
    """Default: request every 10 executed steps and commit 6 future targets.

    A response is installed only after the committed prefix has executed. If
    it arrives after execution has already passed that prefix it is discarded,
    not spliced into a trajectory it was never conditioned on. Request again
    from a fresh observation; an empty queue returns None (hold/stop externally).
    Only the control thread calls this object's public methods.
    """

    def __init__(self, replan_after=10, prefix_steps=6, executor=None):
        if replan_after < 1 or not 1 <= prefix_steps <= 6:
            raise ValueError("need replan_after>=1, prefix_steps in 1..6")
        self.replan_after = replan_after
        self.prefix_steps = prefix_steps
        self._queue = deque()
        self._step = self._generation = self._next_request = 0
        self._pending = None
        self._executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="xr1-rtc")
        self._owns_executor = executor is None
        self.last_error = None
        self.discarded_responses = 0

    @property
    def executed_steps(self):
        return self._step

    @property
    def remaining(self):
        return len(self._queue)

    @property
    def request_due(self):
        self.poll()
        return self._pending is None and self._step >= self._next_request

    def reset(self):
        self._generation += 1
        self._queue.clear()
        self._step = self._next_request = 0
        self.last_error = None
        # Running network requests cannot be cancelled. Drain them and discard
        # by generation before permitting the next request on the same socket.
        if self._pending is not None:
            self._pending[0].cancel()

    def seed(self, value):
        self.poll()
        if self._pending is not None:
            raise RuntimeError("cannot seed while inference is pending")
        value = actions14(value)
        if len(value) <= self.prefix_steps:
            raise ValueError("seed must contain more than prefix_steps actions")
        self.reset()
        self._queue.extend(value)
        self._next_request = self.replan_after

    def schedule(self, infer, observation):
        """Capture observation + the SAME queue's future prefix, then infer."""
        if not self.request_due:
            return False
        # With too few old actions to cover a full prefix, drain and hold first.
        # A fresh prefix-free bootstrap after drain preserves alignment.
        if 0 < len(self._queue) < self.prefix_steps:
            return False
        prefix = np.asarray(list(self._queue)[:self.prefix_steps], dtype=np.float32).reshape(-1, 14)
        request = deepcopy(observation)
        request["rtc_prefix"] = prefix.copy()
        self._pending = (self._executor.submit(infer, request), self._generation,
                         self._step, prefix)
        self._next_request = self._step + self.replan_after
        return True

    def poll(self):
        if self._pending is None or not self._pending[0].done():
            return False
        future, generation, anchor, prefix = self._pending
        if generation != self._generation:
            self._pending = None
            self.discarded_responses += 1
            return False
        elapsed = self._step - anchor
        if elapsed < len(prefix):
            # Fast inference must not replace the already committed old prefix.
            return False
        self._pending = None
        try:
            if elapsed > len(prefix):
                raise ValueError("RTC inference missed its committed-prefix deadline; discard and replan")
            reply = future.result()
            if reply.get("rtc_prefix_length") != len(prefix):
                raise ValueError("server did not acknowledge RTC prefix; upgrade server before enabling RTC")
            value = actions14(reply["actions"])
            if len(value) <= elapsed:
                raise ValueError("response has no unexecuted suffix")
            if len(prefix) and not np.allclose(value[:len(prefix)], prefix, rtol=0, atol=1e-5):
                raise ValueError("server changed committed absolute prefix")
            self._queue = deque(value[elapsed:])
            self.last_error = None
            return True
        except Exception as exc:
            self.last_error = str(exc)
            self.discarded_responses += 1
            self._next_request = self._step
            return False

    def peek_action(self):
        self.poll()
        return self._queue[0].copy() if self._queue else None

    def mark_executed(self):
        """Acknowledge one applied queue target; publishing a chunk is NOT ack."""
        if not self._queue:
            raise RuntimeError("no queued action to acknowledge")
        self._queue.popleft()
        self._step += 1

    def close(self):
        self.reset()
        if self._owns_executor:
            self._executor.shutdown(wait=False)
