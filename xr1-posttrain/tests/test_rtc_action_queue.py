from concurrent.futures import Future

import numpy as np
import pytest

from scripts.rtc_action_queue import RTCActionQueue


class ManualExecutor:
    def __init__(self):
        self.jobs = []

    def submit(self, infer, request):
        f = Future()
        f.set_running_or_notify_cancel()
        self.jobs.append((f, request))
        return f


def chunk(start=0, n=30):
    return np.repeat(np.arange(start, start+n, dtype=np.float32)[:, None], 14, axis=1)


def advance(queue, n):
    for _ in range(n):
        assert queue.peek_action() is not None
        queue.mark_executed()


def make():
    executor = ManualExecutor()
    q = RTCActionQueue(prefix_steps=5, executor=executor)
    q.seed(chunk())
    return q, executor


def finish(executor, start=10):
    f, request = executor.jobs[-1]
    a = chunk(start)
    n = len(request['rtc_prefix'])
    a[:n] = request['rtc_prefix']
    f.set_result({'actions': a, 'rtc_prefix_length': n})


def test_requests_after_tenth_executed_step_not_after_dequeue_or_publish():
    q, e = make()
    for _ in range(10):
        q.peek_action()
    assert q.executed_steps == 0 and not q.request_due
    advance(q, 9)
    assert not q.request_due
    advance(q, 1)
    assert q.schedule(None, {'state': np.zeros(14)})
    np.testing.assert_array_equal(e.jobs[0][1]['rtc_prefix'], chunk(10, 5))
    assert not q.schedule(None, {})


def test_fast_response_waits_for_all_five_committed_steps_and_skips_prefix():
    q, e = make(); advance(q, 10); q.schedule(None, {}); finish(e)
    advance(q, 4)
    assert q.executed_steps == 14
    np.testing.assert_array_equal(q.peek_action(), chunk(14, 1)[0])
    q.mark_executed()
    np.testing.assert_array_equal(q.peek_action(), chunk(15, 1)[0])
    assert q.remaining == 25
    advance(q, 5)
    assert q.request_due


def test_late_response_is_discarded_instead_of_replaying_expired_actions():
    q, e = make(); advance(q, 10); q.schedule(None, {}); advance(q, 6); finish(e)
    assert not q.poll()
    assert 'deadline' in q.last_error and q.discarded_responses == 1
    np.testing.assert_array_equal(q.peek_action(), chunk(16, 1)[0])
    assert q.request_due


def test_default_has_only_future_prefix_and_no_executed_history_cache():
    q = RTCActionQueue(executor=ManualExecutor())
    assert q.prefix_steps == 6 and q.replan_after == 10
    assert not hasattr(q, 'history')
    with pytest.raises(TypeError):
        RTCActionQueue(history_steps=15, executor=ManualExecutor())


def test_reset_discards_inflight_response_from_previous_task():
    q, e = make(); advance(q, 10); q.schedule(None, {}); q.reset(); finish(e)
    assert not q.poll() and q.peek_action() is None
    assert q.request_due


def test_empty_queue_holds_and_bootstraps_without_a_fake_action():
    q, e = make(); advance(q, 30)
    assert q.peek_action() is None
    assert q.schedule(None, {})
    assert e.jobs[-1][1]['rtc_prefix'].shape == (0, 14)
    finish(e, start=30)
    np.testing.assert_array_equal(q.peek_action(), chunk(30, 1)[0])


def test_old_server_without_rtc_ack_is_rejected():
    q, e = make(); advance(q, 10); q.schedule(None, {}); advance(q, 5)
    e.jobs[-1][0].set_result({'actions': chunk(10)})
    assert not q.poll() and 'acknowledge' in q.last_error


def test_request_is_snapshot_not_a_view_of_mutating_sensors():
    q, e = make(); advance(q, 10)
    obs = {'state': np.zeros(14)}; q.schedule(None, obs); obs['state'][:] = 100
    assert np.all(e.jobs[-1][1]['state'] == 0)


@pytest.mark.parametrize('kwargs', [{'prefix_steps': 15}, {'replan_after': 0}])
def test_rejects_unsupported_configuration(kwargs):
    with pytest.raises(ValueError):
        RTCActionQueue(**kwargs)
