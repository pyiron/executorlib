import os
import shutil
import signal
import tempfile
import unittest
from time import sleep

from executorlib.api import TestClusterExecutor
from executorlib.standalone.interactive.communication import ExecutorlibSocketError
from executorlib.standalone.serialize import cloudpickle_register


def get_pid():
    return os.getpid()


def add_function(parameter_1, parameter_2):
    return parameter_1 + parameter_2


def init_function():
    return {"parameter_2": 3}


def kill_worker_on_first_call(marker_file):
    """
    Simulate a worker which is cancelled by the queuing system (e.g. preempted on an overflow queue) while it executes
    a task: the first call creates the marker file and kills its own worker process, every following call returns the
    process id of the worker.
    """
    import os
    import signal

    if not os.path.exists(marker_file):
        open(marker_file, "w").close()
        os.kill(os.getpid(), signal.SIGKILL)
    return os.getpid()


def wait_for_process_to_exit(pid, timeout=10.0):
    """The worker is a child of the test process, so poll until it is gone (or reaped)."""
    for _ in range(int(timeout / 0.1)):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        try:
            finished_pid, _ = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            return
        if finished_pid == pid:
            return
        sleep(0.1)


class TestTestClusterExecutorBlockAllocation(unittest.TestCase):
    def setUp(self):
        self.working_directory = tempfile.mkdtemp()
        self.marker_file = os.path.join(self.working_directory, "killed")

    def tearDown(self):
        shutil.rmtree(self.working_directory, ignore_errors=True)

    def test_block_allocation(self):
        with TestClusterExecutor(max_workers=2, block_allocation=True) as exe:
            cloudpickle_register(ind=1)
            future_lst = [exe.submit(add_function, i, parameter_2=1) for i in range(4)]
            self.assertEqual([f.result() for f in future_lst], [1, 2, 3, 4])

    def test_block_allocation_init_function(self):
        # The init_function is transferred when the worker boots up, so it has to be registered beforehand.
        cloudpickle_register(ind=1)
        with TestClusterExecutor(
            max_workers=1, block_allocation=True, init_function=init_function
        ) as exe:
            self.assertEqual(exe.submit(add_function, 1).result(), 4)

    def test_restart_worker_cancelled_during_task(self):
        with TestClusterExecutor(
            max_workers=1, block_allocation=True, restart_limit=1
        ) as exe:
            cloudpickle_register(ind=1)
            first_pid = exe.submit(get_pid).result()
            restarted_pid = exe.submit(
                kill_worker_on_first_call, self.marker_file
            ).result()
            self.assertTrue(os.path.exists(self.marker_file))
            self.assertNotEqual(first_pid, restarted_pid)
            self.assertEqual(exe.submit(get_pid).result(), restarted_pid)

    def test_restart_worker_cancelled_while_idle(self):
        with TestClusterExecutor(
            max_workers=1, block_allocation=True, restart_limit=1
        ) as exe:
            cloudpickle_register(ind=1)
            first_pid = exe.submit(get_pid).result()
            os.kill(first_pid, signal.SIGKILL)
            wait_for_process_to_exit(pid=first_pid)
            restarted_pid = exe.submit(get_pid).result(timeout=60)
            self.assertNotEqual(first_pid, restarted_pid)

    def test_restart_limit_exhausted(self):
        with self.assertRaises(ExecutorlibSocketError):
            with TestClusterExecutor(
                max_workers=1, block_allocation=True, restart_limit=0
            ) as exe:
                cloudpickle_register(ind=1)
                exe.submit(kill_worker_on_first_call, self.marker_file).result()

    def test_restart_limit_requires_block_allocation(self):
        with self.assertRaises(ValueError):
            TestClusterExecutor(block_allocation=False, restart_limit=1)
