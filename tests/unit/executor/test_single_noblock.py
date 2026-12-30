import unittest
from pickle import PicklingError
from threading import Lock
from time import sleep

from executorlib import SingleNodeExecutor
from executorlib.standalone.serialize import cloudpickle_register
from executorlib.standalone.interactive.communication import ExecutorlibSocketError


def calc(i):
    return i


def resource_dict(resource_dict):
    return resource_dict


def get_worker_id(executorlib_worker_id):
    sleep(0.1)
    return executorlib_worker_id


def init_function():
    return {"a": 1, "b": 2}


def exit_funct():
    import sys
    sys.exit()


def return_unpicklable():
    from threading import Lock
    return Lock()


def raise_unpicklable():
    from threading import Lock
    raise ValueError("original message", Lock())


class ErrorWithTwoArguments(Exception):
    """Can be pickled, but loading the pickle raises a TypeError."""

    def __init__(self, a, b):
        super().__init__(f"{a} {b}")


def raise_error_with_two_arguments():
    raise ErrorWithTwoArguments(1, 2)


class TestExecutorBackend(unittest.TestCase):
    def test_no_block_allocation_disable_dependencies(self):
        with SingleNodeExecutor(
            max_cores=2,
            block_allocation=False,
            disable_dependencies=True,
        ) as exe:
            cloudpickle_register(ind=1)
            fs_1 = exe.submit(calc, 1)
            fs_2 = exe.submit(calc, 2)
            self.assertEqual(fs_1.result(), 1)
            self.assertEqual(fs_2.result(), 2)
            self.assertTrue(fs_1.done())
            self.assertTrue(fs_2.done())

    def test_no_block_allocation_with_dependencies(self):
        with SingleNodeExecutor(
            max_cores=2,
            block_allocation=False,
            disable_dependencies=False,
        ) as exe:
            cloudpickle_register(ind=1)
            fs_1 = exe.submit(calc, 1)
            fs_2 = exe.submit(calc, 2)
            self.assertEqual(fs_1.result(), 1)
            self.assertEqual(fs_2.result(), 2)
            self.assertTrue(fs_1.done())
            self.assertTrue(fs_2.done())

    def test_no_block_allocation_single_core(self):
        with SingleNodeExecutor(
            max_cores=1,
            block_allocation=False,
        ) as exe:
            cloudpickle_register(ind=1)
            fs_1 = exe.submit(calc, 1)
            fs_2 = exe.submit(calc, 2)
            self.assertEqual(fs_1.result(), 1)
            self.assertEqual(fs_2.result(), 2)
            self.assertTrue(fs_1.done())
            self.assertTrue(fs_2.done())

    def test_invalid_constructor_arguments_raise_errors(self):
        with self.assertRaises(TypeError):
            SingleNodeExecutor(
                max_cores=1,
                resource_dict={
                    "cores": 1,
                    "gpus_per_core": 1,
                },
            )
        with self.assertRaises(ValueError):
            with SingleNodeExecutor(
                max_cores=1,
                block_allocation=False,
            ) as exe:
                exe.submit(resource_dict, resource_dict={})
        with self.assertRaises(ValueError):
            with SingleNodeExecutor(
                max_cores=1,
                block_allocation=True,
            ) as exe:
                exe.submit(resource_dict, resource_dict={})


class TestWorkerID(unittest.TestCase):
    def test_block_allocation_True(self):
        with SingleNodeExecutor(
            max_cores=1,
            block_allocation=True,
        ) as exe:
            worker_id = exe.submit(get_worker_id, resource_dict={}).result()
        self.assertEqual(worker_id, 0)

    def test_block_allocation_True_two_workers(self):
        with SingleNodeExecutor(
            max_cores=2,
            block_allocation=True,
        ) as exe:
            f1_worker_id = exe.submit(get_worker_id, resource_dict={})
            f2_worker_id = exe.submit(get_worker_id, resource_dict={})
        self.assertEqual(sum([f1_worker_id.result(), f2_worker_id.result()]), 1)

    def test_init_function(self):
        with SingleNodeExecutor(
            max_cores=1,
            block_allocation=True,
            init_function=init_function,
        ) as exe:
            worker_id = exe.submit(get_worker_id, resource_dict={}).result()
        self.assertEqual(worker_id, 0)

    def test_init_function_two_workers(self):
        with SingleNodeExecutor(
            max_cores=2,
            block_allocation=True,
            init_function=init_function,
        ) as exe:
            f1_worker_id = exe.submit(get_worker_id, resource_dict={})
            f2_worker_id = exe.submit(get_worker_id, resource_dict={})
        self.assertEqual(sum([f1_worker_id.result(), f2_worker_id.result()]), 1)

    def test_block_allocation_False(self):
        with SingleNodeExecutor(
            max_cores=1,
            block_allocation=False,
        ) as exe:
            worker_id = exe.submit(get_worker_id, resource_dict={}).result()
        self.assertEqual(worker_id, 0)

    def test_block_allocation_False_two_workers(self):
        with SingleNodeExecutor(
            max_cores=2,
            block_allocation=False,
        ) as exe:
            f1_worker_id = exe.submit(get_worker_id, resource_dict={})
            f2_worker_id = exe.submit(get_worker_id, resource_dict={})
        self.assertEqual(sum([f1_worker_id.result(), f2_worker_id.result()]), 0)


class TestFunctionCrashes(unittest.TestCase):
    def test_single_node_executor(self):
        with self.assertRaises(ExecutorlibSocketError):
            with SingleNodeExecutor(max_workers=2) as exe:
                f = exe.submit(exit_funct)
                print(f.result())

    def test_single_node_executor_block_allocation(self):
        with self.assertRaises(ExecutorlibSocketError):
            with SingleNodeExecutor(max_workers=2, block_allocation=True, restart_limit=2) as exe:
                f = exe.submit(exit_funct)
                print(f.result())

    def test_single_node_executor_init_function(self):
        with self.assertRaises(ExecutorlibSocketError):
            with SingleNodeExecutor(max_workers=2, init_function=exit_funct, block_allocation=True) as exe:
                f = exe.submit(sum, [1, 1])
                print(f.result())

    def test_single_node_executor_exit(self):
        exe = SingleNodeExecutor(max_workers=2)
        self.assertEqual(exe.submit(sum, [1,2,3]).result(), 6)
        exe.shutdown()
        with self.assertRaises(RuntimeError):
            exe.submit(sum, [1, 2, 3])
        with self.assertRaises(RuntimeError):
            exe.map(calc, [1, 2, 3])


class TestUnpicklable(unittest.TestCase):
    def _get_executor(self, **kwargs):
        # Do not wait during the shutdown, so a failing test does not hang.
        exe = SingleNodeExecutor(max_workers=1, **kwargs)
        self.addCleanup(exe.shutdown, wait=False)
        cloudpickle_register(ind=1)
        return exe

    def test_worker_survives_unpicklable_output(self):
        exe = self._get_executor(block_allocation=True)
        f_result = exe.submit(return_unpicklable)
        f_error = exe.submit(raise_unpicklable)
        f_next = exe.submit(calc, 1)
        self.assertIsInstance(f_result.exception(timeout=30), PicklingError)
        self.assertIn("lock", str(f_result.exception()))
        self.assertIsInstance(f_error.exception(timeout=30), PicklingError)
        self.assertIn("ValueError: ('original message'", str(f_error.exception()))
        self.assertEqual(f_next.result(timeout=30), 1)

    def test_unpicklable_output_without_block_allocation(self):
        exe = self._get_executor(block_allocation=False)
        f = exe.submit(return_unpicklable)
        self.assertIsInstance(f.exception(timeout=30), PicklingError)

    def test_exception_cannot_be_loaded(self):
        for block_allocation in [True, False]:
            with self.subTest(block_allocation=block_allocation):
                exe = self._get_executor(block_allocation=block_allocation)
                f_error = exe.submit(raise_error_with_two_arguments)
                f_next = exe.submit(calc, 1)
                self.assertIsInstance(f_error.exception(timeout=30), PicklingError)
                self.assertIn("ErrorWithTwoArguments: 1 2", str(f_error.exception()))
                self.assertEqual(f_next.result(timeout=30), 1)

    def test_init_function_cannot_be_transferred(self):
        lock = Lock()
        for funct, error in [
            (lambda: {"a": lock}, TypeError),
            (raise_error_with_two_arguments, PicklingError),
        ]:
            with self.subTest(funct=funct.__name__):
                exe = self._get_executor(block_allocation=True, init_function=funct)
                fs = [exe.submit(calc, i) for i in range(2)]
                for f in fs:
                    self.assertIsInstance(f.exception(timeout=30), error)
