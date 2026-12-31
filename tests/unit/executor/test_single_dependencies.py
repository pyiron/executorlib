from concurrent.futures import CancelledError, Future
import unittest
from time import sleep, time
from queue import Queue
from threading import Thread

from executorlib import SingleNodeExecutor, get_item_from_future
from executorlib.executor.single import create_single_node_executor
from executorlib.task_scheduler.interactive.dependency import _execute_tasks_with_dependencies
from executorlib.standalone.serialize import cloudpickle_register
from executorlib.standalone.interactive.spawner import MpiExecSpawner


try:
    import pygraphviz

    skip_graphviz_test = False
except ImportError:
    skip_graphviz_test = True


def add_function(parameter_1, parameter_2):
    sleep(0.2)
    return parameter_1 + parameter_2


def generate_tasks(length):
    sleep(0.2)
    return range(length)


def calc_from_lst(lst, ind, parameter):
    sleep(0.2)
    return lst[ind] + parameter


def merge(lst):
    sleep(0.2)
    return sum(lst)


def return_input_dict(input_dict):
    return input_dict


def raise_error(parameter):
    raise RuntimeError


class Unpicklable:
    def __reduce__(self):
        raise TypeError("cannot pickle Unpicklable")


class TestExecutorWithDependencies(unittest.TestCase):
    def test_future_chaining_resolves_dependency(self):
        with SingleNodeExecutor(max_cores=1) as exe:
            cloudpickle_register(ind=1)
            future_1 = exe.submit(add_function, 1, parameter_2=2)
            future_2 = exe.submit(add_function, 1, parameter_2=future_1)
            self.assertEqual(future_2.result(), 4)

    def test_futures_in_tuple(self):
        with SingleNodeExecutor(max_cores=1) as exe:
            cloudpickle_register(ind=1)
            future_1 = exe.submit(add_function, 1, parameter_2=2)
            future_2 = exe.submit(add_function, 1, parameter_2=future_1)
            future_3 = exe.submit(merge, (future_1, future_2))
            future_4 = exe.submit(merge, (future_3, exe.submit(raise_error, 1)))
            self.assertEqual(future_3.result(), 7)
            with self.assertRaises(RuntimeError):
                future_4.result()

    def test_shutdown_no_wait_still_resolves_futures(self):
        exe = SingleNodeExecutor(max_cores=1)
        cloudpickle_register(ind=1)
        future_1 = exe.submit(add_function, 1, parameter_2=2)
        future_2 = exe.submit(add_function, 1, parameter_2=future_1)
        exe.shutdown(wait=False, cancel_futures=False)
        self.assertEqual(future_2.result(), 4)

    def test_batched(self):
        with SingleNodeExecutor() as exe:
            t1 = time()
            future_first_lst = []
            for i in range(10):
                future_first_lst.append(exe.submit(return_input_dict, i))
            future_second_lst = exe.batched(future_first_lst, n=3)

            future_third_lst = []
            for f in future_second_lst:
                future_third_lst.append(exe.submit(sum, f))

            t2 = time()
            result_lst = [f.result() for f in future_third_lst]
            t3 = time()
            self.assertEqual(sum(result_lst), 45)
            self.assertEqual(len(result_lst), 4)
            self.assertTrue(t3-t2 > t2-t1)

    def test_batched_error_future(self):
        with SingleNodeExecutor() as exe:
            t1 = time()
            future_first_lst = []
            for i in range(10):
                if i % 3 == 0:
                    future_first_lst.append(exe.submit(raise_error, parameter=0))
                else:
                    future_first_lst.append(exe.submit(return_input_dict, i))
            future_second_lst = exe.batched(future_first_lst, n=3)

            future_third_lst = []
            for f in future_second_lst:
                future_third_lst.append(exe.submit(sum, f))

            t2 = time()
            self.assertEqual(future_third_lst[0].result() + future_third_lst[1].result(), 27)
            with self.assertRaises(RuntimeError):
                future_third_lst[2].result()
            with self.assertRaises(RuntimeError):
                future_third_lst[3].result()
            t3 = time()
            self.assertTrue(t3-t2 > t2-t1)

    def test_batched_error_mixed_batch(self):
        with SingleNodeExecutor() as exe:
            future_lst = [
                exe.submit(return_input_dict, 1),
                exe.submit(raise_error, parameter=0),
                exe.submit(return_input_dict, 3),
                exe.submit(return_input_dict, 4),
            ]
            batch_lst = exe.batched(future_lst, n=2)
            self.assertEqual(len(batch_lst[0].result(timeout=60)), 2)
            with self.assertRaises(RuntimeError):
                batch_lst[1].result(timeout=60)

    def test_batched_error(self):
        with self.assertRaises(TypeError):
            with SingleNodeExecutor() as exe:
                exe.batched([])

    def test_cancelled_input_future(self):
        with SingleNodeExecutor() as exe:
            f_input_waiting = Future()
            f_waiting = exe.submit(return_input_dict, f_input_waiting)
            f_next = exe.submit(return_input_dict, 1)
            self.assertEqual(f_next.result(timeout=60), 1)
            f_input_waiting.cancel()
            with self.assertRaises(CancelledError):
                f_waiting.result(timeout=60)
            # The input is already cancelled when the task is submitted
            f_submitted = exe.submit(return_input_dict, f_input_waiting)
            with self.assertRaises(CancelledError):
                f_submitted.result(timeout=60)
            self.assertEqual(exe.submit(return_input_dict, 2).result(timeout=60), 2)

    def test_cancelled_waiting_task(self):
        with SingleNodeExecutor() as exe:
            f_input = Future()
            f_waiting = exe.submit(return_input_dict, f_input)
            self.assertTrue(f_waiting.cancel())
            f_input.set_exception(ValueError())
            self.assertEqual(exe.submit(return_input_dict, 1).result(timeout=60), 1)
            self.assertTrue(f_waiting.cancelled())

    def test_input_future_wrong_key(self):
        with SingleNodeExecutor() as exe:
            f_dict = exe.submit(return_input_dict, {"a": 1})
            f_wrong_key = exe.submit(
                return_input_dict, get_item_from_future(f_dict, key="b")
            )
            with self.assertRaises(KeyError):
                f_wrong_key.result(timeout=60)
            self.assertEqual(exe.submit(return_input_dict, 1).result(timeout=60), 1)

    def test_batched_cancelled_input_future(self):
        with SingleNodeExecutor() as exe:
            f_cancelled = Future()
            f_cancelled.cancel()
            future_lst = [exe.submit(return_input_dict, i) for i in range(2)]
            batch_lst = exe.batched(future_lst + [f_cancelled], n=2)
            self.assertEqual(sorted(batch_lst[0].result(timeout=60)), [0, 1])
            with self.assertRaises(CancelledError):
                batch_lst[1].result(timeout=60)

    def test_batched_cancelled_batch(self):
        with SingleNodeExecutor() as exe:
            future_lst = [Future(), Future()]
            batch_lst = exe.batched(future_lst, n=1)
            self.assertTrue(batch_lst[0].cancel())
            future_lst[0].set_result(1)
            self.assertEqual(batch_lst[1].result(timeout=60), [1])

    def test_dependency_steps(self):
        cloudpickle_register(ind=1)
        fs1 = Future()
        fs2 = Future()
        q = Queue()
        q.put(
            {
                "fn": add_function,
                "args": (),
                "kwargs": {"parameter_1": 1, "parameter_2": 2},
                "future": fs1,
                "resource_dict": {"cores": 1},
            }
        )
        q.put(
            {
                "fn": add_function,
                "args": (),
                "kwargs": {"parameter_1": 1, "parameter_2": fs1},
                "future": fs2,
                "resource_dict": {"cores": 1},
            }
        )
        executor = create_single_node_executor(
            max_workers=1,
            max_cores=2,
            executor_kwargs={
                "cores": 1,
                "threads_per_core": 1,
                "gpus_per_core": 0,
                "cwd": None,
                "openmpi_oversubscribe": False,
                "slurm_cmd_args": [],
            },
        )
        process = Thread(
            target=_execute_tasks_with_dependencies,
            kwargs={
                "future_queue": q,
                "executor_queue": executor._future_queue,
                "executor": executor,
                "refresh_rate": 0.01,
            },
        )
        process.start()
        self.assertFalse(fs1.done())
        self.assertFalse(fs2.done())
        self.assertEqual(fs2.result(), 4)
        self.assertTrue(fs1.done())
        self.assertTrue(fs2.done())
        q.put({"shutdown": True, "wait": True})

    def test_dependency_steps_error(self):
        cloudpickle_register(ind=1)
        fs1 = Future()
        fs2 = Future()
        q = Queue()
        q.put(
            {
                "fn": raise_error,
                "args": (),
                "kwargs": {"parameter": 0},
                "future": fs1,
                "resource_dict": {"cores": 1},
            }
        )
        q.put(
            {
                "fn": add_function,
                "args": (),
                "kwargs": {"parameter_1": 1, "parameter_2": fs1},
                "future": fs2,
                "resource_dict": {"cores": 1},
            }
        )
        executor = create_single_node_executor(
            max_workers=1,
            max_cores=2,
            executor_kwargs={
                "cores": 1,
                "threads_per_core": 1,
                "gpus_per_core": 0,
                "cwd": None,
                "openmpi_oversubscribe": False,
                "slurm_cmd_args": [],
            },
        )
        process = Thread(
            target=_execute_tasks_with_dependencies,
            kwargs={
                "future_queue": q,
                "executor_queue": executor._future_queue,
                "executor": executor,
                "refresh_rate": 0.01,
            },
        )
        process.start()
        self.assertFalse(fs1.done())
        self.assertFalse(fs2.done())
        self.assertTrue(fs1.exception() is not None)
        self.assertTrue(fs2.exception() is not None)
        with self.assertRaises(RuntimeError):
            fs2.result()
        q.put({"shutdown": True, "wait": True})

    def test_dependency_steps_error_before(self):
        cloudpickle_register(ind=1)
        fs1 = Future()
        fs1.set_exception(RuntimeError())
        fs2 = Future()
        q = Queue()
        q.put(
            {
                "fn": add_function,
                "args": (),
                "kwargs": {"parameter_1": 1, "parameter_2": 2},
                "future": fs1,
                "resource_dict": {"cores": 1},
            }
        )
        q.put(
            {
                "fn": add_function,
                "args": (),
                "kwargs": {"parameter_1": 1, "parameter_2": fs1},
                "future": fs2,
                "resource_dict": {"cores": 1},
            }
        )
        executor = create_single_node_executor(
            max_workers=1,
            max_cores=2,
            executor_kwargs={
                "cores": 1,
                "threads_per_core": 1,
                "gpus_per_core": 0,
                "cwd": None,
                "openmpi_oversubscribe": False,
                "slurm_cmd_args": [],
            },
        )
        process = Thread(
            target=_execute_tasks_with_dependencies,
            kwargs={
                "future_queue": q,
                "executor_queue": executor._future_queue,
                "executor": executor,
                "refresh_rate": 0.01,
            },
        )
        process.start()
        self.assertTrue(fs1.exception() is not None)
        self.assertTrue(fs2.exception() is not None)
        with self.assertRaises(RuntimeError):
            fs2.result()
        executor.shutdown(wait=True)
        q.put({"shutdown": True, "wait": True})
        q.join()
        process.join()

    def test_many_to_one(self):
        length = 5
        parameter = 1
        with SingleNodeExecutor(max_cores=2) as exe:
            cloudpickle_register(ind=1)
            future_lst = exe.submit(
                generate_tasks,
                length=length,
                resource_dict={"cores": 1},
            )
            lst = []
            for i in range(length):
                lst.append(
                    exe.submit(
                        calc_from_lst,
                        lst=future_lst,
                        ind=i,
                        parameter=parameter,
                        resource_dict={"cores": 1},
                    )
                )
            future_sum = exe.submit(
                merge,
                lst=lst,
                resource_dict={"cores": 1},
            )
            self.assertEqual(future_sum.result(), 15)

    def test_future_input_dict(self):
        with SingleNodeExecutor() as exe:
            fs = exe.submit(
                return_input_dict,
                input_dict={"a": exe.submit(sum, [2, 2])},
            )
            self.assertEqual(fs.result()["a"], 4)


class TestExecutorErrors(unittest.TestCase):
    def test_block_allocation_false_one_worker(self):
        with self.assertRaises(RuntimeError):
            with SingleNodeExecutor(max_cores=1, block_allocation=False) as exe:
                cloudpickle_register(ind=1)
                fs = exe.submit(raise_error, parameter=0)
                fs.result()

    def test_block_allocation_true_one_worker(self):
        with self.assertRaises(RuntimeError):
            with SingleNodeExecutor(max_cores=1, block_allocation=True) as exe:
                cloudpickle_register(ind=1)
                fs = exe.submit(raise_error, parameter=0)
                fs.result()

    def test_block_allocation_false_two_workers(self):
        with self.assertRaises(RuntimeError):
            with SingleNodeExecutor(max_cores=2, block_allocation=False) as exe:
                cloudpickle_register(ind=1)
                fs = exe.submit(raise_error, parameter=0)
                fs.result()

    def test_block_allocation_true_two_workers(self):
        with self.assertRaises(RuntimeError):
            with SingleNodeExecutor(max_cores=2, block_allocation=True) as exe:
                cloudpickle_register(ind=1)
                fs = exe.submit(raise_error, parameter=0)
                fs.result()

    def test_unpicklable_argument_block_allocation_false(self):
        with self.assertRaises(TypeError):
            with SingleNodeExecutor(max_cores=1, block_allocation=False) as exe:
                cloudpickle_register(ind=1)
                fs = exe.submit(len, [Unpicklable()])
                fs.result(timeout=15)

    def test_unpicklable_argument_block_allocation_true(self):
        with self.assertRaises(TypeError):
            with SingleNodeExecutor(max_cores=1, block_allocation=True) as exe:
                cloudpickle_register(ind=1)
                fs = exe.submit(len, [Unpicklable()])
                fs.result(timeout=15)

    def test_unpicklable_argument_recovers_for_next_task(self):
        with SingleNodeExecutor(max_cores=1, block_allocation=False) as exe:
            cloudpickle_register(ind=1)
            bad_fs = exe.submit(len, [Unpicklable()])
            good_fs = exe.submit(sum, [1, 2])
            with self.assertRaises(TypeError):
                bad_fs.result(timeout=15)
            self.assertEqual(good_fs.result(timeout=15), 3)

    def test_block_allocation_false_one_worker_loop(self):
        with self.assertRaises(RuntimeError):
            with SingleNodeExecutor(max_cores=1, block_allocation=False) as exe:
                cloudpickle_register(ind=1)
                lst = []
                for i in range(1, 4):
                    lst = exe.submit(
                        raise_error,
                        parameter=lst,
                    )
                lst.result()

    def test_block_allocation_true_one_worker_loop(self):
        with self.assertRaises(RuntimeError):
            with SingleNodeExecutor(max_cores=1, block_allocation=True) as exe:
                cloudpickle_register(ind=1)
                lst = []
                for i in range(1, 4):
                    lst = exe.submit(
                        raise_error,
                        parameter=lst,
                    )
                lst.result()

    def test_block_allocation_false_two_workers_loop(self):
        with self.assertRaises(RuntimeError):
            with SingleNodeExecutor(max_cores=2, block_allocation=False) as exe:
                cloudpickle_register(ind=1)
                lst = []
                for i in range(1, 4):
                    lst = exe.submit(
                        raise_error,
                        parameter=lst,
                    )
                lst.result()

    def test_block_allocation_true_two_workers_loop(self):
        with self.assertRaises(RuntimeError):
            with SingleNodeExecutor(max_cores=2, block_allocation=True) as exe:
                cloudpickle_register(ind=1)
                lst = []
                for i in range(1, 4):
                    lst = exe.submit(
                        raise_error,
                        parameter=lst,
                    )
                lst.result()


class TestInfo(unittest.TestCase):
    """Test cases for the info property of SingleNodeExecutor."""

    def setUp(self):
        """Set up the expected info dictionary."""
        self.expected_info = {
            'cores': 1,
            'cwd': None,
            'openmpi_oversubscribe': False,
            'cache_directory': None,
            'hostname_localhost': None,
            'log_obj_size': False,
            'spawner': MpiExecSpawner,
            'max_cores': None,
            'max_workers': None,
        }

    def test_info_disable_dependencies_true(self):
        """Test info property with dependencies disabled."""
        with SingleNodeExecutor(disable_dependencies=True) as exe:
            self.assertEqual(exe.info, self.expected_info)

    def test_info_disable_dependencies_false(self):
        """Test info property with dependencies enabled."""
        with SingleNodeExecutor(disable_dependencies=False) as exe:
            self.assertEqual(exe.info, self.expected_info)

    def test_info_error_handling(self):
        """Test info property error handling when executor is not running."""
        exe = SingleNodeExecutor()
        exe.shutdown(wait=True)
        self.assertIsNone(exe.info)
