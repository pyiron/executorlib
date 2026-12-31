from concurrent.futures import CancelledError, Future
import os
from queue import Queue
import shutil
import unittest
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep

try:
    from executorlib.task_scheduler.file.spawner_subprocess import (
        subprocess_execute,
        subprocess_terminate,
    )
    from executorlib.task_scheduler.file.task_scheduler import FileTaskScheduler, create_file_executor
    from executorlib.task_scheduler.file.shared import execute_tasks_h5, _convert_args_and_kwargs, _refresh_memory_dict
    from executorlib.standalone.select import FutureSelector

    skip_h5py_test = False
except ImportError:
    skip_h5py_test = True


def my_funct(a, b):
    return a + b


def my_funct_wait_for_file(a, b, file_name):
    while not os.path.exists(file_name):
        sleep(0.05)
    return a + b


def list_files_in_working_directory():
    return os.listdir(os.getcwd())


def get_dict_sum(input_dict):
    return input_dict["a"] + input_dict["b"][0] + input_dict["b"][1][0]


def exit_without_output():
    os._exit(1)


def get_error(a):
    raise ValueError(a)


class Unpicklable:
    def __reduce__(self):
        raise TypeError("cannot pickle Unpicklable")


UNPICKLABLE = Unpicklable()


def use_unpicklable_global(a):
    return UNPICKLABLE is not None and [a, a]


@unittest.skipIf(
    skip_h5py_test, "h5py is not installed, so the h5py tests are skipped."
)
class TestCacheExecutorSerial(unittest.TestCase):
    def test_process_exit_without_output(self):
        with FileTaskScheduler(execute_function=subprocess_execute) as exe:
            future = exe.submit(exit_without_output)
            with self.assertRaisesRegex(RuntimeError, "without producing output"):
                future.result(timeout=60)

    def test_submit_dependency_on_failed_task(self):
        for resource_dict in [{"cache_key": "bad_dependency"}, {}]:
            with self.subTest(resource_dict=resource_dict):
                with FileTaskScheduler(execute_function=subprocess_execute) as exe:
                    fs_bad = exe.submit(
                        use_unpicklable_global, 1, resource_dict=resource_dict
                    )
                    fs_args = exe.submit(my_funct, fs_bad, b=1)
                    fs_kwargs = exe.submit(my_funct, 1, b=fs_bad)
                    fs_selector = exe.submit(
                        my_funct, FutureSelector(future=fs_bad, selector=0), b=1
                    )
                    fs_downstream = exe.submit(my_funct, fs_args, b=1)
                    fs_good = exe.submit(my_funct, 1, b=2)
                    for fs in [fs_bad, fs_args, fs_kwargs, fs_selector, fs_downstream]:
                        with self.assertRaises(TypeError):
                            fs.result(timeout=15)
                    self.assertEqual(fs_good.result(timeout=15), 3)
                self.assertFalse(
                    os.path.exists(
                        os.path.join("executorlib_cache", "bad_dependency_i.h5")
                    )
                )

    def test_resubmit_finished_task_with_same_cache_key(self):
        with FileTaskScheduler(execute_function=subprocess_execute) as exe:
            for i in range(3):
                resource_dict = {"cache_key": "error_" + str(i)}
                fs1 = exe.submit(get_error, a=1, resource_dict=resource_dict)
                with self.assertRaises(ValueError):
                    fs1.result(timeout=15)
                fs2 = exe.submit(get_error, a=1, resource_dict=resource_dict)
                with self.assertRaises(ValueError):
                    fs2.result(timeout=15)
                resource_dict = {"cache_key": "result_" + str(i)}
                fs3 = exe.submit(my_funct, 1, b=2, resource_dict=resource_dict)
                self.assertEqual(fs3.result(timeout=15), 3)
                fs4 = exe.submit(my_funct, 1, b=2, resource_dict=resource_dict)
                self.assertEqual(fs4.result(timeout=15), 3)

    def test_submit_futures_in_containers(self):
        with FileTaskScheduler(execute_function=subprocess_execute) as exe:
            fs1 = exe.submit(my_funct, 1, b=2)
            fs2 = exe.submit(my_funct, 3, b=4)
            fs_lst = exe.submit(sum, [fs1, fs2])
            fs_tuple = exe.submit(sum, (fs1, fs2, fs1))
            fs_dict = exe.submit(get_dict_sum, {"a": fs1, "b": [fs2, (fs1,)]})
            self.assertEqual(fs_lst.result(timeout=30), 10)
            self.assertEqual(fs_tuple.result(timeout=30), 13)
            self.assertEqual(fs_dict.result(timeout=30), 13)

    def test_submit_dependency_on_duplicate_task(self):
        with FileTaskScheduler(execute_function=subprocess_execute) as exe:
            fs1 = exe.submit(my_funct, 1, b=2)
            fs2 = exe.submit(my_funct, 1, b=2)
            fs3 = exe.submit(my_funct, fs2, b=1)
            self.assertEqual(fs3.result(timeout=15), 4)
            self.assertEqual(fs1.result(timeout=15), 3)
            self.assertEqual(fs2.result(timeout=15), 3)

    def test_cancel_one_of_multiple_duplicate_tasks(self):
        for ind in range(3):
            with self.subTest(cancelled=ind), TemporaryDirectory() as tmp:
                gate = os.path.join(tmp, "gate")
                with FileTaskScheduler(
                    execute_function=subprocess_execute,
                    terminate_function=subprocess_terminate,
                ) as exe:
                    fs_lst = [
                        exe.submit(my_funct_wait_for_file, ind, b=2, file_name=gate)
                        for _ in range(3)
                    ]
                    exe._future_queue.join()
                    self.assertTrue(fs_lst.pop(ind).cancel())
                    with open(gate, "w"):
                        pass
                    for fs in fs_lst:
                        self.assertEqual(fs.result(timeout=15), ind + 2)
                    self.assertEqual(
                        exe.submit(my_funct, 1, b=2).result(timeout=15), 3
                    )

    def test_shutdown_cancels_duplicate_tasks(self):
        for wait in [True, False]:
            with self.subTest(wait=wait), TemporaryDirectory() as tmp:
                gate = os.path.join(tmp, "gate")
                exe = FileTaskScheduler(
                    execute_function=subprocess_execute,
                    terminate_function=subprocess_terminate,
                )
                fs_lst = [
                    exe.submit(my_funct_wait_for_file, 5, b=2, file_name=gate)
                    for _ in range(3)
                ]
                exe._future_queue.join()
                exe.shutdown(wait=wait, cancel_futures=True)
                with open(gate, "w"):
                    pass
                self.assertTrue(all(fs.cancelled() for fs in fs_lst))

    def test_refresh_keeps_task_cancelled_during_refresh(self):
        class CancelledLate(Future):
            """Cancelled by the user right after the scheduler checked it."""

            def cancelled(self):
                result = super().cancelled()
                self.cancel()
                return result

        with TemporaryDirectory() as tmp:
            primary, duplicate, terminated = CancelledLate(), Future(), []
            arg_dict = {
                "cache_dir_dict": {"key": tmp},
                "process_dict": {"key": 1},
                "duplicate_dict": {"key": [duplicate]},
                "terminate_function": lambda **kwargs: terminated.append(kwargs),
                "backend": "slurm",
            }
            memory_dict = _refresh_memory_dict(memory_dict={"key": primary}, **arg_dict)
            self.assertTrue(primary.cancelled())
            self.assertEqual(memory_dict, {"key": primary})
            memory_dict = _refresh_memory_dict(memory_dict=memory_dict, **arg_dict)
            self.assertEqual(memory_dict, {"key": duplicate})
            self.assertEqual(terminated, [])
            duplicate.cancel()
            self.assertEqual(
                _refresh_memory_dict(memory_dict=memory_dict, **arg_dict), {}
            )
            self.assertEqual(len(terminated), 1)

    def test_resubmit_terminates_cancelled_task(self):
        process_lst, first_running_lst = [], []

        with TemporaryDirectory() as tmp:
            gate = os.path.join(tmp, "gate")
            q = Queue()
            fs1, fs2 = Future(), Future()
            for fs in [fs1, fs2]:
                q.put(
                    {
                        "fn": my_funct_wait_for_file,
                        "args": (7,),
                        "kwargs": {"b": 2, "file_name": gate},
                        "future": fs,
                        "resource_dict": {},
                    }
                )
            q.put({"shutdown": True, "wait": True})

            def execute_and_cancel(*args, **kwargs):
                process_lst.append(subprocess_execute(*args, **kwargs))
                if len(process_lst) == 1:
                    fs1.cancel()
                else:
                    first_running_lst.append(process_lst[0].poll() is None)
                    with open(gate, "w"):
                        pass
                return process_lst[-1]

            execute_tasks_h5(
                future_queue=q,
                execute_function=execute_and_cancel,
                executor_kwargs={
                    "cores": 1,
                    "cwd": None,
                    "cache_directory": os.path.join(tmp, "cache"),
                },
                terminate_function=subprocess_terminate,
            )
            self.assertEqual(first_running_lst, [False])
            self.assertEqual(fs2.result(timeout=15), 9)
            # Windows cannot delete the directory while the process is running in it
            process_lst[-1].wait(timeout=15)

    def test_resubmit_does_not_terminate_cancelled_queue_job(self):
        terminated_lst, terminated_before_lst = [], []

        with TemporaryDirectory() as tmp:
            q = Queue()
            fs1, fs2 = Future(), Future()

            def execute(*args, **kwargs):
                terminated_before_lst.append(len(terminated_lst))
                fs1.cancel()
                return 1

            for fs in [fs1, fs2]:
                q.put(
                    {
                        "fn": my_funct,
                        "args": (7,),
                        "kwargs": {"b": 2},
                        "future": fs,
                        "resource_dict": {},
                    }
                )
            q.put({"shutdown": True, "wait": False, "cancel_futures": True})
            execute_tasks_h5(
                future_queue=q,
                execute_function=execute,
                executor_kwargs={
                    "cores": 1,
                    "cwd": None,
                    "cache_directory": os.path.join(tmp, "cache"),
                },
                terminate_function=lambda **kwargs: terminated_lst.append(kwargs),
                backend="slurm",
            )
            # both tasks are submitted, no job is terminated before the second submission
            self.assertEqual(terminated_before_lst, [0, 0])

    def test_submit_with_positional_and_keyword_args(self):
        with FileTaskScheduler(execute_function=subprocess_execute) as exe:
            fs1 = exe.submit(my_funct, 1, b=2)
            self.assertFalse(fs1.done())
            self.assertEqual(fs1.result(), 3)
            self.assertTrue(fs1.done())

    def test_submit_with_custom_cache_key(self):
        with FileTaskScheduler(execute_function=subprocess_execute) as exe:
            fs1 = exe.submit(my_funct, 1, b=2, resource_dict={"cache_key": "a/b/c"})
            self.assertFalse(fs1.done())
            self.assertEqual(fs1.result(), 3)
            self.assertTrue(fs1.done())

    def test_submit_unpicklable_argument_with_custom_cache_key(self):
        with FileTaskScheduler(execute_function=subprocess_execute) as exe:
            fs_bad = exe.submit(
                len,
                [Unpicklable()],
                resource_dict={"cache_key": "bad/key"},
            )
            fs_good = exe.submit(my_funct, 1, b=2)
            with self.assertRaises(TypeError):
                fs_bad.result(timeout=15)
            self.assertEqual(fs_good.result(timeout=15), 3)

    def test_submit_dependency_with_keyword_arg_future(self):
        with FileTaskScheduler(execute_function=subprocess_execute) as exe:
            fs1 = exe.submit(my_funct, 1, b=2)
            fs2 = exe.submit(my_funct, 1, b=fs1)
            self.assertFalse(fs2.done())
            self.assertEqual(fs1.result(), 3)
            self.assertTrue(fs1.done())
            self.assertEqual(fs2.result(), 4)
            self.assertTrue(fs2.done())

    def test_create_file_executor_error(self):
        with self.assertRaises(TypeError):
            create_file_executor()
        with self.assertRaises(ValueError):
            create_file_executor(block_allocation=True, executor_kwargs={})
        with self.assertRaises(ValueError):
            create_file_executor(init_function=True, executor_kwargs={})

    def test_submit_dependency_raises_when_dependencies_disabled(self):
        with self.assertRaises(ValueError):
            with FileTaskScheduler(
                execute_function=subprocess_execute, disable_dependencies=True
            ) as exe:
                fs = exe.submit(my_funct, 1, b=exe.submit(my_funct, 1, b=2))
                fs.result()

    def test_executor_working_directory(self):
        cwd = os.path.join(os.path.dirname(__file__), "..", "..", "..", "static")
        with FileTaskScheduler(
            executor_kwargs={"cwd": cwd}, execute_function=subprocess_execute
        ) as exe:
            fs1 = exe.submit(list_files_in_working_directory)
            self.assertEqual(fs1.result(), os.listdir(cwd))

    def test_executor_error(self):
        cwd = os.path.join(os.path.dirname(__file__), "..", "..", "..", "static")
        with FileTaskScheduler(
            executor_kwargs={"cwd": cwd}, execute_function=subprocess_execute
        ) as exe:
            fs1 = exe.submit(get_error, a=1)
            with self.assertRaises(ValueError):
                fs1.result()
        self.assertEqual(len(os.listdir(cwd)), 1)

    def test_executor_error_file(self):
        cwd = os.path.join(os.path.dirname(__file__), "..", "..", "..", "static")
        with FileTaskScheduler(
            executor_kwargs={"cwd": cwd, "error_log_file": "error.out"},
            execute_function=subprocess_execute
        ) as exe:
            fs1 = exe.submit(get_error, a=1)
            with self.assertRaises(ValueError):
                fs1.result()
        working_directory_file_lst = os.listdir(cwd)
        self.assertEqual(len(working_directory_file_lst), 2)
        self.assertTrue("error.out" in working_directory_file_lst)
        os.remove(os.path.join(cwd, "error.out"))

    def test_executor_function(self):
        fs1 = Future()
        q = Queue()
        q.put(
            {
                "fn": my_funct,
                "args": (),
                "kwargs": {"a": 1, "b": 2},
                "future": fs1,
                "resource_dict": {},
            }
        )
        cache_dir = os.path.abspath("executorlib_cache")
        os.makedirs(cache_dir, exist_ok=True)
        process = Thread(
            target=execute_tasks_h5,
            kwargs={
                "future_queue": q,
                "execute_function": subprocess_execute,
                "executor_kwargs": {"cores": 1, "cwd": None, "cache_directory": cache_dir},
                "terminate_function": subprocess_terminate,
            },
        )
        process.start()
        self.assertFalse(fs1.done())
        self.assertEqual(fs1.result(), 3)
        self.assertTrue(fs1.done())
        q.put({"shutdown": True, "wait": True})
        process.join()

    def test_executor_function_dependence_kwargs(self):
        fs1 = Future()
        fs2 = Future()
        q = Queue()
        q.put(
            {
                "fn": my_funct,
                "args": (),
                "kwargs": {"a": 1, "b": 2},
                "future": fs1,
                "resource_dict": {},
            }
        )
        q.put(
            {
                "fn": my_funct,
                "args": (),
                "kwargs": {"a": 1, "b": fs1},
                "future": fs2,
                "resource_dict": {},
            }
        )
        cache_dir = os.path.abspath("executorlib_cache")
        os.makedirs(cache_dir, exist_ok=True)
        process = Thread(
            target=execute_tasks_h5,
            kwargs={
                "future_queue": q,
                "execute_function": subprocess_execute,
                "executor_kwargs": {"cores": 1, "cwd": None, "cache_directory": cache_dir},
                "terminate_function": subprocess_terminate,
            },
        )
        process.start()
        self.assertFalse(fs2.done())
        self.assertEqual(fs2.result(), 4)
        self.assertTrue(fs2.done())
        q.put({"shutdown": True, "wait": True})
        process.join()

    def test_executor_function_dependence_args(self):
        fs1 = Future()
        fs2 = Future()
        q = Queue()
        q.put(
            {
                "fn": my_funct,
                "args": (),
                "kwargs": {"a": 1, "b": 2},
                "future": fs1,
                "resource_dict": {},
            }
        )
        q.put(
            {
                "fn": my_funct,
                "args": [fs1],
                "kwargs": {"b": 2},
                "future": fs2,
                "resource_dict": {},
            }
        )
        cache_dir = os.path.abspath("executorlib_cache")
        os.makedirs(cache_dir, exist_ok=True)
        process = Thread(
            target=execute_tasks_h5,
            kwargs={
                "future_queue": q,
                "execute_function": subprocess_execute,
                "executor_kwargs": {"cores": 1, "cache_directory": cache_dir},
                "terminate_function": subprocess_terminate,
            },
        )
        process.start()
        self.assertFalse(fs2.done())
        self.assertEqual(fs2.result(), 5)
        self.assertTrue(fs2.done())
        q.put({"shutdown": True, "wait": True})
        process.join()

    def test_execute_in_subprocess(self):
        process = subprocess_execute(
            command=["sleep", "5"],
            file_name="test.h5",
            data_dict={"fn": sleep, "args": (5,)},
        )
        self.assertIsNone(subprocess_terminate(task=process))

    def test_execute_in_subprocess_errors(self):
        file_name = os.path.abspath(os.path.join(os.path.dirname(__file__), "executorlib_cache", "test.h5"))
        os.makedirs(os.path.dirname(file_name), exist_ok=True)
        with open(file_name, "w") as f:
            f.write("test")
        with self.assertRaises(ValueError):
            subprocess_execute(
                file_name=file_name,
                data_dict={},
                command=[],
                config_directory="test",
            )
        with self.assertRaises(ValueError):
            subprocess_execute(
                file_name=file_name,
                data_dict={},
                command=[],
                backend="flux",
            )

    def test_executor_function_unpicklable_argument(self):
        fs_bad = Future()
        fs_good = Future()
        q = Queue()
        q.put(
            {
                "fn": len,
                "args": ([Unpicklable()],),
                "kwargs": {},
                "future": fs_bad,
                "resource_dict": {},
            }
        )
        q.put(
            {
                "fn": my_funct,
                "args": (),
                "kwargs": {"a": 1, "b": 2},
                "future": fs_good,
                "resource_dict": {},
            }
        )
        cache_dir = os.path.abspath("executorlib_cache")
        os.makedirs(cache_dir, exist_ok=True)
        process = Thread(
            target=execute_tasks_h5,
            kwargs={
                "future_queue": q,
                "execute_function": subprocess_execute,
                "executor_kwargs": {"cores": 1, "cwd": None, "cache_directory": cache_dir},
                "terminate_function": subprocess_terminate,
            },
        )
        process.start()
        with self.assertRaises(TypeError):
            fs_bad.result(timeout=15)
        self.assertEqual(fs_good.result(timeout=15), 3)
        q.put({"shutdown": True, "wait": True})
        process.join()

    def test_executor_function_unpicklable_argument_with_cache_key(self):
        fs_bad = Future()
        fs_good = Future()
        q = Queue()
        q.put(
            {
                "fn": len,
                "args": ([Unpicklable()],),
                "kwargs": {},
                "future": fs_bad,
                "resource_dict": {"cache_key": "bad/key"},
            }
        )
        q.put(
            {
                "fn": my_funct,
                "args": (),
                "kwargs": {"a": 1, "b": 2},
                "future": fs_good,
                "resource_dict": {},
            }
        )
        cache_dir = os.path.abspath("executorlib_cache")
        os.makedirs(cache_dir, exist_ok=True)
        process = Thread(
            target=execute_tasks_h5,
            kwargs={
                "future_queue": q,
                "execute_function": subprocess_execute,
                "executor_kwargs": {"cores": 1, "cwd": None, "cache_directory": cache_dir},
                "terminate_function": subprocess_terminate,
            },
        )
        process.start()
        with self.assertRaises(TypeError):
            fs_bad.result(timeout=15)
        self.assertEqual(fs_good.result(timeout=15), 3)
        q.put({"shutdown": True, "wait": True})
        process.join()

    def test_executor_function_resubmit_after_failed_submission(self):
        fs_bad_1 = Future()
        fs_bad_2 = Future()
        fs_good = Future()
        q = Queue()
        for fs in [fs_bad_1, fs_bad_2]:
            q.put(
                {
                    "fn": len,
                    "args": ([Unpicklable()],),
                    "kwargs": {},
                    "future": fs,
                    "resource_dict": {"cache_key": "bad/key"},
                }
            )
        q.put(
            {
                "fn": my_funct,
                "args": (),
                "kwargs": {"a": 1, "b": 2},
                "future": fs_good,
                "resource_dict": {},
            }
        )
        cache_dir = os.path.abspath("executorlib_cache")
        os.makedirs(cache_dir, exist_ok=True)
        process = Thread(
            target=execute_tasks_h5,
            kwargs={
                "future_queue": q,
                "execute_function": subprocess_execute,
                "executor_kwargs": {"cores": 1, "cwd": None, "cache_directory": cache_dir},
                "terminate_function": subprocess_terminate,
            },
        )
        process.start()
        for fs in [fs_bad_1, fs_bad_2]:
            with self.assertRaises(TypeError):
                fs.result(timeout=15)
        self.assertEqual(fs_good.result(timeout=15), 3)
        q.put({"shutdown": True, "wait": True})
        process.join()

    def test_convert_args_and_kwargs(self):
        f1 = Future()
        f1.set_result(1)
        f2 = Future()
        f2.set_result(2)
        task_args, task_kwargs, future_wait_key_lst = _convert_args_and_kwargs(
            task_dict={"fn": 1, "args": (f1,), "kwargs": {"a": f2}},
            memory_dict={},
            file_name_dict={},
        )
        self.assertEqual(task_args, [1])
        self.assertEqual(task_kwargs, {"a": 2})
        self.assertTrue(len(future_wait_key_lst) == 0)

    def test_convert_args_and_kwargs_selector(self):
        f1 = Future()
        f1.set_result([1, 2])
        task_args, task_kwargs, future_wait_key_lst = _convert_args_and_kwargs(
            task_dict={
                "fn": 1,
                "args": (FutureSelector(future=f1, selector=1),),
                "kwargs": {"a": FutureSelector(future=f1, selector=0)},
            },
            memory_dict={},
            file_name_dict={},
        )
        self.assertEqual(task_args, [2])
        self.assertEqual(task_kwargs, {"a": 1})
        self.assertTrue(len(future_wait_key_lst) == 0)

    def test_convert_args_and_kwargs_nested(self):
        f_done, f_wait, f_failed = Future(), Future(), Future()
        f_done.set_result(1)
        f_failed.set_exception(TypeError("failed before submission"))
        task_args, task_kwargs, future_wait_key_lst = _convert_args_and_kwargs(
            task_dict={
                "fn": 1,
                "args": ([f_done, f_wait], (f_done, 2)),
                "kwargs": {"a": {"b": [(f_wait,)]}},
            },
            memory_dict={"wait": f_wait},
            file_name_dict={"wait": "wait_o.h5"},
        )
        self.assertEqual(task_args[0][0], 1)
        self.assertEqual(task_args[0][1]._file_name, "wait_o.h5")
        self.assertEqual(task_args[1], (1, 2))
        self.assertEqual(task_kwargs["a"]["b"][0][0]._file_name, "wait_o.h5")
        self.assertEqual(future_wait_key_lst, ["wait"])
        with self.assertRaises(TypeError):
            _convert_args_and_kwargs(
                task_dict={"fn": 1, "args": ([f_failed],), "kwargs": {}},
                memory_dict={},
                file_name_dict={},
            )

    def test_convert_args_and_kwargs_failed_future(self):
        f1 = Future()
        f1.set_exception(TypeError("failed before submission"))
        f2 = Future()
        f2.cancel()
        for task_dict, error in [
            ({"fn": 1, "args": (f1,), "kwargs": {}}, TypeError),
            ({"fn": 1, "args": (), "kwargs": {"a": f1}}, TypeError),
            (
                {"fn": 1, "args": (FutureSelector(future=f1, selector=0),), "kwargs": {}},
                TypeError,
            ),
            ({"fn": 1, "args": (f2,), "kwargs": {}}, CancelledError),
        ]:
            with self.subTest(task_dict=task_dict):
                with self.assertRaises(error):
                    _convert_args_and_kwargs(
                        task_dict=task_dict,
                        memory_dict={"failed": f1},
                        file_name_dict={},
                    )

    def tearDown(self):
        shutil.rmtree("executorlib_cache", ignore_errors=True)
