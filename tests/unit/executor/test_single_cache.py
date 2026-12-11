import os
import shutil
import tempfile
import unittest
from time import sleep

from executorlib import SingleNodeExecutor, get_cache_data
from executorlib.standalone.serialize import cloudpickle_register

try:
    import h5py

    skip_h5py_test = False
except ImportError:
    skip_h5py_test = True


def get_error(a):
    raise ValueError(a)


def sum_with_wait(a, b):
    sleep((a + b) / 10)
    return a + b


def init_counter():
    return {"counter": [0]}


def increment(counter):
    counter[0] += 1
    return counter[0]


class AddClass:
    def __call__(self, a, b):
        return a+b


def _make_counting_callable():
    class CountingAdder:
        def __call__(self, a, b, log_file):
            with open(log_file, "a") as f:
                f.write("run\n")
            return a + b

    return CountingAdder()


def _make_dynamic_payload(value):
    class Payload:
        def __init__(self, i):
            self.i = i

    return Payload(value)


def _echo_and_log(obj, log_file):
    with open(log_file, "a") as f:
        f.write("run\n")
    return obj.i


@unittest.skipIf(
    skip_h5py_test, "h5py is not installed, so the h5io tests are skipped."
)
class TestCacheFunctions(unittest.TestCase):
    def test_cache_data(self):
        cache_directory = os.path.abspath("executorlib_cache")
        with SingleNodeExecutor(cache_directory=cache_directory) as exe:
            self.assertTrue(exe)
            future_lst = [exe.submit(sum, [i, i]) for i in range(1, 4)]
            result_lst = [f.result() for f in future_lst]

        cache_lst = get_cache_data(cache_directory=cache_directory)
        self.assertEqual(sum([c["output"] for c in cache_lst]), sum(result_lst))
        self.assertEqual(
            sum([sum(c["input_args"][0]) for c in cache_lst]), sum(result_lst)
        )

    def test_cache_data_class(self):
        cache_directory = os.path.abspath("executorlib_cache")
        with SingleNodeExecutor(cache_directory=cache_directory) as exe:
            self.assertTrue(exe)
            cloudpickle_register(ind=1)
            add_instance = AddClass()
            future_lst = [exe.submit(add_instance, a=i, b=i) for i in range(1, 4)]
            result_lst = [f.result() for f in future_lst]

        cache_lst = get_cache_data(cache_directory=cache_directory)
        self.assertEqual(sum([c["output"] for c in cache_lst]), sum(result_lst))
        self.assertEqual(
            sum([sum([c["input_kwargs"]["a"], c["input_kwargs"]["b"]]) for c in cache_lst]), sum(result_lst)
        )

    def test_cache_key(self):
        cache_directory = os.path.abspath("executorlib_cache")
        with SingleNodeExecutor(cache_directory=cache_directory) as exe:
            self.assertTrue(exe)
            future_lst = [exe.submit(sum, [i, i], resource_dict={"cache_key": "same/j" + str(i)}) for i in range(1, 4)]
            result_lst = [f.result() for f in future_lst]

        cache_lst = get_cache_data(cache_directory=cache_directory)
        for entry in cache_lst:
            self.assertTrue("same" in entry['filename'])
        self.assertEqual(sum([c["output"] for c in cache_lst]), sum(result_lst))
        self.assertEqual(
            sum([sum(c["input_args"][0]) for c in cache_lst]), sum(result_lst)
        )

    def test_cache_duplicate_function(self):
        cache_directory = os.path.abspath("cache_duplicate")
        with SingleNodeExecutor(hostname_localhost=True, cache_directory=cache_directory) as exe:
            f1 = exe.submit(sum_with_wait, 1, 1)
            f2 = exe.submit(sum_with_wait, 1, 1)
            self.assertEqual(f1.result(), f2.result())

    def test_cache_error(self):
        cache_directory = os.path.abspath("cache_error")
        with SingleNodeExecutor(cache_directory=cache_directory) as exe:
            self.assertTrue(exe)
            cloudpickle_register(ind=1)
            f = exe.submit(get_error, a=1)
            with self.assertRaises(ValueError):
                print(f.result())

    def test_cache_error_file(self):
        cache_directory = os.path.abspath("cache_error")
        error_out =  "error.out"
        with SingleNodeExecutor(cache_directory=cache_directory) as exe:
            self.assertTrue(exe)
            cloudpickle_register(ind=1)
            f = exe.submit(get_error, a=1, resource_dict={"error_log_file": error_out})
            with self.assertRaises(ValueError):
                print(f.result())
        self.assertTrue(os.path.exists(error_out))
        os.remove(error_out)

    def test_cache_init_function_warning(self):
        cache_directory = os.path.abspath("cache_init_function")
        with self.assertWarns(UserWarning) as cm:
            with SingleNodeExecutor(
                max_workers=1,
                block_allocation=True,
                init_function=init_counter,
                cache_directory=cache_directory,
            ) as exe:
                cloudpickle_register(ind=1)
                result_lst = [exe.submit(increment).result() for _ in range(3)]
        self.assertIn("init_function", str(cm.warning))
        # Documents the incompatibility from https://github.com/pyiron/executorlib/issues/1084
        self.assertEqual(result_lst, [1, 1, 1])

    def test_cache_reloads_dynamic_classes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_directory = os.path.join(tmpdir, "cache")
            call_log = os.path.join(tmpdir, "callable_runs.txt")
            arg_log = os.path.join(tmpdir, "arg_runs.txt")
            with SingleNodeExecutor(cache_directory=cache_directory) as exe:
                cloudpickle_register(ind=1)
                self.assertEqual(
                    exe.submit(_make_counting_callable(), 1, 2, call_log).result(), 3
                )
                self.assertEqual(
                    exe.submit(_make_counting_callable(), 1, 2, call_log).result(), 3
                )
                self.assertEqual(
                    exe.submit(
                        _echo_and_log, _make_dynamic_payload("Al"), arg_log
                    ).result(),
                    "Al",
                )
                self.assertEqual(
                    exe.submit(
                        _echo_and_log, _make_dynamic_payload("Al"), arg_log
                    ).result(),
                    "Al",
                )

            with open(call_log) as f:
                self.assertEqual(len(f.readlines()), 1)
            with open(arg_log) as f:
                self.assertEqual(len(f.readlines()), 1)
            self.assertEqual(len(get_cache_data(cache_directory=cache_directory)), 2)

    def tearDown(self):
        shutil.rmtree("executorlib_cache", ignore_errors=True)
        shutil.rmtree("cache_error", ignore_errors=True)
        shutil.rmtree("cache_duplicate", ignore_errors=True)
        shutil.rmtree("cache_init_function", ignore_errors=True)
