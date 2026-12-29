import os
import shutil
import unittest
from time import sleep

from executorlib import SingleNodeExecutor, get_cache_data
from executorlib.standalone.serialize import cloudpickle_register

try:
    import h5py

    from executorlib.standalone.hdf import dump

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

    def test_cache_error_from_file(self):
        # The file based executors also store exceptions in the cache
        cache_directory = os.path.abspath("cache_error")
        for block_allocation in [False, True]:
            with self.subTest(block_allocation=block_allocation):
                dump(
                    file_name=os.path.join(cache_directory, "failed_o.h5"),
                    data_dict={"fn": get_error, "args": (1,), "error": ValueError(1)},
                )
                with SingleNodeExecutor(
                    max_workers=1,
                    block_allocation=block_allocation,
                    cache_directory=cache_directory,
                    resource_dict={"cache_key": "failed"},
                ) as exe:
                    f = exe.submit(sum, [1, 1])
                    with self.assertRaises(ValueError):
                        f.result(timeout=30)

    def test_cache_file_without_output(self):
        cache_directory = os.path.abspath("cache_error")
        file_name = os.path.join(cache_directory, "incomplete_o.h5")
        dump(file_name=file_name, data_dict={"fn": sum, "args": ([1, 1],)})
        with SingleNodeExecutor(cache_directory=cache_directory) as exe:
            f = exe.submit(sum, [1, 1], resource_dict={"cache_key": "incomplete"})
            self.assertEqual(f.result(timeout=30), 2)
        cache_lst = get_cache_data(cache_directory=cache_directory)
        self.assertEqual([c["output"] for c in cache_lst], [2])

    def test_cache_file_damaged(self):
        cache_directory = os.path.abspath("cache_error")
        os.makedirs(cache_directory)
        with open(os.path.join(cache_directory, "damaged_o.h5"), "wb") as f_damaged:
            f_damaged.write(b"damaged")
        exe = SingleNodeExecutor(max_workers=1, cache_directory=cache_directory)
        f1 = exe.submit(sum, [1, 1], resource_dict={"cache_key": "damaged"})
        f2 = exe.submit(sum, [2, 2])
        try:
            self.assertIsInstance(f1.exception(timeout=30), OSError)
            self.assertEqual(f2.result(timeout=30), 4)
        finally:
            exe.shutdown(wait=f1.done())

    def test_cache_directory_not_writable(self):
        # A file with the name of the cache directory prevents writing the cache
        cache_directory = os.path.abspath("cache_not_writable")
        with open(cache_directory, "w"):
            pass
        self.addCleanup(os.remove, cache_directory)
        exe = SingleNodeExecutor(max_workers=1, cache_directory=cache_directory)
        f = exe.submit(sum, [1, 1])
        try:
            self.assertIsInstance(f.exception(timeout=30), OSError)
        finally:
            exe.shutdown(wait=f.done())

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

    def tearDown(self):
        shutil.rmtree("executorlib_cache", ignore_errors=True)
        shutil.rmtree("cache_error", ignore_errors=True)
        shutil.rmtree("cache_duplicate", ignore_errors=True)
        shutil.rmtree("cache_init_function", ignore_errors=True)
