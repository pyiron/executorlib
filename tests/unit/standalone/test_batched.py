import unittest
from concurrent.futures import Future

from executorlib.standalone.batched import batched, batched_futures


class TestBatched(unittest.TestCase):
    def test_batched_futures(self):
        lst = []
        for i in range(10):
            f = Future()
            f.set_result(i)
            lst.append(f)
        batched_lst = [Future(), Future(), Future()]
        batched_lst[0].set_result([id(lst[0]), id(lst[1]), id(lst[2])])
        batched_lst[1].set_result([id(lst[3]), id(lst[4]), id(lst[5])])
        batched_lst[2].set_result([id(lst[6]), id(lst[7]), id(lst[8])])
        success, done_lst = batched_futures(lst=lst, n=3, nested_skip_lst=set())
        self.assertTrue(success)
        self.assertEqual([f.result() for f in done_lst], [0, 1, 2])
        success, done_lst = batched_futures(lst=lst, nested_skip_lst=batched_lst[:1], n=3)
        self.assertTrue(success)
        self.assertEqual([f.result() for f in done_lst], [3, 4, 5])
        success, done_lst = batched_futures(lst=lst, nested_skip_lst=batched_lst[:2], n=3)
        self.assertTrue(success)
        self.assertEqual([f.result() for f in done_lst], [6, 7, 8])
        success, done_lst = batched_futures(lst=lst, nested_skip_lst=batched_lst, n=3)
        self.assertTrue(success)
        self.assertEqual([f.result() for f in done_lst], [9])

    def test_batched_futures_duplicated(self):
        lst = []
        for i in range(1,4):
            for _ in range(3):
                f = Future()
                f.set_result(i)
                lst.append(f)
        batched_lst = [Future(), Future(), Future()]
        batched_lst[0].set_result([id(lst[0]), id(lst[1]), id(lst[2])])
        batched_lst[1].set_result([id(lst[3]), id(lst[4]), id(lst[5])])
        batched_lst[2].set_result([id(lst[6]), id(lst[7]), id(lst[8])])
        success, done_lst = batched_futures(lst=lst, n=3, nested_skip_lst=set())
        self.assertTrue(success)
        self.assertEqual([f.result() for f in done_lst], [1, 1, 1])
        success, done_lst = batched_futures(lst=lst, nested_skip_lst=batched_lst[:1], n=3)
        self.assertTrue(success)
        self.assertEqual([f.result() for f in done_lst], [2, 2, 2])
        success, done_lst = batched_futures(lst=lst, nested_skip_lst=batched_lst[:2], n=3)
        self.assertTrue(success)
        self.assertEqual([f.result() for f in done_lst], [3, 3, 3])

    def test_batched_futures(self):
        lst = []
        for i in range(10):
            f = Future()
            if i % 3 == 0:
                f.set_exception(ValueError(f"Error for {i}"))
            else:
                f.set_result(i)
            lst.append(f)
        batched_lst = [Future(), Future()]
        batched_lst[0].set_result([id(lst[1]), id(lst[2]), id(lst[4])])
        batched_lst[1].set_result([id(lst[5]), id(lst[7]), id(lst[8])])
        success, done_lst = batched_futures(lst=lst, n=3, nested_skip_lst=set())
        self.assertTrue(success)
        self.assertEqual([f.result() for f in done_lst], [1, 2, 4])
        success, done_lst = batched_futures(lst=lst, nested_skip_lst=batched_lst[:1], n=3)
        self.assertTrue(success)
        self.assertEqual([f.result() for f in done_lst], [5, 7, 8])
        succss, done_lst = batched_futures(lst=lst, nested_skip_lst=batched_lst, n=3)
        self.assertFalse(succss)
        with self.assertRaises(ValueError):
            raise done_lst[0].exception()

    def test_batched_futures_not_finished(self):
        lst = []
        for _ in list(range(10)):
            f = Future()
            lst.append(f)
        success, done_lst = batched_futures(lst=lst, n=3, nested_skip_lst=set())
        self.assertTrue(success)
        self.assertEqual(done_lst, [])

    def test_batched_futures_too_few_successful(self):
        lst = [Future() for _ in range(5)]
        lst[0].set_result(0)
        lst[1].set_exception(ValueError("Error for 1"))
        lst[2].set_exception(ValueError("Error for 2"))
        lst[3].set_result(3)
        skip_future = Future()
        # The last future is still running, so the batch could still be filled with successful futures
        success, done_lst = batched_futures(lst=lst, n=3, nested_skip_lst=[])
        self.assertTrue(success)
        self.assertEqual(done_lst, [])
        lst[4].set_exception(ValueError("Error for 4"))
        success, done_lst = batched_futures(lst=lst, n=3, nested_skip_lst=[])
        self.assertFalse(success)
        self.assertEqual(done_lst, [lst[1], lst[2], lst[4]])
        # The successful futures are still available for the next batch
        skip_future.set_result([id(f) for f in done_lst])
        success, done_lst = batched_futures(lst=lst, n=3, nested_skip_lst=[skip_future])
        self.assertTrue(success)
        self.assertEqual(done_lst, [lst[0], lst[3]])

    def test_batched_futures_single_failed(self):
        lst = [Future() for _ in range(3)]
        lst[0].set_result(0)
        lst[1].set_exception(ValueError("Error for 1"))
        lst[2].set_result(2)
        success, done_lst = batched_futures(lst=lst, n=3, nested_skip_lst=[])
        self.assertFalse(success)
        self.assertEqual(done_lst, [lst[1]])

    def test_batched_futures_failed_batch_keeps_successful(self):
        lst = [Future() for _ in range(4)]
        lst[0].set_result(0)
        lst[1].set_exception(ValueError("Error for 1"))
        lst[2].set_exception(ValueError("Error for 2"))
        lst[3].set_result(3)
        success, done_lst = batched_futures(lst=lst, n=3, nested_skip_lst=[])
        self.assertFalse(success)
        self.assertEqual(done_lst, [lst[1], lst[2]])
        # The failed batch does not use up any successful future, so the next batch returns both of them
        skip_future = Future()
        skip_future.set_result([id(f) for f in done_lst])
        success, done_lst = batched_futures(lst=lst, n=3, nested_skip_lst=[skip_future])
        self.assertTrue(success)
        self.assertEqual(done_lst, [lst[0], lst[3]])

    def test_batched_helper(self):
        self.assertEqual(batched([0, 1, 2, 3, 4], n=2), [[0, 1], [2, 3], [4]])
        self.assertEqual(batched([0, 1, 2, 3], n=2), [[0, 1], [2, 3]])
        self.assertEqual(batched([0, 1], n=5), [[0, 1]])
        self.assertEqual(batched([], n=3), [])
        self.assertEqual(batched((0, 1, 2), n=2), [[0, 1], [2]])
