import os
import shutil
import unittest
from unittest.mock import MagicMock, patch

try:
    import pysqa  # noqa: F401

    from executorlib.standalone.hdf import dump, get_queue_id
    from executorlib.task_scheduler.file.spawner_pysqa import execute_with_pysqa

    skip_pysqa_test = False
except ImportError:
    skip_pysqa_test = True


def my_funct(a, b):
    return a + b


@unittest.skipIf(
    skip_pysqa_test, "pysqa or h5py is not installed, so the pysqa tests are skipped."
)
class TestExecuteWithPysqa(unittest.TestCase):
    def setUp(self):
        self.cache_directory = os.path.abspath("executorlib_cache_spawner_pysqa")
        os.makedirs(self.cache_directory, exist_ok=True)
        self.file_name = os.path.join(self.cache_directory, "task_i.h5")
        dump(file_name=self.file_name, data_dict={"queue_id": 1})

    def tearDown(self):
        shutil.rmtree(self.cache_directory, ignore_errors=True)

    def _execute(self, status):
        qa = MagicMock()
        qa.get_status_of_job.return_value = status
        qa.submit_job.return_value = 2
        with patch(
            "executorlib.task_scheduler.file.spawner_pysqa.QueueAdapter",
            return_value=qa,
        ):
            queue_id = execute_with_pysqa(
                command=["python", "cache_serial.py", self.file_name],
                file_name=self.file_name,
                data_dict={"fn": my_funct, "args": (1, 2), "kwargs": {}},
                cache_directory=self.cache_directory,
                resource_dict={"cores": 1},
                backend="slurm",
            )
        return queue_id, qa

    def test_resubmit_failed_job(self):
        queue_id, qa = self._execute(status="error")
        qa.submit_job.assert_called_once()
        self.assertEqual(queue_id, 2)
        self.assertEqual(get_queue_id(file_name=self.file_name), 2)

    def test_resubmit_unknown_job(self):
        queue_id, qa = self._execute(status=None)
        qa.submit_job.assert_called_once()
        self.assertEqual(queue_id, 2)

    def test_keep_active_job(self):
        for status in ["running", "pending"]:
            with self.subTest(status=status):
                queue_id, qa = self._execute(status=status)
                qa.submit_job.assert_not_called()
                self.assertEqual(queue_id, 1)
                self.assertEqual(get_queue_id(file_name=self.file_name), 1)
