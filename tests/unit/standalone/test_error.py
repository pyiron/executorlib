import os
import sys
import unittest
from pickle import PicklingError
from threading import Lock

import cloudpickle

from executorlib.standalone.error import (
    backend_write_error_file,
    get_serializable_error,
)


class ErrorWithTwoArguments(Exception):
    """Can be pickled, but loading the pickle raises a TypeError."""

    def __init__(self, a, b):
        super().__init__(f"{a} {b}")


class ErrorWhichExits(Exception):
    """Can be pickled, but loading the pickle raises SystemExit."""

    def __reduce__(self):
        return sys.exit, ()


class TestErrorWriter(unittest.TestCase):
    def test_backend_write_error_file(self):
        backend_write_error_file(
            error=ValueError(),
            apply_dict={
                "error_log_file": "error.out",
                "fn": 1,
                "args": (1, 2, 3),
                "kwargs": {"a": 1, "b": 2, "c": 3},
            }
        )
        error_file_content = [
            'function: 1\n',
            'args: (1, 2, 3)\n',
            "kwargs: {'a': 1, 'b': 2, 'c': 3}\n",
            'ValueError\n'
        ]
        with open("error.out", "r") as f:
            content = f.readlines()
        self.assertEqual(error_file_content, content)

    def tearDown(self):
        if os.path.exists("error.out"):
            os.remove("error.out")

class TestSerializableError(unittest.TestCase):
    def test_serializable(self):
        error = ValueError("message")
        self.assertIs(get_serializable_error(error=error), error)

    def test_not_serializable(self):
        for error, message in [
            (ErrorWithTwoArguments(1, 2), "ErrorWithTwoArguments: 1 2"),
            (ErrorWhichExits("message"), "ErrorWhichExits: message"),
            (ValueError("message", Lock()), "ValueError: ('message'"),
        ]:
            with self.subTest(error=error):
                result = cloudpickle.loads(
                    cloudpickle.dumps(get_serializable_error(error=error))
                )
                self.assertIsInstance(result, PicklingError)
                self.assertIn(message, str(result))
