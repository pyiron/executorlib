import enum
import pickle
import subprocess
import sys
import textwrap
import typing
import unittest

import cloudpickle

from executorlib.standalone.serialize import (
    _get_function_name,
    _get_hash,
    serialize_funct,
)


def my_function(a: int, b: int) -> int:
    return a + b


def echo(x):
    return x


class MyClass:
    def __call__(self, a: int, b: int) -> int:
        return a + b


def _make_callable_class(multiply: bool = False):
    if multiply:

        class Test:
            def __call__(self, a: int, b: int) -> int:
                return a * b

        return Test()

    class Test:
        def __call__(self, a: int, b: int) -> int:
            return a + b

    return Test()


def _make_data_instance(value):
    class DataObj:
        def __init__(self, i):
            self.i = i

    return DataObj(value)


def _make_subclass_instance(value):
    class Base:
        offset = 1

    class Child(Base):
        def __init__(self, i):
            self.i = i

    return Child(value)


def _make_enum_member():
    class Color(enum.Enum):
        RED = 1
        BLUE = 2

    return Color.RED


class TestSerialization(unittest.TestCase):
    def test_serialization(self):
        fn = _get_function_name(fn=my_function)
        self.assertEqual(fn, "my_function")
        fn = _get_function_name(fn=MyClass())
        self.assertEqual(fn, "MyClass")
        fn = _get_function_name(fn=None)
        self.assertEqual(fn, "NoneType")

    def test_callable_class_deterministic_hash(self):
        key_1, _, err_1 = serialize_funct(
            fn=_make_callable_class(), fn_args=[1, 2], fn_kwargs={}
        )
        key_2, _, err_2 = serialize_funct(
            fn=_make_callable_class(), fn_args=[1, 2], fn_kwargs={}
        )
        key_diff, _, err_diff = serialize_funct(
            fn=_make_callable_class(multiply=True), fn_args=[1, 2], fn_kwargs={}
        )
        self.assertIsNone(err_1)
        self.assertIsNone(err_2)
        self.assertIsNone(err_diff)
        self.assertEqual(key_1, key_2)
        self.assertNotEqual(key_1, key_diff)

    def test_dynamic_class_argument_deterministic_hash(self):
        key_1, _, err_1 = serialize_funct(
            fn=echo, fn_args=[_make_data_instance("Al")], fn_kwargs={}
        )
        key_2, _, err_2 = serialize_funct(
            fn=echo, fn_args=[_make_data_instance("Al")], fn_kwargs={}
        )
        key_diff, _, err_diff = serialize_funct(
            fn=echo, fn_args=[_make_data_instance("Fe")], fn_kwargs={}
        )
        self.assertIsNone(err_1)
        self.assertIsNone(err_2)
        self.assertIsNone(err_diff)
        self.assertEqual(key_1, key_2)
        self.assertNotEqual(key_1, key_diff)

    def test_dynamic_subclass_enum_and_typevar_deterministic_hash(self):
        key_sub_1, _, _ = serialize_funct(
            fn=echo, fn_args=[_make_subclass_instance(3)], fn_kwargs={}
        )
        key_sub_2, _, _ = serialize_funct(
            fn=echo, fn_args=[_make_subclass_instance(3)], fn_kwargs={}
        )
        self.assertEqual(key_sub_1, key_sub_2)

        key_enum_1, _, _ = serialize_funct(
            fn=echo, fn_args=[_make_enum_member()], fn_kwargs={}
        )
        key_enum_2, _, _ = serialize_funct(
            fn=echo, fn_args=[_make_enum_member()], fn_kwargs={}
        )
        self.assertEqual(key_enum_1, key_enum_2)

        key_tv_1, _, _ = serialize_funct(
            fn=echo, fn_args=[typing.TypeVar("T")], fn_kwargs={}
        )
        key_tv_2, _, _ = serialize_funct(
            fn=echo, fn_args=[typing.TypeVar("T")], fn_kwargs={}
        )
        self.assertEqual(key_tv_1, key_tv_2)

    def test_user_hex_string_preserved_in_hash(self):
        key_a, _, _ = serialize_funct(
            fn=echo,
            fn_args=[_make_data_instance("a" * 32)],
            fn_kwargs={},
        )
        key_b, _, _ = serialize_funct(
            fn=echo,
            fn_args=[_make_data_instance("b" * 32)],
            fn_kwargs={},
        )
        self.assertNotEqual(key_a, key_b)

    def test_get_hash_across_pickle_protocols_and_raw_bytes(self):
        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            b1 = cloudpickle.dumps(_make_callable_class(), protocol=protocol)
            b2 = cloudpickle.dumps(_make_callable_class(), protocol=protocol)
            self.assertEqual(_get_hash(b1), _get_hash(b2), f"protocol={protocol}")
        self.assertEqual(_get_hash(b"plain raw bytes"), _get_hash(b"plain raw bytes"))

    def test_main_module_classes_deterministic_across_subprocesses(self):
        script = textwrap.dedent(
            """
            from executorlib.standalone.serialize import serialize_funct

            def echo(i):
                return i

            class Test:
                def __call__(self, a, b):
                    return a + b

            class MyClass:
                def __init__(self, i):
                    self.i = i

            k_call, _, _ = serialize_funct(fn=Test(), fn_args=[1, 2], fn_kwargs={})
            k_arg, _, _ = serialize_funct(fn=echo, fn_args=[MyClass("Al")], fn_kwargs={})
            print(k_call)
            print(k_arg)
            """
        )
        run_1 = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
        )
        run_2 = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            run_1.stdout.strip().splitlines(), run_2.stdout.strip().splitlines()
        )
