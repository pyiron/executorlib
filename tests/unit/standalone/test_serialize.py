import enum
import io
import pickle
import subprocess
import sys
import textwrap
import typing
import unittest
from unittest import mock

from executorlib.standalone import serialize as serialize_mod
from executorlib.standalone.serialize import (
    _DeterministicCloudUnpickler,
    _clean_class_state,
    _deterministic_dumps,
    _deterministic_loads,
    _get_cloudpickle_tracker_id,
    _get_function_name,
    _get_hash,
    _get_tracker_id_param_index,
    _unintern_str,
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

        def compute(self):
            return self.offset

    class Child(Base):
        def __init__(self, i):
            self.i = i

        def compute(self):
            return super().compute() + self.i

    return Child(value)


def _make_enum_member():
    class Color(enum.Enum):
        RED = 1
        BLUE = 2

        def label(self):
            return self.name.lower()

    return Color.RED


def _make_mutually_recursive_instance():
    class NodeA:
        pass

    class NodeB:
        other = NodeA

    NodeA.other = NodeB
    return NodeA()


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
        self.assertTrue(key_1)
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
        self.assertTrue(key_1)
        self.assertEqual(key_1, key_2)
        self.assertNotEqual(key_1, key_diff)

    def test_dynamic_subclass_enum_and_typevar_deterministic_hash(self):
        key_sub_1, _, err_sub_1 = serialize_funct(
            fn=echo, fn_args=[_make_subclass_instance(3)], fn_kwargs={}
        )
        key_sub_2, _, err_sub_2 = serialize_funct(
            fn=echo, fn_args=[_make_subclass_instance(3)], fn_kwargs={}
        )
        self.assertIsNone(err_sub_1)
        self.assertIsNone(err_sub_2)
        self.assertTrue(key_sub_1)
        self.assertEqual(key_sub_1, key_sub_2)

        key_enum_1, _, err_enum_1 = serialize_funct(
            fn=echo, fn_args=[_make_enum_member()], fn_kwargs={}
        )
        key_enum_2, _, err_enum_2 = serialize_funct(
            fn=echo, fn_args=[_make_enum_member()], fn_kwargs={}
        )
        self.assertIsNone(err_enum_1)
        self.assertIsNone(err_enum_2)
        self.assertTrue(key_enum_1)
        self.assertEqual(key_enum_1, key_enum_2)

        key_tv_1, _, err_tv_1 = serialize_funct(
            fn=echo, fn_args=[typing.TypeVar("T")], fn_kwargs={}
        )
        key_tv_2, _, err_tv_2 = serialize_funct(
            fn=echo, fn_args=[typing.TypeVar("T")], fn_kwargs={}
        )
        self.assertIsNone(err_tv_1)
        self.assertIsNone(err_tv_2)
        self.assertTrue(key_tv_1)
        self.assertEqual(key_tv_1, key_tv_2)

        key_mut_1, _, err_mut_1 = serialize_funct(
            fn=echo, fn_args=[_make_mutually_recursive_instance()], fn_kwargs={}
        )
        key_mut_2, _, err_mut_2 = serialize_funct(
            fn=echo, fn_args=[_make_mutually_recursive_instance()], fn_kwargs={}
        )
        self.assertIsNone(err_mut_1)
        self.assertIsNone(err_mut_2)
        self.assertTrue(key_mut_1)
        self.assertEqual(key_mut_1, key_mut_2)

    def test_user_hex_string_preserved_in_hash(self):
        key_a, _, err_a = serialize_funct(
            fn=echo,
            fn_args=[_make_data_instance("a" * 32)],
            fn_kwargs={},
        )
        key_b, _, err_b = serialize_funct(
            fn=echo,
            fn_args=[_make_data_instance("b" * 32)],
            fn_kwargs={},
        )
        self.assertIsNone(err_a)
        self.assertIsNone(err_b)
        self.assertNotEqual(key_a, key_b)

    def test_deterministic_dumps_across_pickle_protocols_and_rebind(self):
        member_1 = _make_enum_member()
        member_2 = _make_enum_member()
        color_cls_2 = type(member_2)
        orig_label = color_cls_2.label

        for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
            b1, _ = _deterministic_dumps(member_1, protocol=protocol)
            b2, tracker_map_2 = _deterministic_dumps(member_2, protocol=protocol)
            self.assertEqual(_get_hash(b1), _get_hash(b2), f"protocol={protocol}")
            rebound = _deterministic_loads(b1, class_tracker_map=tracker_map_2)
            self.assertIs(rebound, member_2)
            self.assertEqual(rebound, member_2)
            self.assertIsInstance(rebound, color_cls_2)
            # Reusing the live local class must not mutate its attributes/methods
            self.assertIs(color_cls_2.label, orig_label)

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

            k_call, _, err_call = serialize_funct(fn=Test(), fn_args=[1, 2], fn_kwargs={})
            k_arg, _, err_arg = serialize_funct(fn=echo, fn_args=[MyClass("Al")], fn_kwargs={})
            assert err_call is None and k_call
            assert err_arg is None and k_arg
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
        lines_1 = run_1.stdout.strip().splitlines()
        lines_2 = run_2.stdout.strip().splitlines()
        self.assertEqual(len(lines_1), 2)
        self.assertTrue(all(lines_1))
        self.assertEqual(lines_1, lines_2)

    def test_unregistered_dynamic_class_roundtrip_preserves_tracker_id(self):
        class FreshBox:
            def __init__(self, value: int):
                self.value = value

            def doubled(self) -> int:
                return self.value * 2

        blob_1, map_1 = _deterministic_dumps(FreshBox(7), register_classes=False)
        reconstructed = _deterministic_loads(blob_1, class_tracker_map={})
        self.assertIsNot(type(reconstructed), FreshBox)
        self.assertEqual(reconstructed.doubled(), 14)

        blob_2, map_2 = _deterministic_dumps(reconstructed, register_classes=False)
        self.assertEqual(set(map_1.keys()), set(map_2.keys()))
        rebound = _deterministic_loads(blob_2, class_tracker_map=map_1)
        self.assertIsInstance(rebound, FreshBox)
        self.assertEqual(rebound.doubled(), 14)

    def test_deterministic_helper_edge_cases(self):
        self.assertIsNone(_get_tracker_id_param_index(lambda x: x))

        original_tuple = ("alpha", "beta")
        uninterned_tuple = _unintern_str(original_tuple)
        self.assertEqual(uninterned_tuple, original_tuple)
        self.assertIsInstance(uninterned_tuple, tuple)

        self.assertIsNone(_clean_class_state(None))
        self.assertEqual(_clean_class_state({"a": 1}), {"a": 1})

        unpickler = _DeterministicCloudUnpickler(io.BytesIO())
        self.assertIsNone(unpickler._lookup_existing(None))
        with mock.patch.object(
            serialize_mod, "_get_tracker_id_param_index", return_value=None
        ):
            resolved = unpickler.find_class(
                "cloudpickle.cloudpickle", "_make_skeleton_class"
            )
            self.assertIs(
                resolved,
                serialize_mod._cloudpickle_internal._make_skeleton_class,
            )

        class Dummy:
            pass

        with mock.patch.object(
            serialize_mod._cloudpickle_internal,
            "_DYNAMIC_CLASS_TRACKER_BY_CLASS",
            None,
            create=True,
        ):
            self.assertIsNone(_get_cloudpickle_tracker_id(Dummy))

        with (
            mock.patch.object(
                serialize_mod._cloudpickle_internal,
                "_DYNAMIC_CLASS_TRACKER_BY_CLASS",
                {Dummy: "tracker-123"},
                create=True,
            ),
            mock.patch.object(
                serialize_mod._cloudpickle_internal,
                "_DYNAMIC_CLASS_TRACKER_LOCK",
                None,
                create=True,
            ),
        ):
            self.assertEqual(_get_cloudpickle_tracker_id(Dummy), "tracker-123")

        key, data, err = serialize_funct(fn=my_function)
        self.assertIsNone(err)
        self.assertTrue(key)
        self.assertEqual(data["args"], [])
        self.assertEqual(data["kwargs"], {})

        class UnpicklableObj:
            def __reduce__(self):
                raise TypeError("cannot pickle")

        bad_key, bad_data, bad_err = serialize_funct(
            fn=echo, fn_args=[UnpicklableObj()], fn_kwargs={}
        )
        self.assertEqual(bad_key, "")
        self.assertEqual(bad_data, {})
        self.assertIsInstance(bad_err, TypeError)
