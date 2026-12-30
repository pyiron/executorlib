import importlib
import json
import os
import sys
import unittest

import numpy as np

from executorlib import SingleNodeExecutor, get_item_from_future, split_future

try:
    from python_workflow_definition import executorlib as pwd_executorlib
    from python_workflow_definition import purepython as pwd_purepython

    skip_pwd_loader_test = False
except ImportError:
    skip_pwd_loader_test = True


def get_sum(x, y):
    return x + y


def get_prod_and_div(x, y):
    return {"prod": x * y, "div": x / y}


def get_square(x):
    return x**2


def sum_list(lst):
    return sum(lst)


def get_tuple(x):
    return x, x + 1


def get_nested_and_dotted_dict(x):
    return {"a": {"b": x}, "a.b": 999}


def get_str_keyed_nested_dict(offset):
    return {"0": {"1": offset + 7}}


def _pwd_get_item(obj, key):
    return obj[key]


def _pwd_get_list(**kwargs):
    return [kwargs[str(i)] for i in range(len(kwargs))]


def _pwd_get_dict(**kwargs):
    return dict(kwargs)


_PWD_BUILTINS = {
    "python_workflow_definition.executorlib.get_item": _pwd_get_item,
    "python_workflow_definition.shared.get_list": _pwd_get_list,
    "python_workflow_definition.shared.get_dict": _pwd_get_dict,
}


def _evaluate_pwd_workflow(file_name: str):
    """Evaluate a Python Workflow Definition JSON file using loader semantics."""
    with open(file_name) as f:
        content = json.load(f)

    nodes_by_id = {node["id"]: node for node in content["nodes"]}
    incoming_by_target: dict[int, list[dict]] = {
        node["id"]: [] for node in content["nodes"]
    }
    for edge in content["edges"]:
        source_port = edge["sourcePort"]
        if source_port is not None and not isinstance(source_port, str):
            raise AssertionError(
                f"Expected sourcePort to be str or None, got {type(source_port).__name__}"
            )
        incoming_by_target[edge["target"]].append(edge)

    memo: dict[int, object] = {}

    def _resolve(node_id: int):
        if node_id in memo:
            return memo[node_id]
        node = nodes_by_id[node_id]
        node_type = node["type"]
        if node_type == "input":
            result = node["value"]
        elif node_type == "output":
            edges = incoming_by_target[node_id]
            if len(edges) != 1:
                raise AssertionError(f"Expected 1 output edge, got {len(edges)}")
            edge = edges[0]
            result = _resolve(edge["source"])
            if edge["sourcePort"] is not None:
                result = result[edge["sourcePort"]]
        elif node_type == "function":
            kwargs = {}
            for edge in incoming_by_target[node_id]:
                val = _resolve(edge["source"])
                if edge["sourcePort"] is not None:
                    val = val[edge["sourcePort"]]
                kwargs[edge["targetPort"]] = val
            fn_path = node["value"]
            if fn_path in _PWD_BUILTINS:
                fn = _PWD_BUILTINS[fn_path]
            else:
                mod_name, fn_name = fn_path.rsplit(".", 1)
                mod = sys.modules.get(mod_name) or importlib.import_module(mod_name)
                fn = getattr(mod, fn_name)
            result = fn(**kwargs)
        else:
            raise AssertionError(f"Unexpected node type: {node_type}")
        memo[node_id] = result
        return result

    output_nodes = [node for node in content["nodes"] if node["type"] == "output"]
    if len(output_nodes) != 1:
        raise AssertionError(f"Expected 1 output node, got {len(output_nodes)}")
    return _resolve(output_nodes[0]["id"])


class TestPythonWorkflowDefinition(unittest.TestCase):
    def tearDown(self):
        if os.path.exists("workflow.json"):
            os.remove("workflow.json")

    def _assert_pwd_roundtrip(self, file_name: str, expected):
        self.assertEqual(_evaluate_pwd_workflow(file_name), expected)
        if not skip_pwd_loader_test:
            mod_name = get_sum.__module__
            try:
                importlib.import_module(mod_name)
                can_import_module = True
            except ImportError:
                can_import_module = False
            if can_import_module:
                self.assertEqual(
                    pwd_purepython.load_workflow_json(file_name=file_name), expected
                )
                with SingleNodeExecutor() as exe:
                    future_result = pwd_executorlib.load_workflow_json(
                        file_name=file_name, exe=exe
                    )
                    self.assertEqual(future_result.result(), expected)

    def test_arithmetic(self):
        with SingleNodeExecutor(export_workflow_filename="workflow.json") as exe:
            future_prod_and_div = exe.submit(get_prod_and_div, x=1, y=2)
            future_prod = get_item_from_future(future_prod_and_div, key="prod")
            future_div = get_item_from_future(future_prod_and_div, key="div")
            future_sum = exe.submit(get_sum, x=future_prod, y=future_div)
            future_result = exe.submit(get_square, x=future_sum)
            self.assertIsNone(future_result.result())

        with open("workflow.json") as f:
            content = json.load(f)

        self.assertEqual(len(content["nodes"]), 6)
        self.assertEqual(len(content["edges"]), 6)
        self._assert_pwd_roundtrip("workflow.json", 6.25)

    def test_numpy_array(self):
        with SingleNodeExecutor(export_workflow_filename="workflow.json") as exe:
            future_sum = exe.submit(get_sum, x=np.array([1, 2]), y=np.array([3, 4]))
            self.assertIsNone(future_sum.result())

        with open("workflow.json") as f:
            content = json.load(f)

        self.assertEqual(len(content["nodes"]), 4)
        self.assertEqual(len(content["edges"]), 3)

    def test_batched(self):
        with SingleNodeExecutor(export_workflow_filename="workflow.json") as exe:
            future_first_lst = [exe.submit(get_square, x=i) for i in range(5)]
            future_second_lst = exe.batched(future_first_lst, n=2)
            future_third_lst = [exe.submit(sum_list, lst=f) for f in future_second_lst]
            future_total = exe.submit(sum_list, lst=future_third_lst)
            for f in future_second_lst + future_third_lst + [future_total]:
                self.assertTrue(f.done())
                self.assertIsNone(f.result())

        with open("workflow.json") as f:
            content = json.load(f)

        nodes_by_id = {node["id"]: node for node in content["nodes"]}
        batched_nodes = [
            node
            for node in content["nodes"]
            if node.get("value") == "executorlib.standalone.batched.batched"
        ]
        self.assertEqual(len(batched_nodes), 1)
        batched_id = batched_nodes[0]["id"]

        outgoing_edges = [
            edge for edge in content["edges"] if edge["source"] == batched_id
        ]
        self.assertEqual(len(outgoing_edges), 3)
        self.assertTrue(all(edge["sourcePort"] is None for edge in outgoing_edges))

        selected_keys = []
        for edge in outgoing_edges:
            target_node = nodes_by_id[edge["target"]]
            self.assertEqual(
                target_node["value"], "python_workflow_definition.executorlib.get_item"
            )
            self.assertEqual(edge["targetPort"], "obj")
            key_edges = [
                e
                for e in content["edges"]
                if e["target"] == target_node["id"] and e["targetPort"] == "key"
            ]
            self.assertEqual(len(key_edges), 1)
            key_value = nodes_by_id[key_edges[0]["source"]]["value"]
            self.assertIs(type(key_value), int)
            selected_keys.append(key_value)

        self.assertEqual(sorted(selected_keys), [0, 1, 2])
        self._assert_pwd_roundtrip("workflow.json", 30)

    def test_split_future_and_nested_batched_selectors(self):
        with SingleNodeExecutor(export_workflow_filename="workflow.json") as exe:
            f_tuple = exe.submit(get_tuple, x=3)
            t0, t1 = split_future(f_tuple, n=2)
            batches = exe.batched([t0, t1], n=2)
            e0, e1 = split_future(batches[0], n=2)
            f_sum = exe.submit(get_sum, x=e0, y=e1)
            self.assertIsNone(f_sum.result())

        with open("workflow.json") as f:
            content = json.load(f)

        # batches[0] is shared by e0 and e1 and should be deduplicated into one get_item node
        batched_id = next(
            node["id"]
            for node in content["nodes"]
            if node.get("value") == "executorlib.standalone.batched.batched"
        )
        batched_outgoing = [
            edge for edge in content["edges"] if edge["source"] == batched_id
        ]
        self.assertEqual(len(batched_outgoing), 1)
        self.assertIsNone(batched_outgoing[0]["sourcePort"])
        self._assert_pwd_roundtrip("workflow.json", 7)

    def test_nested_dict_vs_literal_dotted_key(self):
        with SingleNodeExecutor(export_workflow_filename="workflow.json") as exe:
            f_dict = exe.submit(get_nested_and_dotted_dict, x=42)
            f_nested = get_item_from_future(
                get_item_from_future(f_dict, key="a"), key="b"
            )
            f_literal = get_item_from_future(f_dict, key="a.b")
            f_total = exe.submit(get_sum, x=f_nested, y=f_literal)
            self.assertIsNone(f_total.result())

        with open("workflow.json") as f:
            content = json.load(f)

        dict_id = next(
            node["id"]
            for node in content["nodes"]
            if node.get("value", "").endswith(".get_nested_and_dotted_dict")
        )
        dict_outgoing = [edge for edge in content["edges"] if edge["source"] == dict_id]
        # One direct edge with sourcePort="a.b", one get_item edge with sourcePort=None
        self.assertEqual(
            sorted(
                edge["sourcePort"]
                for edge in dict_outgoing
                if edge["sourcePort"] is not None
            ),
            ["a.b"],
        )
        self.assertEqual(
            len([edge for edge in dict_outgoing if edge["sourcePort"] is None]), 1
        )
        self._assert_pwd_roundtrip("workflow.json", 1041)

    def test_int_and_str_key_type_preservation(self):
        with SingleNodeExecutor(export_workflow_filename="workflow.json") as exe:
            f_dict = exe.submit(get_str_keyed_nested_dict, offset=0)
            f_val = get_item_from_future(get_item_from_future(f_dict, key="0"), key="1")
            f_res = exe.submit(get_sum, x=f_val, y=1)
            self.assertIsNone(f_res.result())

        self._assert_pwd_roundtrip("workflow.json", 8)
