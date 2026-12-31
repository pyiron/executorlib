import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from executorlib import SingleNodeExecutor, get_item_from_future, split_future
from executorlib.task_scheduler.interactive.dependency_plot import (
    _short_object_name,
    plot_dependency_graph_function,
)

try:
    import networkx  # noqa: F401

    skip_networkx_test = False
except ImportError:
    skip_networkx_test = True


class MyClass:
    def __init__(self, i):
        self._i = i


class MyClassStr:
    def __init__(self, i):
        self._i = i

    def __str__(self):
        return "MyClassStr(i=" + str(self._i) + ")"


def my_function(i):
    return i


def get_tuple(i):
    return i, i + 1


def get_dict(i):
    return {"a": i, "b": i + 1}


def merge(lst):
    return lst


def echo_dict(data):
    return data


class TestShortObjectName(unittest.TestCase):
    def test_short_object_name(self):
        result = _short_object_name(node=[MyClass("a"), MyClass("b")])
        self.assertEqual("['MyClass()', 'MyClass()']", result)
        result = _short_object_name(node=(MyClass("a"), MyClass("b")))
        self.assertEqual("('MyClass()', 'MyClass()')", result)
        result = _short_object_name(node=[MyClassStr("a"), MyClassStr("b")])
        self.assertEqual("['MyClassStr()', 'MyClassStr()']", result)
        result = _short_object_name(node=[np.array([[1,2], [4,3]]), np.array([[1,2], [4,3]])])
        self.assertEqual("['ndarray()', 'ndarray()']", result)
        result = _short_object_name(node={"this is a very long string far too long for a dictionary key": my_function})
        self.assertEqual("{'this is a very long s...': 'my_function()'}", result)


class TestBatchedDependencyPlot(unittest.TestCase):
    @patch(
        "executorlib.task_scheduler.interactive.dependency.plot_dependency_graph_function"
    )
    def test_batched_nodes_and_edges(self, mock_plot):
        with SingleNodeExecutor(plot_dependency_graph=True) as exe:
            future_first_lst = [exe.submit(my_function, i) for i in range(10)]
            future_second_lst = exe.batched(future_first_lst, n=3)
            future_third_lst = [exe.submit(sum, f) for f in future_second_lst]
            self.assertEqual(len(future_second_lst), 4)
            for f in future_second_lst + future_third_lst:
                self.assertTrue(f.done())
                self.assertIsNone(f.result())
            self.assertEqual(len(exe._task_scheduler._task_hash_dict), 15)

        mock_plot.assert_called_once()
        node_lst = mock_plot.call_args.kwargs["node_lst"]
        edge_lst = mock_plot.call_args.kwargs["edge_lst"]
        self.assertEqual(len(node_lst), 26)
        self.assertEqual(len(edge_lst), 26)

        batched_nodes = [n for n in node_lst if n["name"] == "batched"]
        self.assertEqual(len(batched_nodes), 1)
        batched_id = batched_nodes[0]["id"]
        self.assertEqual(
            batched_nodes[0]["value"], "executorlib.standalone.batched.batched"
        )
        incoming_labels = sorted(e["label"] for e in edge_lst if e["end"] == batched_id)
        self.assertEqual(incoming_labels, ["iterable", "n"])
        outgoing_start_labels = sorted(
            e["start_label"] for e in edge_lst if e["start"] == batched_id
        )
        self.assertEqual(outgoing_start_labels, ["0", "1", "2", "3"])

    @unittest.skipIf(
        skip_networkx_test,
        "networkx is not installed, so the plot_dependency_graph_function test is skipped.",
    )
    @patch(
        "executorlib.task_scheduler.interactive.dependency.plot_dependency_graph_function"
    )
    def test_batched_plot_dependency_graph_function(self, mock_plot):
        with SingleNodeExecutor(plot_dependency_graph=True) as exe:
            future_first_lst = [exe.submit(my_function, i) for i in range(10)]
            future_second_lst = exe.batched(future_first_lst, n=3)
            for f in future_second_lst:
                exe.submit(sum, f)

        mock_plot.assert_called_once()
        node_lst = mock_plot.call_args.kwargs["node_lst"]
        edge_lst = mock_plot.call_args.kwargs["edge_lst"]
        fake_agraph = MagicMock()
        fake_agraph.draw.return_value = b"<svg/>"
        with tempfile.TemporaryDirectory() as tmp_dir:
            graph_file = os.path.join(tmp_dir, "graph.svg")
            with patch(
                "networkx.nx_agraph.to_agraph", return_value=fake_agraph
            ) as mock_to_agraph:
                plot_dependency_graph_function(
                    node_lst=node_lst, edge_lst=edge_lst, filename=graph_file
                )
            self.assertTrue(os.path.exists(graph_file))
        graph = mock_to_agraph.call_args.args[0]
        self.assertEqual(graph.number_of_nodes(), 26)
        self.assertEqual(graph.number_of_edges(), 26)

    @patch(
        "executorlib.task_scheduler.interactive.dependency.plot_dependency_graph_function"
    )
    def test_batched_empty_iterable(self, mock_plot):
        with SingleNodeExecutor(plot_dependency_graph=True) as exe:
            f0 = exe.submit(my_function, 1)
            batches = exe.batched([], n=3)
            self.assertEqual(batches, [])
            self.assertTrue(f0.done())
            self.assertEqual(len(exe._task_scheduler._task_hash_dict), 1)

        mock_plot.assert_called_once()
        node_lst = mock_plot.call_args.kwargs["node_lst"]
        self.assertEqual(
            [n["name"] for n in node_lst if n["type"] == "function"], ["my_function"]
        )

    @patch(
        "executorlib.task_scheduler.interactive.dependency.plot_dependency_graph_function"
    )
    def test_batched_with_selectors_and_chaining(self, mock_plot):
        with SingleNodeExecutor(plot_dependency_graph=True) as exe:
            f_tuple = exe.submit(get_tuple, 1)
            f_dict = exe.submit(get_dict, 2)
            t0, t1 = split_future(f_tuple, n=2)
            d_a = get_item_from_future(f_dict, key="a")
            d_b = get_item_from_future(f_dict, key="b")

            input_futures = [t0, t1, d_a, d_b]
            batches_1 = exe.batched(input_futures, n=2)
            # Mutating caller list after batched() should not affect recorded graph
            input_futures.clear()

            # Calling batched() again on identical arguments reuses the node cleanly
            batches_1_dup = exe.batched([t0, t1, d_a, d_b], n=2)
            self.assertEqual(len(batches_1), 2)
            self.assertEqual(len(batches_1_dup), 2)

            # Nested FutureSelector (split_future on a batch future)
            elem_0, elem_1 = split_future(batches_1[0], n=2)
            f_elem = exe.submit(my_function, elem_1)

            # Nested batched() over tuple of batch futures
            batches_2 = exe.batched(tuple(batches_1), n=2)
            f_nested = exe.submit(sum, batches_2[0])

            # Passing batch futures inside list and dict arguments
            f_list = exe.submit(merge, lst=batches_1_dup)
            f_dict_arg = exe.submit(echo_dict, data={"first": batches_1[1]})

            for f in [f_elem, f_nested, f_list, f_dict_arg]:
                self.assertTrue(f.done())
                self.assertIsNone(f.result())

        mock_plot.assert_called_once()
        node_lst = mock_plot.call_args.kwargs["node_lst"]
        edge_lst = mock_plot.call_args.kwargs["edge_lst"]
        batched_nodes = [n for n in node_lst if n["name"] == "batched"]
        self.assertEqual(len(batched_nodes), 2)
        nested_selector_edges = [e for e in edge_lst if e.get("start_label") == "0.1"]
        self.assertEqual(len(nested_selector_edges), 1)
        self.assertEqual(nested_selector_edges[0]["start"], batched_nodes[0]["id"])
