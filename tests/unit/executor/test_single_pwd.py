import json
import os
import unittest
import numpy as np
from executorlib import SingleNodeExecutor, get_item_from_future


def get_sum(x, y):
    return x + y
    
def get_prod_and_div(x, y):
    return {"prod": x * y, "div": x / y}

def get_square(x):
    return x ** 2


class TestPythonWorkflowDefinition(unittest.TestCase):
    def tearDown(self):
        if os.path.exists("workflow.json"):
            os.remove("workflow.json")

    def test_arithmetic(self):
        with SingleNodeExecutor(export_workflow_filename="workflow.json") as exe:
            future_prod_and_div = exe.submit(get_prod_and_div, x=1, y=2)
            future_prod = get_item_from_future(future_prod_and_div, key="prod")
            future_div = get_item_from_future(future_prod_and_div, key="div")
            future_sum = exe.submit(get_sum, x=future_prod, y=future_div)
            future_result = exe.submit(get_square, x=future_sum)
            self.assertIsNone(future_result.result())

        with open("workflow.json", "r") as f:
            content = json.load(f)

        self.assertEqual(len(content["nodes"]), 6)
        self.assertEqual(len(content["edges"]), 6)

    def test_numpy_array(self):
        with SingleNodeExecutor(export_workflow_filename="workflow.json") as exe:
            future_sum = exe.submit(get_sum, x=np.array([1,2]), y=np.array([3,4]))
            self.assertIsNone(future_sum.result())
        
        with open("workflow.json", "r") as f:
            content = json.load(f)

        self.assertEqual(len(content["nodes"]), 4)
        self.assertEqual(len(content["edges"]), 3)

    def test_batched(self):
        with SingleNodeExecutor(export_workflow_filename="workflow.json") as exe:
            future_first_lst = [exe.submit(get_square, x=i) for i in range(5)]
            future_second_lst = exe.batched(future_first_lst, n=2)
            future_third_lst = [exe.submit(sum, f) for f in future_second_lst]
            for f in future_second_lst + future_third_lst:
                self.assertTrue(f.done())
                self.assertIsNone(f.result())

        with open("workflow.json", "r") as f:
            content = json.load(f)

        batched_nodes = [
            node
            for node in content["nodes"]
            if node.get("value") == "executorlib.standalone.batched.batched"
        ]
        self.assertEqual(len(batched_nodes), 1)
        batched_id = batched_nodes[0]["id"]
        outgoing_ports = sorted(
            edge["sourcePort"]
            for edge in content["edges"]
            if edge["source"] == batched_id
        )
        self.assertEqual(outgoing_ports, ["0", "1", "2"])
