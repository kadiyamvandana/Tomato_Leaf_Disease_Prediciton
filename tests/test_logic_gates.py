import unittest

from and_perceptron import train_and_perceptron
from or_perceptron import train_or_perceptron
from xor_mlp import train_xor_mlp


class PerceptronGateTests(unittest.TestCase):
    def test_and_perceptron_learns_its_truth_table(self):
        result = train_and_perceptron()
        self.assertEqual(result["predictions"], [0, 0, 0, 1])
        self.assertEqual(result["accuracy"], 100)
        self.assertTrue(result["learned"])
        self.assertEqual(len(result["weights"]), 2)

    def test_or_perceptron_learns_its_truth_table(self):
        result = train_or_perceptron()
        self.assertEqual(result["predictions"], [0, 1, 1, 1])
        self.assertEqual(result["accuracy"], 100)
        self.assertTrue(result["learned"])
        self.assertEqual(len(result["weights"]), 2)

    def test_xor_mlp_learns_binary_outputs_and_records_loss(self):
        result = train_xor_mlp()

        self.assertEqual(result["predictions"], [0, 1, 1, 0])
        self.assertEqual(result["accuracy"], 100)
        self.assertEqual(len(result["losses"]), result["epochs"])
        self.assertLess(result["losses"][-1], result["losses"][0])
        self.assertEqual(len(result["probabilities"]), 4)


if __name__ == "__main__":
    unittest.main()
