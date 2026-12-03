import unittest

from logic_gates import train_experiment


class PerceptronGateTests(unittest.TestCase):
    def test_perceptrons_learn_or_and_with_truth_table_results(self):
        for gate, expected in (
            ("or", [0, 1, 1, 1]),
            ("and", [0, 0, 0, 1]),
        ):
            with self.subTest(gate=gate):
                result = train_experiment(gate)
                self.assertEqual(result["predictions"], expected)
                self.assertEqual(result["accuracy"], 100)
                self.assertTrue(result["learned"])
                self.assertEqual(len(result["weights"]), 2)

    def test_xor_mlp_learns_binary_outputs_and_records_loss(self):
        result = train_experiment("xor")

        self.assertEqual(result["predictions"], [0, 1, 1, 0])
        self.assertEqual(result["accuracy"], 100)
        self.assertEqual(len(result["losses"]), result["epochs"])
        self.assertLess(result["losses"][-1], result["losses"][0])
        self.assertEqual(len(result["probabilities"]), 4)

    def test_rejects_unknown_gate(self):
        with self.assertRaises(ValueError):
            train_experiment("nand")


if __name__ == "__main__":
    unittest.main()
