import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from specbench.scoring import common_prefix_ratio, extract_gsm8k_answer, gsm8k_correct, percentile  # noqa: E402


class TestScoring(unittest.TestCase):
    def test_answer_line(self):
        self.assertEqual(extract_gsm8k_answer("so 3+4=7\nAnswer: 1,250"), "1250")
        self.assertEqual(extract_gsm8k_answer("**Answer:** $18.00."), "18")

    def test_boxed_and_fallback(self):
        self.assertEqual(extract_gsm8k_answer("thus \\boxed{42}"), "42")
        self.assertEqual(extract_gsm8k_answer("we get 5 then 9"), "9")
        self.assertIsNone(extract_gsm8k_answer("no numbers"))

    def test_correct(self):
        self.assertTrue(gsm8k_correct("Answer: 125", "125"))
        self.assertFalse(gsm8k_correct("Answer: 124", "125"))

    def test_percentile(self):
        xs = list(range(1, 101))
        self.assertAlmostEqual(percentile(xs, 50), 50.5)
        self.assertAlmostEqual(percentile(xs, 99), 99.01)
        self.assertEqual(percentile([3.0], 99), 3.0)

    def test_prefix(self):
        self.assertEqual(common_prefix_ratio("abc", "abc"), 1.0)
        self.assertEqual(common_prefix_ratio("abcd", "abxx"), 0.5)


if __name__ == "__main__":
    unittest.main()
