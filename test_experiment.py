from pathlib import Path
import tempfile
import unittest

from experiment import analyze, generate, read_counts


class ExperimentTests(unittest.TestCase):
    def test_difference_and_srm(self):
        r = analyze(((100, 1000), (150, 1000)))
        self.assertAlmostEqual(r["difference_pp"], 5)
        self.assertLess(r["conversion_p_value"], 0.001)
        lo, hi = r["difference_ci95_pp"]
        self.assertAlmostEqual(lo, 2.104619705, places=5)
        self.assertLess(lo, 5)
        self.assertGreater(hi, 5)
        self.assertEqual(r["srm_p_value"], 1)

    def test_no_difference(self):
        r = analyze(((30, 200), (30, 200)))
        self.assertEqual(r["conversion_p_value"], 1)
        lo, hi = r["difference_ci95_pp"]
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)

    def test_srm_detects_unequal_allocation(self):
        r = analyze(((10, 100), (90, 900)))
        self.assertEqual(r["conversion_p_value"], 1)
        self.assertLess(r["srm_p_value"], 0.001)

    def test_empty_or_degenerate_group(self):
        with self.assertRaises(ValueError):
            analyze(((0, 0), (20, 200)))
        with self.assertRaises(ValueError):
            analyze(((0, 100), (0, 100)))

    def test_duplicate_user(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.csv"
            p.write_text("user_id,variant,booked\nu1,A,1\nu1,B,0\n")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_counts(p)

    def test_generator_is_reproducible(self):
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder) / "a.csv"
            b = Path(folder) / "b.csv"
            generate(a)
            generate(b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(sum(pair[1] for pair in read_counts(a)), 12000)


if __name__ == "__main__":
    unittest.main()
