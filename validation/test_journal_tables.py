"""Check that journal table layout preserves values and avoids text scaling."""
import unittest
from journal_tables import render, header_cell, deduplicate_noiseless_rows


class JournalTablesTests(unittest.TestCase):
    def test_uncertainty_values_are_stacked_without_changing_numbers(self):
        text=render("Caption","tab:test",["Sequences","SER","CER","Edges","Vertices"],
                    [["20","$0.125 \\pm 0.010$","$0.0026 \\pm 0.0025$","100","320"]])
        for value in ["0.125","0.010","0.0026","0.0025","100","320"]:
            self.assertIn(value,text)
        self.assertNotIn("resizebox",text)
        self.assertNotIn("landscape",text)
        self.assertIn("endfirsthead",text)
        self.assertIn("$M$",text)

    def test_malformed_rows_fail_instead_of_dropping_values(self):
        with self.assertRaises(AssertionError):
            render("Caption","tab:test",["A","B"],[["one"]])

    def test_label_and_caption_occur_once(self):
        text=render("Measured values","tab:test",["Condition","Mean"],[["Mask","0.3"]])
        self.assertEqual(text.count(r"\caption{Measured values}"),1)
        self.assertEqual(text.count(r"\label{tab:test}"),1)

    def test_identical_zero_rate_rows_are_collapsed_without_dropping_conditions(self):
        rows = [["Bit flips", "0.00", "0.555"], ["Masking", "0.00", "0.555"],
                ["Bit flips", "0.05", "0.8"], ["Masking", "0.05", "0.6"]]
        self.assertEqual(deduplicate_noiseless_rows(rows),
                         [["No perturbation", "0.00", "0.555"], *rows[2:]])
        rows[1][2] = "0.556"
        with self.assertRaises(AssertionError):
            deduplicate_noiseless_rows(rows)

    def test_headers_keep_post_hoc_and_slash_together(self):
        self.assertIn(r"Best fixed\\(post hoc)", header_cell("Best fixed (post hoc)"))
        self.assertIn(r"Schedule /\\decoder", header_cell("Schedule / decoder"))


if __name__=="__main__":
    unittest.main()
