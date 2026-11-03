"""Regression checks for the release-content scanner."""
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / "tools/check_public_package.py"
spec = importlib.util.spec_from_file_location("public_package", PATH)
scanner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scanner)


class PublicPackageTests(unittest.TestCase):
    def test_common_credentials_are_detected_without_printing_values(self):
        credential = "ghp_" + "x" * 36
        self.assertEqual(scanner.findings(credential.encode()), [(1, "GitHub credential")])
        private_key = "-" * 5 + "BEGIN OPENSSH PRIVATE KEY" + "-" * 5
        self.assertEqual(scanner.findings(private_key.encode()), [(1, "private key")])

    def test_machine_specific_paths_are_detected(self):
        path = "/".join(["", "Users", "example", "project"])
        self.assertEqual(scanner.findings(path.encode()), [(1, "personal absolute path")])

    def test_scientific_documentation_is_allowed(self):
        self.assertEqual(scanner.findings(b"Seeds 10--29; masked symbols remain unknown."), [])
        self.assertFalse(scanner.excluded("validation/revision_validation/heldout.csv"))
        self.assertFalse(scanner.excluded(".env.example"))

    def test_local_only_artifacts_are_excluded(self):
        for name in [".env", ".venv/bin/python", "notes_private.txt",
                     "paper/old.tex", "RELEASE_CHECKLIST.md"]:
            with self.subTest(name=name):
                self.assertTrue(scanner.excluded(name))


if __name__ == "__main__":
    unittest.main()
