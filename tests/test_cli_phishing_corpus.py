"""Verify the corpus CLI saves reproducible paired runs."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from soc_demo.cli import main
from soc_demo.domain import ExperimentArm
from soc_demo.sqlite_runs import SqliteRunStore


ROOT = Path(__file__).parents[1]
PROFILE_PATH = ROOT / "profiles/frontier-bank/phishing-mock-v1.json"


class PhishingCorpusCliTest(unittest.TestCase):
    def test_command_saves_all_arms_and_pairs_the_selected_case(self):
        with TemporaryDirectory() as directory:
            database = Path(directory) / "runs.sqlite3"
            output = io.StringIO()

            with redirect_stdout(output):
                result = main([
                    "phishing-corpus",
                    "--profile", str(PROFILE_PATH),
                    "--database", str(database),
                    "--scenario", "frontier-phishing-malware-001",
                ])

            report = json.loads(output.getvalue())
            self.assertEqual(result, 0)
            self.assertTrue(report["saved"])
            self.assertEqual(report["run_count"], len(ExperimentArm))
            self.assertEqual(report["comparison"]["pair_count"], 1)
            self.assertTrue(database.is_file())
            with SqliteRunStore(database, read_only=True) as store:
                summaries = store.list_runs()
                self.assertEqual({item.arm for item in summaries}, set(ExperimentArm))
                llm_summary = next(
                    item for item in summaries if item.arm is ExperimentArm.LLM_ONLY
                )
                snapshot = store.get(llm_summary.run_id)
                self.assertTrue(snapshot.to_dict()["investigation_config"]["mcp_tool_definitions"])


if __name__ == "__main__":
    unittest.main()
