"""Check DLP evidence boundaries and inherited response authority."""

import unittest
from pathlib import Path

from soc_demo.sop_markdown import load_sop_markdown_bundle_file


SOP_ROOT = Path(__file__).parents[1] / "sops/frontier-bank"
MANIFEST = SOP_ROOT / "dlp-exfiltration-requirements.json"

class DlpSopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_sop_markdown_bundle_file(MANIFEST)

    def test_branch_keeps_parent_authority_and_all_lifecycle_requirements(self):
        documents = {item.document_id: item for item in self.bundle.documents}
        domain = documents["frontier-bank-dlp-exfiltration"]
        leaf = documents["frontier-bank-dlp-exfiltration-blocked-upload"]
        self.assertEqual(domain.parent_document_ref.artifact_id,
                         "frontier-bank-incident-response")
        self.assertEqual(leaf.parent_document_ref.artifact_id, domain.document_id)
        self.assertIn(leaf.document_id, {ref.artifact_id for ref in domain.links})
        requirements = {item.requirement_id: item for item in self.bundle.requirements}
        for requirement_id in ("IR-GOV-02", "IR-GOV-03", "IR-RC-05", "AUTH-02",
                               "AUTH-04", "AUTH-07", "AUTH-08"):
            self.assertIn(requirement_id, requirements)
        for item in self.bundle.requirements:
            self.assertIsNone(item.override_of)
        for phase in ("Identification", "Containment", "Eradication", "Recovery"):
            self.assertIn("## " + phase, domain.content_markdown)

    def test_extracted_requirements_keep_block_and_authorization_limits(self):
        statements = {item.requirement_id: " ".join(item.statement.split())
                      for item in self.bundle.requirements}
        boundaries = {
            "DLP-UP-01": ("user and device", "Windows 11", "Edge", "onboarding"),
            "DLP-UP-02": ("actual enforcement event", "restricted destination",
                          "audit-only", "override"),
            "DLP-ID-03": ("BigQuery", "lineage", "filename alone"),
            "DLP-ID-04": ("ServiceNow", "query", "external transfer"),
            "DLP-UP-04": ("does not prove completed exfiltration", "recipient access",
                          "intent"),
            "DLP-UP-05": ("Do not isolate the host", "separate evidence", "approval"),
            "DLP-UP-06": ("no response mutation", "owner", "review time", "handoff"),
        }
        for requirement_id, phrases in boundaries.items():
            for phrase in phrases:
                with self.subTest(requirement=requirement_id, boundary=phrase):
                    self.assertIn(phrase, statements[requirement_id])


if __name__ == "__main__":
    unittest.main()
