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
