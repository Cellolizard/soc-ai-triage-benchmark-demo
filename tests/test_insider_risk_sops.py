"""Check inherited controls and export restriction requirements."""

import unittest
from pathlib import Path

from soc_demo.sop_markdown import load_sop_markdown_bundle_file
from soc_demo.sops import resolve_sop_bundle


ROOT = Path(__file__).resolve().parents[1] / "sops/frontier-bank"
MANIFEST = ROOT / "insider-risk-requirements.json"
LEAF_ID = "frontier-bank-insider-risk-02-export-path-restriction"


class InsiderRiskSopsTest(unittest.TestCase):
    def setUp(self):
        self.bundle = load_sop_markdown_bundle_file(MANIFEST)
        self.requirements = {r.requirement_id: r for r in self.bundle.requirements}

    def test_shared_requirements_and_full_parent_documents_remain_unchanged(self):
        parent = load_sop_markdown_bundle_file(
            ROOT / "compromised-cloud-workload-requirements.json"
        )
        shared_ids = {
            "frontier-bank-incident-response", "frontier-bank-response-authority",
            "frontier-bank-operating-model", "frontier-bank-glossary",
        }
        documents = {d.document_id: d for d in self.bundle.documents}
        for document in parent.documents:
            if document.document_id in shared_ids:
                self.assertEqual(documents[document.document_id], document)
        for requirement in parent.requirements:
            if requirement.document_id in shared_ids:
                self.assertEqual(self.requirements[requirement.requirement_id], requirement)
        resolved = resolve_sop_bundle(self.bundle)
        self.assertFalse(resolved.overridden_requirement_refs)
        self.assertTrue(all(r.override_of is None for r in resolved.requirements))

    def test_leaf_inherits_domain_and_all_ider_controls_are_cataloged(self):
        documents = {d.document_id: d for d in self.bundle.documents}
        self.assertEqual(self.bundle.root_document_id, "frontier-bank-insider-risk")
        self.assertEqual(documents[LEAF_ID].parent_document_ref.artifact_id,
                         "frontier-bank-insider-risk")
        self.assertEqual(documents[self.bundle.root_document_id].parent_document_ref.artifact_id,
                         "frontier-bank-incident-response")
        for requirement_id in ("IN-ID-01", "IN-CO-01", "IN-ER-01", "IN-RC-01"):
            self.assertTrue(self.requirements[requirement_id].is_mandatory)
