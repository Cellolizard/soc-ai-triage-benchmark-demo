import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from soc_demo.domain import ArtifactRef, RequirementKind
from soc_demo.sop_markdown import (
    load_sop_markdown_bundle,
    load_sop_markdown_bundle_file,
)
from soc_demo.sops import SopLoadError, sop_bundle_fingerprint


SOP_ROOT = Path(__file__).parents[1] / "sops" / "frontier-bank"


class SopMarkdownTest(unittest.TestCase):
    def test_loads_hierarchy_with_parent_and_link_references(self) -> None:
        bundle = load_sop_markdown_bundle(
            SOP_ROOT,
            bundle_id="frontier-bank-sop",
        )

        documents = {document.document_id: document for document in bundle.documents}
        self.assertEqual(len(documents), 9)
        self.assertEqual(bundle.root_document_id, "frontier-bank")
        self.assertEqual(bundle.requirements, ())
        self.assertEqual(bundle.content_hash, sop_bundle_fingerprint(bundle))
        self.assertEqual(
            documents["frontier-bank-phishing"].parent_document_ref,
            ArtifactRef(
                "frontier-bank",
                "0.1",
                documents["frontier-bank"].content_hash,
            ),
        )
        self.assertEqual(
            documents["frontier-bank-phishing-credential-compromise"].parent_document_ref,
            ArtifactRef(
                "frontier-bank-phishing",
                "0.1",
                documents["frontier-bank-phishing"].content_hash,
            ),
        )
        self.assertIn(
            ArtifactRef(
                "frontier-bank-phishing",
                "0.1",
                documents["frontier-bank-phishing"].content_hash,
            ),
            documents["frontier-bank"].links,
        )

    def test_rejects_missing_local_markdown_link(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text(
                "# Response procedures\n\n[Missing](missing.md)\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(SopLoadError, "missing Markdown"):
                load_sop_markdown_bundle(root, bundle_id="test-sop")

    def test_loads_explicit_requirement_catalog(self) -> None:
        bundle = load_sop_markdown_bundle_file(SOP_ROOT / "requirements.json")

        requirements = {
            requirement.requirement_id: requirement for requirement in bundle.requirements
        }
        self.assertEqual(len(requirements), 88)
        self.assertEqual(bundle.content_hash, sop_bundle_fingerprint(bundle))
        self.assertEqual(requirements["IR-ID-05"].kind, RequirementKind.STOP_CONDITION)
        self.assertEqual(requirements["AUTH-03"].kind, RequirementKind.APPROVAL)
        self.assertTrue(requirements["PH-ID-07"].statement.startswith("Select every applicable"))
        self.assertTrue(all(requirement.statement for requirement in requirements.values()))


if __name__ == "__main__":
    unittest.main()
