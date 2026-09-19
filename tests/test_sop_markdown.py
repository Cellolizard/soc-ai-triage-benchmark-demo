import json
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
            document_paths=(
                "README.md", "glossary.md", "incident-response.md",
                "operating-model.md", "phishing/README.md",
                "phishing/credential-compromise.md", "phishing/malware-delivery.md",
                "phishing/payment-fraud.md", "response-authority.md",
            ),
        )

        documents = {document.document_id: document for document in bundle.documents}
        self.assertEqual(len(documents), 9)
        self.assertEqual(bundle.root_document_id, "frontier-bank")
        self.assertEqual(bundle.requirements, ())
        self.assertEqual(bundle.content_hash, sop_bundle_fingerprint(bundle))
        self.assertIsNone(documents["frontier-bank-incident-response"].parent_document_ref)
        self.assertEqual(
            documents["frontier-bank-phishing"].parent_document_ref,
            ArtifactRef(
                "frontier-bank-incident-response",
                "0.1",
                documents["frontier-bank-incident-response"].content_hash,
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

    def test_allows_links_to_existing_documents_outside_the_selected_bundle(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text(
                "# Shared response\n\n[Endpoint branch](endpoint/README.md)\n",
                encoding="utf-8",
            )
            (root / "endpoint").mkdir()
            (root / "endpoint/README.md").write_text(
                "# Endpoint response\n", encoding="utf-8",
            )
            manifest = root / "requirements.json"
            manifest.write_text(json.dumps({
                "bundle_id": "shared-sop",
                "version": "1",
                "root_document_path": "README.md",
                "documents": ["README.md"],
                "requirements": [],
            }), encoding="utf-8")

            bundle = load_sop_markdown_bundle_file(manifest)

        self.assertEqual(len(bundle.documents), 1)
        self.assertIn("[Endpoint branch](endpoint/README.md)",
                      bundle.documents[0].content_markdown)
        self.assertEqual(bundle.documents[0].links, ())

    def test_loads_explicit_requirement_catalog(self) -> None:
        bundle = load_sop_markdown_bundle_file(SOP_ROOT / "requirements.json")

        requirements = {
            requirement.requirement_id: requirement for requirement in bundle.requirements
        }
        self.assertEqual(len(requirements), 91)
        self.assertEqual(bundle.content_hash, sop_bundle_fingerprint(bundle))
        for requirement_id, kind in (
            ("IR-GOV-01", RequirementKind.APPLICABILITY),
            ("IR-GOV-02", RequirementKind.EVIDENCE),
            ("IR-GOV-03", RequirementKind.APPROVAL),
        ):
            self.assertEqual(
                requirements[requirement_id].document_id, "frontier-bank-incident-response"
            )
            self.assertEqual(requirements[requirement_id].kind, kind)
        for requirement in requirements.values():
            self.assertNotIn("Exit condition:", requirement.statement)
        incident = next(
            document for document in bundle.documents
            if document.document_id == "frontier-bank-incident-response"
        )
        self.assertIn("Exit condition:", incident.content_markdown)

    def test_explicit_manifest_documents_exclude_unrelated_procedures(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text(
                "# Response\n\n[Shared](shared.md)\n", encoding="utf-8"
            )
            (root / "shared.md").write_text("# Shared\n", encoding="utf-8")
            manifest = root / "requirements.json"
            manifest.write_text(json.dumps({
                "bundle_id": "test-sop",
                "version": "1",
                "root_document_path": "README.md",
                "documents": ["README.md", "shared.md"],
                "requirements": [],
            }), encoding="utf-8")

            initial = load_sop_markdown_bundle_file(manifest)
            (root / "endpoint-malware.md").write_text(
                "# Endpoint malware\n\nNew procedure.\n", encoding="utf-8"
            )
            updated = load_sop_markdown_bundle_file(manifest)

        self.assertEqual(
            [document.title for document in initial.documents],
            ["Response", "Shared"],
        )
        self.assertEqual(
            [document.content_hash for document in initial.documents],
            [document.content_hash for document in updated.documents],
        )
        self.assertEqual(initial.content_hash, updated.content_hash)

    def test_extracts_definition_bodies_without_adjacent_policy_text(self) -> None:
        markdown = """# Response

```markdown
### IR-GOV-01: Example only

Not a requirement definition.
```

### IR-GOV-01: Evidence handling

Preserve the original.

#### Details

Record its source.

### IR-GOV-02: Access

Use authorized access.

## AUTH-01: Approval

| Action | Authority |
| --- | --- |
| Isolate | Tier 2 |

- Record approval.
- Verify the target.

## Identification

1. **IR-ID-01:** Record the report.
   Preserve the timestamp.

   Record unavailable evidence.
2. **IR-ID-02:** Assign the investigation.
   Name an owner.

Exit condition: The investigation has an owner.

| Route | Owner |
| --- | --- |
| Uncertain | Tier 2 |

## References

Supporting guidance.
"""
        expected = {
            "IR-GOV-01": "Preserve the original.\n\n#### Details\n\nRecord its source.",
            "IR-GOV-02": "Use authorized access.",
            "AUTH-01": (
                "| Action | Authority |\n| --- | --- |\n| Isolate | Tier 2 |\n\n"
                "- Record approval.\n- Verify the target."
            ),
            "IR-ID-01": (
                "Record the report.\nPreserve the timestamp.\n\nRecord unavailable evidence."
            ),
            "IR-ID-02": "Assign the investigation.\nName an owner.",
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "README.md").write_text(markdown, encoding="utf-8")
            manifest = root / "requirements.json"
            manifest.write_text(json.dumps({
                "bundle_id": "test-sop", "version": "1",
                "requirements": [
                    {"requirement_id": key, "document_path": "README.md", "kind": "evidence"}
                    for key in expected
                ],
            }), encoding="utf-8")

            bundle = load_sop_markdown_bundle_file(manifest)

        self.assertEqual(
            {item.requirement_id: item.statement for item in bundle.requirements}, expected
        )

    def test_rejects_omitted_ambiguous_or_invented_requirement_definitions(self) -> None:
        definition = "# Response\n\n### IR-GOV-01: Ownership\n\nAssign an owner.\n"
        mapping = {
            "requirement_id": "IR-GOV-01", "document_path": "README.md", "kind": "audit",
        }
        cases = (
            (definition, [], "omits labeled requirements: IR-GOV-01"),
            (definition + "\n### IR-GOV-01: Duplicate\n\nOther rule.\n", [mapping],
             "multiple definitions"),
            (definition, [{**mapping, "requirement_id": "IR-GOV-99", "statement": "Invented."}],
             "not an explicit definition"),
        )
        for markdown, requirements, error in cases:
            with self.subTest(error=error), TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "README.md").write_text(markdown, encoding="utf-8")
                manifest = root / "requirements.json"
                manifest.write_text(json.dumps({
                    "bundle_id": "test-sop", "version": "1", "requirements": requirements,
                }), encoding="utf-8")

                with self.assertRaisesRegex(SopLoadError, error):
                    load_sop_markdown_bundle_file(manifest)

    def test_rejects_invalid_parent_links_and_cycles(self) -> None:
        for target, error in (
            ("https://example.invalid/parent.md", "local Markdown"),
            ("missing.md", "document in the SOP directory"),
            ("README.md", "cycle"),
            ("child.md", "cycle"),
        ):
            with self.subTest(target=target), TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "README.md").write_text(
                    f"# Root\n\nParent: [Parent]({target}).\n", encoding="utf-8",
                )
                (root / "child.md").write_text(
                    "# Child\n\nParent: [Root](README.md).\n", encoding="utf-8",
                )

                with self.assertRaisesRegex(SopLoadError, error):
                    load_sop_markdown_bundle(root, bundle_id="test-sop")


if __name__ == "__main__":
    unittest.main()
