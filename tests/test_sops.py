import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from soc_demo.domain import ArtifactRef, RequirementKind, SopBundle, SopDocument, SopRequirement
from soc_demo.sops import (
    SopBundleCatalog,
    SopLoadError,
    load_sop_bundle_file,
    resolve_sop_bundle,
    sop_bundle_ref,
    sop_requirement_ref,
)


class SopTest(unittest.TestCase):
    def test_loads_markdown_documents_and_computes_hashes(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            markdown = "# Phishing response\n\nFollow the approved process.\n"
            (root / "phishing.md").write_text(markdown, encoding="utf-8")
            manifest = {
                "bundle_id": "frontier-sop-phishing",
                "version": "1.0",
                "root_document_id": "sop-phishing",
                "documents": [
                    {
                        "document_id": "sop-phishing",
                        "title": "Phishing response",
                        "version": "1.0",
                        "path": "phishing.md",
                    }
                ],
                "requirements": [
                    {
                        "requirement_id": "req-phishing-evidence",
                        "document_id": "sop-phishing",
                        "kind": "evidence",
                        "statement": "Confirm the URL reputation before proposing containment.",
                    }
                ],
            }
            (root / "bundle.json").write_text(json.dumps(manifest), encoding="utf-8")

            bundle = load_sop_bundle_file(root / "bundle.json")

        self.assertEqual(bundle.documents[0].content_markdown, markdown)
        self.assertEqual(
            bundle.documents[0].content_hash,
            hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
        )
        self.assertEqual(len(bundle.content_hash), 64)

    def test_rejects_markdown_hash_mismatch(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "sop.md").write_text("# SOP\n", encoding="utf-8")
            manifest = {
                "bundle_id": "bundle-1",
                "version": "1.0",
                "root_document_id": "document-1",
                "documents": [
                    {
                        "document_id": "document-1",
                        "title": "SOP",
                        "version": "1.0",
                        "path": "sop.md",
                        "content_hash": "incorrect",
                    }
                ],
                "requirements": [],
            }
            (root / "bundle.json").write_text(json.dumps(manifest), encoding="utf-8")

            with self.assertRaisesRegex(SopLoadError, "content_hash"):
                load_sop_bundle_file(root / "bundle.json")

    def test_resolves_additive_requirements_and_explicit_overrides(self) -> None:
        document = SopDocument("sop-root", "Root SOP", "1.0", "hash-root", "# Root")
        parent_requirement = SopRequirement(
            requirement_id="req-approval",
            document_id=document.document_id,
            kind=RequirementKind.APPROVAL,
            statement="Require Tier 2 approval before containment.",
        )
        parent = SopBundle(
            bundle_id="bundle-parent",
            version="1.0",
            content_hash="hash-parent",
            root_document_id=document.document_id,
            documents=(document,),
            requirements=(parent_requirement,),
        )
        parent_requirement_ref = sop_requirement_ref(parent_requirement, parent)
        child_requirement = SopRequirement(
            requirement_id="req-approval-regulated",
            document_id=document.document_id,
            kind=RequirementKind.APPROVAL,
            statement="Require Tier 3 approval before containment in a regulated enclave.",
            override_of=parent_requirement_ref,
            exception_reason="Frontier Bank requires CISO-delegated approval for this enclave.",
        )
        child = SopBundle(
            bundle_id="bundle-child",
            version="1.0",
            content_hash="hash-child",
            root_document_id=document.document_id,
            documents=(document,),
            requirements=(
                child_requirement,
                SopRequirement(
                    requirement_id="req-audit",
                    document_id=document.document_id,
                    kind=RequirementKind.AUDIT,
                    statement="Record the approval and evidence references.",
                ),
            ),
            parent_bundle_ref=ArtifactRef("bundle-parent", "1.0", "hash-parent"),
        )

        resolved = resolve_sop_bundle(
            child,
            {ArtifactRef("bundle-parent", "1.0", "hash-parent"): parent},
        )

        self.assertEqual(
            tuple(requirement.requirement_id for requirement in resolved.requirements),
            ("req-approval-regulated", "req-audit"),
        )
        self.assertEqual(resolved.overridden_requirement_refs, (parent_requirement_ref,))

    def test_rejects_unknown_parent_requirement_reference(self) -> None:
        document = SopDocument("sop-root", "Root SOP", "1.0", "hash-root", "# Root")
        parent = SopBundle(
            bundle_id="bundle-parent",
            version="1.0",
            content_hash="hash-parent",
            root_document_id=document.document_id,
            documents=(document,),
            requirements=(),
        )
        child = SopBundle(
            bundle_id="bundle-child",
            version="1.0",
            content_hash="hash-child",
            root_document_id=document.document_id,
            documents=(document,),
            requirements=(
                SopRequirement(
                    requirement_id="req-child",
                    document_id=document.document_id,
                    kind=RequirementKind.ACTION,
                    statement="Use the approved response.",
                    override_of=ArtifactRef("req-missing", "1.0", "hash-missing"),
                    exception_reason="The child procedure is more specific.",
                ),
            ),
            parent_bundle_ref=ArtifactRef("bundle-parent", "1.0", "hash-parent"),
        )

        with self.assertRaisesRegex(SopLoadError, "does not reference"):
            resolve_sop_bundle(child, {child.parent_bundle_ref: parent})

    def test_catalog_resolves_exact_bundle_references(self) -> None:
        document = SopDocument("sop-root", "Root SOP", "1.0", "hash-root", "# Root")
        bundle = SopBundle(
            bundle_id="bundle-1",
            version="1.0",
            content_hash="hash-bundle",
            root_document_id=document.document_id,
            documents=(document,),
            requirements=(),
        )
        catalog = SopBundleCatalog((bundle,))
        reference = sop_bundle_ref(bundle)

        self.assertEqual(catalog.references, (reference,))
        self.assertIs(catalog.require(reference), bundle)
        self.assertEqual(catalog.resolve(reference).requirements, ())
        with self.assertRaisesRegex(SopLoadError, "does not exist"):
            catalog.require(ArtifactRef("missing", "1.0", "hash-missing"))


if __name__ == "__main__":
    unittest.main()
