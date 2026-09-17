"""Load a Markdown SOP hierarchy as a versioned document bundle."""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from pathlib import Path
from urllib.parse import unquote, urlparse

from .domain import ArtifactRef, SchemaError, SopBundle, SopDocument
from .sops import SopLoadError, sop_bundle_fingerprint


_LINK_PATTERN = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_TITLE_PATTERN = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


def load_sop_markdown_bundle(
    root: str | Path,
    *,
    bundle_id: str,
    version: str = "0.1",
) -> SopBundle:
    """Load Markdown documents below a directory into one SOP bundle."""
    sop_root = Path(root).resolve()
    if not sop_root.is_dir():
        raise SopLoadError(f"SOP directory does not exist: {sop_root}")

    paths = tuple(
        sorted(
            (path.resolve() for path in sop_root.rglob("*.md") if path.is_file()),
            key=lambda path: path.relative_to(sop_root).as_posix(),
        )
    )
    root_path = sop_root / "README.md"
    if root_path not in paths:
        raise SopLoadError(f"SOP directory must contain {root_path}")
    if not paths:
        raise SopLoadError(f"SOP directory contains no Markdown documents: {sop_root}")

    documents_by_path = {
        path: _read_document(path, sop_root, version) for path in paths
    }
    refs_by_path = {
        path: _document_ref(document) for path, document in documents_by_path.items()
    }
    documents = tuple(
        _complete_document(
            path,
            document,
            sop_root,
            documents_by_path,
            refs_by_path,
        )
        for path, document in documents_by_path.items()
    )
    try:
        bundle = SopBundle(
            bundle_id=bundle_id,
            version=version,
            content_hash="pending",
            root_document_id=documents_by_path[root_path].document_id,
            documents=documents,
            requirements=(),
        )
    except SchemaError as error:
        raise SopLoadError(str(error), source=str(sop_root)) from error
    return replace(bundle, content_hash=sop_bundle_fingerprint(bundle))


def _read_document(path: Path, root: Path, version: str) -> SopDocument:
    try:
        content = path.read_bytes()
    except OSError as error:
        raise SopLoadError(f"could not read {path}", source=str(path)) from error
    try:
        markdown = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise SopLoadError(f"{path} must be UTF-8 Markdown", source=str(path)) from error
    title_match = _TITLE_PATTERN.search(markdown)
    if title_match is None:
        raise SopLoadError(f"{path} must contain a level-one Markdown heading")
    try:
        return SopDocument(
            document_id=_document_id(path, root),
            title=title_match.group(1),
            version=version,
            content_hash=hashlib.sha256(content).hexdigest(),
            content_markdown=markdown,
        )
    except SchemaError as error:
        raise SopLoadError(str(error), source=str(path)) from error


def _complete_document(
    path: Path,
    document: SopDocument,
    root: Path,
    documents_by_path: dict[Path, SopDocument],
    refs_by_path: dict[Path, ArtifactRef],
) -> SopDocument:
    parent_path = _parent_path(path, root, documents_by_path)
    parent_ref = refs_by_path[parent_path] if parent_path is not None else None
    links = tuple(
        _linked_refs(path, document.content_markdown, root, refs_by_path)
    )
    return replace(document, parent_document_ref=parent_ref, links=links)


def _linked_refs(
    source: Path,
    markdown: str,
    root: Path,
    refs_by_path: dict[Path, ArtifactRef],
) -> tuple[ArtifactRef, ...]:
    references: list[ArtifactRef] = []
    seen: set[ArtifactRef] = set()
    for raw_target in _LINK_PATTERN.findall(markdown):
        target = unquote(raw_target.strip().split("#", 1)[0])
        parsed = urlparse(target)
        if not target or parsed.scheme or parsed.netloc:
            continue
        target_path = (source.parent / target).resolve()
        if root not in target_path.parents and target_path != root:
            raise SopLoadError(f"{source} links outside the SOP directory: {raw_target}")
        if target_path.suffix.lower() != ".md":
            continue
        reference = refs_by_path.get(target_path)
        if reference is None:
            raise SopLoadError(f"{source} links to a missing Markdown document: {raw_target}")
        if reference not in seen:
            seen.add(reference)
            references.append(reference)
    return tuple(references)


def _parent_path(
    path: Path,
    root: Path,
    documents_by_path: dict[Path, SopDocument],
) -> Path | None:
    root_path = root / "README.md"
    if path == root_path:
        return None
    candidate_directory = path.parent.parent if path.name == "README.md" else path.parent
    while root in candidate_directory.parents or candidate_directory == root:
        candidate = candidate_directory / "README.md"
        if candidate in documents_by_path:
            return candidate
        if candidate_directory == root:
            break
        candidate_directory = candidate_directory.parent
    return root_path if root_path in documents_by_path else None


def _document_id(path: Path, root: Path) -> str:
    relative = path.relative_to(root).with_suffix("")
    parts = (root.name, *relative.parts)
    if parts[-1].lower() == "readme":
        parts = parts[:-1]
    return "-".join(_identifier_part(part) for part in parts)


def _identifier_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-").lower()


def _document_ref(document: SopDocument) -> ArtifactRef:
    return ArtifactRef(document.document_id, document.version, document.content_hash)
