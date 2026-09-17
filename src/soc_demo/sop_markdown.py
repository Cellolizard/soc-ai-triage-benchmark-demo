"""Load a Markdown SOP hierarchy as a versioned document bundle."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from urllib.parse import unquote, urlparse

from .domain import ArtifactRef, SchemaError, SopBundle, SopDocument, to_dict
from .sops import SopLoadError, load_sop_bundle, sop_bundle_fingerprint


_LINK_PATTERN = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_TITLE_PATTERN = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_REQUIREMENT_LIST_PATTERN = re.compile(
    r"^\d+\. \*\*(?P<requirement_id>[A-Z][A-Z0-9]*-[A-Z][A-Z0-9]*-\d+):\*\* "
)
_REQUIREMENT_HEADING_PATTERN = re.compile(
    r"^## (?P<requirement_id>AUTH-\d+): "
)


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

    paths = _markdown_paths(sop_root)
    root_path = sop_root / "README.md"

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


def load_sop_markdown_bundle_file(path: str | Path) -> SopBundle:
    """Load a Markdown SOP bundle and its explicit JSON requirement mappings."""
    manifest_path = Path(path).resolve()
    try:
        content = manifest_path.read_text(encoding="utf-8")
    except OSError as error:
        raise SopLoadError(
            f"could not read {manifest_path}",
            source=str(manifest_path),
        ) from error
    try:
        value = json.loads(
            content,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError) as error:
        raise SopLoadError(
            f"{manifest_path}: could not parse JSON: {error}",
            source=str(manifest_path),
        ) from error
    if not isinstance(value, Mapping):
        raise SopLoadError("SOP manifest must be a JSON object", source=str(manifest_path))

    required = {"bundle_id", "version", "requirements"}
    optional = {"parent_bundle_ref"}
    unknown = set(value) - required - optional
    missing = required - set(value)
    if missing:
        raise SopLoadError(
            "SOP manifest is missing fields: " + ", ".join(sorted(missing)),
            source=str(manifest_path),
        )
    if unknown:
        raise SopLoadError(
            "SOP manifest has unknown fields: " + ", ".join(sorted(unknown)),
            source=str(manifest_path),
        )

    bundle_id = _manifest_text(value["bundle_id"], "bundle_id")
    version = _manifest_text(value["version"], "version")
    base_bundle = load_sop_markdown_bundle(
        manifest_path.parent,
        bundle_id=bundle_id,
        version=version,
    )
    documents_by_path = {
        path: next(
            document
            for document in base_bundle.documents
            if document.document_id == _document_id(path, manifest_path.parent)
        )
        for path in _markdown_paths(manifest_path.parent)
    }
    requirements = tuple(
        _mapped_requirement(
            item,
            index,
            manifest_path.parent,
            documents_by_path,
        )
        for index, item in enumerate(_manifest_list(value["requirements"], "requirements"))
    )
    payload: dict[str, object] = {
        "bundle_id": bundle_id,
        "version": version,
        "root_document_id": base_bundle.root_document_id,
        "documents": [to_dict(document) for document in base_bundle.documents],
        "requirements": requirements,
    }
    if "parent_bundle_ref" in value:
        payload["parent_bundle_ref"] = value["parent_bundle_ref"]
    return load_sop_bundle(payload)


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


def _markdown_paths(root: Path) -> tuple[Path, ...]:
    paths = tuple(
        sorted(
            (path.resolve() for path in root.rglob("*.md") if path.is_file()),
            key=lambda path: path.relative_to(root).as_posix(),
        )
    )
    root_path = root / "README.md"
    if root_path not in paths:
        raise SopLoadError(f"SOP directory must contain {root_path}")
    return paths


def _manifest_text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SopLoadError(f"SOP manifest {name} must be non-empty text")
    return value


def _manifest_list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        raise SopLoadError(f"SOP manifest {name} must be a list")
    return value


def _mapped_requirement(
    value: object,
    index: int,
    root: Path,
    documents_by_path: Mapping[Path, SopDocument],
) -> dict[str, object]:
    path = f"requirements[{index}]"
    if not isinstance(value, Mapping):
        raise SopLoadError(f"{path} must be an object")
    required = {"requirement_id", "document_path", "kind"}
    optional = {"statement", "is_mandatory", "override_of", "exception_reason"}
    unknown = set(value) - required - optional
    missing = required - set(value)
    if missing:
        raise SopLoadError(f"{path} is missing fields: {', '.join(sorted(missing))}")
    if unknown:
        raise SopLoadError(f"{path} has unknown fields: {', '.join(sorted(unknown))}")

    requirement_id = _manifest_text(value["requirement_id"], f"{path}.requirement_id")
    document_path = _resolve_document_path(root, value["document_path"], path)
    document = documents_by_path.get(document_path)
    if document is None:
        raise SopLoadError(
            f"{path}.document_path does not identify a Markdown document"
        )
    statement = value.get("statement")
    if statement is None:
        statement = _extract_requirement_statement(
            document.content_markdown,
            requirement_id,
            document.document_id,
        )
    elif not isinstance(statement, str) or not statement.strip():
        raise SopLoadError(f"{path}.statement must be non-empty text")

    mapped = dict(value)
    mapped.pop("document_path")
    mapped["document_id"] = document.document_id
    mapped["statement"] = statement
    return mapped


def _resolve_document_path(root: Path, value: object, path: str) -> Path:
    relative = _manifest_text(value, f"{path}.document_path")
    candidate = (root / relative).resolve()
    if root not in candidate.parents or candidate.suffix.lower() != ".md":
        raise SopLoadError(f"{path}.document_path must remain under the SOP directory")
    return candidate


def _extract_requirement_statement(
    markdown: str,
    requirement_id: str,
    document_id: str,
) -> str:
    lines = markdown.splitlines()
    start: int | None = None
    for index, line in enumerate(lines):
        if _requirement_id_at_start(line) == requirement_id:
            start = index
            break
    if start is None:
        raise SopLoadError(
            f"requirement {requirement_id} is not an explicit definition in {document_id}"
        )

    first_line = lines[start]
    list_match = _REQUIREMENT_LIST_PATTERN.match(first_line)
    if list_match is not None:
        statement_lines = [first_line[list_match.end():]]
    else:
        heading_match = _REQUIREMENT_HEADING_PATTERN.match(first_line)
        if heading_match is None:
            raise SopLoadError(
                f"requirement {requirement_id} has an unsupported definition in {document_id}"
            )
        statement_lines = []

    for line in lines[start + 1:]:
        if _requirement_id_at_start(line) is not None:
            break
        if line.startswith("## "):
            break
        statement_lines.append(line)
    statement = " ".join(line.strip() for line in statement_lines if line.strip())
    if not statement:
        raise SopLoadError(f"requirement {requirement_id} has no statement in {document_id}")
    return statement


def _requirement_id_at_start(line: str) -> str | None:
    list_match = _REQUIREMENT_LIST_PATTERN.match(line)
    if list_match is not None:
        return list_match.group("requirement_id")
    heading_match = _REQUIREMENT_HEADING_PATTERN.match(line)
    if heading_match is not None:
        return heading_match.group("requirement_id")
    return None


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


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
