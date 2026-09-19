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
_REQUIREMENT_ID_PATTERN = r"[A-Z][A-Z0-9]*(?:-[A-Z][A-Z0-9]*)*-\d+"
_REQUIREMENT_LIST_PATTERN = re.compile(
    rf"^(?P<marker>\d+\. )\*\*(?P<requirement_id>{_REQUIREMENT_ID_PATTERN}):\*\* "
)
_REQUIREMENT_HEADING_PATTERN = re.compile(
    rf"^(?P<level>#{{1,6}}) +(?P<requirement_id>{_REQUIREMENT_ID_PATTERN}): "
)
_HEADING_PATTERN = re.compile(r"^(#{1,6})(?:[ \t]+|$)")
_FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def load_sop_markdown_bundle(
    root: str | Path,
    *,
    bundle_id: str,
    version: str = "0.1",
    document_paths: tuple[str, ...] | None = None,
    root_document_path: str = "README.md",
) -> SopBundle:
    """Load a selected Markdown hierarchy into one SOP bundle."""
    sop_root = Path(root).resolve()
    if not sop_root.is_dir():
        raise SopLoadError(f"SOP directory does not exist: {sop_root}")

    paths = _markdown_paths(sop_root, document_paths)
    root_path = _resolve_document_path(sop_root, root_document_path, "root_document_path")
    if root_path not in paths:
        raise SopLoadError("SOP root document must be included in the selected documents")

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
    _validate_parent_cycles(documents)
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
    """Load every labeled Markdown requirement using an explicit JSON catalog."""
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
    optional = {"parent_bundle_ref", "documents", "root_document_path"}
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
    has_documents = "documents" in value
    has_root_document_path = "root_document_path" in value
    if has_documents != has_root_document_path:
        raise SopLoadError(
            "SOP manifest documents and root_document_path must be specified together",
            source=str(manifest_path),
        )
    document_paths = (
        _manifest_document_paths(manifest_path.parent, value["documents"])
        if has_documents
        else None
    )
    root_document_path = (
        _manifest_text(value["root_document_path"], "root_document_path")
        if has_root_document_path
        else "README.md"
    )
    base_bundle = load_sop_markdown_bundle(
        manifest_path.parent,
        bundle_id=bundle_id,
        version=version,
        document_paths=document_paths,
        root_document_path=root_document_path,
    )
    documents_by_path = {
        path: next(
            document
            for document in base_bundle.documents
            if document.document_id == _document_id(path, manifest_path.parent)
        )
        for path in _markdown_paths(manifest_path.parent, document_paths)
    }
    definitions = {
        path: _requirement_statements(document.content_markdown, document.document_id)
        for path, document in documents_by_path.items()
    }
    defined_ids: set[str] = set()
    for path, statements in definitions.items():
        duplicates = defined_ids.intersection(statements)
        if duplicates:
            raise SopLoadError(
                f"{path}: requirement IDs are defined in multiple documents: "
                + ", ".join(sorted(duplicates))
            )
        defined_ids.update(statements)
    requirements = tuple(
        _mapped_requirement(
            item,
            index,
            manifest_path.parent,
            documents_by_path,
            definitions,
        )
        for index, item in enumerate(_manifest_list(value["requirements"], "requirements"))
    )
    unmapped_ids = defined_ids - {item["requirement_id"] for item in requirements}
    if unmapped_ids:
        raise SopLoadError(
            "SOP catalog omits labeled requirements: " + ", ".join(sorted(unmapped_ids)),
            source=str(manifest_path),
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


def _markdown_paths(root: Path, document_paths: tuple[str, ...] | None) -> tuple[Path, ...]:
    if document_paths is None:
        paths = tuple(
            sorted(
                (path.resolve() for path in root.rglob("*.md") if path.is_file()),
                key=lambda path: path.relative_to(root).as_posix(),
            )
        )
    else:
        paths = tuple(
            _resolve_document_path(root, relative, f"documents[{index}]")
            for index, relative in enumerate(document_paths)
        )
        if len(set(paths)) != len(paths):
            raise SopLoadError("SOP manifest documents must not contain duplicates")
        for path in paths:
            if not path.is_file():
                raise SopLoadError(f"SOP document does not exist: {path}")
    if not paths:
        raise SopLoadError("SOP bundle must include at least one Markdown document")
    return tuple(sorted(paths, key=lambda path: path.relative_to(root).as_posix()))


def _manifest_document_paths(root: Path, value: object) -> tuple[str, ...]:
    paths = _manifest_list(value, "documents")
    if not paths:
        raise SopLoadError("SOP manifest documents must not be empty")
    return tuple(
        _manifest_text(item, f"documents[{index}]")
        for index, item in enumerate(paths)
    )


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
    definitions: Mapping[Path, Mapping[str, str]],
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
    if requirement_id not in definitions[document_path]:
        raise SopLoadError(
            f"requirement {requirement_id} is not an explicit definition in {document.document_id}"
        )
    statement = value.get("statement")
    if statement is None:
        statement = definitions[document_path][requirement_id]
    if not isinstance(statement, str) or not statement.strip():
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


def _requirement_statements(
    markdown: str,
    document_id: str,
) -> dict[str, str]:
    """Extract labeled heading sections and indented numbered-list contents."""
    lines = markdown.splitlines()
    structural_lines = _structural_lines(lines)
    statements: dict[str, str] = {}
    for start, line in enumerate(structural_lines):
        list_match = _REQUIREMENT_LIST_PATTERN.match(line)
        heading_match = _REQUIREMENT_HEADING_PATTERN.match(line)
        match = list_match or heading_match
        if match is None:
            continue
        requirement_id = match.group("requirement_id")
        if requirement_id in statements:
            raise SopLoadError(
                f"requirement {requirement_id} has multiple definitions in {document_id}"
            )
        statement_lines = [line[list_match.end():]] if list_match else []
        for index in range(start + 1, len(lines)):
            body_line = lines[index]
            if list_match:
                indent = len(list_match.group("marker"))
                if body_line.strip() and not body_line.startswith(" " * indent):
                    break
                statement_lines.append(body_line[indent:])
            else:
                boundary = _HEADING_PATTERN.match(structural_lines[index])
                if boundary and len(boundary.group(1)) <= len(heading_match.group("level")):
                    break
                if _REQUIREMENT_HEADING_PATTERN.match(structural_lines[index]) or (
                    _REQUIREMENT_LIST_PATTERN.match(structural_lines[index])
                ):
                    break
                statement_lines.append(body_line)
        statement = "\n".join(statement_lines).strip()
        if not statement:
            raise SopLoadError(f"requirement {requirement_id} has no statement in {document_id}")
        statements[requirement_id] = statement
    return statements


def _structural_lines(lines: list[str]) -> list[str]:
    """Mask fenced code when locating Markdown declarations."""
    result = []
    fence = ""
    for line in lines:
        match = _FENCE_PATTERN.match(line)
        if fence:
            if match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence):
                if not match.group(2).strip():
                    fence = ""
            result.append("")
        elif match:
            fence = match.group(1)
            result.append("")
        else:
            result.append(line)
    return result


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
    parent_path = _parent_path(path, document.content_markdown, root, documents_by_path)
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
            if target_path.is_file():
                continue
            raise SopLoadError(f"{source} links to a missing Markdown document: {raw_target}")
        if reference not in seen:
            seen.add(reference)
            references.append(reference)
    return tuple(references)


def _parent_path(
    path: Path,
    markdown: str,
    root: Path,
    documents_by_path: dict[Path, SopDocument],
) -> Path | None:
    declarations = [
        line for line in _structural_lines(markdown.splitlines()) if line.startswith("Parent:")
    ]
    if not declarations:
        return None
    if len(declarations) != 1:
        raise SopLoadError(f"{path} must have at most one Parent declaration")
    link = _LINK_PATTERN.match(declarations[0].removeprefix("Parent:").lstrip())
    if link is None:
        raise SopLoadError(f"{path}: Parent must start with a local Markdown link")
    target = urlparse(link.group(1))
    if target.scheme or target.netloc or not target.path or Path(target.path).is_absolute():
        raise SopLoadError(f"{path}: Parent must reference a local Markdown document")
    candidate = (path.parent / unquote(target.path)).resolve()
    if root not in candidate.parents or candidate not in documents_by_path:
        raise SopLoadError(f"{path}: Parent must reference a document in the SOP directory")
    return candidate


def _validate_parent_cycles(documents: tuple[SopDocument, ...]) -> None:
    parents = {
        document.document_id: (
            document.parent_document_ref.artifact_id if document.parent_document_ref else None
        )
        for document in documents
    }
    for document_id in parents:
        ancestry: set[str] = set()
        current = document_id
        while current is not None:
            if current in ancestry:
                raise SopLoadError(f"SOP document parent links contain a cycle at {current}")
            ancestry.add(current)
            current = parents[current]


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
