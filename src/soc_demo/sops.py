"""Load, fingerprint, and resolve synthetic SOP bundles."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .domain import (
    ArtifactRef,
    RequirementKind,
    SchemaError,
    SopBundle,
    SopDocument,
    SopRequirement,
)


class SopLoadError(SchemaError):
    """Raised when an SOP manifest or document cannot be loaded."""

    def __init__(self, message: str, *, path: str = "$", source: str | None = None) -> None:
        self.path = path
        self.source = source
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class ResolvedSopBundle:
    """Contains effective requirements after parent inheritance is applied."""

    bundle: SopBundle
    requirements: tuple[SopRequirement, ...]
    inherited_bundle_refs: tuple[ArtifactRef, ...] = ()
    overridden_requirement_refs: tuple[ArtifactRef, ...] = ()


@dataclass(frozen=True, slots=True)
class SopBundleCatalog:
    """Index versioned SOP bundles by content-addressed reference."""

    bundles: tuple[SopBundle, ...] = ()

    def __post_init__(self) -> None:
        try:
            copied_bundles = tuple(self.bundles)
        except TypeError as error:
            raise SopLoadError("bundles must be iterable") from error
        if any(not isinstance(bundle, SopBundle) for bundle in copied_bundles):
            raise SopLoadError("bundles must contain SopBundle values")
        references = tuple(sop_bundle_ref(bundle) for bundle in copied_bundles)
        if len(references) != len(set(references)):
            raise SopLoadError("SOP bundle references must be unique")
        object.__setattr__(self, "bundles", copied_bundles)

    @property
    def references(self) -> tuple[ArtifactRef, ...]:
        """Return indexed bundle references in catalog order."""
        return tuple(sop_bundle_ref(bundle) for bundle in self.bundles)

    def require(self, reference: ArtifactRef) -> SopBundle:
        """Return the exact bundle identified by a content-addressed reference."""
        if not isinstance(reference, ArtifactRef):
            raise SopLoadError("SOP bundle reference must be an ArtifactRef value")
        for bundle in self.bundles:
            if sop_bundle_ref(bundle) == reference:
                return bundle
        raise SopLoadError(f"SOP bundle {reference.artifact_id} does not exist")

    def resolve(self, reference: ArtifactRef) -> ResolvedSopBundle:
        """Resolve a bundle and its parent requirements from this catalog."""
        return resolve_sop_bundle(self.require(reference), self.as_mapping())

    def as_mapping(self) -> dict[ArtifactRef, SopBundle]:
        """Return the catalog as a reference-to-bundle mapping."""
        return {sop_bundle_ref(bundle): bundle for bundle in self.bundles}


def sop_bundle_ref(bundle: SopBundle) -> ArtifactRef:
    """Return the content-addressed reference for an SOP bundle."""
    if not isinstance(bundle, SopBundle):
        raise TypeError("bundle must be a SopBundle value")
    return ArtifactRef(bundle.bundle_id, bundle.version, bundle.content_hash)


def load_sop_bundle(value: Mapping[str, Any], *, base_path: str | Path | None = None) -> SopBundle:
    """Load an SOP bundle from a manifest mapping."""
    data = _fields(
        value,
        "$",
        {"bundle_id", "version", "root_document_id", "documents", "requirements"},
        {"content_hash", "parent_bundle_ref"},
    )
    root = Path(base_path).resolve() if base_path is not None else None
    documents = tuple(
        _document(item, f"$.documents[{index}]", root)
        for index, item in enumerate(_object_list(data["documents"], "$.documents"))
    )
    requirements = tuple(
        _requirement(item, f"$.requirements[{index}]")
        for index, item in enumerate(_object_list(data["requirements"], "$.requirements"))
    )
    try:
        bundle = SopBundle(
            bundle_id=_string(data["bundle_id"], "$.bundle_id"),
            version=_string(data["version"], "$.version"),
            content_hash="pending",
            root_document_id=_string(data["root_document_id"], "$.root_document_id"),
            documents=documents,
            requirements=requirements,
            parent_bundle_ref=_optional_artifact_ref(
                data.get("parent_bundle_ref"), "$.parent_bundle_ref"
            ),
        )
    except SchemaError as error:
        raise SopLoadError(str(error), source=None) from error

    content_hash = sop_bundle_fingerprint(bundle)
    declared_hash = data.get("content_hash")
    if declared_hash is not None and declared_hash != content_hash:
        raise SopLoadError("$.content_hash does not match the bundle contents")
    return replace(bundle, content_hash=content_hash)


def load_sop_bundle_file(path: str | Path) -> SopBundle:
    """Load an SOP bundle from a JSON manifest file."""
    manifest_path = Path(path)
    try:
        content = manifest_path.read_text(encoding="utf-8")
    except OSError as error:
        raise SopLoadError(f"could not read {manifest_path}", source=str(manifest_path)) from error
    return loads_sop_bundle(
        content,
        source=str(manifest_path),
        base_path=manifest_path.parent,
    )


def loads_sop_bundle(
    text: str,
    *,
    source: str = "<string>",
    base_path: str | Path | None = None,
) -> SopBundle:
    """Load an SOP bundle from a JSON manifest string."""
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError) as error:
        if isinstance(error, json.JSONDecodeError):
            detail = (
                f"at line {error.lineno}, column {error.colno}: {error.msg}"
            )
        else:
            detail = str(error)
        raise SopLoadError(
            f"{source}: could not parse JSON {detail}",
            source=source,
        ) from error
    try:
        return load_sop_bundle(value, base_path=base_path)
    except SopLoadError as error:
        if error.source is None:
            error.source = source
        raise


def sop_bundle_fingerprint(bundle: SopBundle) -> str:
    """Return the SHA-256 fingerprint of an SOP bundle excluding its hash."""
    if not isinstance(bundle, SopBundle):
        raise TypeError("bundle must be a SopBundle value")
    encoded = json.dumps(
        _bundle_payload(bundle),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def sop_requirement_ref(requirement: SopRequirement, bundle: SopBundle) -> ArtifactRef:
    """Return the artifact reference for a requirement in a bundle."""
    if not isinstance(requirement, SopRequirement):
        raise TypeError("requirement must be a SopRequirement value")
    if not isinstance(bundle, SopBundle):
        raise TypeError("bundle must be a SopBundle value")
    encoded = json.dumps(
        _requirement_payload(requirement),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return ArtifactRef(
        requirement.requirement_id,
        bundle.version,
        hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
    )


def resolve_sop_bundle(
    bundle: SopBundle,
    parent_bundles: Mapping[ArtifactRef, SopBundle] | None = None,
) -> ResolvedSopBundle:
    """Resolve effective requirements using an explicit parent bundle catalog."""
    if not isinstance(bundle, SopBundle):
        raise TypeError("bundle must be a SopBundle value")
    catalog = dict(parent_bundles or {})
    return _resolve_sop_bundle(bundle, catalog, ())


def _resolve_sop_bundle(
    bundle: SopBundle,
    catalog: Mapping[ArtifactRef, SopBundle],
    ancestry: tuple[ArtifactRef, ...],
) -> ResolvedSopBundle:
    bundle_ref = sop_bundle_ref(bundle)
    if bundle_ref in ancestry:
        raise SopLoadError("SOP bundle inheritance contains a cycle")
    if bundle.parent_bundle_ref is None:
        inherited_requirements: list[SopRequirement] = []
        inherited_refs: tuple[ArtifactRef, ...] = ()
        inherited_overrides: tuple[ArtifactRef, ...] = ()
        parent_bundle = None
    else:
        parent_bundle = catalog.get(bundle.parent_bundle_ref)
        if parent_bundle is None:
            raise SopLoadError(
                f"parent bundle {bundle.parent_bundle_ref.artifact_id} does not exist"
            )
        parent_result = _resolve_sop_bundle(
            parent_bundle,
            catalog,
            ancestry + (bundle_ref,),
        )
        inherited_requirements = list(parent_result.requirements)
        inherited_refs = parent_result.inherited_bundle_refs + (bundle.parent_bundle_ref,)
        inherited_overrides = parent_result.overridden_requirement_refs

    requirement_positions = {
        requirement.requirement_id: index
        for index, requirement in enumerate(inherited_requirements)
    }
    overridden_refs = list(inherited_overrides)
    for requirement in bundle.requirements:
        if requirement.override_of is None:
            if requirement.requirement_id in requirement_positions:
                raise SopLoadError(
                    f"requirement {requirement.requirement_id} duplicates an inherited requirement"
                )
            requirement_positions[requirement.requirement_id] = len(inherited_requirements)
            inherited_requirements.append(requirement)
            continue

        if parent_bundle is None:
            raise SopLoadError("an override requires a parent bundle")
        if requirement.requirement_id in requirement_positions:
            raise SopLoadError(
                f"requirement {requirement.requirement_id} duplicates an inherited requirement"
            )
        parent_requirement = next(
            (
                candidate
                for candidate in parent_result.requirements
                if sop_requirement_ref(candidate, parent_bundle) == requirement.override_of
            ),
            None,
        )
        if parent_requirement is None:
            raise SopLoadError(
                f"override {requirement.requirement_id} does not reference a requirement "
                "in the parent bundle"
            )
        position = requirement_positions[parent_requirement.requirement_id]
        inherited_requirements[position] = requirement
        requirement_positions.pop(parent_requirement.requirement_id)
        requirement_positions[requirement.requirement_id] = position
        overridden_refs.append(requirement.override_of)

    return ResolvedSopBundle(
        bundle=bundle,
        requirements=tuple(inherited_requirements),
        inherited_bundle_refs=inherited_refs,
        overridden_requirement_refs=tuple(overridden_refs),
    )


def _bundle_payload(bundle: SopBundle) -> dict[str, Any]:
    return {
        "bundle_id": bundle.bundle_id,
        "version": bundle.version,
        "root_document_id": bundle.root_document_id,
        "parent_bundle_ref": _artifact_payload(bundle.parent_bundle_ref),
        "documents": [
            {
                "document_id": document.document_id,
                "title": document.title,
                "version": document.version,
                "content_hash": document.content_hash,
                "content_markdown": document.content_markdown,
                "parent_document_ref": _artifact_payload(document.parent_document_ref),
                "links": [_artifact_payload(link) for link in document.links],
            }
            for document in bundle.documents
        ],
        "requirements": [_requirement_payload(requirement) for requirement in bundle.requirements],
    }


def _requirement_payload(requirement: SopRequirement) -> dict[str, Any]:
    return {
        "requirement_id": requirement.requirement_id,
        "document_id": requirement.document_id,
        "kind": requirement.kind.value,
        "statement": requirement.statement,
        "is_mandatory": requirement.is_mandatory,
        "override_of": _artifact_payload(requirement.override_of),
        "exception_reason": requirement.exception_reason,
    }


def _artifact_payload(reference: ArtifactRef | None) -> dict[str, str] | None:
    if reference is None:
        return None
    return {
        "artifact_id": reference.artifact_id,
        "version": reference.version,
        "content_hash": reference.content_hash,
    }


def _document(value: Any, path: str, base_path: Path | None) -> SopDocument:
    data = _fields(
        value,
        path,
        {"document_id", "title", "version"},
        {"path", "content_markdown", "content_hash", "parent_document_ref", "links"},
    )
    has_path = "path" in data
    has_content = "content_markdown" in data
    if has_path == has_content:
        raise SopLoadError(f"{path} must define exactly one of path or content_markdown")
    if has_path:
        if base_path is None:
            raise SopLoadError(f"{path}.path requires a manifest file base path")
        markdown, content_hash = _read_markdown(data["path"], path, base_path)
    else:
        markdown = _string(data["content_markdown"], f"{path}.content_markdown")
        content_hash = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
    declared_hash = data.get("content_hash")
    if declared_hash is not None and declared_hash != content_hash:
        raise SopLoadError(f"{path}.content_hash does not match the Markdown content")
    try:
        return SopDocument(
            document_id=_string(data["document_id"], f"{path}.document_id"),
            title=_string(data["title"], f"{path}.title"),
            version=_string(data["version"], f"{path}.version"),
            content_hash=content_hash,
            content_markdown=markdown,
            parent_document_ref=_optional_artifact_ref(
                data.get("parent_document_ref"), f"{path}.parent_document_ref"
            ),
            links=tuple(
                _artifact_ref(item, f"{path}.links[{index}]")
                for index, item in enumerate(_object_list(data.get("links", []), f"{path}.links"))
            ),
        )
    except SchemaError as error:
        raise SopLoadError(str(error), path=path) from error


def _requirement(value: Any, path: str) -> SopRequirement:
    data = _fields(
        value,
        path,
        {"requirement_id", "document_id", "kind", "statement"},
        {"is_mandatory", "override_of", "exception_reason"},
    )
    is_mandatory = data.get("is_mandatory", True)
    if not isinstance(is_mandatory, bool):
        raise SopLoadError(f"{path}.is_mandatory must be a boolean")
    try:
        return SopRequirement(
            requirement_id=_string(data["requirement_id"], f"{path}.requirement_id"),
            document_id=_string(data["document_id"], f"{path}.document_id"),
            kind=_enum(data["kind"], RequirementKind, f"{path}.kind"),
            statement=_string(data["statement"], f"{path}.statement"),
            is_mandatory=is_mandatory,
            override_of=_optional_artifact_ref(
                data.get("override_of"), f"{path}.override_of"
            ),
            exception_reason=data.get("exception_reason"),
        )
    except SchemaError as error:
        raise SopLoadError(str(error), path=path) from error


def _read_markdown(value: Any, path: str, base_path: Path) -> tuple[str, str]:
    relative_path = _string(value, f"{path}.path")
    relative = Path(relative_path)
    if relative.is_absolute():
        raise SopLoadError(f"{path}.path must be relative to the manifest")
    candidate = (base_path / relative).resolve()
    if base_path not in candidate.parents and candidate != base_path:
        raise SopLoadError(f"{path}.path must remain under the manifest directory")
    try:
        content = candidate.read_bytes()
    except OSError as error:
        raise SopLoadError(f"{path}.path could not be read", source=str(candidate)) from error
    try:
        markdown = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise SopLoadError(f"{path}.path must be UTF-8 Markdown", source=str(candidate)) from error
    return markdown, hashlib.sha256(content).hexdigest()


def _artifact_ref(value: Any, path: str) -> ArtifactRef:
    data = _fields(value, path, {"artifact_id", "version", "content_hash"}, set())
    try:
        return ArtifactRef(
            _string(data["artifact_id"], f"{path}.artifact_id"),
            _string(data["version"], f"{path}.version"),
            _string(data["content_hash"], f"{path}.content_hash"),
        )
    except SchemaError as error:
        raise SopLoadError(str(error), path=path) from error


def _optional_artifact_ref(value: Any, path: str) -> ArtifactRef | None:
    return None if value is None else _artifact_ref(value, path)


def _fields(
    value: Any,
    path: str,
    required: set[str],
    optional: set[str],
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SopLoadError(f"{path} must be an object")
    missing = sorted(required - set(value))
    if missing:
        raise SopLoadError(f"{path} is missing required fields: {', '.join(missing)}")
    unknown = sorted(set(value) - required - optional)
    if unknown:
        raise SopLoadError(f"{path} has unknown fields: {', '.join(unknown)}")
    return value


def _object_list(value: Any, path: str) -> tuple[Mapping[str, Any], ...]:
    if not isinstance(value, (list, tuple)):
        raise SopLoadError(f"{path} must be an array")
    objects = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise SopLoadError(f"{path}[{index}] must be an object")
        objects.append(item)
    return tuple(objects)


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SopLoadError(f"{path} must be a non-empty string")
    return value


def _enum(value: Any, enum_type: type[Any], path: str) -> Any:
    try:
        return enum_type(value)
    except (TypeError, ValueError) as error:
        allowed = ", ".join(member.value for member in enum_type)
        raise SopLoadError(f"{path} must be one of: {allowed}") from error


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON value: {value}")
