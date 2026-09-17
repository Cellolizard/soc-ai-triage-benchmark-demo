"""Discover and select versioned synthetic scenarios."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .domain import ArtifactRef, Scenario, ScenarioFamily, SchemaError
from .scenarios import ScenarioLoadError, load_scenario_file, scenario_fingerprint
from .sops import SopBundleCatalog, SopLoadError


class ScenarioCorpusError(SchemaError):
    """Raised when a scenario corpus cannot be loaded or selected."""

    def __init__(self, message: str, *, path: str | None = None) -> None:
        self.path = path
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class ScenarioCorpusEntry:
    """Associate a loaded scenario with its source path and artifact reference."""

    path: Path
    scenario: Scenario
    scenario_ref: ArtifactRef

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path):
            raise ScenarioCorpusError("path must be a Path value")
        if not isinstance(self.scenario, Scenario):
            raise ScenarioCorpusError("scenario must be a Scenario value", path=str(self.path))
        if not isinstance(self.scenario_ref, ArtifactRef):
            raise ScenarioCorpusError(
                "scenario_ref must be an ArtifactRef value", path=str(self.path)
            )
        expected_ref = scenario_reference(self.scenario)
        if self.scenario_ref != expected_ref:
            raise ScenarioCorpusError(
                "scenario_ref does not match the loaded scenario", path=str(self.path)
            )


@dataclass(frozen=True, slots=True)
class ScenarioCorpus:
    """Contain deterministically ordered scenario files and selection rules."""

    root: Path
    entries: tuple[ScenarioCorpusEntry, ...]
    require_ground_truth: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.root, Path):
            raise ScenarioCorpusError("root must be a Path value")
        try:
            copied_entries = tuple(self.entries)
        except TypeError as error:
            raise ScenarioCorpusError("entries must be iterable") from error
        if not copied_entries:
            raise ScenarioCorpusError("scenario corpus must contain at least one scenario")
        if any(not isinstance(entry, ScenarioCorpusEntry) for entry in copied_entries):
            raise ScenarioCorpusError("entries must contain ScenarioCorpusEntry values")
        if not isinstance(self.require_ground_truth, bool):
            raise ScenarioCorpusError("require_ground_truth must be a boolean")
        object.__setattr__(self, "entries", copied_entries)

        paths = tuple(entry.path for entry in copied_entries)
        if len(paths) != len(set(paths)):
            raise ScenarioCorpusError("scenario corpus must not repeat source paths")
        keys = tuple(
            (entry.scenario.scenario_id, entry.scenario.version)
            for entry in copied_entries
        )
        if len(keys) != len(set(keys)):
            raise ScenarioCorpusError(
                "scenario corpus must not repeat a scenario ID and version pair"
            )
        if self.require_ground_truth:
            _validate_ground_truth(copied_entries)

    @property
    def scenarios(self) -> tuple[Scenario, ...]:
        """Return scenarios in deterministic source-path order."""
        return tuple(entry.scenario for entry in self.entries)

    @property
    def scenario_refs(self) -> tuple[ArtifactRef, ...]:
        """Return scenario artifact references in corpus order."""
        return tuple(entry.scenario_ref for entry in self.entries)

    def select(
        self,
        *,
        family: ScenarioFamily | str | None = None,
        required_tags: Iterable[str] = (),
        scenario_ids: Iterable[str] = (),
        limit: int | None = None,
        require_ground_truth: bool | None = None,
    ) -> tuple[ScenarioCorpusEntry, ...]:
        """Return matching entries without changing corpus order."""
        selected_family = _scenario_family(family)
        tags = _string_filter(required_tags, "required_tags")
        ids = _string_filter(scenario_ids, "scenario_ids")
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
        ):
            raise ScenarioCorpusError("limit must be a positive integer")
        if require_ground_truth is None:
            require_ground_truth = self.require_ground_truth
        if not isinstance(require_ground_truth, bool):
            raise ScenarioCorpusError("require_ground_truth must be a boolean")

        known_ids = {entry.scenario.scenario_id for entry in self.entries}
        unknown_ids = sorted(set(ids) - known_ids)
        if unknown_ids:
            raise ScenarioCorpusError(
                "scenario_ids are not present in the corpus: " + ", ".join(unknown_ids)
            )

        required_tag_set = set(tags)
        matches = tuple(
            entry
            for entry in self.entries
            if (selected_family is None or entry.scenario.family is selected_family)
            and required_tag_set.issubset(entry.scenario.sampling_tags)
            and (not ids or entry.scenario.scenario_id in ids)
        )
        if not matches:
            raise ScenarioCorpusError("scenario selection returned no scenarios")
        selected = matches if limit is None else matches[:limit]
        if require_ground_truth:
            _validate_ground_truth(selected)
        return selected


def load_scenario_corpus(
    root: str | Path,
    *,
    require_ground_truth: bool = True,
    sop_catalog: SopBundleCatalog | None = None,
) -> ScenarioCorpus:
    """Load all JSON scenarios below a directory in deterministic order."""
    corpus_root = Path(root)
    if not corpus_root.is_dir():
        raise ScenarioCorpusError(f"scenario corpus directory does not exist: {corpus_root}")
    if not isinstance(require_ground_truth, bool):
        raise ScenarioCorpusError("require_ground_truth must be a boolean")
    if sop_catalog is not None and not isinstance(sop_catalog, SopBundleCatalog):
        raise ScenarioCorpusError("sop_catalog must be a SopBundleCatalog value")

    paths = tuple(
        sorted(
            (path for path in corpus_root.rglob("*.json") if path.is_file()),
            key=lambda path: path.relative_to(corpus_root).as_posix(),
        )
    )
    if not paths:
        raise ScenarioCorpusError(f"scenario corpus contains no JSON files: {corpus_root}")

    entries: list[ScenarioCorpusEntry] = []
    for path in paths:
        try:
            scenario = load_scenario_file(path)
        except (OSError, ScenarioLoadError) as error:
            raise ScenarioCorpusError(f"{path}: {error}", path=str(path)) from error
        entries.append(
            ScenarioCorpusEntry(
                path=path,
                scenario=scenario,
                scenario_ref=scenario_reference(scenario),
            )
        )
    try:
        corpus = ScenarioCorpus(corpus_root, tuple(entries), require_ground_truth)
    except ScenarioCorpusError:
        raise
    except SchemaError as error:
        raise ScenarioCorpusError(str(error), path=str(corpus_root)) from error
    if sop_catalog is not None:
        _validate_sop_references(corpus.entries, sop_catalog)
    return corpus


def scenario_reference(scenario: Scenario) -> ArtifactRef:
    """Return the content-addressed artifact reference for a scenario."""
    if not isinstance(scenario, Scenario):
        raise ScenarioCorpusError("scenario must be a Scenario value")
    return ArtifactRef(
        artifact_id=scenario.scenario_id,
        version=scenario.version,
        content_hash=scenario_fingerprint(scenario),
    )


def _scenario_family(value: ScenarioFamily | str | None) -> ScenarioFamily | None:
    if value is None:
        return None
    if isinstance(value, ScenarioFamily):
        return value
    try:
        return ScenarioFamily(value)
    except (TypeError, ValueError) as error:
        raise ScenarioCorpusError(f"unsupported scenario family: {value!r}") from error


def _string_filter(values: Iterable[str], name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ScenarioCorpusError(f"{name} must be an iterable of strings")
    try:
        copied = tuple(values)
    except TypeError as error:
        raise ScenarioCorpusError(f"{name} must be an iterable of strings") from error
    if any(not isinstance(value, str) or not value.strip() for value in copied):
        raise ScenarioCorpusError(f"{name} must contain non-empty strings")
    if len(copied) != len(set(copied)):
        raise ScenarioCorpusError(f"{name} must not contain duplicate values")
    return copied


def _validate_ground_truth(entries: Iterable[ScenarioCorpusEntry]) -> None:
    missing = tuple(
        entry.path for entry in entries if entry.scenario.ground_truth is None
    )
    if missing:
        paths = ", ".join(str(path) for path in missing)
        raise ScenarioCorpusError("selected scenarios require ground_truth: " + paths)


def _validate_sop_references(
    entries: Iterable[ScenarioCorpusEntry],
    sop_catalog: SopBundleCatalog,
) -> None:
    for entry in entries:
        try:
            sop_catalog.require(entry.scenario.sop_bundle_ref)
        except SopLoadError as error:
            raise ScenarioCorpusError(
                f"{entry.path}: {error}",
                path=str(entry.path),
            ) from error
