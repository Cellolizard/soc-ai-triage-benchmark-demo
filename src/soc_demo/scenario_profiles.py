"""Dispatch corpus profiles to their scenario-family loaders."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .corpus_profile import CorpusExperimentProfile
from .cloud_workload_profile import load_cloud_workload_experiment_profile
from .domain import ScenarioFamily
from .data_handling_profile import load_data_handling_experiment_profile
from .errors import WorkflowError
from .endpoint_malware_profile import load_endpoint_malware_experiment_profile
from .phishing_profile import load_phishing_experiment_profile


def load_corpus_profile(path: str | Path) -> CorpusExperimentProfile:
    """Load a corpus profile using its declared scenario family.

    Profiles before schema version 5 default to phishing for compatibility.
    """
    profile_path = Path(path).resolve()
    try:
        document = json.loads(
            profile_path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (OSError, ValueError) as error:
        raise WorkflowError("cannot load corpus profile") from error
    if not isinstance(document, Mapping):
        raise WorkflowError("corpus profile must be a JSON object")
    schema_version = document.get("schema_version")
    if type(schema_version) is not int:
        raise WorkflowError("corpus profile must declare an integer schema_version")
    family_value = document.get("scenario_family")
    if family_value is None:
        if schema_version >= 5:
            raise WorkflowError("corpus profile schema version 5 requires scenario_family")
        family = ScenarioFamily.PHISHING
    else:
        try:
            family = ScenarioFamily(family_value)
        except (TypeError, ValueError) as error:
            raise WorkflowError("corpus profile has an unsupported scenario_family") from error
    if family is ScenarioFamily.PHISHING:
        return load_phishing_experiment_profile(profile_path)
    if family is ScenarioFamily.ENDPOINT_MALWARE:
        return load_endpoint_malware_experiment_profile(profile_path)
    if family is ScenarioFamily.COMPROMISED_CLOUD_WORKLOAD:
        return load_cloud_workload_experiment_profile(profile_path)
    if family in {ScenarioFamily.INSIDER_RISK, ScenarioFamily.DLP_EXFILTRATION}:
        return load_data_handling_experiment_profile(profile_path)
    raise WorkflowError(f"no loader is registered for {family.value}")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("corpus profile must not contain duplicate keys")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"corpus profile contains invalid value: {value}")
