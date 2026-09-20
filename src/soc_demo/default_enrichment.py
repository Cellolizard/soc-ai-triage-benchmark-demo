"""Plan default enrichment from normalized case entities."""

from __future__ import annotations

from ipaddress import ip_address
from urllib.parse import urlsplit

from .domain import Case, EntityType
from .enrichment_plan import EnrichmentStep
from .errors import WorkflowError
from .lookup_catalog import enrichment_step


DEFAULT_ENRICHMENT_VERSION = "default-enrichment-v2"
_ENTITY_LOOKUPS = {
    EntityType.CLOUD_RESOURCE: "lookup_cloud_resource_context",
    EntityType.FILE_HASH: "lookup_file_reputation",
    EntityType.HOST: "lookup_host_context",
    EntityType.USER: "lookup_identity_context",
}


class DefaultEnrichmentPlanner:
    """Select the same initial lookups for matching entity types in any case.

    Planning uses normalized entities only, not alert classifications, entity
    labels, fixture availability, or expert judgments. Duplicate lookup targets
    share one step. Supplier, payment, and cloud-audit lookups are not defaults.
    Google Cloud resource context is selected for cloud resource entities.
    """

    version = DEFAULT_ENRICHMENT_VERSION

    def plan(self, case: Case) -> tuple[EnrichmentStep, ...]:
        """Return steps ordered by lookup name and target.

        URL lookups preserve the normalized URL and also check its hostname.
        Email addresses contribute their domain. IP literals use IP reputation,
        including literals found in URL hosts and bracketed email domains.
        Malformed supported observables raise WorkflowError before execution.
        """
        if not isinstance(case, Case):
            raise WorkflowError("case must be a Case value")
        selected: set[tuple[str, str]] = set()
        for entity in case.entities:
            target = entity.normalized_value
            if entity.entity_type in _ENTITY_LOOKUPS:
                selected.add((_ENTITY_LOOKUPS[entity.entity_type], target))
            elif entity.entity_type is EntityType.IP_ADDRESS:
                try:
                    selected.add(("lookup_ip_reputation", str(ip_address(target))))
                except ValueError as error:
                    raise WorkflowError("normalized IP address is invalid") from error
            elif entity.entity_type is EntityType.URL:
                if any(character.isspace() or not character.isprintable() for character in target):
                    raise WorkflowError("normalized URL must not contain whitespace or controls")
                try:
                    url = urlsplit(target)
                    if url.scheme not in {"http", "https"} or not url.hostname:
                        raise ValueError("missing HTTP scheme or hostname")
                    hostname = url.hostname
                    _ = url.port
                except ValueError as error:
                    raise WorkflowError(
                        "normalized URL must be a valid HTTP or HTTPS URL"
                    ) from error
                selected.add(("lookup_url_reputation", target))
                selected.add(_hostname_lookup(hostname))
            elif entity.entity_type is EntityType.EMAIL_ADDRESS:
                local, separator, domain = target.rpartition("@")
                if (
                    not separator or not local or "@" in local
                    or any(character.isspace() or not character.isprintable()
                           for character in target)
                ):
                    raise WorkflowError("normalized email address must contain one address")
                selected.add(_hostname_lookup(domain))
        return tuple(enrichment_step(name, target) for name, target in sorted(selected))


def _hostname_lookup(hostname: str) -> tuple[str, str]:
    candidate = hostname.lower().removesuffix(".")
    if candidate.startswith("[") and candidate.endswith("]"):
        candidate = candidate[1:-1]
    try:
        return "lookup_ip_reputation", str(ip_address(candidate))
    except ValueError:
        pass
    if (
        not candidate
        or any(character.isspace() or not character.isprintable()
               or character in "/:@[]?#\\<>" for character in candidate)
        or any(not label for label in candidate.split("."))
    ):
        raise WorkflowError("normalized observable contains an invalid hostname")
    return "lookup_domain_reputation", candidate
