"""Map synthetic SOC lookups to API steps and model-directed tools."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .enrichment_plan import EnrichmentStep
from .errors import WorkflowError
from .mcp import McpToolDefinition


LOOKUP_CATALOG_VERSION = "soc-lookup-catalog-v5"


@dataclass(frozen=True, slots=True)
class _Lookup:
    name: str
    provider: str
    operation: str
    description: str
    target_description: str


_LOOKUPS = (
    _Lookup(
        "lookup_url_reputation", "Google Threat Intelligence", "url_lookup",
        "Look up threat intelligence for a URL.", "The complete URL to investigate.",
    ),
    _Lookup(
        "lookup_domain_reputation", "Google Threat Intelligence", "domain_lookup",
        "Look up threat intelligence for a domain.", "The domain name to investigate.",
    ),
    _Lookup(
        "lookup_ip_reputation", "Google Threat Intelligence", "ip_lookup",
        "Look up threat intelligence for an IP address.", "The IP address to investigate.",
    ),
    _Lookup(
        "lookup_file_reputation", "VirusTotal", "file_hash_lookup",
        "Look up threat intelligence for a file hash.", "The file hash to investigate.",
    ),
    _Lookup(
        "lookup_host_context", "CrowdStrike", "host_lookup",
        "Look up endpoint context for a host.", "The host ID to investigate.",
    ),
    _Lookup(
        "lookup_asset_record", "ServiceNow CMDB", "configuration_item_lookup",
        "Look up a host's authoritative configuration item, accountable owner, and protection classification.",
        "The exact host ID to map to one current configuration item.",
    ),
    _Lookup(
        "lookup_identity_context", "Frontier Identity Directory", "user_lookup",
        "Look up identity context for a workforce user.", "The workforce user ID to investigate.",
    ),
    _Lookup(
        "lookup_mailbox_profile", "Frontier Messaging Directory", "mailbox_profile_lookup",
        "Look up mailbox type, VIP status, handling restrictions, and accountable owner.",
        "The exact recipient or mailbox identifier observed in the message event.",
    ),
    _Lookup(
        "lookup_message_containment_scope", "Frontier Messaging Directory",
        "message_containment_scope_lookup",
        "Preview exact message-recipient matches and check preservation and restoration records.",
        "The exact message ID to preview in the messaging system.",
    ),
    _Lookup(
        "lookup_supplier_context", "Frontier Procurement Directory", "supplier_lookup",
        "Look up a supplier's business relationship and verification records.",
        "The supplier domain name to investigate.",
    ),
    _Lookup(
        "lookup_payment_context", "Frontier Treasury System", "payment_lookup",
        "Look up the status of a payment without modifying it.",
        "The payment ID to investigate.",
    ),
    _Lookup(
        "lookup_cloud_resource_context", "Google Cloud", "resource_lookup",
        "Look up context for an exact Google Cloud resource.",
        "The canonical resource name to investigate.",
    ),
    _Lookup(
        "lookup_cloud_instance_context", "Google Cloud", "instance_lookup",
        "Look up current state for an exact Compute Engine instance.",
        "The Compute Engine REST path or Cloud Asset full resource name.",
    ),
    _Lookup(
        "lookup_cloud_network_policy", "Google Cloud", "network_policy_lookup",
        "Look up effective network policy coverage for an exact Compute Engine instance.",
        "The Compute Engine REST path or Cloud Asset full resource name.",
    ),
    _Lookup(
        "lookup_cloud_activity", "Google Cloud", "audit_log_lookup",
        "Look up cloud audit activity for a principal.", "The principal ID to investigate.",
    ),
    _Lookup(
        'lookup_data_profile', 'Google Sensitive Data Protection', 'data_profile_lookup',
        'Look up the classification profile for an exact dataset.', 'The full dataset resource name.',
    ),
    _Lookup(
        'lookup_change_record', 'ServiceNow', 'change_record_lookup',
        'Look up an attributable change record and its approved action scope.', 'The change record ID.',
    ),
    _Lookup(
        'lookup_export_scope', 'Frontier Data Access Registry', 'export_scope_lookup',
        'Look up the current exact export permission, owner, and preservation records.', 'The bank-controlled staging bucket URI.',
    ),
    _Lookup(
        'lookup_dlp_activity', 'Microsoft Purview Endpoint DLP', 'dlp_activity_lookup',
        'Look up enforcement and policy scope for one endpoint upload attempt.', 'The exact attempt ID from the alert.',
    ),
    _Lookup(
        'lookup_file_lineage', 'Frontier File Registry', 'file_lineage_lookup',
        'Look up an attributable file-to-dataset lineage record.', 'The exact file SHA-256 hash.',
    ),
)


def mcp_tools() -> tuple[McpToolDefinition, ...]:
    """Return the same read-only tool catalog for every case.

    Declarations contain no fixture targets, responses, or expert labels. Each
    call returns independent parameter dictionaries.
    """
    return tuple(
        McpToolDefinition(
            name=lookup.name,
            description=lookup.description,
            parameters={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string", "minLength": 1,
                        "description": lookup.target_description,
                    },
                },
                "required": ["target"],
                "additionalProperties": False,
            },
            provider=lookup.provider,
            operation=lookup.operation,
        )
        for lookup in _LOOKUPS
    )


def enrichment_step(tool_name: str, target: str) -> EnrichmentStep:
    """Map an explicitly selected lookup to a deterministic enrichment step.

    The step ID depends on the lookup name and exact target, not its position in
    a plan. Fixture matching uses the provider, operation, and target. This
    function does not select lookups, infer outcomes, or normalize identifiers.
    """
    lookup = next((item for item in _LOOKUPS if item.name == tool_name), None)
    if lookup is None:
        raise WorkflowError("unknown lookup name")
    if not isinstance(target, str) or not target.strip():
        raise WorkflowError("target must be a non-empty string")
    digest = hashlib.sha256(target.encode("utf-8")).hexdigest()
    return EnrichmentStep(
        step_id=f"{lookup.name}-{digest}",
        provider=lookup.provider,
        operation=lookup.operation,
        target=target,
    )
