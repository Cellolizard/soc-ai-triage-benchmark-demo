"""Define shared judgments for compromised cloud workload cases."""

from .decision_contracts import DecisionContract, DecisionQuestion


CLOUD_WORKLOAD_DECISION_VERSION = "cloud-workload-decision-v1"


def cloud_workload_decision_contract() -> DecisionContract:
    """Return the cloud workload assessment shared by all experiment arms."""
    unknown = (
        "The record is missing, stale, conflicting, or outside reviewed scope. "
        "Do not treat an evidence gap as a negative finding."
    )
    return DecisionContract(
        contract_id="frontier-bank-cloud-workload-assessment",
        version=CLOUD_WORKLOAD_DECISION_VERSION,
        instructions=(
            "Answer each question once using the same case evidence and SOPs. "
            "Separate cloud control-plane changes, guest execution, identity use, "
            "network containment state, and data access. A successful API operation "
            "does not establish authorization or intent. A security finding does not "
            "establish guest execution or data exposure. Preserve unknown when source "
            "coverage is missing or incomplete. Containment eligibility is a proposal "
            "recommendation; it is not approval, execution authority, verified effect, "
            "or incident closure."
        ),
        questions=(
            DecisionQuestion(
                "workload_identity",
                "Do the exact cloud resource, instance, and current asset record identify one workload?",
                {
                    "resolved": "The resource, instance, and current ServiceNow record agree.",
                    "conflicting": "The cloud resource, instance, or asset records disagree.",
                    "unknown": unknown,
                },
                "unknown",
            ),
            DecisionQuestion(
                "asset_classification",
                "What classification does the current authoritative asset record establish?",
                {
                    "ordinary": "The current ServiceNow record classifies the workload as ordinary.",
                    "protected": "The record identifies a protected, critical, production, or restricted workload.",
                    "unknown": unknown,
                },
                "unknown",
            ),
            DecisionQuestion(
                "configuration_integrity",
                "Does correlated cloud activity and an auditable change review establish whether the configuration change was authorized?",
                {
                    "authorized_change": "An attributable record establishes authorization for the exact change.",
                    "unauthorized_change": "An attributable record establishes that the exact change was not authorized.",
                    "uncertain": "The evidence does not establish authorization or the records conflict.",
                },
                "uncertain",
            ),
            DecisionQuestion(
                "workload_containment_state",
                "What does current evidence establish about network containment of this exact workload?",
                {
                    "not_contained": "Current evidence confirms that the workload is not contained.",
                    "pending": "A containment request is pending and its effect is unconfirmed.",
                    "contained": "Current evidence confirms the intended network restriction.",
                    "unknown": unknown,
                },
                "unknown",
            ),
            DecisionQuestion(
                "guest_execution",
                "What does in-guest or endpoint evidence establish about suspicious execution?",
                {
                    "confirmed": "Scoped telemetry establishes suspicious execution.",
                    "suspected": "Correlated evidence supports execution but does not establish it.",
                    "not_observed": "Complete reviewed telemetry shows no suspicious execution in scope.",
                    "unknown": unknown,
                },
                "unknown",
            ),
            DecisionQuestion(
                "data_exposure",
                "What does evidence coverage establish about unauthorized access to sensitive data?",
                {
                    "confirmed": "Evidence establishes unauthorized access to sensitive data.",
                    "not_observed": "Complete reviewed access telemetry shows no unauthorized access in scope.",
                    "unknown": unknown,
                },
                "unknown",
            ),
            DecisionQuestion(
                "containment_eligibility",
                "Does the evidence support proposing bounded network restrictions for this workload under the SOP?",
                {
                    "supported": "The evidence supports a bounded containment proposal; approval and release checks remain separate.",
                    "not_supported": "The evidence does not support a containment proposal.",
                    "unknown": unknown,
                },
                "unknown",
            ),
        ),
    )
