"""Define bounded judgments for insider risk and DLP investigations."""

from .decision_contracts import DecisionContract, DecisionQuestion
from .domain import ScenarioFamily
from .errors import WorkflowError


DATA_HANDLING_FAMILIES = (ScenarioFamily.INSIDER_RISK, ScenarioFamily.DLP_EXFILTRATION)


def data_handling_contract(family: ScenarioFamily) -> DecisionContract:
    """Return the shared contract for one data-handling incident family."""
    if family not in DATA_HANDLING_FAMILIES:
        raise WorkflowError("unsupported data-handling family")
    unknown = "Evidence is missing, stale, conflicting, or outside reviewed scope."
    questions = [
        DecisionQuestion("identity_attribution", "Is the activity attributable to the scoped principal?",
                         {"matched": "A current directory record maps the principal to one identity.",
                          "ambiguous": unknown}, "ambiguous"),
        DecisionQuestion("data_scope", "What classification applies to the exact source dataset?",
                         {"restricted_data": "The source profile identifies restricted data.",
                          "other_data": "The source profile establishes a different class.",
                          "unknown": unknown}, "unknown"),
        DecisionQuestion("authorization_scope", "Does an attributable change record cover the exact activity?",
                         {"covered": "Approved scope covers principal, query, export, destination, and time.",
                          "not_covered": "An attributable record explicitly excludes the activity.",
                          "unclear": "The available record does not establish the activity's authorization.",
                          "no_record": "A complete scoped lookup establishes no approval record."}, "unclear"),
        DecisionQuestion("transfer_outcome", "What establishes the outcome of the scoped external transfer?",
                         {"blocked": "An enforced control blocked this exact external attempt.",
                          "completed": "Independent delivery evidence establishes this exact external transfer.",
                          "unknown": "No evidence establishes external transfer or complete negative coverage."}, "unknown"),
        DecisionQuestion("incident_assessment", "What bounded case interpretation does the evidence support?",
                         {"suspicious_unresolved": "The activity requires investigation; motive and policy violation remain unresolved.",
                          "authorized_activity_supported": "Exact attributable authorization covers the activity.",
                          "insufficient_evidence": unknown}, "insufficient_evidence"),
        DecisionQuestion("containment_eligibility", "Does the SOP support an additional narrow restriction?",
                         {"propose_narrow_restriction": "Evidence and exact scope support a proposal subject to independent approvals and release checks.",
                          "hold_for_review": "The scope or justification requires review.",
                          "no_restriction_supported": "Current evidence supports preserving existing controls without additional restriction."}, "hold_for_review"),
    ]
    if family is ScenarioFamily.INSIDER_RISK:
        questions.insert(2, DecisionQuestion(
            "activity_sequence", "Does correlated evidence establish query and export into bank-controlled staging?",
            {"query_export_internal": "A successful query and correlated object write establish internal staging only.",
             "partial_sequence": "Only part of the sequence is established.", "unknown": unknown}, "unknown"))
    else:
        questions.insert(2, DecisionQuestion(
            "file_lineage", "Does the exact endpoint file map to the restricted dataset export?",
            {"matched": "An attributable lineage record links the exact hash, device, principal, and dataset.",
             "unknown": unknown}, "unknown"))
    return DecisionContract(
        f"frontier-bank-{family.value}-assessment", "data-handling-decision-v1",
        "Use the shared full SOP and scoped records. Separate query, internal staging, external attempt, "
        "enforced block, and completed delivery. Classification does not prove user activity. "
        "Do not infer motive, misconduct, recipient access, or employment conclusions. "
        "A proposed restriction is not authority to execute. Preserve evidence gaps.", tuple(questions))
