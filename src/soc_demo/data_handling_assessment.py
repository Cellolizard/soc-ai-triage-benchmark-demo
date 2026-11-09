"""Plan data evidence lookups and route unresolved findings to analysts."""

from dataclasses import replace

from .decision_provenance import is_decision_model_component
from .api_contracts import PolicyContext
from .data_handling_decision import data_handling_contract
from .data_handling_evidence import assess_data_handling, investigation_scope
from .default_enrichment import DefaultEnrichmentPlanner
from .domain import AnalystTier, Case, DecisionRecord, Judgment, ScenarioFamily
from .experiment import PolicyResult, ReviewSpec, ReviewStep
from .enrichment_plan import EnrichmentStep
from .errors import WorkflowError
from .lookup_catalog import enrichment_step
from .sops import ResolvedSopBundle, sop_requirement_ref


DATA_HANDLING_ASSESSMENT_VERSION = "data-handling-assessment-v1"


class DataHandlingAssessmentPolicy:
    """Apply one family's contract to the same records in every execution arm."""

    version = DATA_HANDLING_ASSESSMENT_VERSION

    def __init__(
        self, resolved_sop: ResolvedSopBundle, *, family: ScenarioFamily,
        review_step: ReviewStep, question_ids: tuple[str, ...] | None = None,
    ) -> None:
        if not isinstance(resolved_sop, ResolvedSopBundle):
            raise WorkflowError("data assessment requires a resolved SOP bundle")
        if not isinstance(review_step, ReviewStep) or review_step.tier is not AnalystTier.TIER_2:
            raise WorkflowError("data assessment requires a Tier 2 review step")
        self.family = family
        self.contract = data_handling_contract(family)
        self.assessment_contract = (self.contract if question_ids is None
                                    else self.contract.select_questions(question_ids))
        self.review_step = review_step
        self.review_refs = tuple(sop_requirement_ref(item, resolved_sop.bundle)
                                 for item in resolved_sop.requirements
                                 if item.requirement_id == "IR-ID-05")

    def plan(self, case: Case) -> tuple[EnrichmentStep, ...]:
        """Extend default enrichment with explicit investigation-scope lookups."""
        selected = {step.step_id: step for step in DefaultEnrichmentPlanner().plan(case)}
        scope = investigation_scope(case)
        for name, field in (("lookup_cloud_activity", "principal_id"),
                            ("lookup_data_profile", "dataset"),
                            ("lookup_change_record", "change_id"),
                            ("lookup_export_scope", "bucket"),
                            ("lookup_dlp_activity", "attempt_id"),
                            ("lookup_file_lineage", "file_hash")):
            if scope.get(field):
                step = enrichment_step(name, scope[field])
                selected[step.step_id] = step
        return tuple(selected[key] for key in sorted(selected))

    def evaluate(self, context: PolicyContext) -> PolicyResult:
        """Answer factual questions; leave interpretive restrictions to review."""
        findings = assess_data_handling(context, self.family)
        judgments = tuple(Judgment(
            f"data-{context.case.case_id}-{question.question_id}", question.question_id,
            findings[question.question_id][0], self.version, context.logical_time,
            evidence_refs=findings[question.question_id][1],
        ) for question in self.assessment_contract.questions)
        decision = DecisionRecord(f"data-assessment-{context.case.case_id}", self.version,
                                  context.logical_time, judgments=judgments,
                                  evidence_refs=tuple(dict.fromkeys(ref for j in judgments for ref in j.evidence_refs)))
        return (self.finalize_routed(decision, context)
                if len(judgments) == len(self.contract.questions) else PolicyResult(decision))

    def finalize_routed(self, decision: DecisionRecord, context: PolicyContext) -> PolicyResult:
        """Retain executor findings and request attributable reviews for gaps."""
        findings = assess_data_handling(context, self.family)
        judgments = tuple(replace(j, evidence_refs=tuple(dict.fromkeys((
            *j.evidence_refs, *findings[j.question_id][1]))))
            if is_decision_model_component(j.component) else j for j in decision.judgments)
        questions = {q.question_id: q for q in self.contract.questions}
        unresolved = tuple(j for j in judgments if j.value == questions[j.question_id].uncertain_value)
        decision = replace(decision, judgments=judgments,
                           evidence_refs=tuple(dict.fromkeys(ref for j in judgments for ref in j.evidence_refs)),
                           abstained=bool(unresolved), escalated=bool(unresolved))
        self.contract.validate(decision, context.case, tuple(context.evidence_by_step.values()))
        reviews = []
        eligibility = next((j for j in unresolved if j.question_id == "containment_eligibility"), None)
        if eligibility is not None:
            reviews.append(ReviewSpec(
                "data-assessment-containment_eligibility",
                "Assess whether the exact evidence and plan support proposing a narrow restriction.",
                tuple(questions[eligibility.question_id].choices), (self.review_step,),
                requirement_refs=self.review_refs, evidence_refs=eligibility.evidence_refs,
                assessment_question_id=eligibility.question_id,
            ))
        gaps = tuple(j for j in unresolved if j is not eligibility)
        if gaps:
            reviews.append(ReviewSpec(
                "data-evidence-followup", "Record unresolved evidence scope and the next investigation steps.",
                ("continue_investigation", "escalate"), (self.review_step,),
                requirement_refs=self.review_refs,
                evidence_refs=tuple(dict.fromkeys(ref for j in gaps for ref in j.evidence_refs)),
            ))
        return PolicyResult(decision, review_specs=tuple(reviews), sop_requirement_refs=self.review_refs)
