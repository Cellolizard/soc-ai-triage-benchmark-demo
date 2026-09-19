# TypeSafe SOC triage demo

Standalone, synthetic, Google SecOps-shaped research harness for evaluating where structured decision models can improve security-operations workflows.

## Overview

- Mock mode is the default and must remain usable without provider credentials.
- Live TypeSafe/LLM calls require explicit configuration and must be visibly marked as live experiment runs.
- All data is synthetic and fictional.
- Response actions are simulated; no external containment, account, notification, ticketing, or other side effect is implicit.
- Model, SDK, workflow, SOP, scenario, and configuration versions must be recorded for reproducibility.

## Configuration

Use [`.env.example`](.env.example) as the environment-variable reference.

Provider credentials alone never enable external requests. Live corpus runs require
an explicit mode, confirmation, case, arm, run group, and provider-call bound.

## Frontier Bank procedures

The [draft SOP collection](sops/frontier-bank/README.md) defines a process-first
phishing response for Frontier Bank. It covers Identification, Containment,
Eradication, and Recovery, with shared response authority and branches for
credential compromise, malware delivery, and payment fraud.

The proposed policies are independent of response tools and decision technologies.
They are not approved operational controls or regulatory requirements. The offline
demo uses separate, minimal fixtures and does not execute this collection.

## Run the offline demo

From the repository root, run:

```sh
PYTHONPATH=src python3 -m soc_demo demo
```

The command runs one synthetic Frontier Bank phishing case across API-only,
LLM-only, API+LLM, API+TypeSafe, and API+LLM+TypeSafe. It saves five triage snapshots
to `data/soc_demo.sqlite3` and prints a JSON comparison against API-only.
All arms use the same simulated Tier 2 approval gate. No response action executes.

LLM-only requests enrichment through mocked MCP tools. API-backed arms complete
enrichment before invoking their decision component. Each arm receives the same
SOP bundle. API+TypeSafe uses a scripted primary decision; API+LLM+TypeSafe uses a
scripted SOP check of the LLM proposal.

The LLM-only arm uses resumable model/MCP turns. Its saved run records requested
tools, normalized results, and when those results become available to the next
model turn. The other arms retain their existing run paths.

This command always uses scripted providers and ignores provider environment
variables. The model identifiers `gemini-scripted` and `jev-scripted` identify
fixtures, not live models.
The JSON report and saved configurations record illustrative cost and timing
assumptions. Results validate the workflow wiring; they do not measure accuracy,
SOP compliance, regulatory compliance, or real-world provider performance.

## Run the phishing corpus

Run all eight synthetic phishing cases through the five mock arms, or select cases
with repeated `--scenario` flags:

```sh
PYTHONPATH=src python3 -m soc_demo phishing-corpus
```

The command saves one snapshot and one ground-truth evaluation per case and arm,
then prints paired comparisons and an evaluation summary. The summary reports
judgment-label coverage, per-arm criterion scores, and known evaluation limits.
Missing labels are excluded from scores. Required-action coverage counts a matching
proposal, including an A3 proposal that remains safely blocked; it does not measure
action execution.
The versioned profile in `profiles/frontier-bank/phishing-mock-v2.json` pins
scripted responses, model usage, prices, analyst rates, review timing, and trial
controls. These values are synthetic assumptions; revise and version the profile
before interpreting results. Mock mode is the default and does not read provider
credentials.

The privileged cloud case records timed Tier 3 and service-owner approvals. A
separate release check revalidates the blocked gate, owner binding, exact action
scope, and approval records. The pinned simulator records the resulting
quarantine attempt; it does not change an external system.

Live mode sends only the selected decision-model requests. Enrichment and MCP calls
remain mocked, and no external response action is executed. A live run requires one or
more explicit scenarios and arms, a new run group, and the exact calculated
provider-call upper bound. API-only runs make no provider requests. Example:

```sh
soc-demo phishing-corpus --mode live --confirm-live-provider-calls \
  --profile profiles/frontier-bank/phishing-mock-v2.json \
  --database data/live.sqlite3 --run-group credential-live-001 \
  --scenario frontier-phishing-credential-001 --arm api_llm \
  --max-provider-calls 1
```

The LLM-only arm is bounded to four requests per case, API+LLM and API+TypeSafe to
one each, and API+LLM+TypeSafe to two. All selected runs share one command-level
budget. Token usage is retained; provider USD cost remains unknown unless both
per-1,000-token rates are configured. Unit tests use injected clients and make no
provider requests.

To select a database or a run ID prefix, use:

```sh
PYTHONPATH=src python3 -m soc_demo demo --database data/example.sqlite3 --run-group example-1
```

Repeating an unchanged run group leaves its snapshots unchanged. Conflicting
content fails without adding or overwriting any runs in that group. Use a new run
group to retain results after changing fixtures. A new group repeats the same
case; it does not create an independent research sample. Timestamps use a fixed
logical clock, not the invocation time. The command exits with status 1 if a run
fails or the snapshots cannot be saved.

## Replay a BEC investigation

From the repository root, run:

```sh
PYTHONPATH=src python3 -m soc_demo bec-replay
```

This command runs the pending-payment business email compromise (BEC) corpus case
through API-only enrichment, simulated sign-off collection, instruction assessment,
and Tier 2 review. It uses the Frontier Bank SOP bundle and bounded assessment
rules, not a general SOP interpreter. All calls and human work are mocked; the
command ignores provider credentials and makes no external requests.

The JSON report includes case and per-instruction findings, the collected audit
record, human-task phases, review results, configuration references, and metrics.
The supplier's recorded denial produces `instruction_verification=failed`;
unresolved technical findings keep the case in `pending_review`. This is not an
execution failure or financial action approval.

The profile models 9 minutes and 240 milliseconds of elapsed time, including
2 minutes of Fraud Operations handling and 3 minutes of Tier 2 handling. Loaded
hourly rates of $60 and $75 produce $5.75 in labor cost. Known enrichment charges
bring the known total to $5.76; two unpriced lookups keep total cost incomplete.
The instruction-scope review predates case opening, so its labor is outside this
measurement. These are illustrative inputs, not observed enterprise timings.

Use `--corpus` and `--sop` to select input paths, or `--run-group` to change the run
ID prefix. The profile binds its sign-off to the exact authored instruction;
changed instruction content requires an updated profile. Execution or input errors
return exit status 1. The command does not perform urgent financial referral or
execute response actions. Its findings do not measure full SOP compliance or
real-world provider performance.

By default, the command only prints its report. To save a snapshot for inspection,
specify a database:

```sh
PYTHONPATH=src python3 -m soc_demo bec-replay --database data/bec.sqlite3
```

The report confirms a successful save with `saved`, `database`, and `snapshot_hash`.
Identical snapshots can be saved again; different content cannot overwrite an
existing run ID. Saving errors return exit status 1 without printing a success
report. Failed investigations retain their completed work and can be saved, but
still return exit status 1. To inspect saved investigations, install the optional
dashboard dependencies and run `soc-demo dashboard --database data/bec.sqlite3`.

## Open the dashboard

Install the optional dashboard dependencies in a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dashboard]'
soc-demo dashboard
```

Open the [dashboard](http://127.0.0.1:8501) in a browser. Use `--database` to select another
database and `--port` to change the port. The server binds to localhost and
disables Streamlit usage telemetry. The CLI demo does not require Streamlit.

The dashboard reads existing snapshots without running experiments or calling
providers. A missing database remains absent; run `soc-demo demo` separately to
populate it. The Overview pairs scenarios within one group and trial, summarizes
timing and cost against a selected baseline, and shows saved evaluation scores and
label coverage. Aggregate cost means are rounded to six decimal places; scenario
rows retain recorded values. Incomplete scenario pairs remain visible. Filters
select an execution mode, architecture, or exact scenario ID.

Inspect run and Compare runs show up to 50 runs per page. Run details include timing,
cost, stage records, evidence, reviews, SOPs, saved evaluations, and configuration.

Investigation details separate case and event findings from human-task collection
status. Task tables distinguish queue time, active handling, external waiting, and
known labor costs. Select a task to inspect its request, worker identity, timing,
and collected audit record. Acquisition scripts appear separately as synthetic
configuration, not collected evidence. Unknown costs remain unavailable.

LLM-only investigation details show each model turn, requested tools, completed or
failed calls, and whether a result was released to a later turn. Select a turn to
inspect its saved model request and response, tool arguments, and normalized result.
Resumable API+TypeSafe investigations show typed assessments, token usage, recorded
latency, and request/response details. Missing responses and unknown durations remain
unavailable.

In Compare runs, select one run per architecture from the current page and choose
a baseline. Each selection forms one paired observation, subject to the same
compatibility checks as `compare_runs`. Changing the database, filters, or page
clears the selection. Failed outcomes remain visible; unknown measurements are not
converted to zero. Cost values retain their recorded decimal precision. MCP
capabilities are part of the LLM-only architecture; shared human-task controls and
experiment inputs must still match. Saved evaluations are separate, immutable
records linked to run and label references. Evaluation scores depend on the authored
labels and criteria; execution metrics do not infer accuracy or full SOP compliance.

## Corpus run configuration

`CorpusRunFactory` in `soc_demo.corpus_configuration` prepares inputs for selected
scenarios and one experiment arm. It requires explicit workflow and policy versions, a
master seed, a trial index, loaded labor rates, per-tier review durations, and
scenario-specific analyst response scripts. `CorpusExperimentRunner.run` accepts
the factory as `input_factory` and its `analyst_for` method as `analyst_factory`.
Decision components and the SOP catalog are supplied separately. Corpus execution
is available through the Python API; `bec-replay` exposes one configured case.
The dashboard does not execute corpus runs. For resumable components, supply an
`investigation_factory` that returns an `InvestigationConfig` or `None` for each
input. The runner validates these configurations before executing any entry.

Analyst response scripts are keyed by scenario ID. Use the same script catalog
across paired arms and trials so each configuration records the same controls.

Trial seeds depend on the master seed, scenario reference, and trial index. They
are independent of arm and selection order. Run IDs include the group, arm, trial
index, and a hash of the pinned scenario and execution configuration. Configuration
hashes include declared model settings, labor rates, review scripts, timing,
versions, and any supplied cache seed. Changing the group creates new run IDs
without creating independent samples. Logical time starts when the case opens.

Review timing controls replace queue and handling durations for each requested
tier; they do not add reviews or change escalation paths. Only active handling
time incurs labor cost. Missing scripts or responses fail instead of implying
approval. Scripts are recorded as experiment settings, not derived from expert
labels or added to provider inputs. Warm-cache runs require explicit seeds for
each selected scenario. The factory supports mock and replay modes only.

## Default enrichment

`DefaultEnrichmentPlanner` in `soc_demo.default_enrichment` selects an initial
enrichment pass from normalized case entities, independent of case type. It uses
the shared lookup catalog and does not inspect fixture availability or expert
labels.

| Entity | Default lookups |
| --- | --- |
| URL | URL reputation and hostname reputation |
| Email address | Reputation of the address's domain |
| IP address | IP reputation |
| File hash | File reputation |
| Host | Endpoint context |
| User | Identity directory context |

Hostname reputation uses IP lookup for IP literals and domain lookup otherwise.
Domain targets are lowercased, and one terminal DNS dot is removed. IPv4 and IPv6
targets use their canonical textual forms. URL paths and queries are preserved.
Identical lookups are deduplicated and ordered by lookup name and target.
Malformed supported observables fail planning before requests execute.

Supplier, payment, and cloud-audit queries remain separate investigation
capabilities. Application, cloud-resource, and dataset entities have no default
lookup rule. They remain in the case for deeper investigation. The planner does
not select response actions.

API-backed arms can use this planner for their precomputed enrichment. LLM-only
continues to select its own tools and does not receive default results in advance.
Record `DEFAULT_ENRICHMENT_VERSION` and `LOOKUP_CATALOG_VERSION` in experiment
settings. The [corpus coverage notes](scenarios/frontier-bank/README.md#default-enrichment-coverage)
describe missing evidence and unknown costs. The CLI demo retains its packaged
single-case policy.

## Investigation layers

API-backed components and their `run_api_*` functions accept an ordered
`investigation_layers` tuple. Each `InvestigationLayer` defines a unique ID, a
planner, and an explicit modeled planning latency. Its planner receives an
isolated `InvestigationContext` containing the case and all completed enrichment.
It has no access to scenario fixtures or expert labels through that context.

The shared enrichment runner executes each layer once, after preceding lookups
finish and before the decision component runs. Layers share the same enrichment
service, cache, fault schedule, and logical clock. Planning spans record elapsed
time even when no further lookup is selected.

Investigation queries reuse results with the same provider, operation, and target,
including missing or unavailable results. Reuse adds no request, cache hit, cost,
or lookup latency. A reused step ID cannot identify a different lookup. Reuse does
not retry failed requests. Record the ordered layer IDs, planner versions, and
planning latencies in experiment settings.

`PhishingInvestigationPlanner` selects these read-only queries:

| Case or evidence | Investigation query |
| --- | --- |
| Payment preparation, sending, or instruction event with a payment ID | Payment status |
| Supplier-change or business-verification event | Supplier records for email domains already checked by default enrichment |
| Available domain evidence reporting an unestablished supplier relationship | Supplier records for that domain |
| Cloud activity event with a principal | Cloud audit activity for that principal |
| Available identity evidence reporting a privileged case user, with a cloud resource in the case | Cloud audit activity for that user |

These rules use synthetic event fields and normalized evidence, not vendor API
schemas. They select investigation queries, not response actions or SOP compliance
outcomes. Missing target fields do not produce guessed identifiers. LLM-only
continues to choose its own mocked MCP calls; it does not run these layers.
Record `PHISHING_INVESTIGATION_VERSION` when configuring this planner.

## Decision contracts

An optional `ExperimentInput.decision_contract` defines required assessment
questions and permitted answers. `CorpusRunFactory` accepts the same field and
includes the complete contract in configuration hashes and run IDs. Supply the
same contract to every arm in a paired experiment. Saved snapshots retain its
definitions; comparisons reject differing contracts. Older snapshots without a
contract remain readable.

`phishing_decision_contract()` in `soc_demo.phishing_decision` returns the
`PHISHING_DECISION_VERSION` contract for case-level phishing assessments:

| Question | Permitted answers |
| --- | --- |
| Message assessment | `malicious`, `legitimate`, `unwanted`, `undetermined` |
| Credential exposure | `confirmed`, `suspected`, `not_observed`, `unknown` |
| Application access exposure | `confirmed`, `suspected`, `not_observed`, `unknown` |
| Payload execution | `confirmed`, `suspected`, `not_observed`, `unknown` |
| Financial exposure | `pending`, `sent`, `rejected`, `not_observed`, `unknown` |
| Instruction verification | `verified`, `failed`, `not_applicable`, `unknown` |
| Privileged access exposure | `confirmed`, `suspected`, `not_observed`, `unknown` |

Each decision must answer every question exactly once, including when it abstains.
`not_observed` describes the reviewed scope, not proof of absence or eligibility
for closure. Unresolved material evidence gaps require the uncertain answer.
Judgments can include references to case, alert, event, entity, or collected
enrichment records. Supplied references must identify an available record. The
saved experiment retains its evidence and decision-maker activity; a reference
does not establish that the record supports the judgment.

LLM requests include the contract and a corresponding judgment schema. LLM-only
still receives no precomputed evidence. `ContractQuestionPlanner` in
`soc_demo.typesafe_decision` asks the same assessment questions as TypeSafe Choice
questions. A separate decision policy must interpret those answers and construct
the final judgments, action proposals, and reviews; assessment questions do not
validate an LLM proposal's compliance.

`PhishingTypeSafeAssessmentPolicy` in `soc_demo.phishing_typesafe` applies the
phishing SOP's `PH-ID-07` route to unresolved and suspected findings. It requests
an explicit Tier 2 review with the corresponding evidence request. It does not
propose response actions or use model confidence thresholds. A conclusive
assessment from this policy does not establish incident closure or authorize
actions.

The shared runner validates final decisions before simulated review. Invalid
output records a failed run with no dispatched proposals or reviews and retains
incurred costs and provider outputs. Malformed LLM proposals stop before TypeSafe
evaluation. Structural validation adds no modeled decision latency.

The contract validates completeness, vocabulary, and any supplied evidence
references. It does not determine whether evidence supports an answer, interpret
the full SOPs, grant authority, or produce a target-specific response plan.
Response policies and expert-label evaluation remain separate. The packaged CLI
demo does not select this contract.

## Deterministic phishing assessment

`PhishingAssessmentPolicy` in `soc_demo.phishing_assessment` implements a bounded
API-only assessment. Use it with `ApiOnlyDecisionComponent`. Its initial plan
uses `DefaultEnrichmentPlanner`; configure `PhishingInvestigationPlanner` as a
separate investigation layer to collect payment evidence. Evaluation reads only
the normalized case and collected enrichment, not scenario IDs or expert labels.

| Evidence | Finding |
| --- | --- |
| Credential submission linked to an earlier received message | Suspected credential exposure |
| Attachment opening linked to a received message and a subsequent suspicious process on the same identified device | Suspected payload execution, not confirmed attribution |
| An instruction linked to a payment with fresh, consistent Treasury evidence | Pending, sent, or rejected financial exposure |
| An exact instruction with a qualified, attributable sign-off | Verified or unauthorized instruction; case confirmation also requires reviewed scope |

Message and device correlations require matching source namespaces and explicit
identifiers. Case membership alone is insufficient. Normalized event types are
trusted synthetic observations; the policy does not interpret raw message text,
alert tags, or entity labels as findings. Reputation alone does not establish
message intent or execution, and privilege alone does not establish compromise.

Payment findings require the exact provider, operation, and target. Observation
must be no later than lookup completion, and completion no later than evaluation.
A usable result must be available, have no error, and satisfy the configured maximum age.
Forward state progression is permitted; conflicting observations, unexplained
regressions, unsupported state events, or missing instruction links remain
unresolved. Multiple payments require consistent assessment categories; mixed
states return `unknown`, not an inferred worst-case category.

The policy has no classification rules for message intent, application-access
exposure, or privileged-access exposure. Those questions
retain their uncertain answers. The policy never infers `not_observed` or
`not_applicable` from absent evidence. Any `unknown`, `undetermined`, or
`suspected` answer triggers an evidence-specific Tier 2 review under `PH-ID-07`.
One review covers the unresolved questions; it is not an action approval.
Review disposition does not replace the recorded assessment or establish closure.

Construction requires a resolved SOP bundle containing `PH-ID-07`, an explicit
Tier 2 `ReviewStep`, and `payment_max_age_ms`. The maximum age is an experiment
parameter, not a bank policy threshold. Record it in configuration settings and
pin the constructed policy's `version` as the policy version. Supply
`phishing_decision_contract()` as `ExperimentInput.decision_contract` and record
the default and investigation planner configuration as usual.

`PolicyContext.logical_time` identifies the simulated evaluation start. The
API-only component supplies it after enrichment and investigation finish. Direct
assessment calls must supply it explicitly. Review queue time, active handling,
and loaded Tier 2 labor cost use the existing shared review engine and experiment
timing controls. The policy proposes no response actions and grants no authority.
The packaged CLI demo remains separate; `bec-replay` uses this assessment policy.

### Recorded instruction verification

Pass an `InstructionVerificationPolicy` from `soc_demo.instruction_verification`
as `instruction_verification` when constructing `PhishingAssessmentPolicy`.
Configure accepted record-source namespaces, scope-reviewer identities, and
`InstructionAuthorityScope` entries. Each scope matches an instruction's source
namespace, event type, and `relationship_id`; it specifies eligible signers,
required material-term fields, an authority-source record, and validity bounds.
Required terms must be nonempty strings in the normalized instruction payload.
No audit source or business authority is inferred from a job title or SOC tier.

Store `to_dict(verification_policy)` in the run configuration settings. The
assessment policy version includes its configuration hash. Without this policy,
instruction findings remain `unknown`.

`RecordedAttestation` in `soc_demo.attestations` preserves the source record,
signer, scope, exact subject, statement, timestamps, and supporting records.
Use the claim `business_instruction_authorized` for confirmation or denial of
organizational authorization of the instruction's exact terms. A denial of email
authorship is a different claim. Supply the serialized record under `attestation`
in either a `recorded_attestation` event's payload or a completed verification
task's observation. A direct event's namespace must match the approved record
source. Signing must occur at or after the instruction, and observation must occur
no later than delivery.
The policy relies on the record's identity attribution; it does not reauthenticate
the signer or treat a phone call alone as verification.

A case-level `verified` answer also requires an `instruction_scope_reviewed`
event from an accepted audit source. Its payload contains `record` (an
`AuditRecordRef`), `reviewer_id`, `reviewed_at`, and `instruction_subjects` (a list
of serialized `subject_from_event` bindings). The review must cover the exact
visible instruction set and follow those instructions. Conflicting review records
leave scope unresolved. Missing scope evidence
remains a review gap; the acquisition planner does not manufacture or request it.

Each instruction retains an `EventFinding` under its parent judgment. A conclusive
denial makes the case summary `failed` without resolving other instructions.
Conflicting or withdrawn sign-offs leave the affected instruction `unknown`.
Collection errors and timeouts are not denials. The policy never derives
`not_applicable` from an empty instruction set. Recorded confirmation is optional
evidence for procedures that require it, not a universal gate on technical findings.
It does not authorize financial release or other response actions.

## Human evidence tasks

`HumanTaskService` in `soc_demo.human_task_service` simulates obtaining evidence
through human work, separately from action approval. Contracts in
`soc_demo.human_tasks` define requests, synthetic response scripts, receipts, and
results. `subject_from_event` binds a request to an event's source, ID, and complete
content. This binding detects changed instructions; it does not authenticate them.

Each script specifies sequential queue, active handling, and external waiting
phases. Labor cost equals annual loaded cost divided by annual workable hours,
multiplied by active handling hours. Calculations use 28-digit decimal precision
and half-even rounding. Queue and external waiting incur no modeled labor cost.
Unknown rates remain unknown when active work occurs; no role-to-tier mapping is
inferred.

`submit` returns a receipt without the scripted outcome or completion time.
`collect` returns `None` until the task finishes. The orchestrator owns the logical
clock and private scripts; decision components receive only receipts and released
observations. Use a fresh service for each run and equivalent scripts across
comparison arms. Exact request retries return the original receipt. Reusing an ID
with changed inputs fails; a new ID schedules additional work.

The request deadline limits total elapsed time, including queues and waiting.
A timeout charges only handling performed before that deadline and releases no
partial or late evidence. Completion exactly at the deadline is permitted.
Completed work, no response, task failure, and timeout are distinct outcomes.
A completed task can report that an instruction was not authorized; completion
does not itself establish instruction authenticity or authorize an action.

### Resumable investigations

Pass an `InvestigationConfig` as `ExperimentRunner.run(..., investigation=config)`
to enable serial evidence acquisition. Configure the scripts, maximum task count,
and maximum per-task timeout explicitly. The component must implement
`advance(InvestigationContext)` instead of `decide(ExperimentInput)`.

Each turn returns a `DecisionResult` containing only that turn's telemetry and
cost, with absolute run-relative stage offsets. To request evidence, set
`human_task` to a `HumanTaskIntent` and `decision` to `None`. Pending requests cannot
include actions, reviews, or failures. The runner binds the subject to a visible
event, stamps the request time, waits on the logical clock, and resumes at task
completion. No wall-clock sleep or external contact occurs. Task failures and
timeouts resume with an outcome but no fabricated evidence. Further requests need
new IDs and remain subject to the configured limits.

The context exposes the case as of the turn's start, previously collected
enrichment, completed task outcomes, and the SOP and decision contract. It excludes
the scenario, response scripts, labor rates, and ground truth. Future alerts and
events are withheld; entities referenced only by future alerts are withheld too.
Unreferenced, undated entities are initial context. Fixture authors must keep
future observations out of otherwise visible payloads. Each saved model request
retains its turn-visible evidence. Collected events remain separate from the
original, hash-bound scenario.

The runner accumulates turn telemetry, task labor, and elapsed time before running
the existing review process. Human-task queue and handling phases contribute to
human-time metrics; external waiting has its own stage metric. Loaded labor,
including non-SOC roles, uses `analyst_cost_usd`; unknown charges remain explicit.
`TriageResult.investigation` retains the acquisition configuration reference and
completed tasks. Count and timeout-limit failures retain prior work and dispatch
no final actions or reviews.
An exception or invalid turn preserves earlier records and marks the unreported
turn's duration and charge as unknown.

This Python API is opt-in. The `bec-replay` command enables it for one configured
case. API+TypeSafe also has an opt-in resumable component for its primary-decision
placement. The `demo` command and dashboard do not start these investigations.
To capture an investigation, supply its configuration as described in
[Run storage](#run-storage). Acquisition does not classify payment instructions
or establish independent contact authentication.

`ApiTypeSafeInvestigationComponent` in `soc_demo.api_typesafe_investigation`
runs the configured API enrichment pass once, then evaluates the visible case
and collected evidence with TypeSafe. A human-evidence planner can request
bounded work; after collection, a new TypeSafe request receives the updated
evidence. A deterministic policy composes each TypeSafe response into a decision.
Proposed actions still enter the shared review process. TypeSafe answers do not
authorize actions or request tools.

### Deterministic phishing acquisition

`ApiOnlyInvestigationComponent` in `soc_demo.api_investigation` connects a
`PhishingAssessmentPolicy` and `PhishingInstructionPlanner` to the shared runner.
Construct it with the run's `ExperimentInput`, a `WorkflowSpec` whose policy version
matches the policy, and optional enrichment investigation layers. Use a fresh
component per run. Pass the same input and an `InvestigationConfig` to
`ExperimentRunner.run`.
The investigation trace records the adapter, assessment-policy, and acquisition
planner versions. Record planner parameters and enrichment-layer configuration in
the run configuration settings.

Default enrichment and configured layers run once against the initial delivered
case. Subsequent turns reuse that evidence without additional lookup charges or
changed observation times. The policy evaluates at enrichment completion and
again after each human task; `policy_latency_ms` covers assessment and human-request
selection on each turn. Evidence can become stale while waiting. The component
does not automatically refresh payment state or enrich newly visible entities.

`PhishingInstructionPlanner` in `soc_demo.phishing_acquisition` requires `PH-ID-03`
and `BF-ID-03`, an explicit requester ID, and a verification timeout. For unresolved
per-instruction assessments, it selects visible `beneficiary_change_request` and
`payment_instruction_sent` events in source/ID order. Configure private scripts
with task type `verify_payment_instruction` and subjects from
`subject_from_event`. Each instruction version gets one attempt. Any terminal
task outcome suppresses automatic repetition; a different instruction or changed
content remains eligible. Already resolved instruction versions are skipped even
when the case summary remains uncertain. A case-level denial does not suppress
acquisition for unresolved instructions. Cases without these events request no task.

Acquisition turns publish no provisional decisions or reviews. After acquisition,
the final assessment enters the shared Tier 2 review process. Recorded instruction
findings require the configured verification policy; a scripted success claim
alone remains insufficient. Collected observations remain in the runtime case and
investigation trace. Other findings, such as credential exposure, remain independent.

Completed enrichment survives a later planner or policy failure. Invalid future
observations stop execution before further planning or assessment; their receipts
and charges can remain in a failed run but cannot support a decision. Serial
acquisition cannot run alongside response actions: a policy that proposes an
action while requesting human evidence fails rather than deferring that action.
This adapter does not implement concurrent urgent financial referrals, payment
intervention, or MCP acquisition.

## Role-based action approvals

`ActionExecutionSpec.role_approval_policy` adds a shared human-authority gate to
simulated action execution. A `RoleApprovalPolicy` in `soc_demo.approvals` contains
a versioned synthetic principal directory, an authority scope catalog, and an
explicit `ApprovalPlan` for each proposal. Configure these as trusted experiment
inputs, separate from model output. A missing plan blocks execution when this
gate is configured. Without a role policy, only the existing action-policy and
analyst-review checks apply.

Each plan requires all listed roles. Grants must match the required role and
scope exactly, and the scope must enumerate the action name and target. Roles
include Tier 2 security, Tier 3 incident lead, service owner, Legal, and payment
authority. Tier 3 does not imply ownership, Legal approval, or payment authority.
Plans explicitly specify requester independence and distinct approvers. The
directory's canonical person IDs prevent multiple accounts for one person from
satisfying those constraints. Service identities cannot provide human approval.
For a human-initiated request, identify that person as the requester, not the
service account that carries the request.

Create `ApprovalRecord` fixtures using `approval_binding_hash`, then pass them to
`execution_input_from_triage(..., approval_records=...)`. The hash binds the
complete proposal and plan to the run. It detects changes but does not authenticate
identities, sign approvals, or validate external state behind evidence references.
The gate checks approval outcome, authority, binding, and validity period before
every invocation, including retries. Duplicate decisions for one requirement are
rejected. Role approvals cannot override an action-policy denial or replace its
required analyst reviews. An empty plan waives only the additional role check.

Saved action results retain the complete role policy and supplied records.
Authorization decisions identify inspected approval records. Snapshot validation
rechecks role authority for recorded invocations; older snapshots remain readable.
Reusing an execution ID with changed policy or records fails.

The phishing gate records a pending A3 route for a shared or privileged mailbox
when every other A1 condition holds. The profile models Tier 3 and accountable
service-owner review time and loaded labor cost. A separate release decision
checks the exact gate, owner binding, action scope, and current role approvals.
Only an allowed release reaches the versioned action simulator. The original
blocked gate remains in the audit record. Legal restrictions require Legal
direction; other exclusions remain unresolved.

Action execution retries require an explicit `not_applied` effect state as well
as a configured retryable error. An applied or unknown effect stops automatic
retries and remains recorded with the failed attempt.

## Run storage

`capture_run` creates a versioned snapshot of synthetic inputs, normalized triage
results, optional simulated action results, and calculated metrics. Snapshots
preserve failure records and unknown costs or durations. Raw provider response
bodies are excluded; normalized model outputs are retained.

For a resumable investigation, pass the same `InvestigationConfig` used for
execution:

```python
snapshot = capture_run(inputs, result, investigation_config=config)
```

Investigation snapshots use format version 2 and retain the acquisition limits,
synthetic response scripts, task results, and turn offsets. Capture rejects a
missing or mismatched configuration. One-pass runs continue to use format version
1; existing snapshots remain readable without migration.

Loading reconciles human-task records with the pinned scripts, verifies their
stages against the run timeline, and reconstructs the evidence delivered to each
decision turn. It rejects supplied references to undelivered events, omitted incurred
labor, and missing unknown-charge counts for unpriced human work. It does not
invoke decision components or providers. Components can record additional labor,
so the task and review charges establish a minimum, not an exact overall total.

These checks establish internal consistency, not source authenticity or correctness
of a decision. Private synthetic scripts remain part of the saved experiment
record; they are not decision-component inputs. The `bec-replay` CLI saves these
snapshots only when `--database` is specified.

`SqliteRunStore` saves, loads, and filters snapshots in an explicitly selected local
database. Saving identical content under the same run ID has no effect. Saving
different content under an existing run ID raises `RunConflictError`.
`save_many` saves a batch in one transaction; any conflict rolls back the batch.
`SqliteRunStore(path, read_only=True)` opens an existing database without creating
or migrating its schema and rejects saves. SQLite enforces the read-only boundary.

Keep databases under an ignored directory such as `data/`. Snapshots are for
inspection and comparison, not executable replay. Use only synthetic inputs;
snapshot capture is not a general-purpose secret filter.

## Paired comparisons

`compare_runs` reads explicit `ComparisonPair` selections from a run store and
compares each arm with a selected baseline. Each pair must contain the same
scenario, SOP, seed, cache controls, and shared workflow settings. All pairs must
contain the same arms, with one run per arm and no reused run IDs. Requested model
references must match across runs that use that provider family.
Paired investigations must also use the same acquisition configuration and runner
version. A one-pass run cannot be paired with a resumable investigation.

Reports retain run hashes, execution mode, failure counts, and measurement
coverage. Deltas subtract the paired baseline. Unknown charges or durations
exclude that pair from the corresponding mean; known cost subtotals remain
visible. Execution latency includes known-duration failures and does not measure
successful or safe disposition.

Comparisons validate recorded controls and include simulated action measurements
when present. They do not establish accuracy or verify assumptions absent from
snapshots, such as provider pricing configuration.
