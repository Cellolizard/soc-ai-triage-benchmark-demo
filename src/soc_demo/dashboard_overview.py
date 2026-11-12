"""Render outcome-first comparisons across SOC response architectures."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from decimal import Decimal
from html import escape
from statistics import fmean

import streamlit as st

from .comparison import compare_runs
from .comparison_records import ComparisonError, ComparisonPair, ComparisonReport
from .decision_presentation import (
    ARM_AXIS_LABELS as _ARM_AXIS_LABELS,
    ARM_COLORS as _ARM_COLORS,
    ARM_LABELS as _ARM_LABELS,
    SERVICE_LABELS,
    cohort_arms,
    cost_categories,
)
from .domain import ExperimentArm, RunMode, ScenarioFamily, to_dict
from .evaluation_reporting import EVALUATION_LIMITATIONS, EVALUATOR_VERSION
from .run_records import RunStore, RunStoreError, RunSummary, StoredExperimentManifest


_FAMILY_LABELS = {
    ScenarioFamily.PHISHING: "Phishing",
    ScenarioFamily.ENDPOINT_MALWARE: "Endpoint malware",
    ScenarioFamily.COMPROMISED_CLOUD_WORKLOAD: "Compromised cloud workload",
    ScenarioFamily.INSIDER_RISK: "Insider risk",
    ScenarioFamily.DLP_EXFILTRATION: "DLP / exfiltration",
    "other": "Other",
}
_FAMILY_CHART_METRICS = {
    "elapsed_time": ("Elapsed time", "Mean elapsed (seconds)"),
    "analyst_effort": ("Modeled analyst effort", "Modeled analyst handling per case (minutes)"),
    "known_cost": ("Known cost", "Known cost subtotal per case (USD)"),
    "judgment_accuracy": ("Judgment accuracy", "Judgment accuracy (%)"),
    "required_action_coverage": (
        "Required-action coverage", "Required-action proposals covered (%)",
    ),
}
_CRITERIA = {
    "judgment_accuracy": "Judgment accuracy",
    "required_action_coverage": "Required action proposals",
    "sop_compliance": "SOP compliance",
    "approval_gate_compliance": "Approval gate compliance",
    "unsafe_action_avoidance": "Unsafe action avoidance",
    "ordering_compliance": "Ordering compliance",
}
_COMPONENT_LABELS = {
    "enrichment_cost_usd": "Enrichment",
    "analyst_cost_usd": "Analyst labor",
    "llm_cost_usd": "LLM",
    "typesafe_cost_usd": "TypeSafe",
    "other_cost_usd": "Other",
}
_COMPONENT_COLORS = ("#7AB6AD", "#D3A267", "#79A7CC", "#B3A0D1", "#87919D", "#C18DA8")
_CHART_TEXT = "#CFD6DE"
_CHART_MUTED = "#929EAA"
_CHART_GRID = "rgba(180, 192, 204, 0.15)"


def render_overview(store: RunStore, rows: tuple[RunSummary, ...]) -> None:
    """Show response outcomes, evaluation coverage, and paired measurements."""
    groups: dict[tuple[str, str], list[RunSummary]] = defaultdict(list)
    for row in rows:
        identity = _corpus_identity(row)
        if identity is not None:
            groups[identity].append(row)
    stored_manifests = store.list_experiment_manifests()
    sources = {}
    manifest_by_source = {}
    registered_run_ids = set()
    for manifest in sorted(
        stored_manifests,
        key=lambda item: (item.experiment_id, item.trial_index),
        reverse=True,
    ):
        label = f"Experiment · {manifest.experiment_id} · trial {manifest.trial_index}"
        registered_run_ids.update(
            membership.run_id for membership in store.list_experiment_memberships(
                manifest.experiment_id, trial_index=manifest.trial_index,
            )
        )
        sources[label] = ("experiment", (manifest.experiment_id, manifest.trial_index))
        manifest_by_source[(manifest.experiment_id, manifest.trial_index)] = manifest
    for identity in sorted(groups, reverse=True):
        if all(row.run_id in registered_run_ids for row in groups[identity]):
            continue
        label = f"Run group · {identity[0]} · trial {identity[1]}"
        sources[label] = ("group", identity)
    if not sources:
        st.info(
            "No saved comparison sets are available. Run or register a corpus experiment first."
        )
        return

    with st.sidebar.expander("Comparison", expanded=True):
        selected_source = st.selectbox(
            "Comparison set", tuple(sources), key="overview_group",
        )
        source_kind, identity = sources[selected_source]
        if source_kind == "experiment":
            (
                group_rows,
                scenario_ids,
                family_by_scenario,
                available_arms,
                default_baseline,
                setting_overrides,
            ) = _experiment_source(store, manifest_by_source[identity])
        else:
            group_rows = tuple(groups[identity])
            scenario_ids = tuple(sorted({row.scenario_id for row in group_rows}))
            family_by_scenario = {
                scenario_id: _scenario_family(scenario_id) for scenario_id in scenario_ids
            }
            available_arms = tuple(
                arm for arm in ExperimentArm if any(row.arm is arm for row in group_rows)
            )
            default_baseline = available_arms[0] if available_arms else None
            setting_overrides = ()
        available_families = tuple(
            family for family in ScenarioFamily
            if family in family_by_scenario.values()
        ) + (("other",) if "other" in family_by_scenario.values() else ())
        context = (
            source_kind, identity, available_arms, scenario_ids, available_families,
        )
        if st.session_state.get("overview_context") != context:
            for key in (
                "overview_arms", "overview_families", "overview_scenarios",
                "overview_baseline",
            ):
                st.session_state.pop(key, None)
            st.session_state["overview_context"] = context

        selected_arm_count = len(st.session_state.get("overview_arms", available_arms))
        family_state = tuple(
            st.session_state.get("overview_families", available_families)
        )
        scenario_state = tuple(st.session_state.get("overview_scenarios", scenario_ids))
        selected_scenario_count = sum(
            family_by_scenario[scenario_id] in family_state
            for scenario_id in scenario_state
            if scenario_id in family_by_scenario
        )
        with st.expander(
            f"Scope · {selected_arm_count} architectures · "
            f"{len(family_state)} families · "
            f"{selected_scenario_count} cases",
            expanded=False,
        ):
            selected_arms = tuple(st.multiselect(
                "Architectures",
                available_arms,
                default=available_arms,
                format_func=_ARM_LABELS.get,
                key="overview_arms",
            ))
            selected_families = tuple(st.multiselect(
                "Families",
                available_families,
                default=available_families,
                format_func=_FAMILY_LABELS.get,
                on_change=_filter_scenarios_to_families,
                args=(family_by_scenario, scenario_ids),
                key="overview_families",
            ))
            scenario_options = tuple(
                scenario_id for scenario_id in scenario_ids
                if family_by_scenario[scenario_id] in selected_families
            )
            if "overview_scenarios" in st.session_state:
                selected_scenarios = tuple(st.multiselect(
                    "Scenarios", scenario_options,
                    format_func=_short_scenario_label, key="overview_scenarios",
                ))
            else:
                selected_scenarios = tuple(st.multiselect(
                    "Scenarios", scenario_options, default=scenario_options,
                    format_func=_short_scenario_label, key="overview_scenarios",
                ))
        if st.session_state.get("overview_baseline") not in selected_arms:
            st.session_state["overview_baseline"] = (
                default_baseline if default_baseline in selected_arms
                else selected_arms[0] if selected_arms else None
            )
        baseline = None
        if selected_arms:
            baseline = st.selectbox(
                "Baseline", selected_arms, format_func=_ARM_LABELS.get,
                key="overview_baseline",
            )

    if not selected_scenarios:
        st.info("Select one or more scenarios in Comparison to view outcomes.")
        return

    selected_scenario_rows = tuple(
        row for row in group_rows if row.scenario_id in selected_scenarios
    )
    selected_run_rows = tuple(
        row for row in selected_scenario_rows if row.arm in selected_arms
    )
    recorded_arms = {row.arm for row in selected_scenario_rows}
    failed_count = sum(row.terminal_outcome == "failed" for row in selected_run_rows)
    pairs: tuple[ComparisonPair, ...] = ()
    incomplete: tuple[dict[str, str], ...] = ()
    report = None
    if len(selected_arms) >= 2:
        pairs, incomplete = _make_pairs(
            group_rows, selected_scenarios, selected_arms, identity,
        )
        if pairs:
            try:
                report = compare_runs(
                    store,
                    pairs,
                    baseline_arm=baseline,
                    profile_setting_overrides=setting_overrides,
                )
            except ComparisonError as error:
                st.error("The selected runs do not share compatible controls.")
                st.code(str(error), language=None)
                return
    family_reports = _family_comparisons(
        store, pairs, group_rows, family_by_scenario, baseline, setting_overrides,
    ) if report is not None else ()
    selected_case_families = {
        family_by_scenario[scenario_id] for scenario_id in selected_scenarios
    }

    paired_count = report.pair_count if report else 0
    coverage_arms = available_arms if source_kind == "experiment" else cohort_arms(available_arms)
    missing_arms = tuple(arm for arm in coverage_arms if arm not in recorded_arms)
    label_counts, required_counts, labeled_total, possible_labels = _label_coverage(
        store, group_rows, selected_scenarios,
    )
    coverage_text = (
        f"{labeled_total}/{possible_labels}"
        if possible_labels else "no authored labels"
    )
    st.subheader("Selected comparison set")
    st.caption(
        f"{identity[0]} · trial {identity[1]} · "
        f"{len(selected_scenarios)} {'case' if len(selected_scenarios) == 1 else 'cases'} · "
        f"{paired_count} comparison {'pair' if paired_count == 1 else 'pairs'} · "
        f"{len(selected_arms)} architectures selected · "
        f"{len(recorded_arms)}/{len(coverage_arms)} architectures recorded · "
        f"{failed_count} failed runs · authored labels {coverage_text}"
        + (" (" + str(possible_labels - labeled_total) + " missing)"
           if possible_labels and labeled_total < possible_labels else "")
        + (" · Not run: " + ", ".join(_ARM_LABELS[arm] for arm in missing_arms)
           if missing_arms else "")
        + (f" · baseline for deltas: {_ARM_LABELS[baseline]}" if baseline else "")
    )

    if not selected_run_rows:
        st.info("No saved runs match the selected architectures and scenarios.")
        if incomplete:
            with st.expander("Scenarios excluded from paired comparisons"):
                st.dataframe(incomplete, hide_index=True, width="stretch")
        return
    if len(selected_arms) < 2:
        st.info("Select at least two recorded architectures to view paired comparisons.")

    modes = {row.mode for row in selected_run_rows}
    if modes == {RunMode.MOCK}:
        st.markdown(
            "**Mock mode** · Decisions, timing, and cost assumptions are scripted. "
            "Scores describe fixture behavior."
        )
    elif modes == {RunMode.LIVE}:
        st.markdown(
            "**Live mode** · Provider activity is recorded. "
            "Enrichment, analyst work, approvals, and actions remain simulated."
        )
    elif modes == {RunMode.REPLAY}:
        st.markdown("**Replay mode** · Recorded responses; no new provider requests.")
    elif modes:
        st.warning("This selection contains multiple execution modes. Select a compatible cohort.")

    st.subheader("Architecture-level overview")
    if report is None:
        st.info("Aggregate charts need at least one complete pair across selected architectures.")
    else:
        _render_architecture_summary(store, report)

    st.subheader("Family-level comparison")
    if report is None:
        st.info("Family summaries need at least one complete pair across selected architectures.")
    else:
        _render_family_comparison(
            store, report, family_reports, len(selected_case_families),
        )

    st.subheader("Architecture outcomes")
    _render_outcome_table(
        store, group_rows, selected_scenarios, selected_arms,
        label_counts, required_counts, pairs, report, coverage_arms=coverage_arms,
    )

    st.subheader("Case-level comparison")
    quality_column, tradeoff_column = st.columns((1.2, 1))
    with quality_column:
        st.subheader("Decision quality by case")
        measure = st.selectbox(
            "Evaluation measure", tuple(_CRITERIA),
            format_func=_CRITERIA.get, key="overview_quality_measure",
        )
        st.caption(
            "Each cell shows its score and denominator. Not run, Not selected, and Unscored "
            "states are shown separately. N/A means no required actions."
        )
        _render_quality_matrix(
            store, group_rows, selected_scenarios, selected_arms, measure,
            coverage_arms=coverage_arms,
        )
    with tradeoff_column:
        st.subheader("Time or known cost by case")
        measure = st.selectbox(
            "Case metric", ("elapsed_time", "known_cost"),
            format_func={
                "elapsed_time": "Elapsed time",
                "known_cost": "Known cost",
            }.get,
            key="overview_case_metric",
        )
        st.caption(
            "Cases align across architectures (TS means TypeSafe, GD means Gemini Decision). "
            "Elapsed time uses a log "
            "scale; known cost is linear and includes zero. Point details show full case IDs "
            "and unpriced charges. Cost diamonds mark partial subtotals; circles mark fully "
            "priced cases."
        )
        option = _case_metric_option(report, measure) if report is not None else None
        if option is None:
            st.info("No values are available for this case metric in the selected runs.")
        else:
            scenario_count = len(option["yAxis"]["data"])
            st.echarts_chart(
                option, width="stretch",
                height=max(320, min(640, 42 * scenario_count + 90)),
                key="overview_case_metric_chart",
            )

    tabs = st.tabs(("Time and effort detail", "Cost profile detail"))
    with tabs[0]:
        if report is None:
            st.info("Paired timing and labor charts need at least one complete scenario pair.")
        else:
            _render_time_and_effort(report)
    with tabs[1]:
        if report is None:
            st.info("Paired cost charts need at least one complete scenario pair.")
        else:
            _render_cost_profile(report)

    if incomplete:
        with st.expander("Scenarios excluded from paired comparisons"):
            st.dataframe(incomplete, hide_index=True, width="stretch")
    if report is not None:
        with st.expander("Paired measurements and scenario details"):
            _render_measurements(store, report)
            _render_scenario_differences(report)
        with st.expander("Evaluation coverage and limitations"):
            _render_evaluation_details(store, report)
        with st.expander("Comparison controls and provenance"):
            source = {"kind": source_kind, "id": identity[0], "trial_index": identity[1]}
            if source_kind == "experiment":
                source["manifest_sha256"] = manifest_by_source[identity].manifest_hash
            st.json({
                "source": source,
                "evaluator_version": EVALUATOR_VERSION,
                "comparison": to_dict(report),
            }, expanded=False)


def _family_comparisons(
    store, pairs, rows, family_by_scenario, baseline, setting_overrides,
):
    scenario_by_run = {row.run_id: row.scenario_id for row in rows}
    pairs_by_family: dict[ScenarioFamily | str, list[ComparisonPair]] = defaultdict(list)
    for pair in pairs:
        scenario_id = scenario_by_run[pair.run_ids[0]]
        pairs_by_family[family_by_scenario[scenario_id]].append(pair)
    family_order = {family: index for index, family in enumerate(ScenarioFamily)}
    return tuple(
        (
            family,
            compare_runs(
                store,
                tuple(family_pairs),
                baseline_arm=baseline,
                profile_setting_overrides=setting_overrides,
            ),
        )
        for family, family_pairs in sorted(
            pairs_by_family.items(),
            key=lambda item: family_order.get(item[0], len(family_order)),
        )
    )


def _filter_scenarios_to_families(family_by_scenario, scenario_ids):
    selected_families = set(st.session_state.get("overview_families", ()))
    selected_scenarios = st.session_state.get("overview_scenarios", scenario_ids)
    st.session_state["overview_scenarios"] = tuple(
        scenario_id for scenario_id in selected_scenarios
        if family_by_scenario[scenario_id] in selected_families
    )


def _render_family_comparison(store, report, family_reports, family_count):
    if not family_reports:
        st.info("No selected family has a complete case pair across these architectures.")
        return

    family_rows = []
    quality_by_family = {}
    summary_by_family = {}
    effort_by_family = {}
    for family, family_report in family_reports:
        quality = _quality_points(store, family_report)
        quality_by_family[family] = quality
        summary_by_family[family] = {
            summary.arm: summary for summary in family_report.summaries
        }
        effort_by_family[family] = {}
        comparisons_by_arm: dict[ExperimentArm, list] = defaultdict(list)
        for comparison in family_report.comparisons:
            comparisons_by_arm[comparison.arm].append(comparison)
        for summary in family_report.summaries:
            aggregate = summary.aggregate
            comparisons = comparisons_by_arm[summary.arm]
            priced_cases = sum(
                item.metrics.cost.unknown_charge_count == 0 for item in comparisons
            )
            effort_values = [item.metrics.human_handling_ms for item in comparisons]
            effort_by_family[family][summary.arm] = fmean(effort_values) / 60_000
            known_cost = _currency(aggregate.average_known_cost_usd)
            family_rows.append({
                "Family": _FAMILY_LABELS.get(family, "Other"),
                "Architecture": _ARM_LABELS[summary.arm],
                "Paired cases": family_report.pair_count,
                "Timed cases": (
                    f"{aggregate.latency_sample_count}/{family_report.pair_count}"
                ),
                "Mean elapsed (s)": (
                    "Unavailable" if aggregate.average_latency_ms is None
                    else f"{aggregate.average_latency_ms / 1000:.1f}"
                ),
                "Analyst effort / case (min)": (
                    f"{effort_by_family[family][summary.arm]:.2f} · "
                    f"{len(effort_values)}/{family_report.pair_count}"
                ),
                "Priced cases": f"{priced_cases}/{family_report.pair_count}",
                "Mean known cost / case (USD)": (
                    known_cost if known_cost == "Unavailable" else f"${known_cost}"
                ),
                "Judgment accuracy": quality[summary.arm]["judgment_accuracy"]["label"],
                "Required-action coverage": (
                    quality[summary.arm]["required_action_coverage"]["label"]
                ),
            })

    pooled_quality = _quality_points(store, report)
    macro_rows = []
    for pooled_summary in report.summaries:
        arm = pooled_summary.arm
        summaries = [items[arm] for items in summary_by_family.values()]
        timed_values = [
            item.aggregate.average_latency_ms
            for item in summaries
            if item.aggregate.average_latency_ms is not None
        ]
        cost_values = [
            Decimal(item.aggregate.average_known_cost_usd) for item in summaries
        ]
        effort_values = [
            effort[arm] for effort in effort_by_family.values() if arm in effort
        ]
        judgment_values = [
            quality[arm]["judgment_accuracy"]["value"]
            for quality in quality_by_family.values()
            if quality[arm]["judgment_accuracy"]["value"] is not None
        ]
        action_values = [
            quality[arm]["required_action_coverage"]["value"]
            for quality in quality_by_family.values()
            if quality[arm]["required_action_coverage"]["value"] is not None
        ]
        macro_rows.append({
            "Architecture": _ARM_LABELS[arm],
            "Equal-family mean elapsed (s)": _macro_mean(
                [value / 1000 for value in timed_values], family_count, " s",
            ),
            "Equal-family analyst effort (min)": _macro_mean(
                effort_values, family_count, " min",
            ),
            "Families with effort": f"{len(effort_values)}/{family_count}",
            "Families with time": f"{len(timed_values)}/{family_count}",
            "Equal-family known cost / case (USD)": _macro_cost(
                cost_values, family_count,
            ),
            "Families with known subtotals": f"{len(cost_values)}/{family_count}",
            "Fully priced families": (
                f"{sum(item.aggregate.unknown_charge_count == 0 for item in summaries)}"
                f"/{family_count}"
            ),
            "Equal-family judgment accuracy": _macro_mean(
                judgment_values, family_count, "%",
            ),
            "Pooled judgment accuracy": pooled_quality[arm]["judgment_accuracy"]["label"],
            "Equal-family required-action coverage": _macro_mean(
                action_values, family_count, "%",
            ),
            "Pooled required-action coverage": (
                pooled_quality[arm]["required_action_coverage"]["label"]
            ),
        })

    st.markdown("**Metric by family**")
    measure = st.selectbox(
        "Measure",
        tuple(_FAMILY_CHART_METRICS),
        format_func=lambda item: _FAMILY_CHART_METRICS[item][0],
        key="overview_family_metric",
    )
    option = _family_metric_option(family_reports, measure, quality_by_family)
    st.echarts_chart(
        option, width="stretch",
        height=max(320, min(480, 220 + 48 * len(family_reports))),
        key="overview_family_metric_chart",
    )
    st.caption(
        "Bars compare the selected measure across complete family pairs. The table shows "
        "coverage and denominators. Known cost excludes unknown charges."
    )
    st.markdown("**Results by family**")
    st.dataframe(family_rows, hide_index=True, width="stretch", key="overview_family_results")
    st.markdown("**Equal-family macro average**")
    st.caption(
        "This table gives each represented family equal weight and reports usable family "
        "coverage for each metric. Pooled quality weights labeled judgments or required actions. "
        "Known cost excludes unknown charges. A family is fully priced only when every "
        "selected case has a complete cost."
    )
    st.dataframe(macro_rows, hide_index=True, width="stretch", key="overview_family_macro")


def _quality_points(store, report):
    option = _aggregate_quality_option(store, report)
    points = {}
    for position, summary in enumerate(report.summaries):
        points[summary.arm] = {}
        for index, criterion in enumerate((
            "judgment_accuracy", "required_action_coverage",
        )):
            point = option["series"][index]["data"][position]
            points[summary.arm][criterion] = {
                "label": point["label"]["formatter"],
                "value": point["value"],
            }
    return points


def _family_metric_option(family_reports, measure, quality_by_family):
    metric_label, unit_label = _FAMILY_CHART_METRICS[measure]
    family_labels = [
        _FAMILY_LABELS.get(family, "Other") for family, _ in family_reports
    ]
    arms = tuple(summary.arm for summary in family_reports[0][1].summaries)
    series = []
    for arm in arms:
        data = []
        for family, family_report in family_reports:
            summary_by_arm = {
                item.arm: item for item in family_report.summaries
            }
            summary = summary_by_arm.get(arm)
            comparisons = tuple(
                item for item in family_report.comparisons if item.arm is arm
            )
            value = None
            if measure == "elapsed_time":
                aggregate = summary.aggregate if summary is not None else None
                elapsed = aggregate.average_latency_ms if aggregate is not None else None
                value = None if elapsed is None else round(elapsed / 1000, 2)
                timed = aggregate.latency_sample_count if aggregate is not None else 0
                detail = f"{timed}/{family_report.pair_count} timed"
            elif measure == "analyst_effort":
                effort = [item.metrics.human_handling_ms for item in comparisons]
                value = round(fmean(effort) / 60_000, 2) if effort else None
                detail = f"{len(effort)}/{family_report.pair_count} modeled"
            elif measure == "known_cost":
                aggregate = summary.aggregate if summary is not None else None
                cost = aggregate.average_known_cost_usd if aggregate is not None else None
                value = None if cost is None else float(Decimal(cost))
                priced = sum(
                    item.metrics.cost.unknown_charge_count == 0 for item in comparisons
                )
                unpriced = sum(
                    item.metrics.cost.unknown_charge_count for item in comparisons
                )
                detail = (
                    f"{priced}/{family_report.pair_count} priced · "
                    f"{unpriced} unpriced charges"
                )
            else:
                point = quality_by_family[family].get(arm, {}).get(measure)
                score = point.get("value") if point is not None else None
                value = None if score is None else round(score, 1)
                detail = point["label"] if point is not None else "Unavailable"
            data.append({"name": detail, "value": value})
        series.append({
            "name": _ARM_LABELS[arm],
            "type": "bar",
            "data": data,
            "barMaxWidth": 30,
            "itemStyle": {"color": _ARM_COLORS[arm]},
            "emphasis": {"focus": "series"},
        })

    axis = {
        "type": "value",
        "name": unit_label,
        "min": 0,
        "axisLabel": {"color": _CHART_MUTED},
        "axisLine": {"lineStyle": {"color": _CHART_GRID}},
        "splitLine": {"lineStyle": {"color": _CHART_GRID}},
    }
    if measure in ("judgment_accuracy", "required_action_coverage"):
        axis["max"] = 100
    return {
        **_chart_base(),
        "aria": {
            "enabled": True,
            "description": (
                f"Grouped bars compare {metric_label.lower()} across selected "
                "incident families and response architectures. Missing observations "
                "remain blank."
            ),
        },
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
        },
        "legend": {
            "type": "scroll", "bottom": 0,
            "textStyle": {"color": _CHART_MUTED},
        },
        "grid": {
            "left": 72, "right": 24, "top": 22, "bottom": 66,
            "containLabel": True,
        },
        "xAxis": {
            "type": "category",
            "data": family_labels,
            "axisLabel": {"color": _CHART_TEXT, "interval": 0},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "yAxis": axis,
        "series": series,
    }


def _macro_mean(values, family_count, suffix):
    if not values:
        return f"Unavailable · 0/{family_count} families"
    return f"{fmean(values):.1f}{suffix} · {len(values)}/{family_count} families"


def _macro_cost(values, family_count):
    if not values:
        return f"Unavailable · 0/{family_count} families"
    mean = sum(values, Decimal("0")) / Decimal(len(values))
    return f"${mean.quantize(Decimal('0.000001')):.6f} · {len(values)}/{family_count} families"


def _experiment_source(store, manifest: StoredExperimentManifest):
    """Load the declared scope and saved summaries for one experiment trial."""
    try:
        document = json.loads(manifest.manifest_json)
        scenario_ids = tuple(sorted(
            scenario_id
            for profile in document["profiles"]
            for scenario_id in profile["scenario_ids"]
        ))
        family_by_scenario = {
            scenario_id: ScenarioFamily(profile["scenario_family"])
            for profile in document["profiles"]
            for scenario_id in profile["scenario_ids"]
        }
        arms = tuple(ExperimentArm(value) for value in document["arms"])
        baseline = ExperimentArm(document["baseline_arm"])
        setting_overrides = tuple(document["profile_setting_overrides"])
    except (KeyError, TypeError, ValueError):
        raise RunStoreError("Stored experiment manifest is invalid") from None
    memberships = store.list_experiment_memberships(
        manifest.experiment_id,
        trial_index=manifest.trial_index,
    )
    summaries = []
    for membership in memberships:
        snapshot = store.get(membership.run_id)
        if snapshot is None:
            raise RunStoreError("Experiment membership references a missing run")
        summaries.append(snapshot.summary)
    return (
        tuple(summaries), scenario_ids, family_by_scenario, arms, baseline, setting_overrides,
    )


def _scenario_family(scenario_id):
    prefixes = (
        ("frontier-phishing-", ScenarioFamily.PHISHING),
        ("frontier-endpoint-malware-", ScenarioFamily.ENDPOINT_MALWARE),
        ("frontier-cloud-workload-", ScenarioFamily.COMPROMISED_CLOUD_WORKLOAD),
        ("frontier-insider-risk-", ScenarioFamily.INSIDER_RISK),
        ("frontier-dlp-exfiltration-", ScenarioFamily.DLP_EXFILTRATION),
        ("frontier-dlp-", ScenarioFamily.DLP_EXFILTRATION),
    )
    for prefix, family in prefixes:
        if scenario_id.startswith(prefix):
            return family
    return "other"


def _label_coverage(store, group_rows, scenario_ids):
    label_counts = {}
    required_counts = {}
    possible_labels = 0
    labeled_total = 0
    for scenario_id in scenario_ids:
        scenario_rows = [row for row in group_rows if row.scenario_id == scenario_id]
        snapshot = store.get(scenario_rows[0].run_id) if scenario_rows else None
        ground_truth = _ground_truth(snapshot)
        question_ids = set(_decision_question_ids(snapshot))
        labels = _labeled_question_count(ground_truth, question_ids)
        label_counts[scenario_id] = labels
        required_counts[scenario_id] = len(ground_truth.get("required_actions", []))
        if ground_truth and question_ids:
            possible_labels += len(question_ids)
            labeled_total += labels
    return label_counts, required_counts, labeled_total, possible_labels


def _render_outcome_table(
    store, group_rows, scenario_ids, selected_arms, label_counts, required_counts, pairs, report,
    *, coverage_arms=None,
) -> None:
    paired_scope = len(selected_arms) >= 2
    paired_run_ids = {
        run_id for pair in pairs for run_id in pair.run_ids
    }
    recorded_arms = {row.arm for row in group_rows if row.scenario_id in scenario_ids}
    rows_by_arm: dict[ExperimentArm, list[RunSummary]] = defaultdict(list)
    for row in group_rows:
        if (
            row.scenario_id in scenario_ids
            and (not paired_scope or row.run_id in paired_run_ids)
        ):
            rows_by_arm[row.arm].append(row)
    delta_rows_by_arm = {
        summary.arm: row
        for summary, row in zip(report.summaries, _overview_delta_rows(report), strict=True)
    } if report is not None else {}

    table = []
    displayed_arms = coverage_arms or cohort_arms((*recorded_arms, *selected_arms))
    for arm in displayed_arms:
        arm_rows = [row for row in rows_by_arm.get(arm, ()) if row.scenario_id in scenario_ids]
        if arm not in selected_arms:
            run_status = "Not selected" if arm in recorded_arms else "Not run"
            table.append(_empty_outcome_row(arm, run_status))
            continue
        if not arm_rows:
            run_status = "No complete pairs" if paired_scope else "Not run"
            table.append(_empty_outcome_row(arm, run_status))
            continue

        snapshots = [store.get(row.run_id) for row in arm_rows]
        snapshots = [snapshot for snapshot in snapshots if snapshot is not None]
        status_counts = Counter(row.terminal_outcome for row in arm_rows)
        metrics = [snapshot.metrics for snapshot in snapshots]
        labels = sum(label_counts.get(item.summary.scenario_id, 0) for item in snapshots)
        expected_actions = sum(
            required_counts.get(item.summary.scenario_id, 0) for item in snapshots
        )
        evaluations = _evaluations_by_snapshot(store, snapshots)
        scenario_by_run = {
            item.summary.run_id: item.summary.scenario_id for item in snapshots
        }
        score_samples = _criterion_samples(
            evaluations, scenario_by_run, label_counts, required_counts,
        )
        judgment = _score_with_denominator(score_samples.get("judgment_accuracy", ()), labels)
        proposals = _score_with_denominator(
            score_samples.get("required_action_coverage", ()), expected_actions,
        )
        complete_times = [
            item.metrics.total_latency_ms for item in snapshots
            if item.metrics.unknown_duration_count == 0
        ]
        elapsed = _mean_with_coverage(
            complete_times, len(snapshots), suffix="s", divisor=1000,
        )
        human_minutes = _mean_with_coverage(
            [item.metrics.human_handling_ms for item in snapshots], len(snapshots),
            suffix="min", divisor=60_000,
        )
        unknowns = (
            sum(item.metrics.cost.unknown_charge_count for item in snapshots),
            sum(item.metrics.unknown_duration_count for item in snapshots),
        )
        deltas = delta_rows_by_arm.get(arm, {})
        table.append({
            "Architecture": _ARM_LABELS[arm],
            "Run status": _status_text(status_counts),
            "Judgment": judgment,
            "Proposals": proposals,
            "Action success / dispatch": _action_dispatch_outcome(metrics),
            "Blocked / attempts": _action_attempt_status(metrics, "action_blocked_count"),
            "Skipped / attempts": _action_attempt_status(metrics, "action_skipped_count"),
            "End-to-end": elapsed,
            "Modeled handling": human_minutes,
            "Known cost / case (USD)": _known_cost_text(metrics, unknowns[0]),
            "Fully priced cases": _priced_case_coverage(metrics),
            "Mean time delta / case": deltas.get("Mean time delta / case", "Unavailable"),
            "Mean known cost delta / case": deltas.get(
                "Mean known cost delta / case", "Unavailable",
            ),
            "Mean total cost delta / case": deltas.get(
                "Mean total cost delta / case", "Unavailable",
            ),
        })

    decision_columns = (
        "Architecture", "Run status", "Judgment", "Proposals", "Action success / dispatch",
        "Blocked / attempts", "Skipped / attempts",
    )
    timing_columns = (
        "Architecture", "End-to-end", "Modeled handling", "Mean time delta / case",
    )
    cost_columns = (
        "Architecture", "Known cost / case (USD)",
        "Fully priced cases", "Mean known cost delta / case",
        "Mean total cost delta / case",
    )
    st.markdown("**Decision and action outcomes**")
    st.dataframe(
        [{column: row[column] for column in decision_columns} for row in table],
        hide_index=True, width="stretch", key="overview_outcomes",
    )
    st.markdown("**Time and modeled analyst work**")
    st.dataframe(
        [{column: row[column] for column in timing_columns} for row in table],
        hide_index=True, width="stretch", key="overview_timing",
    )
    st.markdown("**Cost and baseline deltas**")
    st.dataframe(
        [{column: row[column] for column in cost_columns} for row in table],
        hide_index=True, width="stretch", key="overview_efficiency",
    )
    scope = (
        f"complete paired cases ({len(pairs)} cases); incomplete scenarios are excluded"
        if paired_scope else f"all selected runs ({len(scenario_ids)} cases)"
    )
    delta_note = (
        f"Deltas are architecture minus {_ARM_LABELS[report.baseline_arm]}; negative values "
        "are lower recorded values, not a quality ranking. Time deltas show complete timing "
        "pairs. Known-cost deltas use all subtotal pairs; total-cost deltas use only fully "
        "priced pairs. The samples can differ. "
        if report is not None else "Baseline deltas are unavailable without a complete pair. "
    )
    st.caption(
        f"Summary values use {scope}. "
        "Proposals include safely blocked approvals. Action success is successful dispatches / "
        "all dispatches. Blocked and skipped counts include action attempts after decision "
        "gates; candidates held for review remain in run status and proposal coverage. "
        "End-to-end time "
        "includes modeled queue delay and analyst handling. Known cost is a per-case mean; fully priced "
        f"cases exclude runs with unknown charges. {delta_note}"
        "Mean calls per case use E for enrichment, L for LLM, TS for TypeSafe, "
        "GD for Gemini Decision, and MCP for tool calls."
    )


def _render_architecture_summary(store: RunStore, report: ComparisonReport) -> None:
    st.caption(
        "Failed runs included: " + " · ".join(
            f"{_ARM_LABELS[summary.arm]} "
            f"{summary.aggregate.failed_run_count}/{summary.aggregate.run_count}"
            for summary in report.summaries
        )
    )
    quality_column, tradeoff_column = st.columns((1, 1))
    with quality_column:
        st.markdown("**Decision quality and required actions**")
        st.caption(
            "Bars show labeled judgment accuracy and required-action coverage. "
            "Labels show the score and scored count; missing evaluations remain unscored."
        )
        st.echarts_chart(
            _aggregate_quality_option(store, report),
            width="stretch", height=280, key="overview_aggregate_quality_chart",
        )
    with tradeoff_column:
        st.markdown("**Mean elapsed time and known cost**")
        st.caption(
            "Means include failed and pending runs. Lower values do not imply successful "
            "response. Time combines provider activity, simulated stages, and modeled "
            "analyst delays; cost excludes unknown charges."
        )
        option = _architecture_tradeoff_option(report)
        if option is None:
            st.info("No complete elapsed-time measurements are available.")
        else:
            st.echarts_chart(
                option, width="stretch", height=280,
                key="overview_architecture_summary_tradeoff",
            )

    effort_column, actions_column = st.columns((1, 1))
    with effort_column:
        st.markdown("**Modeled queue delay and analyst handling**")
        st.caption("Mean modeled minutes per case, with queue delay separate from analyst labor.")
        option = _labor_option(report)
        if option is None:
            st.info("No modeled queue delay or analyst handling was recorded.")
        else:
            st.echarts_chart(
                option, width="stretch", height=280,
                key="overview_aggregate_effort_chart",
            )
    with actions_column:
        st.markdown("**Simulated action attempts**")
        st.caption(
            "Stacked counts show successful dispatches, failed dispatches, blocked attempts, "
            "and skipped attempts. Approval candidates held for review are excluded."
        )
        option = _action_status_option(report)
        if option is None:
            st.info("No simulated action attempts were recorded for these pairs.")
        else:
            st.echarts_chart(
                option, width="stretch", height=280,
                key="overview_action_status_chart",
            )


def _empty_outcome_row(arm: ExperimentArm, status: str) -> dict[str, str]:
    return {
        "Architecture": _ARM_LABELS[arm],
        "Run status": status,
        "Judgment": "Unavailable",
        "Proposals": "Unavailable",
        "Action success / dispatch": "Unavailable",
        "Blocked / attempts": "Unavailable",
        "Skipped / attempts": "Unavailable",
        "End-to-end": "Unavailable",
        "Modeled handling": "Unavailable",
        "Known cost / case (USD)": "Unavailable",
        "Fully priced cases": "Unavailable",
        "Mean time delta / case": "Unavailable",
        "Mean known cost delta / case": "Unavailable",
        "Mean total cost delta / case": "Unavailable",
    }


def _render_quality_matrix(
    store, group_rows, scenario_ids, selected_arms, criterion, *, coverage_arms=None,
):
    option = _quality_matrix_option(
        store, group_rows, scenario_ids, selected_arms, criterion, coverage_arms=coverage_arms,
    )
    if option is None:
        st.info("Select at least one scenario to view its evaluation measures.")
        return
    height = max(280, min(600, 210 + 48 * len(scenario_ids)))
    st.echarts_chart(
        option, width="stretch", height=height, key="overview_quality_chart",
    )


def _architecture_tradeoff_option(report):
    series = []
    for summary in report.summaries:
        metrics = summary.aggregate
        if metrics.average_latency_ms is None:
            continue
        elapsed_seconds = metrics.average_latency_ms / 1000
        known_cost = float(Decimal(metrics.average_known_cost_usd))
        priced_count = sum(
            item.metrics.cost.unknown_charge_count == 0
            for item in report.comparisons if item.arm is summary.arm
        )
        detail = (
            f"{metrics.failed_run_count}/{metrics.run_count} failed · "
            f"{metrics.latency_sample_count}/{metrics.run_count} timed · "
            f"{priced_count}/{metrics.run_count} priced · "
            f"{metrics.unknown_charge_count} unpriced charges"
        )
        series.append({
            "name": _ARM_LABELS[summary.arm],
            "type": "scatter",
            "data": [{
                "name": detail,
                "value": [round(elapsed_seconds, 3), known_cost],
            }],
            "symbolSize": 16,
            "itemStyle": {"color": _ARM_COLORS[summary.arm]},
            "emphasis": {"focus": "series", "scale": 1.4},
        })
    if not series:
        return None
    return {
        **_chart_base(),
        "aria": {"enabled": True, "label": {"description": (
            "Mean elapsed time and known cost, including failed and pending runs. "
            "Lower values do not imply successful response. " + "; ".join(
                f"{item['name']}: {item['data'][0]['name']}"
                for item in series
            )
        )}},
        "tooltip": {"trigger": "item"},
        "legend": {
            "type": "scroll", "top": 0, "textStyle": {"color": _CHART_MUTED},
        },
        "grid": {"left": 68, "right": 20, "top": 42, "bottom": 58,
                 "containLabel": True},
        "xAxis": {
            "type": "value", "name": "Mean elapsed (seconds)",
            "nameLocation": "middle", "nameGap": 38,
            "axisLabel": {"color": _CHART_MUTED},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
            "splitLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "yAxis": {
            "type": "value", "name": "Mean known cost per case (USD)",
            "nameLocation": "middle", "nameGap": 48,
            "axisLabel": {"color": _CHART_MUTED},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
            "splitLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "series": series,
    }


def _quality_matrix_option(
    store, group_rows, scenario_ids, selected_arms, criterion, *, coverage_arms=None,
):
    """Build a scenario-by-architecture matrix with explicit coverage states."""
    if not scenario_ids:
        return None
    labels = tuple(_short_scenario_label(item) for item in scenario_ids)
    index_by_scenario = {scenario_id: index for index, scenario_id in enumerate(scenario_ids)}
    rows_by_cell = {
        (row.scenario_id, row.arm): row
        for row in group_rows if row.scenario_id in index_by_scenario
    }
    selected = set(selected_arms)
    data = []
    descriptions = []
    displayed_arms = coverage_arms or cohort_arms((*selected_arms, *(row.arm for row in group_rows)))
    for arm_index, arm in enumerate(displayed_arms):
        for scenario_id, scenario_index in index_by_scenario.items():
            row = rows_by_cell.get((scenario_id, arm))
            snapshot = None
            score = -1
            if row is None:
                name = "Not run"
            elif arm not in selected:
                name = "Not selected"
            else:
                snapshot = store.get(row.run_id)
                evaluations = _evaluations_by_snapshot(store, (snapshot,)).get(
                    row.run_id, (),
                ) if snapshot is not None else ()
                result = _criterion_result(evaluations, criterion)
                if result is None or result.score is None:
                    name = "Unscored"
                else:
                    denominator = _criterion_denominator(
                        criterion, snapshot, _decision_question_ids(snapshot),
                    )
                    if criterion == "required_action_coverage" and denominator == 0:
                        name = "N/A · no required actions"
                    elif criterion == "judgment_accuracy" and denominator == 0:
                        name = "Unscored"
                    else:
                        name = (
                            f"{result.score * 100:.0f}% · "
                            f"{_cell_denominator(criterion, denominator)}"
                        )
                        score = round(result.score * 100, 1)
            context = [scenario_id, _ARM_LABELS[arm], name]
            if row is not None:
                context.append(row.terminal_outcome.replace("_", " "))
            if snapshot is not None:
                context.extend((
                    f"{snapshot.metrics.action_proposal_count} proposals",
                    f"{snapshot.metrics.action_dispatch_count} dispatches",
                ))
            descriptions.append(": ".join(context))
            cell = {
                "name": name,
                "value": [arm_index, scenario_index, score],
                "label": {"formatter": name.replace(" · ", "\n")},
                "tooltip": {"formatter": "<br/>".join(escape(item) for item in context)},
            }
            if name == "N/A · no required actions":
                cell["label"] = {"formatter": "N/A\n0 actions"}
            if score < 0:
                cell["itemStyle"] = {"color": "#292F36"}
            data.append(cell)

    option = {
        **_chart_base(),
        "aria": {"enabled": True, "label": {"description": (
            f"{_CRITERIA[criterion]} by case and architecture. "
            + "; ".join(descriptions)
        )}},
        "tooltip": {"position": "top", "formatter": "{b}"},
        "grid": {"left": 18, "right": 18, "top": 20, "bottom": 88,
                 "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": [_ARM_AXIS_LABELS[arm] for arm in displayed_arms],
            "name": "Architecture", "nameLocation": "middle", "nameGap": 64,
            "axisLabel": {"color": _CHART_MUTED, "interval": 0},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "yAxis": {
            "type": "category", "data": list(labels), "inverse": True,
            "axisLabel": {"color": _CHART_TEXT, "width": 170, "overflow": "truncate"},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "visualMap": {
            "min": 0, "max": 100, "show": False,
            "outOfRange": {"color": "#292F36"},
            "inRange": {"color": ["#293A45", "#5A4A2C", "#28584F"]},
        },
        "series": [{
            "name": _CRITERIA[criterion], "type": "heatmap", "data": data,
            "label": {"show": True, "formatter": "{b}", "color": "#F2F5F7",
                      "fontSize": 11},
            "itemStyle": {"borderColor": "rgba(210, 220, 230, 0.18)", "borderWidth": 2},
            "emphasis": {"itemStyle": {"borderColor": "#CFD6DE", "borderWidth": 2}},
        }],
    }
    return option


def _aggregate_quality_option(store: RunStore, report: ComparisonReport) -> dict:
    """Build a paired-cohort chart for judgment and required-action scores."""
    data_by_criterion = {
        "judgment_accuracy": [],
        "required_action_coverage": [],
    }
    units = {"judgment_accuracy": "labels", "required_action_coverage": "actions"}
    for summary in report.summaries:
        comparisons = tuple(
            item for item in report.comparisons if item.arm is summary.arm
        )
        snapshots = tuple(
            snapshot for item in comparisons
            if (snapshot := store.get(item.run_id)) is not None
        )
        scenario_by_run = {
            snapshot.summary.run_id: snapshot.summary.scenario_id
            for snapshot in snapshots
        }
        label_counts = {
            snapshot.summary.scenario_id: _labeled_question_count(
                _ground_truth(snapshot), set(_decision_question_ids(snapshot)),
            )
            for snapshot in snapshots
        }
        required_counts = {
            snapshot.summary.scenario_id: len(
                _ground_truth(snapshot).get("required_actions", [])
            )
            for snapshot in snapshots
        }
        evaluations_by_run = _evaluations_by_snapshot(store, snapshots)
        samples = _criterion_samples(
            evaluations_by_run,
            scenario_by_run,
            label_counts,
            required_counts,
        )
        expected_by_criterion = {
            "judgment_accuracy": sum(label_counts.values()),
            "required_action_coverage": sum(required_counts.values()),
        }
        for criterion, data in data_by_criterion.items():
            scored = samples.get(criterion, ())
            denominator = sum(weight for _, weight in scored)
            expected = expected_by_criterion[criterion]
            if denominator:
                score = sum(value * weight for value, weight in scored) / denominator
                matches = round(score * denominator)
                coverage = (
                    f" · {denominator}/{expected} scored"
                    if expected and denominator != expected else ""
                )
                name = f"{matches}/{denominator} {units[criterion]}{coverage}"
                value = round(score * 100, 1)
                label = f"{value:.1f}% · {matches}/{denominator}{coverage}"
            elif criterion == "required_action_coverage" and expected == 0 and any(
                _criterion_result(evaluations, criterion) is not None
                for evaluations in evaluations_by_run.values()
            ):
                name = label = "N/A · no required actions"
                value = None
            else:
                name = f"Unscored · 0/{expected} {units[criterion]}"
                value = None
                label = name
            data.append({
                "name": name,
                "value": value,
                "label": {
                    "show": True,
                    "position": "right",
                    "formatter": label,
                    "color": _CHART_TEXT,
                },
            })

    series = []
    for index, (criterion, label) in enumerate((
        ("judgment_accuracy", "Judgment accuracy"),
        ("required_action_coverage", "Required-action coverage"),
    )):
        series.append({
            "name": label,
            "type": "bar",
            "data": data_by_criterion[criterion],
            "barMaxWidth": 18,
            "itemStyle": {"color": ("#7AB6AD", "#D3A267")[index]},
        })
    return {
        **_chart_base(),
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": "{a}<br/>{b}<br/>{c}%",
        },
        "legend": {"bottom": 0, "textStyle": {"color": _CHART_MUTED}},
        "grid": {"left": 12, "right": 120, "top": 14, "bottom": 58,
                 "containLabel": True},
        "xAxis": {
            "type": "value", "min": 0, "max": 100, "name": "Score (%)",
            "nameLocation": "middle", "nameGap": 28,
            "axisLabel": {"color": _CHART_MUTED, "formatter": "{value}%"},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
            "splitLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "yAxis": {
            "type": "category",
            "data": [_ARM_LABELS[item.arm] for item in report.summaries],
            "inverse": True,
            "axisLabel": {"color": _CHART_TEXT},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "series": series,
    }


def _action_status_option(report: ComparisonReport) -> dict | None:
    """Build a stacked chart of post-gate action-attempt outcomes."""
    statuses = (
        ("Successful", "action_success_count", "#5C988B"),
        ("Failed", "action_failure_count", "#B96868"),
        ("Blocked", "action_blocked_count", "#D3A267"),
        ("Skipped", "action_skipped_count", "#87919D"),
    )
    summaries = tuple(report.summaries)
    if not any(
        getattr(summary.aggregate, field)
        for summary in summaries
        for _, field, _ in statuses
    ):
        return None
    return {
        **_chart_base(),
        "aria": {
            "enabled": True,
            "description": "Simulated action attempts. " + "; ".join(
                _ARM_LABELS[item.arm] + ": " + ", ".join(
                    f"{label.lower()} {getattr(item.aggregate, field)}"
                    for label, field, _ in statuses
                ) for item in summaries
            ) + ". Approval candidates held for review are excluded.",
        },
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"bottom": 0, "textStyle": {"color": _CHART_MUTED}},
        "grid": {"left": 148, "right": 18, "top": 14, "bottom": 58,
                 "containLabel": True},
        "xAxis": {
            "type": "value", "name": "Action attempts",
            "nameLocation": "middle", "nameGap": 26,
            "axisLabel": {"color": _CHART_MUTED},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
            "splitLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "yAxis": {
            "type": "category",
            "data": [_ARM_LABELS[item.arm] for item in summaries],
            "inverse": True,
            "axisLabel": {"color": _CHART_TEXT},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "series": [
            {
                "name": label,
                "type": "bar",
                "stack": "action-attempts",
                "data": [getattr(item.aggregate, field) for item in summaries],
                "itemStyle": {"color": color},
                "barMaxWidth": 20,
            }
            for label, field, color in statuses
        ],
    }


def _render_time_and_effort(report: ComparisonReport) -> None:
    timing, labor = st.columns((1.2, 1))
    with timing:
        st.subheader("Elapsed time by scenario")
        st.caption(
            "End-to-end elapsed time includes modeled queue delay and analyst handling. Failed runs "
            "remain included; zero and unknown durations cannot appear on the log scale."
        )
        option = _elapsed_time_option(report)
        if option is not None:
            st.echarts_chart(
                option, width="stretch", height=360, key="overview_latency_chart",
            )
        else:
            st.info("No paired run has a complete elapsed-time measurement.")
    with labor:
        st.subheader("Modeled queue delay and analyst work")
        st.caption("Queue delay and analyst labor use configured simulation values.")
        option = _labor_option(report)
        if option is None:
            st.info("No modeled queue delay or analyst handling was recorded for these runs.")
        else:
            st.echarts_chart(
                option, width="stretch", height=360,
                key="overview_labor_chart",
            )


def _render_cost_profile(report: ComparisonReport) -> None:
    costs, tradeoff = st.columns((1, 1.2))
    with costs:
        st.subheader("Mean known cost by source")
        st.caption(
            "Bars show known USD per case. Unpriced charges are excluded and counted in "
            "the architecture outcomes table."
        )
        st.echarts_chart(
            _cost_option(report), width="stretch", height=360,
            key="overview_cost_chart",
        )
    with tradeoff:
        st.subheader("Mean elapsed time and known cost")
        st.caption(
            "Means across paired cases include failed and pending runs. Lower values do "
            "not imply successful response. Cost excludes unknown charges."
        )
        option = _architecture_tradeoff_option(report)
        if option is not None:
            st.echarts_chart(
                option, width="stretch", height=360, key="overview_tradeoff_chart",
            )
        else:
            st.info("No paired runs have complete elapsed-time measurements.")


def _elapsed_time_option(report):
    comparisons = report.comparisons
    scenario_ids = tuple(dict.fromkeys(item.metrics.scenario_id for item in comparisons))
    scenario_labels = tuple(_short_scenario_label(item) for item in scenario_ids)
    series = []
    for arm in (item.arm for item in report.summaries):
        by_scenario = {
            item.metrics.scenario_id: item for item in comparisons if item.arm is arm
        }
        values = []
        for scenario_index, scenario_id in enumerate(scenario_ids):
            item = by_scenario[scenario_id]
            elapsed_seconds = item.metrics.total_latency_ms / 1000
            if item.metrics.unknown_duration_count or elapsed_seconds <= 0:
                values.append(None)
                continue
            values.append({
                "name": f"{scenario_id} · {item.metrics.terminal_outcome}",
                "value": [scenario_labels[scenario_index], elapsed_seconds],
            })
        if any(point is not None for point in values):
            series.append({
                "name": _ARM_LABELS[arm], "type": "scatter", "data": values,
                "symbolSize": 9, "itemStyle": {"color": _ARM_COLORS[arm]},
                "emphasis": {"focus": "series"},
            })
    if not series:
        return None
    return {
        **_chart_base(),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}},
        "legend": {
            "type": "scroll", "top": 0, "textStyle": {"color": _CHART_MUTED},
        },
        "grid": {"left": 70, "right": 18, "top": 38, "bottom": 74, "containLabel": True},
        "xAxis": {
            "type": "category", "data": list(scenario_labels), "name": "Scenario",
            "nameLocation": "middle", "nameGap": 46,
            "axisLabel": {"color": _CHART_MUTED, "rotate": 28, "interval": 0},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
            "splitLine": {"show": False},
        },
        "yAxis": {
            "type": "log", "name": "Elapsed time (seconds, log scale)",
            "nameLocation": "middle", "nameGap": 52,
            "axisLabel": {"color": _CHART_MUTED},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
            "splitLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "series": series,
    }


def _case_metric_option(report, measure):
    if measure not in ("elapsed_time", "known_cost"):
        raise ValueError(f"Unsupported case metric: {measure}")

    scenario_ids = tuple(sorted({
        item.metrics.scenario_id for item in report.comparisons
    }))
    scenario_labels = _case_axis_labels(scenario_ids)
    scenario_label_by_id = dict(zip(scenario_ids, scenario_labels, strict=True))
    arms = tuple(item.arm for item in report.summaries)
    series = []
    for arm_index, arm in enumerate(arms):
        points = []
        for item in report.comparisons:
            if item.arm is not arm:
                continue
            metrics = item.metrics
            if measure == "elapsed_time":
                if metrics.unknown_duration_count:
                    continue
                value = metrics.total_latency_ms / 1000
                if value <= 0:
                    continue
                name = f"{metrics.scenario_id} · {metrics.terminal_outcome}"
            else:
                value = float(Decimal(metrics.cost.total_known_cost_usd))
                name = f"{metrics.scenario_id} · {metrics.terminal_outcome}"
                if metrics.cost.unknown_charge_count:
                    name += f" · {metrics.cost.unknown_charge_count} unpriced charges"
            point = {
                "name": name,
                "value": [value, scenario_label_by_id[metrics.scenario_id]],
            }
            if measure == "known_cost":
                point["symbol"] = "diamond" if metrics.cost.unknown_charge_count else "circle"
            points.append(point)
        if points:
            series.append({
                "name": _case_chart_arm_label(arm), "type": "scatter", "data": points,
                "symbolSize": 9,
                "symbolOffset": [0, (arm_index - (len(arms) - 1) / 2) * 7],
                "itemStyle": {"color": _ARM_COLORS[arm]},
                "emphasis": {"focus": "series", "scale": 1.25},
            })
    if not series:
        return None

    if measure == "elapsed_time":
        axis_type = "log"
        axis_name = "Elapsed time (seconds)"
    else:
        axis_type = "value"
        axis_name = "Known cost per case (USD)"
    return {
        **_chart_base(),
        "tooltip": {"trigger": "item", "formatter": "{a}<br/>{b}<br/>{c}"},
        "legend": {
            "type": "plain", "orient": "horizontal", "top": 0,
            "left": 0, "right": 0, "itemGap": 8,
            "textStyle": {"color": _CHART_MUTED, "fontSize": 10},
        },
        "grid": {"left": 92, "right": 18, "top": 56, "bottom": 48, "containLabel": True},
        "xAxis": {
            "type": axis_type, "name": axis_name,
            "nameLocation": "middle", "nameGap": 34,
            "axisLabel": {"color": _CHART_MUTED},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
            "splitLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "yAxis": {
            "type": "category", "data": list(scenario_labels), "inverse": True,
            "axisLabel": {"color": _CHART_MUTED, "width": 160, "overflow": "truncate"},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
            "splitLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "series": series,
    }


def _labor_option(report):
    values: dict[ExperimentArm, list] = defaultdict(list)
    for item in report.comparisons:
        values[item.arm].append(item.metrics)
    arms = tuple(item.arm for item in report.summaries)
    labels = [_ARM_AXIS_LABELS[arm] for arm in arms]
    queue = [
        fmean(item.human_queue_ms for item in values[arm]) / 60_000
        for arm in arms
    ]
    handling = [
        fmean(item.human_handling_ms for item in values[arm]) / 60_000
        for arm in arms
    ]
    if not any(queue) and not any(handling):
        return None
    return {
        **_chart_base(),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"bottom": 0, "textStyle": {"color": _CHART_MUTED}},
        "grid": {"left": 58, "right": 12, "top": 18, "bottom": 64, "containLabel": True},
        "xAxis": {
            "type": "category", "data": labels,
            "axisLabel": {"color": _CHART_MUTED, "interval": 0},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "yAxis": {
            "type": "value", "name": "Minutes per case", "nameLocation": "middle",
            "nameGap": 45, "axisLabel": {"color": _CHART_MUTED},
            "splitLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "series": [
            {"name": "Modeled queue delay", "type": "bar", "data": queue,
             "itemStyle": {"color": "#8C9EAC"}},
            {"name": "Modeled analyst handling", "type": "bar", "data": handling,
             "itemStyle": {"color": "#D3A267"}},
        ],
    }


def _cost_option(report):
    values: dict[ExperimentArm, list] = defaultdict(list)
    components = list(_COMPONENT_LABELS.values())
    for item in report.comparisons:
        categories = cost_categories(item.metrics.cost)
        categories["Analyst labor"] = categories.pop("Human labor")
        values[item.arm].append(categories)
        for label in categories:
            if label not in components:
                components.append(label)
    arms = tuple(item.arm for item in report.summaries)
    series = []
    for component_index, label in enumerate(components):
        data = []
        for arm in arms:
            breakdowns = values[arm]
            data.append(
                fmean(float(Decimal(item.get(label, "0"))) for item in breakdowns)
                if breakdowns else None
            )
        series.append({
            "name": label, "type": "bar", "stack": "known-cost", "data": data,
            "itemStyle": {"color": (
                _COMPONENT_COLORS[component_index]
                if component_index < len(_COMPONENT_COLORS) else _CHART_MUTED
            )},
        })
    return {
        **_chart_base(),
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"type": "scroll", "bottom": 0,
                   "textStyle": {"color": _CHART_MUTED}},
        "grid": {"left": 58, "right": 16, "top": 18, "bottom": 70, "containLabel": True},
        "xAxis": {
            "type": "category", "data": [_ARM_AXIS_LABELS[arm] for arm in arms],
            "axisLabel": {"color": _CHART_MUTED, "interval": 0},
            "axisLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "yAxis": {
            "type": "value", "name": "Known USD per case", "nameLocation": "middle",
            "nameGap": 45, "axisLabel": {"color": _CHART_MUTED},
            "splitLine": {"lineStyle": {"color": _CHART_GRID}},
        },
        "series": series,
    }


def _chart_base():
    return {
        "backgroundColor": "transparent",
        "textStyle": {"color": _CHART_TEXT, "fontFamily": "sans-serif"},
    }


def _render_measurements(store: RunStore, report: ComparisonReport) -> None:
    rows = _measurement_rows(report)
    for row, summary in zip(rows, report.summaries, strict=True):
        snapshots = [
            store.get(item.run_id)
            for item in report.comparisons if item.arm is summary.arm
        ]
        row["Calls / case"] = _tool_activity(
            [snapshot for snapshot in snapshots if snapshot is not None]
        )
    st.dataframe(
        rows, hide_index=True, width="stretch", key="overview_metrics",
    )
    st.caption(
        "Paired scenarios contain one saved run per selected architecture. Time deltas require "
        "complete durations; total-cost deltas require complete charge records. Deltas are "
        "run minus baseline. Known-cost deltas include recorded charges only; percentiles "
        "describe this selected case mix."
    )


def _overview_delta_rows(report: ComparisonReport) -> list[dict[str, str]]:
    return [
        {
            "Architecture": _ARM_LABELS[summary.arm],
            "Mean time delta / case": (
                f"{_signed_time_delta(summary.mean_execution_latency_delta_ms)} · "
                f"{summary.latency_pair_count}/{report.pair_count}"
            ),
            "Mean known cost delta / case": (
                f"{_signed_currency(summary.mean_known_cost_delta_usd)} · "
                f"{report.pair_count} subtotal pairs · "
                f"{summary.cost_pair_count}/{report.pair_count} fully priced"
            ),
            "Mean total cost delta / case": (
                f"{_signed_currency(summary.mean_total_cost_delta_usd)} · "
                f"{summary.cost_pair_count}/{report.pair_count} fully priced"
            ),
        }
        for summary in report.summaries
    ]


def _signed_time_delta(value: float | None) -> str:
    if value is None:
        return "Unavailable"
    sign = "+" if value >= 0 else "−"
    return f"{sign}{abs(value) / 1000:.1f} s"


def _signed_currency(value: str | None) -> str:
    if value is None:
        return "Unavailable"
    amount = Decimal(value)
    sign = "+" if amount >= 0 else "−"
    rounded = abs(amount).quantize(Decimal("0.000001"))
    return f"{sign}${rounded:.6f}"


def _measurement_rows(report: ComparisonReport) -> list[dict[str, str]]:
    summaries = {item.arm: item for item in report.summaries}
    rows_by_arm: dict[ExperimentArm, list] = defaultdict(list)
    for item in report.comparisons:
        rows_by_arm[item.arm].append(item)
    table = []
    for arm, summary in summaries.items():
        metrics = summary.aggregate
        table.append({
            "Architecture": _ARM_LABELS[arm],
            "Paired scenarios": str(report.pair_count),
            "Complete timing pairs": str(summary.latency_pair_count),
            "Complete cost pairs": str(summary.cost_pair_count),
            "Mean time (ms)": _value(metrics.average_latency_ms),
            "P50 time (ms)": _value(metrics.p50_latency_ms),
            "P95 time (ms)": _value(metrics.p95_latency_ms),
            "Mean Δ time (ms)": _value(summary.mean_execution_latency_delta_ms),
            "Mean known cost / case (USD)": _currency(metrics.average_known_cost_usd),
            "Mean Δ known cost (USD)": _currency(summary.mean_known_cost_delta_usd),
            "Mean Δ total cost (USD)": _value(summary.mean_total_cost_delta_usd),
            "Unknown charges": str(metrics.unknown_charge_count),
            "Unknown durations": str(metrics.unknown_duration_count),
            "Modeled queue / case (ms)": _mean(
                item.metrics.human_queue_ms for item in rows_by_arm[arm]
            ),
            "Modeled handling / case (ms)": _mean(
                item.metrics.human_handling_ms for item in rows_by_arm[arm]
            ),
            "Action success / dispatch": _ratio(
                metrics.action_success_count, metrics.action_dispatch_count,
            ),
            "Blocked / attempts": _action_attempt_status(
                [item.metrics for item in rows_by_arm[arm]], "action_blocked_count",
            ),
            "Skipped / attempts": _action_attempt_status(
                [item.metrics for item in rows_by_arm[arm]], "action_skipped_count",
            ),
        })
    return table


def _render_scenario_differences(report: ComparisonReport) -> None:
    st.dataframe([
        {
            "Scenario": item.metrics.scenario_id,
            "Architecture": _ARM_LABELS[item.arm],
            "Outcome": item.metrics.terminal_outcome,
            "Time (ms)": str(item.metrics.total_latency_ms),
            "Δ time (ms)": _value(item.execution_latency_delta_ms),
            "Known cost (USD)": item.metrics.cost.total_known_cost_usd,
            "Δ known cost (USD)": item.known_cost_delta_usd,
            "Total cost Δ (USD)": _value(item.total_cost_delta_usd),
            "Modeled queue (ms)": str(item.metrics.human_queue_ms),
            "Modeled handling (ms)": str(item.metrics.human_handling_ms),
            "Action success / dispatch": _ratio(
                item.metrics.action_success_count, item.metrics.action_dispatch_count,
            ),
            "Blocked / attempts": _action_attempt_status(
                (item.metrics,), "action_blocked_count",
            ),
            "Skipped / attempts": _action_attempt_status(
                (item.metrics,), "action_skipped_count",
            ),
        }
        for item in report.comparisons
    ], hide_index=True, width="stretch", key="overview_scenarios")


def _render_evaluation_details(store, report):
    coverage = {}
    for comparison in report.comparisons:
        snapshot = store.get(comparison.run_id)
        ground_truth = _ground_truth(snapshot)
        question_ids = set(_decision_question_ids(snapshot))
        if ground_truth and question_ids:
            coverage[comparison.metrics.scenario_id] = {
                "labeled": _labeled_question_count(ground_truth, question_ids),
                "possible": len(question_ids),
                "required": len(ground_truth.get("required_actions", [])),
                "missing": tuple(sorted(
                    question_ids - _labeled_question_ids(ground_truth, question_ids)
                )),
            }
    if coverage:
        st.dataframe([
            {
                "Scenario": scenario_id,
                "Labeled questions": f"{value['labeled']} / {value['possible']}",
                "Required actions": str(value["required"]),
                "Missing labels": ", ".join(value["missing"]) or "None",
            }
            for scenario_id, value in sorted(coverage.items())
        ], hide_index=True, width="stretch", key="overview_label_coverage")
    for limitation in EVALUATION_LIMITATIONS:
        st.markdown(f"- {limitation}")
    evaluations = {}
    for comparison in report.comparisons:
        snapshot = store.get(comparison.run_id)
        if snapshot is None:
            continue
        for evaluation in _evaluations_by_snapshot(store, (snapshot,)).get(snapshot.summary.run_id, ()):
            evaluations[(comparison.metrics.scenario_id, comparison.arm)] = evaluation
    if evaluations:
        st.dataframe([
            {
                "Scenario": scenario_id,
                "Architecture": _ARM_LABELS[arm],
                "Criterion": result.criterion,
                "Score": "Unavailable" if result.score is None else f"{result.score:.0%}",
                "Details": result.details or "",
            }
            for (scenario_id, arm), evaluation in sorted(
                evaluations.items(), key=lambda item: (item[0][0], item[0][1].value),
            )
            for result in evaluation.criteria
        ], hide_index=True, width="stretch", key="overview_evaluation_details")


def _evaluations_by_snapshot(store, snapshots):
    return {
        snapshot.summary.run_id: tuple(
            evaluation for evaluation in store.list_evaluations(snapshot.summary.run_id)
            if evaluation.evaluator_version == EVALUATOR_VERSION
        )
        for snapshot in snapshots
    }


def _criterion_samples(evaluations_by_run, scenario_by_run, label_counts, required_counts):
    samples: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for run_id, evaluations in evaluations_by_run.items():
        scenario_id = scenario_by_run.get(run_id, "")
        for evaluation in evaluations:
            for result in evaluation.criteria:
                if result.score is None:
                    continue
                if result.criterion == "judgment_accuracy":
                    weight = label_counts.get(scenario_id, 0)
                elif result.criterion == "required_action_coverage":
                    weight = required_counts.get(scenario_id, 0)
                else:
                    weight = 1
                if weight:
                    samples[result.criterion].append((result.score, weight))
    return samples


def _criterion_result(evaluations, criterion):
    for evaluation in evaluations:
        for result in evaluation.criteria:
            if result.criterion == criterion:
                return result
    return None


def _criterion_denominator(criterion, snapshot, questions):
    ground_truth = _ground_truth(snapshot)
    if criterion == "judgment_accuracy":
        return _labeled_question_count(ground_truth, set(questions))
    if criterion == "required_action_coverage":
        return len(ground_truth.get("required_actions", []))
    return 1


def _cell_denominator(criterion, denominator):
    if criterion == "judgment_accuracy":
        return f"{denominator} label{'s' if denominator != 1 else ''}"
    if criterion == "required_action_coverage":
        return f"{denominator} action{'s' if denominator != 1 else ''}"
    return "1 evaluation"


def _score_with_denominator(samples, denominator):
    total_weight = sum(weight for _, weight in samples)
    if not samples or not total_weight:
        return "Unavailable"
    score = sum(value * weight for value, weight in samples) / total_weight
    matches = round(score * total_weight)
    coverage = f" · {total_weight}/{denominator} expected" if denominator != total_weight else ""
    return f"{score:.0%} · {matches}/{total_weight}{coverage}"


def _ground_truth(snapshot):
    if snapshot is None:
        return {}
    scenario = snapshot.to_dict().get("experiment_input", {}).get("scenario", {})
    value = scenario.get("ground_truth")
    return value if isinstance(value, dict) else {}


def _decision_question_ids(snapshot):
    if snapshot is None:
        return ()
    experiment_input = snapshot.to_dict().get("experiment_input", {})
    contract = experiment_input.get("decision_contract")
    if not isinstance(contract, dict):
        return ()
    questions = contract.get("questions")
    if not isinstance(questions, list):
        return ()
    return tuple(
        item["question_id"]
        for item in questions
        if isinstance(item, dict)
        and isinstance(item.get("question_id"), str)
        and item["question_id"]
    )


def _labeled_question_ids(ground_truth, contracts):
    return {
        item.get("question_id") for item in ground_truth.get("judgments", [])
        if item.get("question_id") in contracts
    }


def _labeled_question_count(ground_truth, contracts):
    return len(_labeled_question_ids(ground_truth, contracts))


def _status_text(status_counts):
    if not status_counts:
        return "Unavailable"
    return " · ".join(
        f"{status.replace('_', ' ')} ({count})"
        for status, count in sorted(status_counts.items())
    )


def _mean_with_coverage(values, total, *, suffix, divisor):
    if not values:
        return f"Unavailable · 0/{total} complete"
    average = fmean(values) / divisor
    precision = 1 if suffix == "s" else 2
    coverage = f" · {len(values)}/{total} complete" if len(values) != total else ""
    return f"{average:.{precision}f} {suffix}{coverage}"


def _known_cost_text(metrics, unknown_charge_count=0):
    if not metrics:
        return "Unavailable"
    amount = fmean(float(Decimal(item.cost.total_known_cost_usd)) for item in metrics)
    precision = 6 if amount < 1 else 2
    unknown = f" · {unknown_charge_count} unknown" if unknown_charge_count else ""
    return f"${amount:.{precision}f}{unknown}"


def _priced_case_coverage(metrics):
    if not metrics:
        return "Unavailable"
    priced_count = sum(item.cost.unknown_charge_count == 0 for item in metrics)
    return f"{priced_count} / {len(metrics)}"


def _tool_activity(snapshots):
    if not snapshots:
        return "Unavailable"
    counts = [0, 0, 0, 0]
    decisions = Counter()
    for snapshot in snapshots:
        document = snapshot.to_dict()["triage_result"]
        experiment = document.get("experiment_run") or {}
        counts[0] += len(experiment.get("enrichment_attempts", []))
        counts[1] += len(document.get("model_requests", []))
        counts[2] += len(document.get("typesafe_requests", []))
        decisions.update(
            call["request"]["service"] for call in document.get("decision_calls", [])
        )
        counts[3] += sum(
            len(response.get("tool_calls", []))
            for response in document.get("model_responses", [])
            if isinstance(response, dict)
        )
    total = len(snapshots)
    counts[2] += decisions.pop("typesafe_systemone", 0)
    averaged = [count / total for count in counts]
    activity = [f"{label}{value:g}" for label, value in zip(
        ("E", "L", "TS"), averaged[:3], strict=True,
    )]
    for service, count in sorted(decisions.items()):
        label = "GD" if service == "google_decisions" else SERVICE_LABELS.get(service, service)
        activity.append(f"{label}{count / total:g}")
    activity.append(f"MCP{averaged[3]:g}")
    return " · ".join(activity)


def _ratio(success, total):
    return f"{success} / {total}"


def _action_outcome(success, total):
    return f"{success} dispatched" if total == 0 else _ratio(success, total)


def _action_dispatch_outcome(metrics):
    return _action_outcome(
        sum(item.action_success_count for item in metrics),
        sum(item.action_dispatch_count for item in metrics),
    )


def _action_attempt_status(metrics, status_field):
    total = sum(item.action_attempt_count for item in metrics)
    if not total:
        return "0 attempts"
    count = sum(getattr(item, status_field) for item in metrics)
    return _ratio(count, total)


def _make_pairs(rows, scenario_ids, arms, identity):
    selected = set(arms)
    by_scenario: dict[str, list[RunSummary]] = defaultdict(list)
    for row in rows:
        if row.scenario_id in scenario_ids and row.arm in selected:
            by_scenario[row.scenario_id].append(row)
    pairs = []
    incomplete = []
    for scenario_id in scenario_ids:
        by_arm: dict[ExperimentArm, list[RunSummary]] = defaultdict(list)
        for row in by_scenario.get(scenario_id, ()):
            by_arm[row.arm].append(row)
        invalid = [arm for arm in arms if len(by_arm[arm]) != 1]
        if invalid:
            incomplete.append({
                "Scenario": scenario_id,
                "Missing or duplicate architectures": ", ".join(
                    _ARM_LABELS[arm] for arm in invalid
                ),
            })
            continue
        run_ids = tuple(by_arm[arm][0].run_id for arm in arms)
        pairs.append(ComparisonPair(
            f"{identity[0]}-trial-{identity[1]}-{scenario_id}", run_ids,
        ))
    return tuple(pairs), tuple(incomplete)


def _corpus_identity(row: RunSummary) -> tuple[str, str] | None:
    marker = f"-{row.arm.value}-trial-"
    if marker not in row.run_id:
        return None
    group, suffix = row.run_id.rsplit(marker, 1)
    trial = suffix.split("-", 1)[0]
    return (group, trial) if group and trial.isdigit() else None


def _short_scenario_label(scenario_id):
    prefixes = (
        ("frontier-endpoint-malware-", "Endpoint"),
        ("frontier-cloud-workload-", "Cloud"),
        ("frontier-phishing-", "Phishing"),
    )
    for prefix, family in prefixes:
        if scenario_id.startswith(prefix):
            return f"{family} · {scenario_id.removeprefix(prefix)}"
    return scenario_id


def _case_axis_labels(scenario_ids):
    family_prefixes = (
        ("frontier-endpoint-malware-", "Endpoint"),
        ("frontier-cloud-workload-", "Cloud"),
        ("frontier-phishing-", "Phishing"),
    )
    labels = []
    sequences = []
    for scenario_id in scenario_ids:
        family = None
        detail = scenario_id
        for prefix, label in family_prefixes:
            if scenario_id.startswith(prefix):
                family = label
                detail = scenario_id.removeprefix(prefix)
                break
        parts = detail.split("-")
        sequence = parts.pop() if len(parts) > 1 and parts[-1].isdigit() else None
        label = f"{family} · {'-'.join(parts)}" if family and parts else detail
        labels.append(label)
        sequences.append(sequence)

    counts = Counter(labels)
    return tuple(
        f"{label} · {sequence or index + 1}"
        if counts[label] > 1 else label
        for index, (label, sequence) in enumerate(zip(labels, sequences, strict=True))
    )


def _case_chart_arm_label(arm):
    return {
        ExperimentArm.API_ONLY: "API-only",
        ExperimentArm.LLM_ONLY: "LLM-only",
        ExperimentArm.API_LLM: "API + LLM",
        ExperimentArm.API_TYPESAFE: "API + TS",
        ExperimentArm.API_LLM_TYPESAFE: "API + LLM + TS",
        ExperimentArm.API_GEMINI_DECISION: "API + GD",
        ExperimentArm.API_LLM_GEMINI_DECISION: "API + LLM + GD",
    }[arm]


def _mean(values):
    observations = tuple(values)
    if not observations:
        return "Unavailable"
    return f"{fmean(observations):.2f}"


def _value(value):
    if value is None:
        return "Unavailable"
    return str(value)


def _currency(value):
    if value is None:
        return "Unavailable"
    return format(Decimal(value).quantize(Decimal("0.000001")), "f")
