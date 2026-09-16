import unittest
from copy import deepcopy

from soc_demo.domain import Alert, Entity, EntityType, Event, Severity
from soc_demo.secops import (
    CaseGroupingMode,
    CaseGroupingPolicy,
    CaseStateError,
    IngestionDisposition,
    MockSecOpsState,
)


TIMESTAMP = "2026-09-16T12:00:00+00:00"


def make_alert(
    alert_id: str,
    event_id: str,
    entity_id: str,
    source_namespace: str = "crowdstrike-lab",
    created_at: str = TIMESTAMP,
) -> tuple[Alert, tuple[Event, ...], tuple[Entity, ...]]:
    entity = Entity(
        entity_id,
        source_namespace,
        EntityType.HOST,
        f"{entity_id}.example.invalid",
        entity_id,
    )
    event = Event(event_id, source_namespace, "synthetic_detection", created_at)
    alert = Alert(
        alert_id=alert_id,
        source_namespace=source_namespace,
        source_product="CrowdStrike",
        alert_type="malware_detection",
        severity=Severity.HIGH,
        created_at=created_at,
        event_ids=(event_id,),
        entity_ids=(entity_id,),
    )
    return alert, (event,), (entity,)


class MockSecOpsStateTest(unittest.TestCase):
    def test_default_policy_creates_one_case_per_alert(self) -> None:
        state = MockSecOpsState("frontier-lab")
        first = make_alert("alert-1", "event-1", "entity-1")
        second = make_alert("alert-2", "event-2", "entity-2")

        first_result = state.ingest(*first)
        second_result = state.ingest(*second)

        self.assertEqual(first_result.disposition, IngestionDisposition.CREATED)
        self.assertEqual(second_result.disposition, IngestionDisposition.CREATED)
        self.assertEqual(len(state.snapshot().cases), 2)
        self.assertNotEqual(first_result.case.case_id, second_result.case.case_id)

    def test_source_grouping_key_adds_alerts_to_one_case(self) -> None:
        state = MockSecOpsState(
            "frontier-lab",
            CaseGroupingPolicy(CaseGroupingMode.SOURCE_GROUPING_KEY)
        )
        first = make_alert("alert-1", "event-1", "entity-1")
        second = make_alert("alert-2", "event-2", "entity-2")

        first_result = state.ingest(*first, source_grouping_key="source-case-1")
        second_result = state.ingest(*second, source_grouping_key="source-case-1")

        self.assertEqual(first_result.disposition, IngestionDisposition.CREATED)
        self.assertEqual(second_result.disposition, IngestionDisposition.ADDED_TO_CASE)
        self.assertEqual(second_result.case.case_id, first_result.case.case_id)
        self.assertEqual(len(second_result.case.alerts), 2)
        self.assertEqual(len(second_result.case.events), 2)
        self.assertEqual(len(state.snapshot().cases), 1)

    def test_duplicate_alert_is_idempotent(self) -> None:
        state = MockSecOpsState("frontier-lab")
        alert_bundle = make_alert("alert-1", "event-1", "entity-1")

        first = state.ingest(*alert_bundle)
        second = state.ingest(*alert_bundle)

        self.assertEqual(second.disposition, IngestionDisposition.DUPLICATE)
        self.assertEqual(first.case, second.case)
        self.assertEqual(len(state.snapshot().cases), 1)

    def test_conflicting_duplicate_alert_is_rejected(self) -> None:
        state = MockSecOpsState("frontier-lab")
        first = make_alert("alert-1", "event-1", "entity-1")
        conflicting = make_alert("alert-1", "event-2", "entity-2")
        state.ingest(*first)

        with self.assertRaisesRegex(CaseStateError, "conflicts"):
            state.ingest(*conflicting)

    def test_default_grouping_rejects_source_key(self) -> None:
        state = MockSecOpsState("frontier-lab")

        with self.assertRaisesRegex(CaseStateError, "not allowed"):
            state.ingest(
                *make_alert("alert-1", "event-1", "entity-1"),
                source_grouping_key="source-case-1",
            )

    def test_shared_event_and_entity_records_are_deduplicated(self) -> None:
        state = MockSecOpsState(
            "frontier-lab",
            CaseGroupingPolicy(CaseGroupingMode.SOURCE_GROUPING_KEY)
        )
        first = make_alert("alert-1", "event-1", "entity-1")
        second = make_alert("alert-2", "event-1", "entity-1")

        state.ingest(*first, source_grouping_key="source-case-1")
        result = state.ingest(*second, source_grouping_key="source-case-1")

        self.assertEqual(len(result.case.events), 1)
        self.assertEqual(len(result.case.entities), 1)

    def test_source_grouping_without_key_creates_individual_cases(self) -> None:
        state = MockSecOpsState(
            "frontier-lab",
            CaseGroupingPolicy(CaseGroupingMode.SOURCE_GROUPING_KEY),
        )

        state.ingest(*make_alert("alert-1", "event-1", "entity-1"))
        state.ingest(*make_alert("alert-2", "event-2", "entity-2"))

        self.assertEqual(len(state.snapshot().cases), 2)

    def test_grouping_keys_are_scoped_to_source_namespace(self) -> None:
        state = MockSecOpsState(
            "frontier-lab",
            CaseGroupingPolicy(CaseGroupingMode.SOURCE_GROUPING_KEY),
        )
        first = make_alert("alert-1", "event-1", "entity-1", "crowdstrike-lab")
        second = make_alert("alert-1", "event-1", "entity-1", "crowdstrike-uk")

        state.ingest(*first, source_grouping_key="source-case-1")
        state.ingest(*second, source_grouping_key="source-case-1")

        self.assertEqual(len(state.snapshot().cases), 2)

    def test_blank_grouping_key_is_rejected_without_mutating_state(self) -> None:
        state = MockSecOpsState(
            "frontier-lab",
            CaseGroupingPolicy(CaseGroupingMode.SOURCE_GROUPING_KEY),
        )
        before = state.snapshot()

        with self.assertRaisesRegex(CaseStateError, "must not be blank"):
            state.ingest(
                *make_alert("alert-1", "event-1", "entity-1"),
                source_grouping_key="  ",
            )

        self.assertEqual(state.snapshot(), before)

    def test_conflicting_supporting_record_rolls_back(self) -> None:
        state = MockSecOpsState(
            "frontier-lab",
            CaseGroupingPolicy(CaseGroupingMode.SOURCE_GROUPING_KEY),
        )
        first = make_alert("alert-1", "event-1", "entity-1")
        second = make_alert("alert-2", "event-1", "entity-2")
        state.ingest(*first, source_grouping_key="source-case-1")
        before = state.snapshot()

        conflicting_event = deepcopy(second[1][0])
        conflicting_event.payload["changed"] = True

        with self.assertRaisesRegex(CaseStateError, "event event-1 conflicts"):
            state.ingest(
                second[0],
                (conflicting_event,),
                second[2],
                source_grouping_key="source-case-1",
            )

        self.assertEqual(state.snapshot(), before)

    def test_returned_case_is_isolated_from_state(self) -> None:
        state = MockSecOpsState("frontier-lab")
        alert, events, entities = make_alert("alert-1", "event-1", "entity-1")
        result = state.ingest(alert, events, entities)
        result.case.alerts[0].raw_payload["changed"] = True

        stored = state.get_case(result.case.case_id)

        self.assertNotIn("changed", stored.alerts[0].raw_payload)

    def test_case_ids_are_stable_for_same_inputs(self) -> None:
        first_state = MockSecOpsState("frontier-lab")
        second_state = MockSecOpsState("frontier-lab")
        bundle = make_alert("alert-1", "event-1", "entity-1")

        first_case = first_state.ingest(*bundle).case
        second_case = second_state.ingest(*bundle).case

        self.assertEqual(first_case.case_id, second_case.case_id)
        self.assertEqual(
            first_case.case_id,
            "case-b254765a2f8605d3dd5c81483ec03cf315bfef7b4145c51cff92aa31ffa84098",
        )

    def test_snapshot_is_independent_of_grouped_arrival_order(self) -> None:
        first = make_alert("alert-1", "event-1", "entity-1")
        second = make_alert("alert-2", "event-2", "entity-2")
        first_state = MockSecOpsState(
            "frontier-lab",
            CaseGroupingPolicy(CaseGroupingMode.SOURCE_GROUPING_KEY),
        )
        second_state = MockSecOpsState(
            "frontier-lab",
            CaseGroupingPolicy(CaseGroupingMode.SOURCE_GROUPING_KEY),
        )

        first_state.ingest(*first, source_grouping_key="source-case-1")
        first_state.ingest(*second, source_grouping_key="source-case-1")
        second_state.ingest(*second, source_grouping_key="source-case-1")
        second_state.ingest(*first, source_grouping_key="source-case-1")

        self.assertEqual(first_state.snapshot(), second_state.snapshot())

    def test_late_arrival_updates_opened_at_using_utc_order(self) -> None:
        first = make_alert(
            "alert-1",
            "event-1",
            "entity-1",
            created_at="2026-09-16T12:00:00+00:00",
        )
        second = make_alert(
            "alert-2",
            "event-2",
            "entity-2",
            created_at="2026-09-16T06:30:00-05:00",
        )
        state = MockSecOpsState(
            "frontier-lab",
            CaseGroupingPolicy(CaseGroupingMode.SOURCE_GROUPING_KEY),
        )

        state.ingest(*first, source_grouping_key="source-case-1")
        result = state.ingest(*second, source_grouping_key="source-case-1")

        self.assertEqual(result.case.opened_at, "2026-09-16T11:30:00Z")


if __name__ == "__main__":
    unittest.main()
