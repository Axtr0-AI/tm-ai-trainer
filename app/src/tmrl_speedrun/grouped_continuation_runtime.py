"""Explicit typed runtime dispatch; historical incident scope stays unchanged.

Neither a saved dictionary nor a diagnostic audit grants runtime permission.
Each accepted token comes from its own independently revalidating admission
loader, and the Windows owner must still repeat the live fresh-race gate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeAlias

if TYPE_CHECKING:
    from tmrl_speedrun.bounded_transition_audit import AuditRetentionPolicy
    from tmrl_speedrun.qrsac_grouped_incident_continuation_admission import (
        AdmittedIncidentContinuation,
        FreshRaceIdentityGate,
    )
    from tmrl_speedrun.qrsac_grouped_successor_continuation_admission import (
        AdmittedSuccessorContinuation,
    )

    AdmittedGroupedContinuation: TypeAlias = (
        AdmittedIncidentContinuation | AdmittedSuccessorContinuation
    )


def _admission_module(token: AdmittedGroupedContinuation) -> Any:
    from tmrl_speedrun import qrsac_grouped_incident_continuation_admission as incident
    from tmrl_speedrun import qrsac_grouped_successor_continuation_admission as successor

    if type(token) is successor.AdmittedSuccessorContinuation:
        return successor
    # Preserve the historical loader/validator seam. Unknown values still fail
    # closed in the original sealed-token validator, never in a permissive
    # dictionary decoder; only the exact new type selects the successor branch.
    return incident


def validate_admitted_token(token: AdmittedGroupedContinuation) -> dict[str, Any]:
    result: dict[str, Any] = _admission_module(token).validate_admitted_token(token)
    return result


def runtime_declaration(token: AdmittedGroupedContinuation) -> dict[str, Any]:
    result: dict[str, Any] = _admission_module(token).runtime_declaration(token)
    return result


def declaration_key(token: AdmittedGroupedContinuation) -> str:
    module = _admission_module(token)
    return (
        "grouped_incident_continuation"
        if module.__name__.endswith("qrsac_grouped_incident_continuation_admission")
        else "grouped_successor_continuation"
    )


def validate_runtime_fresh_gate(
    token: AdmittedGroupedContinuation, gate: FreshRaceIdentityGate,
) -> None:
    _admission_module(token).validate_runtime_fresh_gate(token, gate)


def transition_audit_policy(token: AdmittedGroupedContinuation) -> AuditRetentionPolicy:
    # Keep the two metadata/range contracts distinct, even though their actual
    # TransitionRecord authentication, WAL and n-step implementations are shared.
    if declaration_key(token) == "grouped_incident_continuation":
        from tmrl_speedrun.qrsac_grouped_continuation_transition_audit import (
            GroupedFullContinuationTransitionAuditPolicy,
        )

        return GroupedFullContinuationTransitionAuditPolicy(admitted=token)  # type: ignore[arg-type]
    from tmrl_speedrun.qrsac_grouped_successor_transition_audit import (
        GroupedSuccessorLongDoseTransitionAuditPolicy,
        GroupedSuccessorTransitionAuditPolicy,
    )

    if validate_admitted_token(token).get("schema_version") == 4:
        return GroupedSuccessorLongDoseTransitionAuditPolicy(admitted=token)  # type: ignore[arg-type]
    return GroupedSuccessorTransitionAuditPolicy(admitted=token)  # type: ignore[arg-type]
