#!/usr/bin/env python3
"""Validate the bounded CPU/GPU VIStream pipeline from its structured log."""

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


TAG = "[OPT-PC-ASYNC]"
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
FIELD = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")
RESET_FAILURES = (
    "asynchronous model reset barrier failed",
    "reset barrier could not serialize local request execution",
    "reset barrier requires a finite positive timeout",
    "was not acknowledged; refusing model request",
)
TRANSPORT_FAILURES = (
    "reached a failed/incomplete server terminal",
    "server terminal topic is not connected",
    "still pending after",
)
GENERIC_RUNTIME_ERROR = re.compile(
    r"(?i:\[(?:ERROR|FATAL)\])|(?m:^\s*(?:ERROR|FATAL):)"
)
COMPLETION_REASONS = {
    "applied": {"model_observation_recorded"},
    "klt_only": {"no_model_observation_recorded"},
    "dropped": {
        "optimizer_frame_lag",
        "sensor_age",
        "source_inactive",
        "source_marginalizing",
    },
}
FAILURE_COMPLETION_REASONS = {
    "apply_failed",
    "missing_manager_owner",
    "timestamp_mismatch",
    "transport_incomplete",
}


@dataclass(frozen=True)
class Event:
    line_number: int
    kind: str
    fields: Dict[str, str]


def _source(event: Event) -> Optional[str]:
    return event.fields.get("source")


def _number(event: Event, name: str, errors: List[str]) -> Optional[float]:
    raw = event.fields.get(name)
    if raw is None:
        errors.append(f"line {event.line_number}: missing {name}")
        return None
    try:
        value = float(raw)
    except ValueError:
        errors.append(f"line {event.line_number}: invalid {name}={raw!r}")
        return None
    if not math.isfinite(value):
        errors.append(f"line {event.line_number}: non-finite {name}={raw!r}")
        return None
    return value


def _integer(event: Event, name: str, errors: List[str]) -> Optional[int]:
    raw = event.fields.get(name)
    if raw is None:
        errors.append(f"line {event.line_number}: missing {name}")
        return None
    try:
        value = int(raw)
    except ValueError:
        errors.append(f"line {event.line_number}: invalid {name}={raw!r}")
        return None
    if value < 0:
        errors.append(f"line {event.line_number}: negative {name}={value}")
        return None
    return value


def _validate_frame_geometry(
    event: Event, errors: List[str]
) -> Tuple[Optional[int], Optional[float]]:
    source = _number(event, "source", errors)
    current = _number(event, "current", errors)
    source_sequence = _integer(event, "source_seq", errors)
    current_sequence = _integer(event, "current_seq", errors)
    lag = _integer(event, "lag_optimizer_frames", errors)
    age = _number(event, "age_sec", errors)
    if (
        source_sequence is not None
        and current_sequence is not None
        and lag is not None
        and current_sequence >= source_sequence
        and lag != current_sequence - source_sequence
    ):
        errors.append(
            f"line {event.line_number}: lag_optimizer_frames={lag} does not equal "
            f"current_seq-source_seq={current_sequence - source_sequence}"
        )
    elif (
        source_sequence is not None
        and current_sequence is not None
        and current_sequence < source_sequence
    ):
        errors.append(
            f"line {event.line_number}: current_seq={current_sequence} precedes "
            f"source_seq={source_sequence}"
        )
    if source is not None and current is not None and age is not None:
        expected_age = current - source
        # The logger prints source/current/age to six decimal places.
        if abs(age - expected_age) > 2e-6:
            errors.append(
                f"line {event.line_number}: age_sec={age:g} does not equal "
                f"current-source={expected_age:g}"
            )
    return lag, age


def parse_events(text: str) -> List[Event]:
    events: List[Event] = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = ANSI_ESCAPE.sub("", raw_line)
        if TAG not in line:
            continue
        fields = dict(FIELD.findall(line.split(TAG, 1)[1]))
        kind = fields.get("event", "")
        events.append(Event(line_number, kind, fields))
    return events


def validate_log_text(
    text: str,
    max_lag_frames: int = 4,
    max_lag_seconds: float = 0.5,
    min_completion_lag_frames: int = 2,
    require_applied: bool = True,
) -> Dict[str, object]:
    if max_lag_frames < 0 or min_completion_lag_frames < 0:
        raise ValueError("frame limits must be non-negative")
    if not math.isfinite(max_lag_seconds) or max_lag_seconds < 0.0:
        raise ValueError("max_lag_seconds must be finite and non-negative")

    events = parse_events(text)
    errors: List[str] = []
    submitted: Dict[str, Event] = {}
    completed: Dict[str, Event] = {}
    active_source: Optional[str] = None
    released_source: Optional[str] = None
    accepted_lags: List[int] = []
    accepted_ages: List[float] = []
    service_seconds: List[float] = []
    status_counts = {"applied": 0, "klt_only": 0, "dropped": 0}
    event_counts: Dict[str, int] = {}
    last_totals: Dict[str, int] = {}
    expected_totals = {
        "submitted_total": 0,
        "completed_total": 0,
        "applied_total": 0,
        "klt_only_total": 0,
        "dropped_total": 0,
        "replaced_total": 0,
    }
    stale_sources = set()

    clean_text = ANSI_ESCAPE.sub("", text)
    for line_number, line in enumerate(clean_text.splitlines(), start=1):
        lowered = line.lower()
        if GENERIC_RUNTIME_ERROR.search(line):
            errors.append(f"line {line_number}: runtime error severity was logged")
        if any(pattern in lowered for pattern in RESET_FAILURES):
            errors.append(f"line {line_number}: reset barrier failure")
        elif any(pattern in lowered for pattern in TRANSPORT_FAILURES):
            errors.append(f"line {line_number}: asynchronous transport failure")
        elif "reset barrier epoch=" in lowered and (
            "timed out" in lowered or "topics are not connected" in lowered
        ):
            errors.append(f"line {line_number}: reset barrier failure")

    for event in events:
        event_counts[event.kind] = event_counts.get(event.kind, 0) + 1
        source = _source(event)

        if event.kind == "submit":
            if source is None:
                errors.append(f"line {event.line_number}: submit has no source")
                continue
            if source in submitted:
                errors.append(f"line {event.line_number}: duplicate submit for source {source}")
            submitted[source] = event
            expected_totals["submitted_total"] += 1
            if released_source is not None:
                errors.append(
                    f"line {event.line_number}: another submit occurred before completion "
                    f"for released source {released_source} was logged"
                )
            if active_source is not None:
                # The manager takes the old transport completion, starts the latest
                # pending request, then logs ingestion of the old completion.
                released_source = active_source
            active_source = source

            lag, age = _validate_frame_geometry(event, errors)
            if lag is not None and (lag < 0 or lag > max_lag_frames):
                errors.append(
                    f"line {event.line_number}: submitted lag {lag:g} exceeds [0,{max_lag_frames}]"
                )
            if age is not None and (age < -1e-9 or age > max_lag_seconds + 1e-9):
                errors.append(
                    f"line {event.line_number}: submitted age {age:g} exceeds "
                    f"[0,{max_lag_seconds}]"
                )

        elif event.kind == "complete":
            if source is None:
                errors.append(f"line {event.line_number}: completion has no source")
                continue
            if source not in submitted:
                errors.append(f"line {event.line_number}: completion for unsubmitted source {source}")
            if source in completed:
                errors.append(f"line {event.line_number}: duplicate completion for source {source}")
            completed[source] = event
            expected_totals["completed_total"] += 1

            if released_source is not None:
                if source != released_source:
                    errors.append(
                        f"line {event.line_number}: expected completion for released source "
                        f"{released_source}, got {source}"
                    )
                released_source = None
            elif source == active_source:
                active_source = None
            else:
                errors.append(
                    f"line {event.line_number}: completion {source} has no capacity-one owner"
                )

            status = event.fields.get("status", "")
            if status not in status_counts:
                errors.append(f"line {event.line_number}: unknown completion status {status!r}")
            else:
                status_counts[status] += 1
                expected_totals[f"{status}_total"] += 1
                reason = event.fields.get("reason", "")
                if reason in FAILURE_COMPLETION_REASONS:
                    errors.append(
                        f"line {event.line_number}: completion reported failure reason {reason!r}"
                    )
                elif reason not in COMPLETION_REASONS[status]:
                    errors.append(
                        f"line {event.line_number}: completion status {status!r} has "
                        f"unexpected reason {reason!r}"
                    )

            lag, age = _validate_frame_geometry(event, errors)
            submitted_event = submitted.get(source)
            if submitted_event is not None:
                submitted_sequence = submitted_event.fields.get("source_seq")
                completed_sequence = event.fields.get("source_seq")
                if submitted_sequence != completed_sequence:
                    errors.append(
                        f"line {event.line_number}: completion source_seq={completed_sequence!r} "
                        f"does not match submit source_seq={submitted_sequence!r}"
                    )
            service = _number(event, "service_sec", errors)
            if service is not None:
                if service < 0.0:
                    errors.append(f"line {event.line_number}: negative service time")
                service_seconds.append(service)
            if status in ("applied", "klt_only") and lag is not None and age is not None:
                if lag < min_completion_lag_frames or lag > max_lag_frames:
                    errors.append(
                        f"line {event.line_number}: accepted completion lag {lag:g} is outside "
                        f"[{min_completion_lag_frames},{max_lag_frames}]"
                    )
                if age < -1e-9 or age > max_lag_seconds + 1e-9:
                    errors.append(
                        f"line {event.line_number}: accepted completion age {age:g} exceeds "
                        f"[0,{max_lag_seconds}]"
                    )
                accepted_lags.append(lag)
                accepted_ages.append(age)

        elif event.kind == "pending_drop":
            if source is None:
                errors.append(f"line {event.line_number}: pending drop has no source")
            if event.fields.get("status") != "dropped":
                errors.append(f"line {event.line_number}: pending drop has non-dropped status")
            expected_totals["dropped_total"] += 1
            if event.fields.get("reason") == "pending_overwritten":
                expected_totals["replaced_total"] += 1
            if "current" in event.fields:
                _validate_frame_geometry(event, errors)

        elif event.kind == "inflight_stale":
            if source is None:
                errors.append(f"line {event.line_number}: stale event has no source")
            elif source != active_source:
                errors.append(
                    f"line {event.line_number}: stale source {source} is not the active "
                    f"capacity-one owner {active_source}"
                )
            elif source in stale_sources:
                errors.append(f"line {event.line_number}: duplicate stale event for source {source}")
            stale_sources.add(source)
            _validate_frame_geometry(event, errors)

        else:
            errors.append(f"line {event.line_number}: unknown async event {event.kind!r}")

        for total_name in (
            "submitted_total",
            "completed_total",
            "applied_total",
            "klt_only_total",
            "dropped_total",
            "replaced_total",
        ):
            if total_name not in event.fields:
                continue
            raw_total = event.fields[total_name]
            try:
                total = int(raw_total)
            except ValueError:
                errors.append(
                    f"line {event.line_number}: invalid counter {total_name}={raw_total!r}"
                )
                continue
            previous = last_totals.get(total_name)
            if total < 0 or (previous is not None and total < previous):
                errors.append(
                    f"line {event.line_number}: non-monotonic counter {total_name}={total}"
                )
            last_totals[total_name] = total
            expected = expected_totals[total_name]
            if total != expected:
                errors.append(
                    f"line {event.line_number}: {total_name}={total} does not match "
                    f"observed event total {expected}"
                )

    if not events:
        errors.append("no structured async inference events found")
    if not submitted:
        errors.append("no asynchronous inference request was submitted")
    if not completed:
        errors.append("no asynchronous inference request completed")
    if require_applied and status_counts["applied"] == 0:
        errors.append("no asynchronous inference result was applied")
    if released_source is not None:
        errors.append(f"completion log missing for released source {released_source}")
    if len(submitted) - len(completed) > 1:
        errors.append(
            f"{len(submitted) - len(completed)} submitted requests have no completion; "
            "capacity one permits only the final EOF request"
        )
    if active_source is not None and active_source in stale_sources:
        errors.append(
            f"stale outstanding request {active_source} never reached a terminal completion"
        )

    summary: Dict[str, object] = {
        "valid": not errors,
        "mode": "asynchronous",
        "event_count": len(events),
        "event_counts": event_counts,
        "submitted": len(submitted),
        "completed": len(completed),
        "status_counts": status_counts,
        "accepted_lag_frames_min": min(accepted_lags) if accepted_lags else None,
        "accepted_lag_frames_max": max(accepted_lags) if accepted_lags else None,
        "accepted_age_seconds_max": max(accepted_ages) if accepted_ages else None,
        "service_seconds_max": max(service_seconds) if service_seconds else None,
        "outstanding_source": active_source,
        "errors": errors,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--max-lag-frames", type=int, default=4)
    parser.add_argument("--max-lag-seconds", type=float, default=0.5)
    parser.add_argument("--min-completion-lag-frames", type=int, default=2)
    parser.add_argument("--allow-no-applied", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    text = args.log.read_text(encoding="utf-8", errors="replace")
    summary = validate_log_text(
        text,
        max_lag_frames=args.max_lag_frames,
        max_lag_seconds=args.max_lag_seconds,
        min_completion_lag_frames=args.min_completion_lag_frames,
        require_applied=not args.allow_no_applied,
    )
    rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0 if summary["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
