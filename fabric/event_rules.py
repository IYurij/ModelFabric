"""Scenario definitions, actor-bound sequences and event-level scoring."""

from collections import defaultdict
from decimal import Decimal
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .media import check
from .store import uid

Name = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)
]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Unit = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Role(Input):
    id: Name
    name: Name
    label: Name


class Signal(Input):
    id: Name
    name: Name
    role: Name
    kind: Literal["action", "state"]
    source: Literal["", "manual", "motion", "line", "classifier"] = ""
    tolerance: Seconds = 4
    minimum: Seconds = 0
    line: tuple[Unit, Unit, Unit, Unit] = (0.5, 0, 0.5, 1)
    direction: Literal[1, -1] = 1
    model: str = ""
    positive: str = ""
    obscured: str = ""
    confidence: Unit = 0.5


class Condition(Input):
    signal: Name
    seconds: Seconds = 0


class Step(Input):
    action: Name
    conditions: list[Condition] = Field(default_factory=list)
    delay: Seconds | None = None


class Rule(Input):
    name: Name
    roles: list[Role]
    signals: list[Signal]
    steps: list[Step]
    plate_role: str = ""
    plate_label: str = ""

    @model_validator(mode="after")
    def valid(self):
        roles = {r.id for r in self.roles}
        signals = {s.id: s for s in self.signals}
        check(
            len(roles) == len(self.roles) and len(signals) == len(self.signals),
            "Role and observation IDs must be unique.",
        )
        check(
            len({r.name for r in self.roles}) == len(roles),
            "Give each role a different name.",
        )
        for s in self.signals:
            check(s.role in roles, "Choose a role for each observation.")
            check(
                s.source
                in (
                    ("", "manual", "line")
                    if s.kind == "action"
                    else ("", "manual", "motion", "classifier")
                ),
                "Choose a compatible observation source.",
            )
            if s.source == "line":
                check(
                    s.line[:2] != s.line[2:],
                    "Choose two different points for the line.",
                )
        for step in self.steps:
            check(
                step.action in signals and signals[step.action].kind == "action",
                "Choose an action for every step.",
            )
            check(
                all(
                    c.signal in signals and signals[c.signal].kind == "state"
                    for c in step.conditions
                ),
                "Choose a state for each While condition.",
            )
        check(
            not self.plate_role or self.plate_role in roles,
            "Choose a valid vehicle role.",
        )
        return self


class Mark(Input):
    signal: Name
    track: Name
    start: Seconds
    end: Seconds
    value: Literal["active", "inactive", "unknown"] = "active"


class ActorBox(Input):
    track: Name
    label: Name
    frame: int = Field(ge=0)
    rect: tuple[Unit, Unit, Unit, Unit]

    @model_validator(mode="after")
    def nonempty(self):
        x, y, r, b = self.rect
        check(x < r and y < b, "Draw a nonempty participant box.")
        return self


class Reference(Input):
    id: Name
    track: Name
    start: Seconds
    end: Seconds
    plate: str = ""


class Annotations(Input):
    marks: list[Mark] = Field(default_factory=list)
    boxes: list[ActorBox] = Field(default_factory=list)
    references: list[Reference] = Field(default_factory=list)
    reference_complete: bool = False


def compatible(bindings, role, track):
    return (
        bindings[role] == track if role in bindings else track not in bindings.values()
    )


def elapsed(a, b):
    return Decimal(str(a)) - Decimal(str(b))


def match(rule, observations):
    signals = {s.id: s for s in rule.signals}
    by_signal = defaultdict(list)
    for o in sorted(observations, key=lambda o: (o["start"], o["track"])):
        by_signal[o["signal"]].append(o)
    check(rule.steps, "Add at least one action step.")
    results, misses = {}, []
    visited = set()

    def missed(bind, trace, reason, at):
        misses.append(dict(actors=bind, trace=trace, reason=reason, time=at))

    def advance(index, bind, trace, uncertain):
        step = rule.steps[index]
        action = signals[step.action]
        previous = trace[-1]["time"] if trace else None
        cursor = (index, tuple(sorted(bind.items())), previous, uncertain)
        if cursor in visited:
            return
        visited.add(cursor)
        eligible = False
        for o in by_signal[action.id]:
            t = o["start"]
            if previous is not None and t <= previous:
                continue
            if not compatible(bind, action.role, o["track"]):
                continue
            if (
                previous is not None
                and step.delay is not None
                and elapsed(t, previous) > Decimal(str(step.delay))
            ):
                break
            eligible = True
            actors = {**bind, action.role: o["track"]}
            branches = [(actors, [], uncertain)]
            for c in step.conditions:
                state = signals[c.signal]
                following = []
                for bindings, evidence, unknown in branches:
                    satisfied = False
                    failure = "no marked state covers the action"
                    for m in by_signal[state.id]:
                        if not (
                            m["start"] <= t < m["end"]
                            and compatible(bindings, state.role, m["track"])
                        ):
                            continue
                        # Unknown evidence stays reviewable even when its onset is uncertain.
                        if m["value"] == "inactive":
                            failure = f"track {m['track']} was inactive"
                            continue
                        if m["value"] == "active" and elapsed(t, m["start"]) < Decimal(
                            str(c.seconds)
                        ):
                            failure = f"track {m['track']} had been active for {t - m['start']:g} s of the required {c.seconds:g} s"
                            continue
                        following.append(
                            (
                                {**bindings, state.role: m["track"]},
                                [*evidence, m],
                                unknown or m["value"] == "unknown",
                            )
                        )
                        satisfied = True
                    if not satisfied:
                        missed(
                            bindings,
                            trace,
                            f"{state.name} at {t:g} s: {failure}.",
                            t,
                        )
                branches = following
            for bindings, evidence, unknown in branches:
                path = [
                    *trace,
                    dict(
                        step=index + 1,
                        action=action.name,
                        role=action.role,
                        track=o["track"],
                        time=t,
                        conditions=evidence,
                    ),
                ]
                if index + 1 < len(rule.steps):
                    advance(index + 1, bindings, path, unknown)
                else:
                    key = (tuple(sorted(bindings.items())), t)
                    if key not in results or (
                        results[key]["uncertain"] and not unknown
                    ):
                        results[key] = dict(
                            id=uid(),
                            start=path[0]["time"],
                            end=t,
                            track=o["track"],
                            actors=bindings,
                            trace=path,
                            uncertain=unknown,
                            review=None,
                            plate=None,
                        )
        if not eligible:
            reason = (
                f"No later {action.name} for the bound participant within the allowed time."
                if trace
                else f"No {action.name} observation."
            )
            missed(bind, trace, reason, previous if previous is not None else 0)

    advance(0, {}, [], False)
    return list(results.values()), misses


def compare(events, references, tolerance):
    """Maximum one-to-one matches per track, then least total timing error."""
    pairs = []
    for track in {r["track"] for r in references}:
        predicted = sorted(
            [e for e in events if e["track"] == track], key=lambda x: x["end"]
        )
        actual = sorted(
            [r for r in references if r["track"] == track], key=lambda x: x["end"]
        )
        # Rolling score rows, with compact backpointers for reconstruction.
        previous = [(0, 0.0)] * (len(actual) + 1)
        directions = []
        for e in predicted:
            row = [(0, 0.0)]
            moves = bytearray(len(actual) + 1)
            for j, r in enumerate(actual, 1):
                score, move = (
                    (previous[j], 1) if previous[j] >= row[-1] else (row[-1], 2)
                )
                delta = abs(elapsed(e["end"], r["end"]))
                candidate = (previous[j - 1][0] + 1, previous[j - 1][1] - float(delta))
                if delta <= Decimal(str(tolerance)) and candidate >= score:
                    score, move = candidate, 3
                row.append(score)
                moves[j] = move
            directions.append(moves)
            previous = row
        i, j = len(predicted), len(actual)
        while i and j:
            move = directions[i - 1][j]
            if move == 3:
                pairs.append((predicted[i - 1], actual[j - 1]))
            if move != 2:
                i -= 1
            if move != 1:
                j -= 1
    used = {e["id"] for e, _ in pairs}
    found = {r["id"] for _, r in pairs}
    return dict(
        matches=[
            dict(event=e["id"], reference=r["id"], error=abs(e["end"] - r["end"]))
            for e, r in pairs
        ],
        missed=[r for r in references if r["id"] not in found],
        false=[e["id"] for e in events if e["id"] not in used],
        readable=sum(bool(r["plate"]) for r in references),
        exact=sum(
            bool(r["plate"])
            and (e.get("plate") or {}).get("text") == r["plate"].strip().upper()
            for e, r in pairs
        ),
    )
