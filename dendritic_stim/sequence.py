"""ROI stimulation sequences: when each ROI is exposed, like a digital waveform.

A Sequence has tracks; each track is an ROI (or an ROI set, "3-5") with pulses. A pulse
is on from `start` to `start + width` (ms). The DMD shows, at every moment, the OR of
the masks of the tracks that are high.

Constraints tie an edge (rising or falling) to another edge:
    t(dst) = t(src) + value        (ms)
They have names (c1, c2, ... by default) so an experiment can sweep their value.
Solving goes through the edges in dependency order:
  * a constrained rising edge moves its pulse (the width stays);
  * a constrained falling edge changes the width.
A constraint that would make a loop is refused.

User edits (drag an edge, move pulses) change times directly; afterwards the value of
every constraint whose *dependent* edge was edited is re-read from the new positions,
and the dependents of everything else are updated (so moving a reference edge drags the
edges tied to it along, and moving a tied edge changes its constraint's value).

For the DMD a sequence compiles to segments (start, end, active tracks) and those to
hardware sequence events: one stored frame per distinct set of active ROIs, shown for
the segment's length, followed by the dark gap up to the next segment.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

MIN_WIDTH_MS = 0.01
RISE, FALL = "rise", "fall"


@dataclass
class Pulse:
    id: int
    start: float          # ms
    width: float          # ms

    @property
    def end(self) -> float:
        return self.start + self.width


@dataclass
class Track:
    id: int
    roi: str              # ROI name or ROI set spec ("3-5,7")
    pulses: list[Pulse] = field(default_factory=list)


@dataclass
class Constraint:
    name: str
    dst: tuple[int, str]  # (pulse id, RISE/FALL): the edge that follows
    src: tuple[int, str]  # the reference edge
    value: float          # ms: t(dst) = t(src) + value


class ConstraintError(ValueError):
    pass


class Sequence:
    def __init__(self, name: str = "sequence"):
        self.name = name
        self.tracks: list[Track] = []
        self.constraints: list[Constraint] = []
        self._next = 1

    # ------------------------------------------------------------ structure
    def _id(self) -> int:
        self._next += 1
        return self._next - 1

    def add_track(self, roi: str) -> Track:
        t = Track(self._id(), str(roi))
        self.tracks.append(t)
        return t

    def remove_track(self, track_id: int) -> None:
        t = self.track(track_id)
        for p in list(t.pulses):
            self.remove_pulse(p.id)
        self.tracks.remove(t)

    def add_pulse(self, track_id: int, start: float, width: float) -> Pulse:
        p = Pulse(self._id(), float(start), max(MIN_WIDTH_MS, float(width)))
        t = self.track(track_id)
        t.pulses.append(p)
        t.pulses.sort(key=lambda q: q.start)
        return p

    def remove_pulse(self, pulse_id: int) -> None:
        t = self.track_of(pulse_id)
        t.pulses = [p for p in t.pulses if p.id != pulse_id]
        self.constraints = [c for c in self.constraints
                            if c.dst[0] != pulse_id and c.src[0] != pulse_id]

    def track(self, track_id: int) -> Track:
        for t in self.tracks:
            if t.id == track_id:
                return t
        raise KeyError(track_id)

    def track_of(self, pulse_id: int) -> Track:
        for t in self.tracks:
            if any(p.id == pulse_id for p in t.pulses):
                return t
        raise KeyError(pulse_id)

    def pulse(self, pulse_id: int) -> Pulse:
        for t in self.tracks:
            for p in t.pulses:
                if p.id == pulse_id:
                    return p
        raise KeyError(pulse_id)

    def pulses(self):
        return [p for t in self.tracks for p in t.pulses]

    # ------------------------------------------------------------ edges
    def edge_time(self, edge) -> float:
        p = self.pulse(edge[0])
        return p.start if edge[1] == RISE else p.end

    def edge_label(self, edge) -> str:
        t = self.track_of(edge[0])
        n = [p.id for p in t.pulses].index(edge[0])
        num = f"[{n + 1}]" if len(t.pulses) > 1 else ""
        return f"{t.roi}{num} {'↑' if edge[1] == RISE else '↓'}"

    def constraint_on(self, edge) -> Constraint | None:
        return next((c for c in self.constraints if c.dst == tuple(edge)), None)

    def constraint(self, name) -> Constraint:
        for c in self.constraints:
            if c.name == name:
                return c
        raise KeyError(name)

    def _set_edge_raw(self, edge, t: float) -> None:
        p = self.pulse(edge[0])
        if edge[1] == RISE:                  # keep the falling edge where it is
            end = p.end
            p.start = min(t, end - MIN_WIDTH_MS)
            p.width = end - p.start
        else:
            p.width = max(MIN_WIDTH_MS, t - p.start)

    # ------------------------------------------------------------ constraints
    def _order(self, extra: Constraint | None = None, drop=None) -> list[tuple[int, str]]:
        """Edges in dependency order; raises ConstraintError on a loop."""
        cons = [c for c in self.constraints if c is not drop] + ([extra] if extra else [])
        nodes = [(p.id, k) for p in self.pulses() for k in (RISE, FALL)]
        succ = {n: [] for n in nodes}
        indeg = {n: 0 for n in nodes}
        arcs = [((p.id, RISE), (p.id, FALL)) for p in self.pulses()]
        arcs += [(tuple(c.src), tuple(c.dst)) for c in cons]
        for a, b in arcs:
            succ[a].append(b)
            indeg[b] += 1
        ready = [n for n in nodes if indeg[n] == 0]
        out = []
        while ready:
            n = ready.pop()
            out.append(n)
            for m in succ[n]:
                indeg[m] -= 1
                if indeg[m] == 0:
                    ready.append(m)
        if len(out) != len(nodes):
            raise ConstraintError("That constraint would make a loop")
        return out

    def default_name(self) -> str:
        used = {c.name for c in self.constraints}
        k = 1
        while f"c{k}" in used:
            k += 1
        return f"c{k}"

    def add_constraint(self, dst, src, name: str | None = None,
                       value: float | None = None) -> Constraint:
        """Tie edge `dst` to edge `src`. The value defaults to their present distance,
        so nothing moves. Replaces an existing constraint on `dst`."""
        dst, src = tuple(dst), tuple(src)
        if dst == src:
            raise ConstraintError("An edge can't follow itself")
        if dst[0] == src[0] and dst[1] == RISE and src[1] == FALL:
            raise ConstraintError("A pulse's rising edge can't follow its own falling edge")
        name = (name or "").strip() or self.default_name()
        old = self.constraint_on(dst)
        if any(c.name == name and c is not old for c in self.constraints):
            raise ConstraintError(f"There is already a constraint named {name}")
        if value is None:
            value = self.edge_time(dst) - self.edge_time(src)
        c = Constraint(name, dst, src, float(value))
        self._order(extra=c, drop=old)                         # loop check
        if old is not None:
            self.constraints.remove(old)
        self.constraints.append(c)
        self.solve()
        return c

    def remove_constraint(self, name) -> None:
        self.constraints = [c for c in self.constraints if c.name != name]

    def rename_constraint(self, old, new) -> None:
        new = new.strip()
        if not new:
            raise ConstraintError("A constraint needs a name")
        if new != old and any(c.name == new for c in self.constraints):
            raise ConstraintError(f"There is already a constraint named {new}")
        self.constraint(old).name = new

    def set_value(self, name, value: float) -> None:
        self.constraint(name).value = float(value)
        self.solve()

    def solve(self) -> None:
        by_dst = {tuple(c.dst): c for c in self.constraints}
        for edge in self._order():
            c = by_dst.get(edge)
            if c is None:
                continue
            t = self.edge_time(c.src) + c.value
            p = self.pulse(edge[0])
            if edge[1] == RISE:
                p.start = t                   # the pulse moves, its width stays
            else:
                p.width = max(MIN_WIDTH_MS, t - p.start)

    # ------------------------------------------------------------ user edits
    def _after_edit(self, edited_edges) -> None:
        edited = {tuple(e) for e in edited_edges}
        for c in self.constraints:
            if tuple(c.dst) in edited:
                c.value = self.edge_time(c.dst) - self.edge_time(c.src)
        self.solve()

    def drag_edge(self, edge, t: float) -> None:
        self._set_edge_raw(edge, t)
        self._after_edit([edge])

    def move_pulses(self, pulse_ids, dt: float) -> None:
        ids = list(pulse_ids)
        for pid in ids:
            self.pulse(pid).start += dt
        self._after_edit([(pid, k) for pid in ids for k in (RISE, FALL)])

    def move_tracks(self, track_ids, dt: float) -> None:
        self.move_pulses([p.id for tid in track_ids for p in self.track(tid).pulses], dt)

    def set_pulse(self, pulse_id, start: float, width: float) -> None:
        p = self.pulse(pulse_id)
        p.start, p.width = float(start), max(MIN_WIDTH_MS, float(width))
        self._after_edit([(pulse_id, RISE), (pulse_id, FALL)])

    # ------------------------------------------------------------ sweeps
    def with_values(self, values: dict) -> "Sequence":
        """A solved copy with some constraint values replaced ({name: ms})."""
        s = self.copy()
        for name, v in (values or {}).items():
            try:
                s.constraint(name).value = float(v)
            except KeyError:
                raise ConstraintError(f"Sequence '{self.name}' has no constraint "
                                      f"'{name}'") from None
        s.solve()
        return s

    def copy(self) -> "Sequence":
        return copy.deepcopy(self)

    # ------------------------------------------------------------ timing
    def span(self) -> tuple[float, float]:
        ps = self.pulses()
        if not ps:
            return 0.0, 0.0
        return min(p.start for p in ps), max(p.end for p in ps)

    def duration_ms(self) -> float:
        a, b = self.span()
        return b - a

    def segments(self) -> list[tuple[float, float, tuple[int, ...]]]:
        """(t0, t1, ids of the tracks that are high) from the first rising edge to the
        last falling edge, merged where nothing changes. Dark stretches have ()."""
        times = sorted({round(p.start, 6) for p in self.pulses()}
                       | {round(p.end, 6) for p in self.pulses()})
        out: list = []
        for a, b in zip(times, times[1:]):
            mid = (a + b) / 2
            on = tuple(t.id for t in self.tracks
                       if any(p.start <= mid < p.end for p in t.pulses))
            if out and out[-1][2] == on:
                out[-1] = (out[-1][0], b, on)
            else:
                out.append((a, b, on))
        return out

    def edge_times(self, exclude=()) -> list[float]:
        ex = {tuple(e) for e in exclude}
        return [self.edge_time((p.id, k)) for p in self.pulses() for k in (RISE, FALL)
                if (p.id, k) not in ex]

    def short_segments(self, min_dt: float) -> list[tuple[float, float]]:
        """Stretches between consecutive edges shorter than min_dt (the DMD can't show
        them): [(t0, t1), ...]. Edges at the same time are fine."""
        times = sorted({round(t, 6) for t in self.edge_times()})
        return [(a, b) for a, b in zip(times, times[1:]) if b - a < min_dt - 1e-9]

    def check(self, min_dt: float) -> str:
        """'' if the DMD can play it, else what is wrong."""
        bad = self.short_segments(min_dt)
        if bad:
            a, b = bad[0]
            return (f"'{self.name}': {len(bad)} stretch(es) shorter than the minimum "
                    f"{min_dt:g} ms (first at {a:g}–{b:g} ms)")
        if not self.pulses():
            return f"'{self.name}' has no pulses"
        return ""

    def roi_union(self, parse) -> list[str]:
        """All ROI names used (parse: spec -> names)."""
        out: list[str] = []
        for t in self.tracks:
            if t.pulses:
                out += [n for n in parse(t.roi) if n not in out]
        return out

    # ------------------------------------------------------------ storage
    def to_dict(self) -> dict:
        return {"name": self.name,
                "tracks": [{"id": t.id, "roi": t.roi,
                            "pulses": [{"id": p.id, "start": p.start, "width": p.width}
                                       for p in t.pulses]} for t in self.tracks],
                "constraints": [{"name": c.name, "dst": list(c.dst), "src": list(c.src),
                                 "value": c.value} for c in self.constraints]}

    @classmethod
    def from_dict(cls, d: dict) -> "Sequence":
        s = cls(d.get("name", "sequence"))
        top = 0
        for td in d.get("tracks", []):
            t = Track(int(td["id"]), str(td["roi"]),
                      [Pulse(int(p["id"]), float(p["start"]), float(p["width"]))
                       for p in td.get("pulses", [])])
            s.tracks.append(t)
            top = max([top, t.id] + [p.id for p in t.pulses])
        s._next = top + 1
        for cd in d.get("constraints", []):
            s.constraints.append(Constraint(cd["name"], (int(cd["dst"][0]), cd["dst"][1]),
                                            (int(cd["src"][0]), cd["src"][1]),
                                            float(cd["value"])))
        s.solve()
        return s

    def restore(self, d: dict) -> None:
        """Reset to a to_dict() snapshot, in place (the object stays the same)."""
        other = Sequence.from_dict(d)
        self.name, self.tracks, self.constraints, self._next = \
            other.name, other.tracks, other.constraints, other._next

    def resolved(self) -> dict:
        """For metadata: pulse times relative to the sequence start (first edge)."""
        t0 = self.span()[0]
        return {"name": self.name, "duration_ms": round(self.duration_ms(), 4),
                "tracks": [{"roi": t.roi,
                            "pulses_ms": [[round(p.start - t0, 4), round(p.end - t0, 4)]
                                          for p in t.pulses]} for t in self.tracks],
                "constraints": {c.name: {"edge": self.edge_label(c.dst),
                                         "reference": self.edge_label(c.src),
                                         "value_ms": c.value} for c in self.constraints}}


def legal_shift(moving: list[float], fixed: list[float], dt: float, min_dt: float,
                rounds: int = 6) -> float:
    """Adjust a shift dt of the `moving` edge times so that each lands either exactly on
    a `fixed` edge or at least min_dt away from it (whichever is nearer). Several
    rounds settle conflicts between edges; if they can't all be met, the last try is
    returned (short stretches are then flagged)."""
    if min_dt <= 0 or not moving or not fixed:
        return dt
    for _ in range(rounds):
        worst = None
        for m in moving:
            for f in fixed:
                d = (m + dt) - f
                if 1e-9 < abs(d) < min_dt - 1e-9 and (worst is None or abs(d) < abs(worst)):
                    worst = d
        if worst is None:
            return dt
        # snap onto the edge, or push out to min_dt, whichever is the smaller move
        dt += -worst if abs(worst) < min_dt / 2 else (min_dt - abs(worst)) * (1 if worst > 0 else -1)
    return dt


def sweep_label(sweep: dict) -> str:
    """{"dt": 10} -> 'dt-10ms' (for file names; -5 -> 'm5')."""
    def num(v):
        v = float(v)
        t = str(int(v)) if v.is_integer() else f"{v:g}"
        return t.replace(".", "p").replace("-", "m")
    return "_".join(f"{k}-{num(v)}ms" for k, v in sweep.items())


def compile_sequences(items, mask_for, limit: int, overlap: bool = True,
                      tail_ms: float = 0.0):
    """Hardware program for several (key, Sequence) items.

    One DMD frame per unique combination of ROI ON states. mask_for(on, seq) -> (frame
    key, mask), where `on` is the tuple of high track ids (() = all mirrors off); equal
    keys share a frame.

    overlap=True (the DMD's OverlapMode: no mirrors-off time between frames, gap times
    ignored): every segment is an event, dark stretches show the all-off frame.
    overlap=False: dark stretches become the gap after the previous frame.

    tail_ms > 0: each sequence ends with that much dark (the all-off frame), so it can
    be looped as one trial + inter-trial interval.

    Returns (masks, events, ranges, keys): events are (frame index, exposure ms, gap ms),
    ranges {key: (first event, number of events)}, keys the frame key of each mask."""
    frame_of: dict = {}
    masks: list = []
    keys: list = []
    events: list = []
    ranges: dict = {}

    def frame(on, seq):
        fkey, mask = mask_for(on, seq)
        if fkey not in frame_of:
            frame_of[fkey] = len(masks)
            masks.append(mask)
            keys.append(fkey)
        return frame_of[fkey]

    for key, seq in items:
        segs = seq.segments()
        first = len(events)
        if not any(on for _, _, on in segs):
            raise ConstraintError(f"Sequence '{seq.name}' has no pulses")
        for i, (a, b, on) in enumerate(segs):
            if overlap:
                events.append((frame(on, seq), b - a, 0.0))
                continue
            if not on:
                continue
            gap = 0.0
            if i + 1 < len(segs) and not segs[i + 1][2]:
                gap = segs[i + 1][1] - segs[i + 1][0]
            events.append((frame(on, seq), b - a, gap))
        if tail_ms > 0:
            events.append((frame((), seq), tail_ms, 0.0))
        ranges[key] = (first, len(events) - first)
    if len(masks) > limit:
        raise ConstraintError(f"The sequences need {len(masks)} different DMD patterns; "
                              f"frame memory holds {limit}")
    return masks, events, ranges, keys
