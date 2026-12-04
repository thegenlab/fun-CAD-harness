"""Shared real motion observation; the judge only binds inputs/outputs and does not invent its own periodic criteria."""

import math
from .native import Signal


class CycleReturnObserver:
    """Observe the output returning to position each time the actual input advances by a whole period; do not guess the input phase from wall-clock time.

    The crossing point is only linearly interpolated between adjacent real samples, with no extrapolation; count is 0 when a full cycle has not been completed.
    Input reversal does not count the same threshold twice; the count increases only when the next whole-cycle phase is exceeded.
    """

    def __init__(self, input_read, output_read, period):
        if not math.isfinite(period) or period <= 0:
            raise ValueError("The period must be finite and positive")
        self.input_read = input_read
        self.output_read = output_read
        self.period = period
        self.start = float(input_read())
        self.home = float(output_read())
        if not math.isfinite(self.start) or not math.isfinite(self.home):
            raise ValueError("Initial observation is not finite")
        self.previous_input = self.start
        self.previous_output = self.home
        self.completed = 0
        self.max_return_error = 0.0

    def update(self):
        current = float(self.input_read())
        output = float(self.output_read())
        if not math.isfinite(current) or not math.isfinite(output):
            raise ValueError("Actual observation is not finite")
        threshold = self.start + (self.completed + 1) * self.period
        while current >= threshold and current > self.previous_input:
            fraction = (threshold - self.previous_input) / (
                current - self.previous_input
            )
            if not 0 <= fraction <= 1:
                raise ValueError("The whole-period sampling has no real crossing interval")
            at_return = self.previous_output + fraction * (
                output - self.previous_output
            )
            self.max_return_error = max(
                self.max_return_error, abs(at_return - self.home)
            )
            self.completed += 1
            threshold = self.start + (self.completed + 1) * self.period
        self.previous_input = current
        self.previous_output = output


def observe_cycle_returns(
    model, input_signal, output_signal, period, *, count_name, error_name
):
    """Read the real phase after the original model after_step; apply no force, and do not change the machine or advance time."""
    observer = CycleReturnObserver(input_signal.read, output_signal.read, period)
    previous = model.after_step

    def after(now, dt):
        if previous:
            previous(now, dt)
        observer.update()

    model.after_step = after
    model.signals[count_name] = Signal(
        lambda: float(observer.completed), "source_scalar"
    )
    model.signals[error_name] = Signal(
        lambda: observer.max_return_error, "source_scalar"
    )
    from .source_loading import retain_objects

    retain_objects(model, observer, after)
    return observer


class PairedPeakPhaseObserver:
    """Two-sided prominence confirms the actual maximum; a small reversal during motion is not treated as a complete peak.

    The event is confirmed only after rising half a travel from the actual trough and then falling half a travel from the candidate highest point.
    The candidate is updated with a truly higher position; the confirmation delay does not change its actual time/axis angle.
    """

    def __init__(self, crank, positions, stroke):
        self.crank = crank
        self.positions = positions
        self.stroke = stroke
        self.minimum = {k: positions[k].read() for k in positions}
        self.candidates = {k: None for k in positions}
        self.peaks = {k: [] for k in positions}

    def observe(self, time_s):
        theta = self.crank.read()
        for key, signal in self.positions.items():
            x = signal.read()
            candidate = self.candidates[key]
            prominence = 0.5 * self.stroke[key]
            event = {"time_s": time_s, "position_m": x, "crank_angle_rad": theta}
            if candidate is None:
                self.minimum[key] = min(self.minimum[key], x)
                if x - self.minimum[key] >= prominence:
                    self.candidates[key] = event
            else:
                if x > candidate["position_m"]:
                    self.candidates[key] = event
                    candidate = event
                if candidate["position_m"] - x >= prominence:
                    self.peaks[key].append(candidate)
                    self.candidates[key] = None
                    self.minimum[key] = x

    def count(self):
        return min(len(self.peaks["a"]), len(self.peaks["b"]))

    def max_error(self, target):
        """Worst circular distance over each pair of real peak events; positive and negative errors are not averaged to cancel, and the 2pi wrap-around is not wrongly penalized."""
        n = self.count()
        if n == 0:
            return 0.0  # The independent phase_pairs criterion requires enough real events; this value alone cannot decide a pass.
        errors = []
        for i in range(n):
            delta = (
                self.peaks["b"][i]["crank_angle_rad"]
                - self.peaks["a"][i]["crank_angle_rad"]
                - target
            )
            errors.append(abs(math.atan2(math.sin(delta), math.cos(delta))))
        return max(errors)

    def phase(self):
        n = self.count()
        if n == 0:
            return 0.0
        differences = [
            (
                self.peaks["b"][i]["crank_angle_rad"]
                - self.peaks["a"][i]["crank_angle_rad"]
            )
            % (2 * math.pi)
            for i in range(n)
        ]
        return math.atan2(
            sum(math.sin(x) for x in differences), sum(math.cos(x) for x in differences)
        ) % (2 * math.pi)


class CyclicPluckObserver:
    """Read the score order from real contact events; several pins can pluck at the same phase simultaneously.

    programs Source CAD pin table: pin_id, note_id, phase_rad. phase is the angle at which that pin passes the plucking line,
    meaning the actual cylinder angle, not an expected trajectory composed from the simulation clock. events identify the actual pin and reed through instance binding.
    """

    def __init__(self, programs):
        self.programs = programs
        self.program = None
        self.expected = 0
        self.pending = set()
        self.seen = set()
        self.notes_seen = set()
        self.count = 0
        self.repluck = 0
        self.pin_note = self.tine_note = -1.0
        self.phase_gap = self.restore_error = 0.0
        self.groups = []
        self.order_resolution_gap = False

    def select(self, program, angle):
        if program == self.program:
            return
        self.program = program
        self.notes_seen.clear()
        self.groups = []
        if program not in self.programs:
            return
        grouped = {}
        for pin in self.programs[program]:
            grouped.setdefault(float(pin["phase_rad"]) % math.tau, []).append(pin)
        self.groups = sorted(grouped.items())
        phase = angle % math.tau
        self.expected = next(
            (i for i, (p, _) in enumerate(self.groups) if p >= phase - 1e-12), 0
        )
        self.pending = {p["pin_id"] for p in self.groups[self.expected][1]}

    def observe(self, program, angle, events):
        self.select(program, angle)
        self.pin_note = self.tine_note = -1.0
        self.phase_gap = self.restore_error = 0.0
        accepted = []
        self.order_resolution_gap = False
        if not self.groups:
            return accepted
        pins = {p["pin_id"]: p for p in self.programs[program]}
        # A chord in the same solver step is not squeezed into one event; each identity and contact source is returned to the run record.
        new_events = [
            e
            for e in events
            if (
                program,
                e["pin_id"],
                e["tine_id"],
                int(round((angle - float(pins[e["pin_id"]]["phase_rad"])) / math.tau)),
            )
            not in self.seen
        ]
        phases = {float(pins[e["pin_id"]]["phase_rad"]) % math.tau for e in new_events}
        # Two different pin positions first seen in the same step give only partial order evidence; a chord at the same phase is not subject to this restriction.
        self.order_resolution_gap = len(phases) > 1

        def unfolded_phase(event):
            phase = float(pins[event["pin_id"]]["phase_rad"])
            return phase + round((angle - phase) / math.tau) * math.tau

        for event in sorted(new_events, key=unfolded_phase):
            pin = pins[event["pin_id"]]
            turn = int(round((angle - float(pin["phase_rad"])) / math.tau))
            key = (program, event["pin_id"], event["tine_id"], turn)
            if key in self.seen:
                continue
            self.seen.add(key)
            self.count += 1
            if event["tine_id"] in self.notes_seen:
                self.repluck += 1
            self.notes_seen.add(event["tine_id"])
            actual_note, target_note = float(event["tine_note_id"]), float(
                pin["note_id"]
            )
            if abs(actual_note - target_note) >= abs(self.tine_note - self.pin_note):
                self.pin_note, self.tine_note = target_note, actual_note
            expected_phase = self.groups[self.expected][0]
            gap = (float(pin["phase_rad"]) - expected_phase) % math.tau
            self.phase_gap = max(self.phase_gap, gap)
            self.restore_error = max(
                self.restore_error, float(event["restore_before_m"])
            )
            if event["pin_id"] in self.pending:
                self.pending.remove(event["pin_id"])
                if not self.pending:
                    self.expected = (self.expected + 1) % len(self.groups)
                    self.pending = {p["pin_id"] for p in self.groups[self.expected][1]}
            accepted.append(
                {
                    **event,
                    "program": program,
                    "turn": turn,
                    "pin_note_id": target_note,
                    "phase_gap_rad": gap,
                }
            )
        return accepted


class InterPluckRecoveryObserver:
    """The measured residual closest to the free position between two real contact pluckings; the reed is not required to stop vibrating."""

    def __init__(self, initial_displacements):
        self.current = dict(initial_displacements)
        self.previous = dict(initial_displacements)
        self.plucked = set()
        self.minimum = {}

    def sample(self, displacements, contacting):
        # An instantaneous zero crossing during contact does not count as recovery after release; only actual samples with no pin contact are accumulated.
        self.previous = self.current
        self.current = dict(displacements)
        contacting = set(contacting)
        for tine in self.plucked:
            if tine not in contacting:
                value = float(self.current[tine])
                prior = self.minimum.get(tine)
                self.minimum[tine] = value if prior is None else min(prior, value)

    def pluck(self, tine):
        applicable = tine in self.plucked
        minimum = self.minimum.get(tine)
        observed = not applicable or minimum is not None
        previous = float(self.previous[tine])
        # The first plucking has no prerequisite of recovering again, and 0 is explicitly a neutral term; the original displacement is still fully kept.
        # For a later interval where leaving contact was not observed, keep the actual previous sample and report missing evidence separately; never fill in 0.
        error = (
            0.0 if not applicable else previous if minimum is None else float(minimum)
        )
        result = dict(
            restore_applicable=applicable,
            restore_interval_observed=observed,
            restore_before_m=error,
            pre_contact_displacement_m=previous,
        )
        self.plucked.add(tine)
        self.minimum[tine] = None
        return result


class ContactMotionObserver:
    """Plucking is confirmed only when a real pin contacts and the reed indeed moves during that contact; there are no dynamic side effects."""

    def __init__(self, initial_positions, minimum_motion_m):
        if not math.isfinite(minimum_motion_m) or minimum_motion_m <= 0:
            raise ValueError("pluck_motion_min_m must be finite and positive")
        self.minimum = float(minimum_motion_m)
        self.previous = {k: tuple(v) for k, v in initial_positions.items()}
        self.pending = {}
        self.confirmed = set()

    def sample(self, time_s, contacts, positions):
        positions = {k: tuple(v) for k, v in positions.items()}
        current = {tuple(event["contact_key"]): event for event in contacts}
        accepted, expired = [], []
        self.started = []
        for key, event in current.items():
            if key in self.confirmed:
                continue
            tine = event["tine_id"]
            if key not in self.pending:
                self.pending[key] = dict(
                    event,
                    contact_start_s=float(time_s),
                    pre_contact_position_m=self.previous[tine],
                    max_contact_motion_m=0.0,
                )
                self.started.append(dict(self.pending[key]))
            pending = self.pending[key]
            motion = math.dist(positions[tine], pending["pre_contact_position_m"])
            pending["max_contact_motion_m"] = max(
                pending["max_contact_motion_m"], motion
            )
            if pending["max_contact_motion_m"] >= self.minimum:
                accepted.append(
                    dict(
                        pending,
                        motion_confirmed_s=float(time_s),
                        confirmation_position_m=positions[tine],
                        confirmation_contacts=event.get("contacts", []),
                    )
                )
                self.confirmed.add(key)
                del self.pending[key]
        for key in list(self.pending):
            if key not in current:
                expired.append(
                    dict(
                        self.pending.pop(key),
                        contact_end_s=float(time_s),
                        reason="contact ended without measured minimum tine motion",
                    )
                )
        self.previous = positions
        return accepted, expired


def signed_direction_angle(reference, current, axis):
    """The signed angle between two actual directions in the plane normal to the specified axis; the wheel axis direction is not affected by wheel spin."""

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    length = math.sqrt(dot(axis, axis))
    if length <= 1e-15:
        raise ValueError("Measurement axis must be nonzero")
    axis = tuple(x / length for x in axis)

    def projected(v):
        parallel = dot(v, axis)
        v = tuple(v[i] - parallel * axis[i] for i in range(3))
        length = math.sqrt(dot(v, v))
        if length <= 1e-12:
            raise ValueError("Measured direction must not be parallel to angle axis")
        return tuple(x / length for x in v)

    a, b = projected(reference), projected(current)
    cross = (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )
    return math.atan2(dot(axis, cross), dot(a, b))
