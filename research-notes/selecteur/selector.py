"""One resident engine, FIFO waves, decisions using only the currently admitted requests."""
from collections import defaultdict
from dataclasses import dataclass
import math

MODES = ("base", "mtp", "dflash2")
MIN_CASES = 4


@dataclass(frozen=True)
class Features:
    kind: str
    long_context: bool
    long_cap: bool


def features(task):
    # No tokenizer RPC and no access to the realized answer, task ID, grader or test outcomes.
    length = sum(len(message["content"]) for message in task["messages"])
    return Features(task["kind"], length >= 3000, task["max_tokens"] >= 384)


def keys(x, load):
    return [(load, x.kind, x.long_context, x.long_cap), (load, x.kind, x.long_context),
            (load, x.kind), (load,)]


class Policy:
    def __init__(self, rows, startup, shutdown):
        self.modes = tuple(m for m in MODES if m in startup)
        if not self.modes or set(startup) != set(shutdown) or set(startup) != set(self.modes):
            raise ValueError("unmatched lifecycle measurements")
        if any(not math.isfinite(v) or v < 0 for v in [*startup.values(), *shutdown.values()]):
            raise ValueError("invalid lifecycle cost")
        self.startup, self.shutdown = dict(startup), dict(shutdown)
        self.cells = defaultdict(lambda: [0, 0., 0])
        coverage = defaultdict(dict)
        for r in rows:
            if r["split"] != "cal" or r["mode"] not in self.modes:
                raise ValueError("only calibration observations from admitted modes may enter the policy")
            m, load, task_id = r["mode"], r["load"], r["id"]
            x = Features(**r["features"])
            seconds, ok = r["service_s"], r["ok"]
            if not math.isfinite(seconds) or seconds <= 0 or type(ok) is not bool or load < 1:
                raise ValueError("invalid observation")
            key = load, task_id
            if key in coverage[m]:
                raise ValueError("duplicate observation")
            coverage[m][key] = x
            for k in keys(x, load):
                cell = self.cells[m, k]
                cell[0] += 1
                cell[1] += seconds
                cell[2] += ok
        if not coverage or any(coverage[m] != coverage[self.modes[0]] for m in self.modes):
            raise ValueError("calibration must be paired across all admitted modes")
        self.loads = {load for load, _ in coverage[self.modes[0]]}

    def estimate(self, m, x, load):
        for k in keys(x, load):
            cell = self.cells.get((m, k))
            if cell and (cell[0] >= MIN_CASES or k == (load,)):
                count, seconds, successes = cell
                return seconds / count, successes / count
        raise ValueError("unseen load")

    def decide(self, queue, load, resident=None):
        """One choice for an individual request or a queue already present at admission."""
        if not queue or load not in self.loads or (resident is not None and resident not in self.modes):
            raise ValueError("unknown load/resident or empty queue")
        scores = {}
        for m in self.modes:
            delay = 0.
            if m != resident:
                delay = self.startup[m] + (self.shutdown[resident] if resident else 0.)
            total, successes = 0., 0.
            for i in range(0, len(queue), load):
                wave = [self.estimate(m, x, load) for x in queue[i:i + load]]
                total += sum(delay + service for service, _ in wave)
                successes += sum(p for _, p in wave)
                delay += max(service for service, _ in wave)
            scores[m] = total / successes if successes else math.inf
        pick = min(self.modes, key=lambda m: (scores[m], m != resident, self.modes.index(m)))
        # Require a 5% predicted advantage to move a live service. Keep it on ties/unknown success.
        if resident is not None and scores[pick] >= .95 * scores[resident]:
            pick = resident
        return pick, scores
