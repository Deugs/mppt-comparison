"""Periodic voltage-scan MPPT controller (classical global-search baseline).

CLAUDE.md Phase 5 / major-revision remediation: a peer reviewer correctly
pointed out that without any global-search method in the comparison, "every
local-search paradigm (P&O, IncCond, fuzzy, SMC -- all following the same
dP/dV=0 local gradient information) converges to the same local maximum
under partial shading" is close to a tautology: local-search methods
stalling on a multimodal curve is well established and expected, not a new
finding. This algorithm periodically re-scans the full duty-cycle range,
jumps to the best point found, then resumes local tracking (delegated to a
`PerturbObserve` instance) from there -- the classical answer to exactly
this failure mode, and a genuine point of comparison against the other four
paradigms.

Deliberately not a bio-inspired metaheuristic (GWO, PSO, etc.) -- those are
reserved for Paper 2 per RESEARCH_PROGRAM.md's scope split, and a periodic
full-range scan is a much older, non-population-based classical technique,
so it doesn't recreate the "yet another optimizer" pattern this project's
Novelty Strategy is built to avoid.

Citation: Patel, H. and Agarwal, V. (2008). "Maximum Power Point Tracking
Scheme for PV Systems Operating Under Partially Shaded Conditions." IEEE
Transactions on Industrial Electronics, 55(4), 1689-1698. Full-range P-V/
duty-cycle scanning is the classical global-search baseline this and later
partial-shading MPPT literature compares itself against.
"""

import numpy as np

from .. import config
from .base import MPPTAlgorithm
from .p_and_o import PerturbObserve


class PeriodicScan(MPPTAlgorithm):
    def __init__(
        self,
        scan_interval_s: float = config.PERIODIC_SCAN_INTERVAL_S,
        scan_points: int = config.PERIODIC_SCAN_POINTS,
        sample_period_s: float = config.MPPT_SAMPLE_PERIOD_S,
        duty_min: float = config.MPPT_DUTY_MIN,
        duty_max: float = config.MPPT_DUTY_MAX,
        local_tracker_factory=PerturbObserve,
    ):
        self.scan_interval_steps = max(1, round(scan_interval_s / sample_period_s))
        self.scan_duty_points = np.linspace(duty_min, duty_max, scan_points)
        self.duty_min = duty_min
        self.duty_max = duty_max
        self._local_tracker_factory = local_tracker_factory
        self.reset()

    def reset(self) -> None:
        self._local_tracker = self._local_tracker_factory()
        self._steps_since_scan = 0
        self._scanning = False
        self._scan_index = 0
        self._scan_best_power = -float("inf")
        self._scan_best_duty = self.scan_duty_points[0]
        self._pending_duty = None

    def step(self, v: float, i: float, duty_cycle: float) -> float:
        p = v * i

        if not self._scanning:
            self._steps_since_scan += 1
            if self._steps_since_scan < self.scan_interval_steps:
                new_duty = self._local_tracker.step(v, i, duty_cycle)
                return min(max(new_duty, self.duty_min), self.duty_max)
            # Begin a scan. This call's (v, i) reflects the pre-scan duty
            # cycle, not a scan point -- discard it (don't attribute it to
            # any scan_duty_points entry), same "one wasted bootstrap call"
            # pattern SMC/Q-learning already use for their own history gaps.
            self._scanning = True
            self._scan_index = 0
            self._scan_best_power = -float("inf")
            self._scan_best_duty = duty_cycle
            self._pending_duty = None

        if self._pending_duty is not None and p > self._scan_best_power:
            self._scan_best_power = p
            self._scan_best_duty = self._pending_duty

        if self._scan_index >= len(self.scan_duty_points):
            # Scan complete: jump to the best point found and resume local
            # tracking from there (fresh history, since the jump is a large,
            # discontinuous move the local tracker shouldn't interpret as
            # its own perturbation).
            self._scanning = False
            self._steps_since_scan = 0
            self._local_tracker.reset()
            return self._scan_best_duty

        new_duty = self.scan_duty_points[self._scan_index]
        self._pending_duty = new_duty
        self._scan_index += 1
        return new_duty
