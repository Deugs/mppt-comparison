import pytest

from src import config
from src.algorithms.p_and_o import PerturbObserve
from src.algorithms.periodic_scan import PeriodicScan
from src.pv_model import extract_two_diode_parameters
from src.scenarios_partial_shading import (build_pv_string,
                                           run_partial_shading_scenario,
                                           scenario_partial_shading_complex_pattern_a)
from src.simulate import reachable_global_mpp
from tests._helpers import run_tracking, true_mpp_power


@pytest.fixture(scope="module")
def stc_params():
    return extract_two_diode_parameters(
        voc=config.PANEL_VOC_STC,
        isc=config.PANEL_ISC_STC,
        vmp=config.PANEL_VMP_STC,
        imp=config.PANEL_IMP_STC,
    )


def test_finds_mpp_at_stc(pv_model_stc):
    """Same sanity bar as every other algorithm (CLAUDE.md "each new
    algorithm gets a standalone sanity test... before being added to
    comparison")."""
    algorithm = PeriodicScan()
    history = run_tracking(
        algorithm, pv_model_stc, iterations=1500, irradiance=config.STC_IRRADIANCE
    )
    mpp_power = true_mpp_power(pv_model_stc)
    steady_state_powers = [v * i for v, i, _ in history[-200:]]
    mean_power = sum(steady_state_powers) / len(steady_state_powers)
    assert abs(mean_power - mpp_power) / mpp_power < config.MPPT_CONVERGENCE_THRESHOLD


def test_reset_clears_scan_state():
    algorithm = PeriodicScan(scan_interval_s=0.0, sample_period_s=1.0)
    algorithm.step(30.0, 8.0, 0.3)
    assert algorithm._scanning

    algorithm.reset()
    assert not algorithm._scanning
    assert algorithm._steps_since_scan == 0


def test_duty_cycle_stays_within_bounds(pv_model_stc):
    algorithm = PeriodicScan()
    history = run_tracking(
        algorithm, pv_model_stc, iterations=1500, irradiance=config.STC_IRRADIANCE
    )
    duty_cycles = [d for _, _, d in history]
    assert all(config.MPPT_DUTY_MIN <= d <= config.MPPT_DUTY_MAX for d in duty_cycles)


def test_relocates_global_mpp_under_partial_shading_where_po_gets_stuck(stc_params):
    """The whole point of this baseline (CLAUDE.md Phase 5 / major-revision
    remediation review item: no global-search method meant "every local
    method stalls on the same local maximum" was close to a tautology).

    Checked directly (see the investigation behind this test, CLAUDE.md
    Phase 6 / second major-revision remediation): with each string topology's
    own correctly-sized converter/load (`config.converter_load_resistance`;
    a single shared, single-module-sized load put the reachable R_in window
    entirely below a multi-module string's own R_mp, an unrelated bug a peer
    reviewer caught), every partial-shading pattern -- not only pattern_a --
    turns out to have multiple local maxima in reachable duty-cycle space,
    consistent with bypass-diode partial shading's well-known multi-peak
    behavior. pattern_a has a local (non-global) maximum near duty~=0.47
    (~354 W) that is clearly separated from the true global maximum near
    duty~=0.22 (~450 W), confirmed by a dense duty-cycle sweep. This test
    starts right at that local trap and confirms PeriodicScan escapes it to
    the global MPP, while plain P&O, started from the same point, does not.
    """
    scenario = scenario_partial_shading_complex_pattern_a()
    pv_string = build_pv_string(stc_params, num_modules=len(scenario.irradiances))
    load_resistance = config.converter_load_resistance(len(scenario.irradiances))
    _, _, _, reachable_global_power = reachable_global_mpp(
        pv_string,
        scenario.irradiances,
        scenario.temperature_c,
        load_resistance=load_resistance,
    )

    # Start at pattern_a's local (non-global) maximum in reachable duty-cycle
    # space, confirmed by direct duty-cycle sweep (see docstring above).
    local_trap_initial_duty = 0.47

    # scan_interval_s tuned so exactly one scan happens early in this 2 s
    # scenario and finishes well before the trailing measurement window --
    # the production default (config.PERIODIC_SCAN_INTERVAL_S=0.5 s) rescans
    # repeatedly, which is the right behavior in a long-running sweep (and
    # shows up honestly as steady-state oscillation/efficiency cost in
    # metrics.py's time-integrated measures there) but would make a 50-sample
    # tail average here landed mid-scan rather than testing whether the
    # algorithm *can* relocate the global MPP.
    scan_result = run_partial_shading_scenario(
        scenario,
        PeriodicScan(
            scan_interval_s=1.0, sample_period_s=config.PARTIAL_SHADING_SAMPLE_PERIOD_S
        ),
        pv_string,
        initial_duty=local_trap_initial_duty,
        theoretical_max_power=reachable_global_power,
    )
    po_result = run_partial_shading_scenario(
        scenario,
        PerturbObserve(),
        pv_string,
        initial_duty=local_trap_initial_duty,
        theoretical_max_power=reachable_global_power,
    )

    scan_final_power = scan_result.powers[-50:].mean()
    po_final_power = po_result.powers[-50:].mean()

    assert (
        abs(scan_final_power - reachable_global_power) / reachable_global_power
        < config.MPPT_CONVERGENCE_THRESHOLD
    )
    assert po_final_power < reachable_global_power * (
        1 - config.MPPT_CONVERGENCE_THRESHOLD
    )
