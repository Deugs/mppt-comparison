"""Regression tests for the reachable-set MPP fix (CLAUDE.md Phase 5 /
major-revision remediation: a peer reviewer correctly identified that
`TwoDiodeModel.find_mpp`/`PVString.find_global_mpp` search the unconstrained
PV curve, ignoring that the boost converter can only present R_in =
R_load*(1-D)^2 for D in [MPPT_DUTY_MIN, MPPT_DUTY_MAX]. `reachable_mpp`/
`reachable_global_mpp` in src/simulate.py are the fix; these tests guard
that (a) the fix actually changes the reference where the unconstrained MPP
is unreachable, and (b) it changes nothing where the unconstrained MPP was
already reachable (STC), so the fix doesn't silently perturb every other
validated result.
"""

import pytest

from src import config
from src.pv_model import PVModule, PVString, extract_two_diode_parameters, TwoDiodeModel
from src.simulate import (
    effective_input_resistance,
    reachable_global_mpp,
    reachable_mpp,
)


@pytest.fixture(scope="module")
def stc_params():
    return extract_two_diode_parameters(
        voc=config.PANEL_VOC_STC,
        isc=config.PANEL_ISC_STC,
        vmp=config.PANEL_VMP_STC,
        imp=config.PANEL_IMP_STC,
    )


@pytest.fixture(scope="module")
def pv_model(stc_params):
    return TwoDiodeModel(stc_params, num_cells=config.PANEL_NS)


def test_reachable_mpp_matches_unconstrained_at_stc(pv_model):
    """At STC the true MPP's required R_in is within the converter's
    reachable range, so the reachable-set search should land on (nearly)
    the same power as the unconstrained search -- the fix must not perturb
    the already-validated STC behavior."""
    _, p_unconstrained = pv_model.find_mpp(
        config.STC_IRRADIANCE, config.STC_TEMPERATURE_C
    )
    _, _, _, p_reachable = reachable_mpp(
        pv_model, config.STC_IRRADIANCE, config.STC_TEMPERATURE_C
    )
    assert p_reachable == pytest.approx(p_unconstrained, rel=5e-3)


def test_reachable_mpp_duty_cycle_within_bounds(pv_model):
    d, _, _, _ = reachable_mpp(
        pv_model, config.STC_IRRADIANCE, config.STC_TEMPERATURE_C
    )
    assert config.MPPT_DUTY_MIN <= d <= config.MPPT_DUTY_MAX


def test_reachable_mpp_strictly_below_unconstrained_at_low_irradiance(pv_model):
    """At 200 W/m^2, CLAUDE.md's own changelog documents the true MPP needs
    R_in ~= 18.6 Ohm, but R_load*(1-MPPT_DUTY_MIN)^2 < R_load = 9.2 Ohm means
    no valid duty cycle can ever present that much R_in. The reachable-set
    MPP must therefore sit strictly below the unconstrained one -- if this
    ever becomes equal, either the converter/duty-cycle bounds changed or the
    fix has regressed to searching the unconstrained curve again."""
    _, p_unconstrained = pv_model.find_mpp(
        config.LOW_IRRADIANCE, config.STC_TEMPERATURE_C
    )
    d, v, i, p_reachable = reachable_mpp(
        pv_model, config.LOW_IRRADIANCE, config.STC_TEMPERATURE_C
    )
    assert p_reachable < p_unconstrained * 0.999
    assert config.MPPT_DUTY_MIN <= d <= config.MPPT_DUTY_MAX

    r_in = effective_input_resistance(config.CONVERTER_LOAD_RESISTANCE, d)
    assert r_in <= config.CONVERTER_LOAD_RESISTANCE
    assert i == pytest.approx(v / r_in, rel=1e-6)


def test_reachable_global_mpp_matches_unconstrained_at_stc(stc_params):
    """Uniform illumination (no shading) at STC: same reachability argument
    as the single-module case above."""
    pv_string = PVString([PVModule(stc_params) for _ in range(2)])
    irradiances = [config.STC_IRRADIANCE, config.STC_IRRADIANCE]
    _, p_unconstrained = pv_string.find_global_mpp(irradiances)
    _, _, _, p_reachable = reachable_global_mpp(pv_string, irradiances)
    assert p_reachable == pytest.approx(p_unconstrained, rel=1e-2)


def test_reachable_global_mpp_strictly_below_unconstrained_under_low_irradiance_shading():
    """A heavily-shaded string (same mechanism as the single-module 200 W/m^2
    case): the unconstrained global MPP's required R_in exceeds what any
    valid duty cycle can present."""
    params = extract_two_diode_parameters(
        voc=config.PANEL_VOC_STC,
        isc=config.PANEL_ISC_STC,
        vmp=config.PANEL_VMP_STC,
        imp=config.PANEL_IMP_STC,
    )
    pv_string = PVString([PVModule(params) for _ in range(2)])
    irradiances = [config.LOW_IRRADIANCE, config.LOW_IRRADIANCE]
    _, p_unconstrained = pv_string.find_global_mpp(irradiances)
    d, v, i, p_reachable = reachable_global_mpp(pv_string, irradiances)
    assert p_reachable < p_unconstrained * 0.999
    assert config.MPPT_DUTY_MIN <= d <= config.MPPT_DUTY_MAX

    r_in = effective_input_resistance(config.CONVERTER_LOAD_RESISTANCE, d)
    assert r_in <= config.CONVERTER_LOAD_RESISTANCE
    assert i == pytest.approx(v / r_in, rel=1e-5)


def test_converter_load_resistance_scales_up_with_num_modules():
    """CLAUDE.md Phase 6 / second major-revision remediation: a peer reviewer
    correctly identified that a single, single-module-sized load resistance
    was being reused unmodified for multi-module strings. The fix must scale
    *up* with num_modules (a series string's own R_mp = Vmp/Imp scales up by
    N, same Imp at N times the voltage) -- scaling down, as a naive
    fixed-output-bus power argument would suggest, puts the converter's
    entire reachable R_in range below the string's own MPP resistance for
    every valid duty cycle (see the function's docstring)."""
    assert config.converter_load_resistance(1) == pytest.approx(
        config.CONVERTER_LOAD_RESISTANCE
    )
    assert config.converter_load_resistance(2) == pytest.approx(
        2 * config.CONVERTER_LOAD_RESISTANCE
    )
    assert config.converter_load_resistance(3) == pytest.approx(
        3 * config.CONVERTER_LOAD_RESISTANCE
    )


def test_reachable_global_mpp_with_topology_correct_load_brackets_string_r_mp():
    """A 3-module unshaded string's natural R_mp (~Vmp_string/Imp, roughly 3x
    a single module's) must fall within the *topology-correct* load's
    reachable R_in range -- the single-module-sized load's range falls
    entirely below it (confirmed during this investigation), which would
    force every algorithm into a permanently current-saturated, far-below-MPP
    regime regardless of shading."""
    params = extract_two_diode_parameters(
        voc=config.PANEL_VOC_STC,
        isc=config.PANEL_ISC_STC,
        vmp=config.PANEL_VMP_STC,
        imp=config.PANEL_IMP_STC,
    )
    num_modules = 3
    pv_string = PVString([PVModule(params) for _ in range(num_modules)])
    irradiances = [config.STC_IRRADIANCE] * num_modules
    load_resistance = config.converter_load_resistance(num_modules)

    d, v, i, p = reachable_global_mpp(
        pv_string, irradiances, load_resistance=load_resistance
    )
    r_mp_string = num_modules * (config.PANEL_VMP_STC / config.PANEL_IMP_STC)
    r_in_min = effective_input_resistance(load_resistance, config.MPPT_DUTY_MAX)
    r_in_max = effective_input_resistance(load_resistance, config.MPPT_DUTY_MIN)
    assert r_in_min <= r_mp_string <= r_in_max

    # And the single-module-sized load's range does NOT bracket it -- this is
    # the bug being guarded against, not merely a difference in magnitude.
    old_r_in_max = effective_input_resistance(
        config.CONVERTER_LOAD_RESISTANCE, config.MPPT_DUTY_MIN
    )
    assert old_r_in_max < r_mp_string
