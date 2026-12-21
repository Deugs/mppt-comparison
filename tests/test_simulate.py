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
