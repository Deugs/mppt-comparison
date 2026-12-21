"""Steady-state PV/converter operating-point solver.

Treats the boost converter as an ideal, instantaneously-settled DC
transformer rather than simulating its switching transients: for a resistive
load R and duty cycle D, a lossless CCM boost converter presents the PV
source with an effective input resistance

    R_in = R * (1 - D)^2

(from Vin = Vout*(1-D) and Iin = Iout/(1-D) with Vout = Iout*R). The PV
operating point is then the intersection of the panel's I-V curve with the
load line I = V / R_in.

This is the standard simplification for MPPT *algorithm* comparison studies
(this module backs the Phase 2 per-algorithm sanity tests and, later, the
Phase 3 scenario runner) -- it is not a substitute for the transient
state-space model in converter.py, which characterizes the converter itself
rather than the PV-source/converter interaction.
"""

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from . import config
from .pv_model import photocurrent


def effective_input_resistance(load_resistance: float, duty_cycle: float) -> float:
    """Ideal lossless boost converter: R_in = R_load * (1 - D)^2."""
    return load_resistance * (1.0 - duty_cycle) ** 2


def pv_operating_point(
    pv_model,
    duty_cycle: float,
    load_resistance: float = config.CONVERTER_LOAD_RESISTANCE,
    irradiance: float = config.STC_IRRADIANCE,
    temperature_c: float = config.STC_TEMPERATURE_C,
):
    """Solve for the (V, I) operating point at a given duty cycle.

    Substitutes the load line V = I*R_in directly into the two-diode
    equation, turning the PV-curve/load-line intersection into a single
    root-find over I rather than an outer voltage search that calls
    `current_at_voltage` (itself a root-find) at every trial point. That
    nested formulation is ~10x slower and matters here: Monte Carlo scenario
    runs and Q-learning training call this thousands of times.

    Args:
        pv_model: A `pv_model.TwoDiodeModel` (needs `.params.iph` and
            `.equation_residual`).
        duty_cycle: Converter duty cycle, in [0, 1).

    Returns:
        (voltage, current) tuple, in V and A.
    """
    r_in = effective_input_resistance(load_resistance, duty_cycle)
    iph = photocurrent(pv_model.params.iph, irradiance, temperature_c)

    def residual(i: float) -> float:
        return pv_model.equation_residual(i, i * r_in, irradiance, temperature_c)

    i = brentq(residual, -1e-3, iph * 1.01, xtol=1e-9, maxiter=100)
    return i * r_in, i


def pv_string_operating_point(
    pv_string,
    duty_cycle: float,
    irradiances,
    load_resistance: float = config.CONVERTER_LOAD_RESISTANCE,
    temperature_c: float = config.STC_TEMPERATURE_C,
):
    """Solve for the (V, I) operating point of a multi-module PVString.

    Unlike the single-module case, this can't be collapsed into one
    closed-form substitution: each bypass-diode group's two-diode equation is
    independently transcendental in V given a shared I, so PVString.
    voltage_at_current already does one root-find per group. This function
    just brackets and solves the outer root-find over I -- for the group-level
    solves to be cheap even so, pass the *same* PVString/PVModuleGroup
    instances across repeated calls at a fixed shading pattern, so
    PVModuleGroup's per-(irradiance, temperature) Isc/Voc cache actually hits.

    Args:
        pv_string: A `pv_model.PVString`.
        irradiances: Per-module irradiance, in `pv_string.modules` order.

    Returns:
        (voltage, current) tuple, in V and A.
    """
    r_in = effective_input_resistance(load_resistance, duty_cycle)
    max_current = max(
        photocurrent(module.groups[0].model.params.iph, irradiance, temperature_c)
        for module, irradiance in zip(pv_string.modules, irradiances)
    )

    def residual(i: float) -> float:
        return pv_string.voltage_at_current(i, irradiances, temperature_c) - i * r_in

    i = brentq(residual, 1e-6, max_current * 1.01, xtol=1e-7, maxiter=100)
    v = pv_string.voltage_at_current(i, irradiances, temperature_c)
    return v, i


def reachable_mpp(
    pv_model,
    irradiance: float = config.STC_IRRADIANCE,
    temperature_c: float = config.STC_TEMPERATURE_C,
    load_resistance: float = config.CONVERTER_LOAD_RESISTANCE,
    duty_min: float = config.MPPT_DUTY_MIN,
    duty_max: float = config.MPPT_DUTY_MAX,
):
    """Find the true achievable MPP given the boost converter's reachable set.

    `TwoDiodeModel.find_mpp` searches the unconstrained PV curve over all V,
    but a boost converter driven at duty cycle D can only present the PV
    source with R_in = R_load*(1-D)^2 (`effective_input_resistance` above).
    With D clamped to [duty_min, duty_max], R_in is itself clamped to a
    sub-range of R_load, so some irradiance/temperature points have an
    unconstrained MPP voltage that no valid duty cycle can actually produce
    (documented in CLAUDE.md's "Note on IncCond/SMC duty-cycle-clamp bug":
    at 200 W/m^2 the true MPP needs R_in ~= 18.6 Ohm, but R_load = 9.2 Ohm
    means R_in can never exceed R_load*(1-duty_min)^2 < R_load). Using the
    unconstrained MPP as the efficiency/convergence reference in that regime
    makes "tracking efficiency" and "convergence within 2%" compare actual
    power against a target the plant cannot reach at any duty cycle -- this
    function is the reachable-set-correct replacement for that reference.

    Searches duty cycle (not voltage) directly, reusing `pv_operating_point`
    so the search is automatically consistent with whatever operating point
    each algorithm's own duty-cycle perturbations can actually reach. Bounded
    scalar search assumes power is unimodal in duty cycle over
    [duty_min, duty_max], which holds for a single module under uniform
    illumination (same unimodality `TwoDiodeModel.find_mpp` already relies
    on, just reparametrized from V to D).

    Returns:
        (duty_cycle, voltage, current, power) at the reachable MPP.
    """

    def neg_power(d: float) -> float:
        v, i = pv_operating_point(pv_model, d, load_resistance, irradiance, temperature_c)
        return -(v * i)

    result = minimize_scalar(
        neg_power,
        bounds=(duty_min, duty_max),
        method="bounded",
        options={"xatol": 1e-5},
    )
    d = result.x
    v, i = pv_operating_point(pv_model, d, load_resistance, irradiance, temperature_c)
    return d, v, i, v * i


def reachable_global_mpp(
    pv_string,
    irradiances,
    temperature_c: float = config.STC_TEMPERATURE_C,
    load_resistance: float = config.CONVERTER_LOAD_RESISTANCE,
    duty_min: float = config.MPPT_DUTY_MIN,
    duty_max: float = config.MPPT_DUTY_MAX,
    num_points: int = 300,
):
    """String/partial-shading counterpart to `reachable_mpp`.

    `PVString.find_global_mpp` has the same unconstrained-search problem as
    `TwoDiodeModel.find_mpp`, compounded by partial shading: bypass diodes
    create multiple local maxima not just in V but in D too, so (unlike
    `reachable_mpp`) this can't assume unimodality and uses a dense grid scan
    over duty cycle instead of a bounded search -- the same reasoning
    `find_global_mpp` already uses for its dense current sweep, just
    reparametrized to duty cycle so the result respects the converter's
    reachable set.

    Returns:
        (duty_cycle, voltage, current, power) at the reachable global MPP.
    """
    duty_cycles = np.linspace(duty_min, duty_max, num_points)
    powers = np.empty(num_points)
    voltages = np.empty(num_points)
    currents = np.empty(num_points)
    for idx, d in enumerate(duty_cycles):
        v, i = pv_string_operating_point(
            pv_string, d, irradiances, load_resistance, temperature_c
        )
        voltages[idx] = v
        currents[idx] = i
        powers[idx] = v * i
    peak_index = int(np.argmax(powers))
    return (
        duty_cycles[peak_index],
        voltages[peak_index],
        currents[peak_index],
        powers[peak_index],
    )
