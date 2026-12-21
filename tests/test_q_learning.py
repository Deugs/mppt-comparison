import pytest

from src import config
from src.algorithms.q_learning import (QLearning, train_q_learning,
                                       train_q_learning_on_string)
from src.pv_model import PVModule, PVString, extract_two_diode_parameters
from tests._helpers import (run_string_tracking, run_tracking,
                            true_mpp_power, true_string_mpp_power)


@pytest.fixture(scope="module")
def trained_agent(pv_model_stc):
    agent = QLearning()
    train_q_learning(agent, pv_model_stc)
    return agent


def _relative_mpp_error(agent, pv_model, irradiance, iterations=200):
    agent.reset()
    history = run_tracking(
        agent, pv_model, iterations=iterations, irradiance=irradiance
    )
    mpp_power = true_mpp_power(pv_model, irradiance=irradiance)
    steady_state_powers = [v * i for v, i, _ in history[-50:]]
    mean_power = sum(steady_state_powers) / len(steady_state_powers)
    return abs(mean_power - mpp_power) / mpp_power


def test_finds_mpp_at_stc(pv_model_stc, trained_agent):
    assert (
        _relative_mpp_error(trained_agent, pv_model_stc, config.STC_IRRADIANCE)
        < config.MPPT_CONVERGENCE_THRESHOLD
    )


@pytest.mark.parametrize("irradiance", list(config.QL_TRAINING_IRRADIANCES))
def test_finds_mpp_on_training_irradiances(pv_model_stc, trained_agent, irradiance):
    assert (
        _relative_mpp_error(trained_agent, pv_model_stc, irradiance)
        < config.MPPT_CONVERGENCE_THRESHOLD
    )


def test_generalizes_to_held_out_irradiance(pv_model_stc, trained_agent):
    """700 W/m2 is deliberately excluded from QL_TRAINING_IRRADIANCES (config.py)
    so this test can verify the policy generalizes rather than memorizing the
    training conditions -- see CLAUDE.md's Q-learning generalization risk."""
    held_out_irradiance = 700.0
    assert held_out_irradiance not in config.QL_TRAINING_IRRADIANCES
    assert (
        _relative_mpp_error(trained_agent, pv_model_stc, held_out_irradiance)
        < config.MPPT_CONVERGENCE_THRESHOLD
    )


def test_reset_clears_history():
    agent = QLearning()
    agent.step(30.0, 8.0, 0.3)
    assert agent._v_prev is not None

    agent.reset()
    assert agent._v_prev is None
    assert agent._p_prev is None


def test_duty_cycle_stays_within_bounds(pv_model_stc, trained_agent):
    trained_agent.reset()
    history = run_tracking(
        trained_agent, pv_model_stc, iterations=200, irradiance=config.STC_IRRADIANCE
    )
    duty_cycles = [d for _, _, d in history]
    assert all(config.MPPT_DUTY_MIN <= d <= config.MPPT_DUTY_MAX for d in duty_cycles)


# --- Voltage-binning / string-topology fix (CLAUDE.md Phase 5 /
# major-revision remediation: a peer reviewer correctly identified that a
# single-module voltage_max=37.2 V silently clipped every multi-module
# string voltage above 37.2 V into the top bin) ---


def test_voltage_binning_scales_with_topology():
    """A 2-module string's Voc is ~2x a single module's; discretize() must
    not clip a mid-string-range voltage into the single-module agent's top
    bin just because it exceeds 37.2 V."""
    single_module_agent = QLearning(voltage_max=config.PANEL_VOC_STC)
    string_agent = QLearning(voltage_max=2 * config.PANEL_VOC_STC)

    v = 1.5 * config.PANEL_VOC_STC  # plausible 2-module string operating voltage

    single_module_bin, _ = single_module_agent.discretize(v, 0.0)
    string_bin, _ = string_agent.discretize(v, 0.0)

    # Clipped (wrong) behavior collapses to the single-module agent's last bin.
    assert single_module_bin == single_module_agent.n_voltage_bins - 1
    # Topology-correct binning places it in the interior of the range instead.
    assert string_bin < string_agent.n_voltage_bins - 1


@pytest.fixture(scope="module")
def two_module_stc_string():
    params = extract_two_diode_parameters(
        voc=config.PANEL_VOC_STC,
        isc=config.PANEL_ISC_STC,
        vmp=config.PANEL_VMP_STC,
        imp=config.PANEL_IMP_STC,
    )
    return PVString([PVModule(params) for _ in range(2)])


@pytest.fixture(scope="module")
def trained_string_agent(two_module_stc_string):
    agent = QLearning(voltage_max=2 * config.PANEL_VOC_STC)
    train_q_learning_on_string(
        agent, two_module_stc_string, config.QL_STRING_TRAINING_PATTERNS_2MODULE
    )
    return agent


def test_string_agent_finds_mpp_on_uniform_training_pattern(
    two_module_stc_string, trained_string_agent
):
    """(1000, 1000) W/m^2 -- uniform full-sun illumination, no shading -- is
    one of QL_STRING_TRAINING_PATTERNS_2MODULE, so this is an in-distribution
    sanity check, the string-topology analogue of test_finds_mpp_at_stc.

    Uses a looser bound than MPPT_CONVERGENCE_THRESHOLD (2%) on purpose:
    QL_STRING_TRAINING_EPISODES is deliberately much smaller than the
    single-module agent's budget (see its config.py comment for the
    benchmarked per-call cost that makes the larger budget impractical for a
    string), so this agent's policy is measurably less refined -- this test
    checks it learned the right *region* of duty-cycle space, not that it
    matches the single-module agent's tracking precision.
    """
    irradiances = (config.STC_IRRADIANCE, config.STC_IRRADIANCE)
    trained_string_agent.reset()
    history = run_string_tracking(
        trained_string_agent, two_module_stc_string, irradiances, iterations=300
    )
    mpp_power = true_string_mpp_power(two_module_stc_string, irradiances)
    steady_state_powers = [v * i for v, i, _ in history[-50:]]
    mean_power = sum(steady_state_powers) / len(steady_state_powers)
    assert abs(mean_power - mpp_power) / mpp_power < 0.10
