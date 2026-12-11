"""Tests for current-state filtering followed by predictive policy rollout."""

import copy

import numpy as np
import pytest

from PyAIF import (
    ActiveInfAgent,
    CategoricalLikelihood,
    FilteredRecedingHorizonInference,
    GenerativeModel,
    ShallowInference,
    categorical_expected_utility,
)
from test_component_api import continuous_likelihood, make_components, object_array


def make_agent(
    *,
    continuous=False,
    horizon=3,
    workers=1,
    average_future_states=False,
    policy_batch_size=None,
    policy_cost_fn=None,
):
    inference = FilteredRecedingHorizonInference(
        horizon=horizon,
        message_passing_iterations=10,
        policy_workers=workers,
        average_future_states=average_future_states,
        policy_batch_size=policy_batch_size,
    )
    model, likelihood = make_components(inference)
    if continuous:
        likelihood = continuous_likelihood()
    return ActiveInfAgent(
        model=model,
        likelihood=likelihood,
        inference=inference,
        action_selection="deterministic",
        policy_cost_fn=policy_cost_fn,
    ).reset()


@pytest.mark.parametrize("continuous", [False, True])
def test_state_stage_only_filters_current_state(continuous):
    agent = make_agent(continuous=continuous)
    observation = [-1.0] if continuous else [0]
    agent.observe(observation)
    before = copy.deepcopy(agent.policy_dep_posteriors)
    agent.infer_states()

    assert agent.last_state_inference.iterations <= 10
    for posterior in agent.last_state_inference.posteriors:
        assert np.isclose(posterior.sum(), 1.0)
        assert np.all(np.isfinite(posterior))
    # No policy trajectory is created during current-state estimation.
    for policy_index in range(agent.num_policies):
        for timestep in range(agent.temporal_horizon):
            for factor in range(agent.num_factors):
                assert np.array_equal(
                    agent.policy_dep_posteriors[policy_index, timestep, factor],
                    before[policy_index, timestep, factor],
                )


def test_categorical_current_filter_matches_shallow_inference():
    filtered = make_agent()
    shallow_inference = ShallowInference(
        message_passing_iterations=10,
        convergence_tolerance=filtered.inference.convergence_tolerance,
    )
    model, likelihood = make_components(shallow_inference)
    shallow = ActiveInfAgent(
        model=model,
        likelihood=likelihood,
        inference=shallow_inference,
        action_selection="deterministic",
    ).reset()

    for agent in (filtered, shallow):
        agent.observe([0])
        agent.infer_states()
    assert np.allclose(
        filtered.last_state_inference.posteriors[0],
        shallow.last_state_inference.posteriors[0],
    )


@pytest.mark.parametrize("continuous", [False, True])
def test_state_free_energy_exposes_accuracy_and_complexity(continuous):
    agent = make_agent(continuous=continuous)
    observation = [-1.0] if continuous else [0]
    agent.observe(observation)
    agent.infer_states()

    result = agent.last_state_inference
    assert np.isfinite(result.accuracy)
    assert np.isfinite(result.complexity)
    assert result.complexity >= -1e-12
    assert np.isclose(
        result.variational_free_energy,
        result.complexity - result.accuracy,
    )


@pytest.mark.parametrize("invalid", [0, -1])
def test_policy_batch_size_must_be_positive(invalid):
    with pytest.raises(ValueError, match="policy_batch_size must be positive"):
        FilteredRecedingHorizonInference(horizon=3, policy_batch_size=invalid)


@pytest.mark.parametrize("batch_size", [1, 3, 128])
def test_batched_policy_scoring_matches_unbounded_scoring(batch_size):
    def policy_cost(agent, policy_index, expected_states):
        del agent
        return 0.125 * policy_index + 0.05 * expected_states[0][-1][0]

    def evaluate(size):
        agent = make_agent(
            horizon=4,
            policy_batch_size=size,
            policy_cost_fn=policy_cost,
        )
        agent.observe([0])
        agent.infer_states()
        state_result = agent.last_state_inference
        agent.infer_policies()
        policy_result = agent.last_policy_inference
        expected_observations = tuple(
            tuple(
                np.asarray(
                    agent.policy_dep_expected_obs[policy_index, timestep][modality]
                )
                for modality in range(agent.num_modalities)
            )
            for policy_index in range(agent.num_policies)
            for timestep in range(1, agent.temporal_horizon)
        )
        return agent, state_result, policy_result, expected_observations

    baseline = evaluate(None)
    batched = evaluate(batch_size)

    assert np.allclose(
        baseline[1].variational_free_energy,
        batched[1].variational_free_energy,
    )
    for field in (
        "expected_free_energy",
        "variational_free_energy",
        "policy_posterior",
        "expected_utility",
        "state_information_gain",
        "parameter_information_gain",
        "policy_cost",
    ):
        assert np.allclose(
            np.asarray(getattr(baseline[2], field), dtype=float),
            np.asarray(getattr(batched[2], field), dtype=float),
        )
    for expected, actual in zip(baseline[3], batched[3]):
        assert np.allclose(expected, actual)
    assert np.array_equal(baseline[0].select_action(), batched[0].select_action())


@pytest.mark.parametrize("continuous", [False, True])
@pytest.mark.parametrize("horizon", [2, 3, 4])
def test_policy_stage_rolls_out_full_horizon_and_always_acts(continuous, horizon):
    agent = make_agent(continuous=continuous, horizon=horizon)
    for step in range(2 * horizon + 1):
        observation = [-1.0 if step % 2 == 0 else 1.0] if continuous else [step % 2]
        agent.observe(observation, time_step=step)
        agent.infer_states()
        current = [posterior.copy() for posterior in agent.filtered_posteriors]
        agent.infer_policies()

        for policy_index, policy in enumerate(agent.policies):
            for factor in range(agent.num_factors):
                assert np.allclose(
                    agent.policy_dep_posteriors[policy_index, 0, factor],
                    current[factor],
                )
            for policy_step, action in enumerate(policy):
                for factor in range(agent.num_factors):
                    expected = (
                        agent.B[factor][:, :, action[factor]]
                        @ agent.policy_dep_posteriors[policy_index, policy_step, factor]
                    )
                    assert np.allclose(
                        agent.policy_dep_posteriors[
                            policy_index, policy_step + 1, factor
                        ],
                        expected / expected.sum(),
                    )
            if not continuous:
                expected_utility, _ = categorical_expected_utility(
                    agent.A,
                    agent.C,
                    agent.policy_dep_posteriors[policy_index],
                    1,
                )
                assert np.isclose(
                    agent.last_policy_inference.expected_utility[policy_index],
                    expected_utility,
                )
        assert np.isclose(np.asarray(agent.posterior_pi, float).sum(), 1.0)
        assert agent.select_action() is not None


@pytest.mark.parametrize("continuous", [False, True])
def test_filter_result_does_not_depend_on_policy_set(continuous):
    baseline = make_agent(continuous=continuous)
    reduced = make_agent(continuous=continuous)
    reduced.policies = reduced.policies[:1]
    reduced.num_policies = 1
    reduced.reset()
    observation = [-1.0] if continuous else [0]
    for agent in (baseline, reduced):
        agent.observe(observation)
        agent.infer_states()
    for baseline_q, reduced_q in zip(
        baseline.filtered_posteriors,
        reduced.filtered_posteriors,
    ):
        assert np.allclose(baseline_q, reduced_q)


def test_joint_likelihood_updates_multiple_factors_before_policy_rollout():
    horizon = 3
    first_transitions = np.empty((2, 2, 2), dtype=float)
    first_transitions[:, :, 0] = np.eye(2)
    first_transitions[:, :, 1] = np.fliplr(np.eye(2))
    second_transitions = np.eye(3)[:, :, None]
    model = GenerativeModel(
        B=object_array(first_transitions, second_transitions),
        D=object_array(np.ones(2), np.ones(3)),
        controls_dim=[2, 1],
        controllable_factors=[0],
    )
    outcome_zero = np.array(
        [
            [0.95, 0.80, 0.65],
            [0.35, 0.20, 0.05],
        ]
    )
    likelihood = CategoricalLikelihood(
        A=object_array(np.stack((outcome_zero, 1.0 - outcome_zero))),
        preferences=object_array(np.zeros((2, horizon))),
        modality_dependencies=[[0, 1]],
    )
    agent = ActiveInfAgent(
        model=model,
        likelihood=likelihood,
        inference=FilteredRecedingHorizonInference(horizon=horizon),
        action_selection="deterministic",
    ).reset()

    agent.observe([0])
    agent.infer_states()

    assert agent.filtered_posteriors[0][0] > agent.filtered_posteriors[0][1]
    assert agent.filtered_posteriors[1][0] > agent.filtered_posteriors[1][2]
    shared_current = [posterior.copy() for posterior in agent.filtered_posteriors]
    agent.infer_policies()
    for policy_index in range(agent.num_policies):
        for factor, posterior in enumerate(shared_current):
            assert np.allclose(
                agent.policy_dep_posteriors[policy_index, 0, factor],
                posterior,
            )


@pytest.mark.parametrize("continuous", [False, True])
def test_parallel_policy_scoring_matches_serial(continuous):
    def run(workers):
        agent = make_agent(continuous=continuous, workers=workers)
        observation = [-1.0] if continuous else [0]
        agent.observe(observation)
        agent.infer_states()
        agent.infer_policies()
        return np.asarray(agent.G_policy, float), np.asarray(agent.posterior_pi, float)

    serial = run(1)
    parallel = run(2)
    assert np.allclose(serial[0], parallel[0])
    assert np.allclose(serial[1], parallel[1])


@pytest.mark.parametrize("continuous", [False, True])
def test_default_reuses_current_filter_without_future_model_average(continuous):
    agent = make_agent(continuous=continuous)
    observation = [-1.0] if continuous else [0]
    agent.observe(observation)
    agent.infer_states()
    current = [posterior.copy() for posterior in agent.filtered_posteriors]
    agent.infer_policies()

    for factor, posterior in enumerate(current):
        assert np.allclose(agent.bayesian_mod_avg[0, factor], posterior)
        for timestep in range(1, agent.temporal_horizon):
            assert np.allclose(agent.bayesian_mod_avg[timestep, factor], 0.0)

    agent.select_action()
    for carried, posterior in zip(agent._receding_posterior, current):
        assert np.allclose(carried, posterior)


def test_future_model_average_is_available_as_opt_in_diagnostic():
    agent = make_agent(average_future_states=True)
    agent.observe([0])
    agent.infer_states()
    current = [posterior.copy() for posterior in agent.filtered_posteriors]
    agent.infer_policies()

    for factor, posterior in enumerate(current):
        assert np.allclose(agent.bayesian_mod_avg[0, factor], posterior)
        for timestep in range(1, agent.temporal_horizon):
            stacked = np.vstack(agent.policy_dep_posteriors[:, timestep, factor])
            expected = stacked.T @ np.asarray(agent.posterior_pi, dtype=float)
            assert np.allclose(agent.bayesian_mod_avg[timestep, factor], expected)


def test_future_model_average_option_does_not_change_policy_selection():
    def evaluate(average_future_states):
        agent = make_agent(average_future_states=average_future_states)
        agent.observe([0])
        agent.infer_states()
        agent.infer_policies()
        return (
            np.asarray(agent.G_policy, dtype=float),
            np.asarray(agent.posterior_pi, dtype=float),
            agent.select_action(),
        )

    without_average = evaluate(False)
    with_average = evaluate(True)
    assert np.allclose(without_average[0], with_average[0])
    assert np.allclose(without_average[1], with_average[1])
    assert np.array_equal(without_average[2], with_average[2])


def _agent_with_prior(prior, *, continuous=False):
    agent = make_agent(continuous=continuous)
    agent.D[0] = np.asarray(prior, dtype=float)
    return agent.reset(normalize=False)


@pytest.mark.parametrize("continuous", [False, True])
def test_filter_without_likelihood_returns_prior(continuous):
    agent = _agent_with_prior([0.8, 0.2], continuous=continuous)
    agent.observe([-1.0] if continuous else [0])
    agent.infer_states(use_likelihood=False)

    result = agent.last_state_inference
    assert np.allclose(result.posteriors[0], [0.8, 0.2], rtol=0, atol=1e-15)
    assert np.allclose(agent.filtered_posteriors[0], [0.8, 0.2], rtol=0, atol=1e-15)
    assert result.accuracy == 0.0
    assert abs(result.complexity) < 1e-12
    assert result.variational_free_energy == result.complexity
    assert agent._receding_stage == "states"


def test_filter_without_likelihood_matches_flat_likelihood():
    skipped = _agent_with_prior([0.7, 0.3])
    flat = _agent_with_prior([0.7, 0.3])
    flat.A[0] = np.full_like(flat.A[0], 1.0 / flat.A[0].shape[0])

    skipped.observe([1])
    flat.observe([1])
    skipped.infer_states(use_likelihood=False)
    flat.infer_states()
    assert np.allclose(
        skipped.filtered_posteriors[0], flat.filtered_posteriors[0], rtol=0, atol=1e-15
    )
    # The evidence term differs only by a constant shared by every policy.
    offsets = np.array(skipped.F_policy, dtype=float) - np.array(
        flat.F_policy, dtype=float
    )
    assert np.allclose(offsets, offsets[0])

    skipped.A[0] = flat.A[0] = make_agent().A[0]
    for agent in (skipped, flat):
        agent.infer_policies()
    assert np.allclose(skipped.posterior_pi, flat.posterior_pi, rtol=0, atol=1e-12)
    assert skipped.select_action() == flat.select_action()


def test_filter_without_likelihood_requires_filtered_inference():
    inference = ShallowInference(message_passing_iterations=10)
    model, likelihood = make_components(inference)
    agent = ActiveInfAgent(
        model=model,
        likelihood=likelihood,
        inference=inference,
        action_selection="deterministic",
    ).reset()
    agent.observe([0])
    with pytest.raises(ValueError, match="FilteredRecedingHorizonInference"):
        agent.infer_states(use_likelihood=False)
