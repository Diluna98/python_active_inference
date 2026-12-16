"""Policy terms with factors whose posterior is shared by every policy."""

import numpy as np
import pytest

from PyAIF import (
    ActiveInfAgent,
    CategoricalLikelihood,
    DeepTemporalInference,
    GenerativeModel,
)
from PyAIF.inference import deep_temporal
from PyAIF.numerics import log_stable_probability
from test_component_api import object_array


def reference_terms(agent, start_time):
    """Unreduced contraction: every factor contracted per policy (0.6.1)."""
    num_policies = len(agent.policies)
    utility = np.zeros(num_policies)
    gain = np.zeros(num_policies)
    predictions = []
    for timestep in range(start_time, agent.temporal_horizon):
        timestep_predictions = []
        for modality, likelihood in enumerate(agent.A):
            dependencies = agent.mod_dep[modality]
            entropy = -np.sum(likelihood * log_stable_probability(likelihood), axis=0)
            outcomes = np.empty((num_policies, likelihood.shape[0]))
            for policy in range(num_policies):
                arguments = [likelihood, [50] + list(dependencies)]
                entropy_arguments = [entropy, list(dependencies)]
                for factor in dependencies:
                    posterior = agent.policy_dep_posteriors[policy, timestep, factor]
                    arguments.extend([posterior, [factor]])
                    entropy_arguments.extend([posterior, [factor]])
                outcome = np.einsum(*arguments, [50])
                outcomes[policy] = outcome
                gain[policy] += -np.sum(
                    outcome * log_stable_probability(outcome)
                ) - np.einsum(*entropy_arguments, [])
                utility[policy] += outcome.dot(agent.C[modality][:, timestep])
            timestep_predictions.append(outcomes)
        predictions.append(timestep_predictions)
    return utility, gain, predictions


def two_factor_agent(horizon=3):
    """Factor 0: robot (3 states, controllable). Factor 1: static target (4 states)."""
    rng = np.random.default_rng(0)
    moves = np.zeros((3, 3, 3))
    moves[:, :, 0] = np.eye(3)
    moves[:, :, 1] = np.roll(np.eye(3), 1, axis=0)
    moves[:, :, 2] = np.roll(np.eye(3), -1, axis=0)
    static = np.eye(4)[:, :, None]
    model = GenerativeModel(
        B=object_array(moves, static),
        D=object_array(np.array([1.0, 0.0, 0.0]), np.array([0.4, 0.3, 0.2, 0.1])),
        controls_dim=[3, 1],
        controllable_factors=[0],
    )

    def random_likelihood(*shape):
        values = rng.random(shape) + 0.05
        return values / values.sum(axis=0, keepdims=True)

    likelihoods = object_array(
        random_likelihood(2, 3, 4),  # depends on robot and target
        random_likelihood(3, 4),  # depends on the target only
        random_likelihood(2, 3),  # depends on the robot only
    )
    preferences = object_array(
        *(np.repeat(rng.normal(size=(size, 1)), horizon, axis=1) for size in (2, 3, 2))
    )
    likelihood = CategoricalLikelihood(
        A=likelihoods,
        preferences=preferences,
        modality_dependencies=[[0, 1], [1], [0]],
    )
    agent = ActiveInfAgent(
        model=model,
        likelihood=likelihood,
        inference=DeepTemporalInference(horizon=horizon),
        action_selection="deterministic",
    ).reset()
    agent.observe([0, 1, 0])
    agent.infer_states()
    agent.infer_policies()
    return agent


@pytest.mark.parametrize("batch_size", [None, 4])
def test_shared_factor_reduction_matches_full_contraction(batch_size):
    agent = two_factor_agent()
    start_time = 1
    shared = deep_temporal._policy_independent_posteriors(agent, start_time)
    assert set(shared) == {1}

    utility, gain, predictions = deep_temporal._deep_categorical_policy_terms_batch(
        agent, start_time, batch_size
    )
    ref_utility, ref_gain, ref_predictions = reference_terms(agent, start_time)
    np.testing.assert_allclose(utility, ref_utility, rtol=0, atol=1e-12)
    np.testing.assert_allclose(gain, ref_gain, rtol=0, atol=1e-12)
    for timestep_predictions, ref_timestep in zip(predictions, ref_predictions):
        for modality_predictions, ref_modality in zip(
            timestep_predictions, ref_timestep
        ):
            np.testing.assert_allclose(
                modality_predictions, ref_modality, rtol=0, atol=1e-12
            )


def test_no_shared_factor_leaves_tensors_unchanged():
    tensor = np.arange(24.0).reshape(2, 3, 4)
    reduced, remaining = deep_temporal._sum_out_shared_factors(tensor, 1, [0, 1], {})
    assert reduced is tensor
    assert remaining == [0, 1]
