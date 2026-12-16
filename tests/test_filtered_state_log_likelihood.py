"""Filtered state inference reuses one observation log likelihood per call."""

import numpy as np

from PyAIF.inference import filtered_receding
from PyAIF.numerics import log_stable_probability


class FourFactorAgent:
    """Minimal categorical agent: 4 factors, modalities with 1-4 dependencies."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.states_dim = [3, 4, 5, 2]
        self.num_factors = 4
        self.mod_dep = [[0], [0, 1], [0, 1, 2, 3], [2, 3]]
        self.continous_obs = False

        def likelihood(outcomes, dependencies):
            shape = [outcomes] + [self.states_dim[f] for f in dependencies]
            values = rng.random(shape) + 0.01
            return values / values.sum(axis=0, keepdims=True)

        self.A = [likelihood(o, d) for o, d in zip((3, 2, 6, 4), self.mod_dep)]
        self.beliefs = [rng.dirichlet(np.ones(size)) for size in self.states_dim]
        self.priors = [rng.dirichlet(np.ones(size)) for size in self.states_dim]
        self.observation = [1, 0, 4, 2]


def reference_expected_log_likelihood(agent, observation, factor, beliefs):
    """0.6.2 contraction: log of the observed slice, unoptimised einsum."""
    result = np.zeros(agent.states_dim[factor])
    for modality, dependencies in enumerate(agent.mod_dep):
        if factor not in dependencies:
            continue
        sliced = np.take(agent.A[modality], observation[modality], axis=0)
        arguments = [log_stable_probability(sliced), list(dependencies)]
        for dependency in dependencies:
            if dependency != factor:
                arguments.extend([beliefs[dependency], [dependency]])
        arguments.append([factor])
        result += np.einsum(*arguments)
    return result


def test_cached_log_likelihood_matches_reference():
    agent = FourFactorAgent()
    cached = filtered_receding._observation_log_likelihoods(agent, agent.observation)
    for factor in range(agent.num_factors):
        expected = reference_expected_log_likelihood(
            agent, agent.observation, factor, agent.beliefs
        )
        for log_likelihoods in (None, cached):
            np.testing.assert_allclose(
                filtered_receding._expected_log_likelihood(
                    agent, agent.observation, factor, agent.beliefs, log_likelihoods
                ),
                expected,
                rtol=0,
                atol=1e-12,
            )


def test_free_energy_terms_match_with_and_without_cache():
    agent = FourFactorAgent(seed=1)
    cached = filtered_receding._observation_log_likelihoods(agent, agent.observation)
    without = filtered_receding._accuracy_complexity(
        agent, agent.observation, agent.priors, agent.beliefs
    )
    with_cache = filtered_receding._accuracy_complexity(
        agent, agent.observation, agent.priors, agent.beliefs, cached
    )
    np.testing.assert_allclose(with_cache, without, rtol=0, atol=1e-12)


def test_infer_current_states_matches_reference(monkeypatch):
    agent = FourFactorAgent(seed=2)
    kwargs = dict(message_passing_iterations=8, convergence_tolerance=1e-10)
    result = filtered_receding.infer_current_states(
        agent, agent.observation, agent.priors, **kwargs
    )

    def reference(agent_, observation, factor, beliefs, log_likelihoods=None):
        return reference_expected_log_likelihood(agent_, observation, factor, beliefs)

    monkeypatch.setattr(filtered_receding, "_expected_log_likelihood", reference)
    expected = filtered_receding.infer_current_states(
        agent, agent.observation, agent.priors, **kwargs
    )
    for got, want in zip(result.posteriors, expected.posteriors):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        result.variational_free_energy,
        expected.variational_free_energy,
        rtol=0,
        atol=1e-10,
    )
    assert result.iterations == expected.iterations
