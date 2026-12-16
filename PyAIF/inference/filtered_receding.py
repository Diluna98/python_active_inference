"""Current-state filtering followed by policy-specific predictive rollouts."""

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from PyAIF.numerics import log_stable_probability, softmax
from PyAIF.transitions import predict_states

from .deep_temporal import infer_deep_temporal_policies
from .receding import RecedingHorizonInference, require_stage

_MIN_PROBABILITY = 1e-16


@dataclass(frozen=True)
class FilteredStateInferenceResult:
    """Diagnostics from one policy-independent current-state update."""

    posteriors: tuple[np.ndarray, ...]
    accuracy: float
    complexity: float
    variational_free_energy: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class FilteredRecedingHorizonInference(RecedingHorizonInference):
    """Filter the current state once, then roll it forward under each policy.

    This is the conventional robotics estimator/planner split. State inference
    conditions one current belief on the latest observation. Policy inference
    creates deterministic predictive belief trajectories through ``B`` and
    scores them with the existing deep expected-free-energy implementation.
    Unlike :class:`RecedingHorizonInference`, future messages do not influence
    the current posterior.
    """

    average_future_states: bool = False
    policy_batch_size: Optional[int] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.average_future_states, bool):
            raise ValueError("average_future_states must be a boolean.")
        if self.policy_batch_size is not None and self.policy_batch_size < 1:
            raise ValueError("policy_batch_size must be positive.")

    def infer_states(
        self,
        agent: Any,
        time_step: int,
        *,
        use_likelihood: bool = True,
    ) -> FilteredStateInferenceResult:
        require_stage(agent, "observed")
        if use_likelihood:
            result = infer_current_states(
                agent,
                agent.observations[0],
                agent._receding_prior,
                message_passing_iterations=self.message_passing_iterations,
                convergence_tolerance=self.convergence_tolerance,
            )
        else:
            result = prior_current_states(
                agent,
                agent._receding_prior,
                message_passing_iterations=self.message_passing_iterations,
            )
        agent.filtered_posteriors = [
            np.asarray(posterior, dtype=float).copy() for posterior in result.posteriors
        ]
        # Current evidence is common to all policies and therefore cancels in
        # the policy softmax. Retain it for compatible policy diagnostics.
        for policy_index in range(agent.num_policies):
            agent.F_policy[policy_index] = -result.variational_free_energy
        agent._receding_stage = "states"
        return result

    def infer_policies(self, agent: Any, trial: int, time_step: int):
        require_stage(agent, "states")
        roll_out_policy_states(agent, agent.filtered_posteriors)
        # Relative time zero is the already-observed present and is identical
        # under every policy. Expected free energy therefore starts at the
        # first predicted state after an action.
        for factor, posterior in enumerate(agent.filtered_posteriors):
            agent.bayesian_mod_avg[0, factor] = posterior.copy()
        result = infer_deep_temporal_policies(
            agent,
            trial,
            1,
            policy_workers=self.policy_workers,
            state_average_start=1 if self.average_future_states else None,
            policy_batch_size=self.policy_batch_size,
        )
        agent._receding_stage = "policies"
        return result


def _observation_log_likelihoods(
    agent: Any,
    observation: Sequence[float],
) -> list[np.ndarray]:
    """Log likelihood of the observation in each modality, over its factors.

    It depends only on the observation, so one state-inference call computes
    it once and reuses it for every factor update, sweep, iteration and
    free-energy evaluation.
    """
    log_likelihoods = []
    for modality in range(len(agent.mod_dep)):
        if agent.continous_obs:
            likelihood = agent.likelihood.likelihoods(
                observation[modality],
                modality,
            )
        else:
            likelihood = np.take(
                agent.A[modality],
                observation[modality],
                axis=0,
            )
        log_likelihoods.append(log_stable_probability(likelihood))
    return log_likelihoods


def _expected_log_likelihood(
    agent: Any,
    observation: Sequence[float],
    factor: int,
    beliefs: Sequence[np.ndarray],
    log_likelihoods: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    if log_likelihoods is None:
        log_likelihoods = _observation_log_likelihoods(agent, observation)
    result = np.zeros(agent.states_dim[factor], dtype=float)
    for modality, dependencies in enumerate(agent.mod_dep):
        if factor not in dependencies:
            continue
        arguments: list[Any] = [
            log_likelihoods[modality],
            list(dependencies),
        ]
        for dependency in dependencies:
            if dependency != factor:
                arguments.extend([beliefs[dependency], [dependency]])
        arguments.append([factor])
        result += np.einsum(*arguments, optimize=len(dependencies) > 2)
    return result


def _accuracy_complexity(
    agent: Any,
    observation: Sequence[float],
    priors: Sequence[np.ndarray],
    beliefs: Sequence[np.ndarray],
    log_likelihoods: Optional[Sequence[np.ndarray]] = None,
) -> tuple[float, float]:
    """Return expected log likelihood and posterior-prior KL terms."""

    if log_likelihoods is None:
        log_likelihoods = _observation_log_likelihoods(agent, observation)
    accuracy = 0.0
    complexity = 0.0
    for factor, posterior in enumerate(beliefs):
        likelihood = _expected_log_likelihood(
            agent,
            observation,
            factor,
            beliefs,
            log_likelihoods,
        )
        accuracy += posterior.dot(likelihood)
        complexity += posterior.dot(
            log_stable_probability(posterior) - log_stable_probability(priors[factor])
        )
    return float(accuracy), float(complexity)


def _variational_free_energy(
    agent: Any,
    observation: Sequence[float],
    priors: Sequence[np.ndarray],
    beliefs: Sequence[np.ndarray],
    log_likelihoods: Optional[Sequence[np.ndarray]] = None,
) -> float:
    accuracy, complexity = _accuracy_complexity(
        agent, observation, priors, beliefs, log_likelihoods
    )
    return float(complexity - accuracy)


def _normalized_priors(agent: Any, prior: Sequence[np.ndarray]) -> list[np.ndarray]:
    priors = []
    for factor, values in enumerate(prior):
        normalized = np.asarray(values, dtype=float).copy()
        if (
            normalized.shape != (agent.states_dim[factor],)
            or np.any(~np.isfinite(normalized))
            or np.any(normalized < 0)
            or normalized.sum() <= 0
        ):
            raise ValueError("Current-state priors must be valid distributions.")
        normalized /= normalized.sum()
        priors.append(normalized)
    return priors


def prior_current_states(
    agent: Any,
    prior: Sequence[np.ndarray],
    *,
    message_passing_iterations: int,
) -> FilteredStateInferenceResult:
    """Current-state result when the observation contributes no evidence.

    Every update of :func:`infer_current_states` is then
    ``softmax(log prior + constant)``, so the posterior is the clipped,
    normalised prior and no likelihood needs to be evaluated. Accuracy is zero
    and complexity is the posterior-prior KL divergence. Compared with running
    :func:`infer_current_states` on flat likelihoods, the posteriors agree to
    rounding and the free energy differs by a policy-independent constant.
    """

    priors = _normalized_priors(agent, prior)
    current = []
    for values in priors:
        posterior = np.clip(
            softmax(log_stable_probability(values)), _MIN_PROBABILITY, 1.0
        )
        posterior = posterior / posterior.sum()
        posterior = np.clip(posterior, _MIN_PROBABILITY, 1.0)
        current.append(posterior / posterior.sum())
    complexity = float(
        sum(
            posterior.dot(
                log_stable_probability(posterior) - log_stable_probability(values)
            )
            for posterior, values in zip(current, priors)
        )
    )
    iterations = min(2, message_passing_iterations)
    return FilteredStateInferenceResult(
        posteriors=tuple(posterior.copy() for posterior in current),
        accuracy=0.0,
        complexity=complexity,
        variational_free_energy=complexity,
        iterations=iterations,
        converged=message_passing_iterations >= 2,
    )


def infer_current_states(
    agent: Any,
    observation: Sequence[float],
    prior: Sequence[np.ndarray],
    *,
    message_passing_iterations: int,
    convergence_tolerance: float,
) -> FilteredStateInferenceResult:
    """Infer one factorized current-state posterior without policy rollouts."""

    priors = _normalized_priors(agent, prior)
    log_likelihoods = _observation_log_likelihoods(agent, observation)
    current = [values.copy() for values in priors]
    previous_free_energy = None
    change = np.inf
    completed_iterations = 0

    for iteration in range(message_passing_iterations):
        base = [posterior.copy() for posterior in current]
        sweep_results = []
        for factor_order in (
            range(agent.num_factors),
            range(agent.num_factors - 1, -1, -1),
        ):
            sweep = [posterior.copy() for posterior in base]
            for factor in factor_order:
                likelihood = _expected_log_likelihood(
                    agent,
                    observation,
                    factor,
                    sweep,
                    log_likelihoods,
                )
                posterior = softmax(log_stable_probability(priors[factor]) + likelihood)
                posterior = np.clip(posterior, _MIN_PROBABILITY, 1.0)
                sweep[factor] = posterior / posterior.sum()
            sweep_results.append(sweep)

        current = []
        for factor in range(agent.num_factors):
            posterior = 0.5 * (sweep_results[0][factor] + sweep_results[1][factor])
            posterior = np.clip(posterior, _MIN_PROBABILITY, 1.0)
            current.append(posterior / posterior.sum())

        free_energy = _variational_free_energy(
            agent,
            observation,
            priors,
            current,
            log_likelihoods,
        )
        completed_iterations = iteration + 1
        if previous_free_energy is not None:
            change = abs(free_energy - previous_free_energy)
            if change < convergence_tolerance:
                break
        previous_free_energy = free_energy

    accuracy, complexity = _accuracy_complexity(
        agent, observation, priors, current, log_likelihoods
    )
    return FilteredStateInferenceResult(
        posteriors=tuple(posterior.copy() for posterior in current),
        accuracy=accuracy,
        complexity=complexity,
        variational_free_energy=float(complexity - accuracy),
        iterations=completed_iterations,
        converged=bool(change < convergence_tolerance),
    )


def roll_out_policy_states(
    agent: Any,
    current_posteriors: Sequence[np.ndarray],
) -> None:
    """Populate policy trajectories from a shared current belief through ``B``."""

    for policy_index, policy in enumerate(agent.policies):
        for factor, posterior in enumerate(current_posteriors):
            agent.policy_dep_posteriors[policy_index, 0, factor] = posterior.copy()
        for policy_step, action in enumerate(policy):
            if getattr(agent, "has_B_dependencies", False):
                previous_beliefs = [
                    agent.policy_dep_posteriors[policy_index, policy_step, factor]
                    for factor in range(agent.num_factors)
                ]
                predictions = predict_states(
                    agent.B, agent.B_dependencies, previous_beliefs, action
                )
                for factor, prediction in enumerate(predictions):
                    agent.policy_dep_posteriors[
                        policy_index, policy_step + 1, factor
                    ] = prediction
                continue
            for factor in range(agent.num_factors):
                previous = agent.policy_dep_posteriors[
                    policy_index,
                    policy_step,
                    factor,
                ]
                prediction = agent.B[factor][:, :, action[factor]].dot(previous)
                agent.policy_dep_posteriors[
                    policy_index,
                    policy_step + 1,
                    factor,
                ] = prediction / prediction.sum()
