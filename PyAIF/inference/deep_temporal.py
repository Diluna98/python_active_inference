"""Configuration and implementation for deep temporal state inference."""

import copy
import warnings
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from PyAIF.inference.base import map_policies
from PyAIF.inference.continuous import continuous_policy_terms
from PyAIF.inference.efe import (
    DeprecatedTermNames,
    categorical_expected_utility,
    categorical_state_information_gain,
    deep_expected_states,
    evaluate_policy_cost,
    store_policy_terms,
)
from PyAIF.numerics import log_stable_probability, softmax
from PyAIF.transitions import (
    backward_kernels,
    batched_backward_log_message,
    batched_forward_log_message,
)


@dataclass(frozen=True)
class DeepStateInferenceResult:
    """Diagnostics from marginal message passing over all policies."""

    free_energy: np.ndarray
    accuracy: tuple[float, ...]
    complexity: tuple[float, ...]
    iterations: tuple[int, ...]
    converged: tuple[bool, ...]


@dataclass(frozen=True)
class DeepPolicyInferenceResult(DeprecatedTermNames):
    """Diagnostics from expected-free-energy evaluation over deep policies.

    ``expected_free_energy`` is the negative expected free energy (larger
    is better), the same convention as the variational free energy. See
    :mod:`PyAIF.inference.efe` for the definition of each term.
    """

    expected_free_energy: np.ndarray
    variational_free_energy: np.ndarray
    policy_posterior: np.ndarray
    expected_utility: tuple[float, ...]
    state_information_gain: tuple[float, ...]
    parameter_information_gain: tuple[float, ...]
    policy_cost: tuple[float, ...]


def deep_expected_free_energy(
    risk: float,
    ambiguity: float,
    information_gain: float = 0.0,
) -> float:
    """Deprecated: combine the pre-0.5.0 term names.

    Use :func:`PyAIF.inference.efe.expected_free_energy` instead, whose
    ``parameter_information_gain`` is non-negative.
    """
    warnings.warn(
        "deep_expected_free_energy is deprecated; use "
        "PyAIF.expected_free_energy(expected_utility, state_information_gain, "
        "parameter_information_gain, policy_cost).",
        DeprecationWarning,
        stacklevel=2,
    )
    return float(risk + ambiguity - information_gain)


def deep_categorical_policy_ambiguity(likelihoods, posterior_trajectory, start_time):
    """Deprecated alias of ``categorical_state_information_gain``."""
    warnings.warn(
        "deep_categorical_policy_ambiguity is deprecated; it returns the state "
        "information gain. Use categorical_state_information_gain.",
        DeprecationWarning,
        stacklevel=2,
    )
    return categorical_state_information_gain(
        likelihoods, posterior_trajectory, start_time
    )


def deep_categorical_policy_risk(
    likelihoods, preferences, posterior_trajectory, start_time
):
    """Deprecated alias of ``categorical_expected_utility``."""
    warnings.warn(
        "deep_categorical_policy_risk is deprecated; it returns the expected "
        "utility. Use categorical_expected_utility.",
        DeprecationWarning,
        stacklevel=2,
    )
    return categorical_expected_utility(
        likelihoods, preferences, posterior_trajectory, start_time
    )


def _policy_independent_posteriors(agent: Any, timestep: int) -> dict:
    """Return the factors whose posterior is the same for every policy.

    A factor whose transitions do not depend on the action (for example a
    static target location) keeps one posterior across all policies.
    """
    posteriors = agent.policy_dep_posteriors
    shared = {}
    for factor in range(agent.num_factors):
        first = posteriors[0, timestep, factor]
        if all(
            np.array_equal(posteriors[policy_index, timestep, factor], first)
            for policy_index in range(1, len(agent.policies))
        ):
            shared[factor] = first
    return shared


def _sum_out_shared_factors(tensor, num_leading_axes, dependencies, shared):
    """Contract ``tensor`` with the shared factor posteriors it depends on.

    ``tensor`` has ``num_leading_axes`` axes (e.g. outcomes) followed by one
    axis per entry of ``dependencies``. Returns the reduced tensor and the
    dependencies that remain policy-specific.
    """
    remaining = [factor for factor in dependencies if factor not in shared]
    summed = [factor for factor in dependencies if factor in shared]
    if not summed:
        return tensor, list(dependencies)
    leading = list(range(51 - num_leading_axes, 51))
    arguments = [tensor, leading + list(dependencies)]
    for factor in summed:
        arguments.extend([shared[factor], [factor]])
    arguments.append(leading + remaining)
    return np.einsum(*arguments, optimize=True), remaining


def _deep_categorical_policy_terms_batch(
    agent: Any,
    start_time: int,
    policy_batch_size: Optional[int] = None,
):
    """Vectorize categorical policy terms in bounded policy batches."""
    num_policies = len(agent.policies)
    if policy_batch_size is not None and policy_batch_size < 1:
        raise ValueError("policy_batch_size must be positive")
    batch_size = min(num_policies, policy_batch_size or num_policies)
    batch_axis = agent.num_factors
    outcome_axis = agent.num_factors + 1
    expected_utility = np.zeros(num_policies)
    state_information_gain = np.zeros(num_policies)
    predictions = tuple(
        tuple(
            np.empty((num_policies, likelihood.shape[0]), dtype=float)
            for likelihood in agent.A
        )
        for _ in range(start_time, agent.temporal_horizon)
    )

    # These values are shared by every policy and future timestep.  Building
    # them inside the modality loop used to repeat the same allocations and
    # A * log(A) reductions once per timestep.
    likelihood_entropies = tuple(
        -np.sum(likelihood * log_stable_probability(likelihood), axis=0)
        for likelihood in agent.A
    )

    # Factors with the same posterior under every policy are summed out of the
    # likelihood and its entropy once per timestep, instead of once per policy
    # batch. Only the policy-specific factors remain in the batched
    # contractions below.
    reduced_terms = []
    for timestep in range(start_time, agent.temporal_horizon):
        shared = _policy_independent_posteriors(agent, timestep)
        timestep_terms = []
        for modality, likelihood in enumerate(agent.A):
            dependencies = agent.mod_dep[modality]
            reduced_likelihood, remaining = _sum_out_shared_factors(
                likelihood, 1, dependencies, shared
            )
            reduced_entropy, _ = _sum_out_shared_factors(
                likelihood_entropies[modality], 0, dependencies, shared
            )
            timestep_terms.append((reduced_likelihood, reduced_entropy, remaining))
        reduced_terms.append(timestep_terms)

    for batch_start in range(0, num_policies, batch_size):
        batch_end = min(batch_start + batch_size, num_policies)
        batch_slice = slice(batch_start, batch_end)
        batch_count = batch_end - batch_start
        posterior_batches = tuple(
            tuple(
                np.stack(
                    [
                        agent.policy_dep_posteriors[policy_index, timestep, factor]
                        for policy_index in range(batch_start, batch_end)
                    ]
                )
                for factor in range(agent.num_factors)
            )
            for timestep in range(start_time, agent.temporal_horizon)
        )

        for timestep_offset, timestep in enumerate(
            range(start_time, agent.temporal_horizon)
        ):
            for modality in range(len(agent.A)):
                likelihood, entropy, dependencies = reduced_terms[timestep_offset][
                    modality
                ]
                if dependencies:
                    arguments = [likelihood, [outcome_axis] + dependencies]
                    for factor in dependencies:
                        arguments.extend(
                            [
                                posterior_batches[timestep_offset][factor],
                                [batch_axis, factor],
                            ]
                        )
                    arguments.append([batch_axis, outcome_axis])
                    expected_outcome = np.einsum(*arguments, optimize=True)

                    entropy_arguments = [entropy, list(dependencies)]
                    for factor in dependencies:
                        entropy_arguments.extend(
                            [
                                posterior_batches[timestep_offset][factor],
                                [batch_axis, factor],
                            ]
                        )
                    entropy_arguments.append([batch_axis])
                    expected_likelihood_entropy = np.einsum(
                        *entropy_arguments,
                        optimize=True,
                    )
                else:
                    expected_outcome = np.repeat(
                        likelihood[np.newaxis, :], batch_count, axis=0
                    )
                    expected_likelihood_entropy = np.full(batch_count, float(entropy))
                predictions[timestep_offset][modality][batch_slice] = expected_outcome

                outcome_entropy = -np.sum(
                    expected_outcome * log_stable_probability(expected_outcome),
                    axis=1,
                )
                state_information_gain[batch_slice] += (
                    outcome_entropy - expected_likelihood_entropy
                )
                expected_utility[batch_slice] += expected_outcome.dot(
                    agent.C[modality][:, timestep]
                )

    return expected_utility, state_information_gain, predictions


def _expected_log_likelihood_for_trajectory(
    agent: Any,
    observation: Any,
    factor: int,
    posterior_trajectory: Any,
    tau_reference: int,
) -> np.ndarray:
    """Contract observation likelihoods against one policy trajectory."""
    result = np.zeros(agent.states_dim[factor])
    for modality_index, dependencies in enumerate(agent.mod_dep):
        if factor not in dependencies:
            continue

        if agent.continous_obs:
            likelihood = agent.likelihood.likelihoods(
                observation[modality_index],
                modality_index,
            )
        else:
            likelihood = np.take(
                agent.A[modality_index],
                observation[modality_index],
                axis=0,
            )
        log_likelihood = log_stable_probability(likelihood)
        arguments = [log_likelihood, list(dependencies)]
        for dependency in dependencies:
            if dependency != factor:
                arguments.extend(
                    [
                        posterior_trajectory[tau_reference, dependency],
                        [dependency],
                    ]
                )
        arguments.append([factor])
        result += np.einsum(*arguments)
    return result


def _infer_deep_policy_states(
    agent: Any,
    policy_index: int,
    time_step: int,
    convergence_tolerance: float,
):
    """Infer one policy without mutating shared agent state."""
    policy = agent.policies[policy_index]
    posterior_trajectory = copy.deepcopy(agent.policy_dep_posteriors[policy_index])
    free_energy = None
    reported_free_energy = None
    completed_iterations = 0
    policy_converged = False

    for message_passing_index in range(agent.number_of_msg_passing):
        previous_free_energy = copy.deepcopy(free_energy)
        reported_free_energy = previous_free_energy
        free_energy = 0
        accuracy = 0
        complexity = 0

        for factor in range(agent.num_factors):
            for tau in range(agent.planning_from, agent.planning_to):
                tau_reference = tau % agent.temporal_horizon
                likelihood_message = np.zeros(agent.states_dim[factor])

                if time_step % agent.temporal_horizon == 0:
                    depolarization = log_stable_probability(agent.D[factor])
                else:
                    depolarization = log_stable_probability(
                        posterior_trajectory[tau_reference, factor]
                    )

                if tau in agent.observations:
                    likelihood_message = _expected_log_likelihood_for_trajectory(
                        agent,
                        agent.observations[tau],
                        factor,
                        posterior_trajectory,
                        tau_reference,
                    )

                if tau_reference == 0:
                    if time_step < agent.temporal_horizon:
                        forward_message = log_stable_probability(agent.D[factor])
                    else:
                        forward_message = log_stable_probability(
                            agent.previous_qs_T[factor]
                        )

                    action = policy[tau_reference, :]
                    future_posterior = posterior_trajectory[
                        tau_reference + 1,
                        factor,
                    ]
                    backward_message = log_stable_probability(
                        agent.transposed_B[factor][
                            :,
                            :,
                            action[factor],
                        ].dot(future_posterior)
                    )
                elif tau_reference == agent.temporal_horizon - 1:
                    previous_action = policy[tau_reference - 1, :]
                    previous_posterior = posterior_trajectory[
                        tau_reference - 1,
                        factor,
                    ]
                    forward_message = log_stable_probability(
                        agent.B[factor][
                            :,
                            :,
                            previous_action[factor],
                        ].dot(previous_posterior)
                    )
                    backward_message = np.zeros(agent.D[factor].shape)
                else:
                    previous_action = policy[tau_reference - 1, :]
                    previous_posterior = posterior_trajectory[
                        tau_reference - 1,
                        factor,
                    ]
                    forward_message = log_stable_probability(
                        agent.B[factor][
                            :,
                            :,
                            previous_action[factor],
                        ].dot(previous_posterior)
                    )

                    action = policy[tau_reference, :]
                    future_posterior = posterior_trajectory[
                        tau_reference + 1,
                        factor,
                    ]
                    backward_message = log_stable_probability(
                        agent.transposed_B[factor][
                            :,
                            :,
                            action[factor],
                        ].dot(future_posterior)
                    )

                prediction_error = (
                    0.5 * (forward_message + backward_message)
                    + likelihood_message
                    - depolarization
                )
                depolarization += prediction_error / agent.timeconst

                posterior = posterior_trajectory[tau_reference, factor]
                free_energy += posterior.dot(
                    -log_stable_probability(posterior)
                    + 0.5 * (forward_message + backward_message)
                    + likelihood_message
                )
                posterior_trajectory[tau_reference, factor] = softmax(
                    np.array(depolarization)
                )

                if time_step == tau:
                    accuracy += np.mean(likelihood_message)
                    updated_posterior = posterior_trajectory[tau_reference, factor]
                    complexity += (
                        updated_posterior.dot(
                            -log_stable_probability(updated_posterior)
                            + 0.5 * (forward_message + backward_message)
                        )
                        / agent.states_dim[factor]
                    )

        completed_iterations = message_passing_index + 1
        if (
            message_passing_index > 5
            and previous_free_energy is not None
            and abs(free_energy) - abs(previous_free_energy) <= convergence_tolerance
        ):
            reported_free_energy = previous_free_energy
            policy_converged = True
            break

    return (
        posterior_trajectory,
        reported_free_energy,
        float(accuracy),
        float(complexity),
        completed_iterations,
        policy_converged,
    )


def _dependent_messages(
    agent: Any,
    factor: int,
    tau_reference: int,
    time_step: int,
    policies: np.ndarray,
    trajectories: list,
    kernels: Any,
    shape: tuple,
):
    """Forward and backward log messages when transitions span factors."""

    horizon = agent.temporal_horizon
    if tau_reference == 0:
        if time_step < horizon:
            initial = agent.D[factor]
        else:
            initial = agent.previous_qs_T[factor]
        forward_message = np.broadcast_to(log_stable_probability(initial), shape)
    else:
        forward_message = batched_forward_log_message(
            agent.B[factor],
            agent.B_dependencies[factor],
            [values[:, tau_reference - 1, :] for values in trajectories],
            policies[:, tau_reference - 1, factor],
        )

    if tau_reference == horizon - 1:
        backward_message = np.zeros(shape)
    else:
        backward_message = batched_backward_log_message(
            kernels,
            agent.B_dependencies,
            agent.transition_children[factor],
            factor,
            [values[:, tau_reference, :] for values in trajectories],
            [values[:, tau_reference + 1, :] for values in trajectories],
            policies[:, tau_reference, :],
        )
    return forward_message, backward_message


def _infer_deep_policy_batch(
    agent: Any,
    policy_indices: np.ndarray,
    time_step: int,
    convergence_tolerance: float,
):
    """Vectorize deep state inference over a batch of independent policies."""
    policy_indices = np.asarray(policy_indices, dtype=int)
    num_batch_policies = len(policy_indices)
    policies = np.stack([agent.policies[index] for index in policy_indices])
    trajectories = [
        np.stack(
            [
                [
                    agent.policy_dep_posteriors[index, tau, factor]
                    for tau in range(agent.temporal_horizon)
                ]
                for index in policy_indices
            ]
        )
        for factor in range(agent.num_factors)
    ]

    dependent_transitions = bool(getattr(agent, "has_B_dependencies", False))
    kernels = (
        backward_kernels(agent.pB, agent.B_dependencies)
        if dependent_transitions
        else None
    )

    previous_free_energy = np.full(num_batch_policies, np.nan)
    reported_free_energy = np.full(num_batch_policies, np.nan)
    last_accuracy = np.zeros(num_batch_policies)
    last_complexity = np.zeros(num_batch_policies)
    completed_iterations = np.zeros(num_batch_policies, dtype=int)
    converged = np.zeros(num_batch_policies, dtype=bool)
    active = np.ones(num_batch_policies, dtype=bool)

    def expected_log_likelihood(
        observation: Any,
        target_factor: int,
        tau_reference: int,
    ) -> np.ndarray:
        result = np.zeros((num_batch_policies, agent.states_dim[target_factor]))
        batch_axis = agent.num_factors
        for modality_index, dependencies in enumerate(agent.mod_dep):
            if target_factor not in dependencies:
                continue

            if agent.continous_obs:
                likelihood = agent.likelihood.likelihoods(
                    observation[modality_index],
                    modality_index,
                )
            else:
                likelihood = np.take(
                    agent.A[modality_index],
                    observation[modality_index],
                    axis=0,
                )
            log_likelihood = log_stable_probability(likelihood)
            other_dependencies = [
                dependency for dependency in dependencies if dependency != target_factor
            ]
            if not other_dependencies:
                result += np.broadcast_to(log_likelihood, result.shape)
                continue

            arguments = [log_likelihood, list(dependencies)]
            for dependency in other_dependencies:
                arguments.extend(
                    [
                        trajectories[dependency][:, tau_reference, :],
                        [batch_axis, dependency],
                    ]
                )
            arguments.append([batch_axis, target_factor])
            result += np.einsum(*arguments)
        return result

    for message_passing_index in range(agent.number_of_msg_passing):
        reported_free_energy[active] = previous_free_energy[active]
        free_energy = np.zeros(num_batch_policies)
        accuracy = np.zeros(num_batch_policies)
        complexity = np.zeros(num_batch_policies)

        for factor in range(agent.num_factors):
            transition = np.asarray(agent.B[factor])
            reverse_transition = np.asarray(agent.transposed_B[factor])
            for tau in range(agent.planning_from, agent.planning_to):
                tau_reference = tau % agent.temporal_horizon
                likelihood_message = np.zeros(
                    (num_batch_policies, agent.states_dim[factor])
                )

                if time_step % agent.temporal_horizon == 0:
                    depolarization = np.broadcast_to(
                        log_stable_probability(agent.D[factor]),
                        likelihood_message.shape,
                    ).copy()
                else:
                    depolarization = log_stable_probability(
                        trajectories[factor][:, tau_reference, :]
                    )

                if tau in agent.observations:
                    likelihood_message = expected_log_likelihood(
                        agent.observations[tau],
                        factor,
                        tau_reference,
                    )

                if dependent_transitions:
                    forward_message, backward_message = _dependent_messages(
                        agent,
                        factor,
                        tau_reference,
                        time_step,
                        policies,
                        trajectories,
                        kernels,
                        likelihood_message.shape,
                    )
                else:
                    if tau_reference == 0:
                        if time_step < agent.temporal_horizon:
                            forward_message = np.broadcast_to(
                                log_stable_probability(agent.D[factor]),
                                likelihood_message.shape,
                            )
                        else:
                            forward_message = np.broadcast_to(
                                log_stable_probability(agent.previous_qs_T[factor]),
                                likelihood_message.shape,
                            )

                        actions = policies[:, tau_reference, factor]
                        matrices = np.transpose(
                            reverse_transition[:, :, actions],
                            (2, 0, 1),
                        )
                        backward_message = log_stable_probability(
                            np.einsum(
                                "pij,pj->pi",
                                matrices,
                                trajectories[factor][:, tau_reference + 1, :],
                            )
                        )
                    elif tau_reference == agent.temporal_horizon - 1:
                        actions = policies[:, tau_reference - 1, factor]
                        matrices = np.transpose(
                            transition[:, :, actions],
                            (2, 0, 1),
                        )
                        forward_message = log_stable_probability(
                            np.einsum(
                                "pij,pj->pi",
                                matrices,
                                trajectories[factor][:, tau_reference - 1, :],
                            )
                        )
                        backward_message = np.zeros_like(forward_message)
                    else:
                        previous_actions = policies[:, tau_reference - 1, factor]
                        forward_matrices = np.transpose(
                            transition[:, :, previous_actions],
                            (2, 0, 1),
                        )
                        forward_message = log_stable_probability(
                            np.einsum(
                                "pij,pj->pi",
                                forward_matrices,
                                trajectories[factor][:, tau_reference - 1, :],
                            )
                        )

                        actions = policies[:, tau_reference, factor]
                        backward_matrices = np.transpose(
                            reverse_transition[:, :, actions],
                            (2, 0, 1),
                        )
                        backward_message = log_stable_probability(
                            np.einsum(
                                "pij,pj->pi",
                                backward_matrices,
                                trajectories[factor][:, tau_reference + 1, :],
                            )
                        )

                prediction_error = (
                    0.5 * (forward_message + backward_message)
                    + likelihood_message
                    - depolarization
                )
                depolarization += prediction_error / agent.timeconst

                posterior = trajectories[factor][:, tau_reference, :]
                free_energy += np.sum(
                    posterior
                    * (
                        -log_stable_probability(posterior)
                        + 0.5 * (forward_message + backward_message)
                        + likelihood_message
                    ),
                    axis=1,
                )

                shifted = depolarization - np.max(
                    depolarization,
                    axis=1,
                    keepdims=True,
                )
                updated_posterior = np.exp(shifted)
                updated_posterior /= np.sum(
                    updated_posterior,
                    axis=1,
                    keepdims=True,
                )
                trajectories[factor][:, tau_reference, :] = np.where(
                    active[:, None],
                    updated_posterior,
                    posterior,
                )

                if time_step == tau:
                    accuracy += np.mean(likelihood_message, axis=1)
                    complexity += (
                        np.sum(
                            updated_posterior
                            * (
                                -log_stable_probability(updated_posterior)
                                + 0.5 * (forward_message + backward_message)
                            ),
                            axis=1,
                        )
                        / agent.states_dim[factor]
                    )

        completed_iterations[active] = message_passing_index + 1
        last_accuracy[active] = accuracy[active]
        last_complexity[active] = complexity[active]
        newly_converged = (
            active
            & (message_passing_index > 5)
            & np.isfinite(previous_free_energy)
            & (
                np.abs(free_energy) - np.abs(previous_free_energy)
                <= convergence_tolerance
            )
        )
        converged[newly_converged] = True
        previous_free_energy[active] = free_energy[active]
        active[newly_converged] = False
        if not np.any(active):
            break

    return (
        policy_indices,
        trajectories,
        reported_free_energy,
        last_accuracy,
        last_complexity,
        completed_iterations,
        converged,
    )


def infer_deep_temporal_states(
    agent: Any,
    time_step: int,
    *,
    convergence_tolerance: float = np.exp(-8),
    policy_workers: int = 1,
) -> DeepStateInferenceResult:
    """Update policy-dependent state beliefs using marginal message passing."""
    # The batched solver is exact for any number of policies; it is the only
    # path that implements transitions spanning several factors.
    if len(agent.policies) >= 4 or getattr(agent, "has_B_dependencies", False):
        num_batches = min(policy_workers, len(agent.policies))
        policy_batches = [
            batch
            for batch in np.array_split(
                np.arange(len(agent.policies)),
                num_batches,
            )
            if len(batch)
        ]
        batch_results = map_policies(
            lambda batch_index: _infer_deep_policy_batch(
                agent,
                policy_batches[batch_index],
                time_step,
                convergence_tolerance,
            ),
            len(policy_batches),
            policy_workers,
        )

        agent.model_evd = 0
        accuracy = np.zeros(len(agent.policies))
        complexity = np.zeros(len(agent.policies))
        iterations = np.zeros(len(agent.policies), dtype=int)
        convergence = np.zeros(len(agent.policies), dtype=bool)
        for result in batch_results:
            indices = result[0]
            trajectories = result[1]
            for local_index, policy_index in enumerate(indices):
                for factor in range(agent.num_factors):
                    for tau in range(agent.temporal_horizon):
                        agent.policy_dep_posteriors[
                            policy_index,
                            tau,
                            factor,
                        ] = trajectories[factor][local_index, tau]
                agent.F_policy[policy_index] = result[2][local_index]
            accuracy[indices] = result[3]
            complexity[indices] = result[4]
            iterations[indices] = result[5]
            convergence[indices] = result[6]

        agent.accuracy_policy = accuracy.tolist()
        agent.complexity_policy = complexity.tolist()
        return DeepStateInferenceResult(
            free_energy=copy.deepcopy(agent.F_policy),
            accuracy=tuple(agent.accuracy_policy),
            complexity=tuple(agent.complexity_policy),
            iterations=tuple(int(value) for value in iterations),
            converged=tuple(bool(value) for value in convergence),
        )

    if policy_workers > 1 and len(agent.policies) > 1:
        results = map_policies(
            lambda policy_index: _infer_deep_policy_states(
                agent,
                policy_index,
                time_step,
                convergence_tolerance,
            ),
            len(agent.policies),
            policy_workers,
        )
        for policy_index, result in enumerate(results):
            agent.policy_dep_posteriors[policy_index] = result[0]
            agent.F_policy[policy_index] = result[1]
        agent.model_evd = 0
        agent.accuracy_policy = [result[2] for result in results]
        agent.complexity_policy = [result[3] for result in results]
        return DeepStateInferenceResult(
            free_energy=copy.deepcopy(agent.F_policy),
            accuracy=tuple(agent.accuracy_policy),
            complexity=tuple(agent.complexity_policy),
            iterations=tuple(result[4] for result in results),
            converged=tuple(result[5] for result in results),
        )

    agent.model_evd = 0
    agent.accuracy_policy = []
    agent.complexity_policy = []
    iterations = []
    convergence = []

    for policy_index, policy in enumerate(agent.policies):
        depolarization = None
        free_energy = None
        completed_iterations = 0
        policy_converged = False

        for message_passing_index in range(agent.number_of_msg_passing):
            previous_free_energy = copy.deepcopy(free_energy)
            agent.F_policy[policy_index] = previous_free_energy
            free_energy = 0
            accuracy = 0
            complexity = 0

            for factor in range(agent.num_factors):
                for tau in range(agent.planning_from, agent.planning_to):
                    tau_reference = tau % agent.temporal_horizon
                    likelihood_message = np.zeros(agent.states_dim[factor])

                    if time_step % agent.temporal_horizon == 0:
                        depolarization = log_stable_probability(agent.D[factor])
                    else:
                        depolarization = log_stable_probability(
                            agent.policy_dep_posteriors[
                                policy_index,
                                tau_reference,
                                factor,
                            ]
                        )

                    if tau in agent.observations:
                        likelihood_message = agent.expected_log_likelihood_einsum(
                            agent.observations[tau],
                            factor,
                            policy_index,
                            tau_reference,
                        )

                    if tau_reference == 0:
                        if time_step < agent.temporal_horizon:
                            forward_message = log_stable_probability(agent.D[factor])
                        else:
                            forward_message = log_stable_probability(
                                agent.previous_qs_T[factor]
                            )

                        action = policy[tau_reference, :]
                        future_posterior = agent.policy_dep_posteriors[
                            policy_index,
                            tau_reference + 1,
                            factor,
                        ]
                        backward_message = log_stable_probability(
                            agent.transposed_B[factor][
                                :,
                                :,
                                action[factor],
                            ].dot(future_posterior)
                        )
                    elif tau_reference == agent.temporal_horizon - 1:
                        previous_action = policy[tau_reference - 1, :]
                        previous_posterior = agent.policy_dep_posteriors[
                            policy_index,
                            tau_reference - 1,
                            factor,
                        ]
                        forward_message = log_stable_probability(
                            agent.B[factor][
                                :,
                                :,
                                previous_action[factor],
                            ].dot(previous_posterior)
                        )
                        backward_message = np.zeros(agent.D[factor].shape)
                    else:
                        previous_action = policy[tau_reference - 1, :]
                        previous_posterior = agent.policy_dep_posteriors[
                            policy_index,
                            tau_reference - 1,
                            factor,
                        ]
                        forward_message = log_stable_probability(
                            agent.B[factor][
                                :,
                                :,
                                previous_action[factor],
                            ].dot(previous_posterior)
                        )

                        action = policy[tau_reference, :]
                        future_posterior = agent.policy_dep_posteriors[
                            policy_index,
                            tau_reference + 1,
                            factor,
                        ]
                        backward_message = log_stable_probability(
                            agent.transposed_B[factor][
                                :,
                                :,
                                action[factor],
                            ].dot(future_posterior)
                        )

                    prediction_error = (
                        0.5 * (forward_message + backward_message)
                        + likelihood_message
                        - depolarization
                    )
                    depolarization += prediction_error / agent.timeconst

                    posterior = agent.policy_dep_posteriors[
                        policy_index,
                        tau_reference,
                        factor,
                    ]
                    free_energy_term = posterior.dot(
                        -log_stable_probability(posterior)
                        + 0.5 * (forward_message + backward_message)
                        + likelihood_message
                    )
                    free_energy += free_energy_term
                    agent.policy_dep_posteriors[
                        policy_index,
                        tau_reference,
                        factor,
                    ] = softmax(np.array(depolarization))

                    if time_step == tau:
                        accuracy += np.mean(likelihood_message)
                        updated_posterior = agent.policy_dep_posteriors[
                            policy_index,
                            tau_reference,
                            factor,
                        ]
                        complexity += (
                            updated_posterior.dot(
                                -log_stable_probability(updated_posterior)
                                + 0.5 * (forward_message + backward_message)
                            )
                            / agent.states_dim[factor]
                        )

            completed_iterations = message_passing_index + 1
            if (
                message_passing_index > 5
                and previous_free_energy is not None
                and abs(free_energy) - abs(previous_free_energy)
                <= convergence_tolerance
            ):
                agent.F_policy[policy_index] = previous_free_energy
                policy_converged = True
                break

        iterations.append(completed_iterations)
        convergence.append(policy_converged)
        agent.accuracy_policy.append(accuracy)
        agent.complexity_policy.append(complexity)

    return DeepStateInferenceResult(
        free_energy=copy.deepcopy(agent.F_policy),
        accuracy=tuple(float(value) for value in agent.accuracy_policy),
        complexity=tuple(float(value) for value in agent.complexity_policy),
        iterations=tuple(iterations),
        converged=tuple(convergence),
    )


def _store_predictions(agent: Any, policy_index: int, start_time: int, predictions):
    for offset, timestep_predictions in enumerate(predictions):
        for modality, prediction in enumerate(timestep_predictions):
            agent.policy_dep_expected_obs[policy_index, start_time + offset][
                modality
            ] = prediction


def _continuous_terms(agent: Any, time_step: int, policy_index: int):
    start_time = time_step % agent.temporal_horizon
    expected_utility = 0.0
    state_information_gain = 0.0
    predictions = []
    clock = (
        agent._current_time if getattr(agent, "receding_horizon", False) else time_step
    )
    for timestep in range(start_time, agent.temporal_horizon):
        state_beliefs = [
            agent.policy_dep_posteriors[policy_index, timestep, factor]
            for factor in range(agent.num_factors)
        ]
        cost, information_gain, timestep_predictions = continuous_policy_terms(
            agent.likelihood,
            state_beliefs,
            seed_offset=(
                (clock * len(agent.policies) + policy_index) * agent.temporal_horizon
                + timestep
            ),
        )
        # continuous_policy_terms returns the expected preference cost.
        expected_utility -= cost
        state_information_gain += information_gain
        predictions.append(timestep_predictions)
    return expected_utility, state_information_gain, tuple(predictions)


def _categorical_terms(agent: Any, time_step: int, policy_index: int):
    start_time = time_step % agent.temporal_horizon
    trajectory = agent.policy_dep_posteriors[policy_index]
    state_information_gain = categorical_state_information_gain(
        agent.A, trajectory, start_time, agent.mod_dep
    )
    expected_utility, predictions = categorical_expected_utility(
        agent.A, agent.C, trajectory, start_time, agent.mod_dep
    )
    return expected_utility, state_information_gain, predictions


def _parameter_information_gain(agent: Any, time_step: int, policy_index: int):
    start_time = time_step % agent.temporal_horizon
    value = 0.0
    if agent.learning_A:
        if agent.continous_obs:
            for timestep in range(start_time, agent.temporal_horizon):
                value += agent.likelihood.parameter_information_gain(
                    [
                        agent.policy_dep_posteriors[policy_index, timestep, factor]
                        for factor in range(agent.num_factors)
                    ]
                )
        else:
            value += agent.calculate_pA_info_gain(time_step, policy_index)
    if agent.learning_D:
        value += agent.calculate_pD_info_gain(policy_index)
    if agent.learning_B:
        value += agent.calculate_pB_info_gain_vectorized(time_step, policy_index)
    return float(value)


def infer_deep_temporal_policies(
    agent: Any,
    trial: int,
    time_step: int,
    *,
    policy_workers: int = 1,
    state_average_start: Optional[int] = 0,
    policy_batch_size: Optional[int] = None,
) -> DeepPolicyInferenceResult:
    """Score deep policies by expected free energy and update their posterior."""

    start_time = time_step % agent.temporal_horizon
    num_policies = len(agent.policies)

    if not agent.continous_obs and num_policies >= 4:
        utility, state_gain, batch_predictions = _deep_categorical_policy_terms_batch(
            agent, start_time, policy_batch_size
        )
        for offset, timestep_predictions in enumerate(batch_predictions):
            for modality, modality_predictions in enumerate(timestep_predictions):
                for policy_index, prediction in enumerate(modality_predictions):
                    agent.policy_dep_expected_obs[policy_index, start_time + offset][
                        modality
                    ] = prediction
    else:
        terms = _continuous_terms if agent.continous_obs else _categorical_terms
        policy_terms = map_policies(
            lambda policy_index: terms(agent, time_step, policy_index),
            num_policies,
            policy_workers,
        )
        utility = [result[0] for result in policy_terms]
        state_gain = [result[1] for result in policy_terms]
        for policy_index, result in enumerate(policy_terms):
            _store_predictions(agent, policy_index, start_time, result[2])

    def remaining_terms(policy_index: int):
        parameter_gain = _parameter_information_gain(agent, time_step, policy_index)
        cost = evaluate_policy_cost(
            agent,
            policy_index,
            deep_expected_states(agent, policy_index, start_time),
        )
        return parameter_gain, cost

    extra = map_policies(remaining_terms, num_policies, policy_workers)
    store_policy_terms(
        agent,
        utility,
        state_gain,
        [value[0] for value in extra],
        [value[1] for value in extra],
    )
    agent.update_policy_posterior(
        trial,
        time_step,
        state_average_start=state_average_start,
    )
    return DeepPolicyInferenceResult(
        expected_free_energy=np.asarray(agent.expected_free_energy, dtype=float),
        variational_free_energy=copy.deepcopy(agent.F_policy),
        policy_posterior=copy.deepcopy(agent.posterior_pi),
        expected_utility=tuple(agent.expected_utility),
        state_information_gain=tuple(agent.state_information_gain),
        parameter_information_gain=tuple(agent.parameter_information_gain),
        policy_cost=tuple(agent.policy_cost),
    )


@dataclass(frozen=True)
class DeepTemporalInference:
    horizon: int
    message_passing_iterations: int = 16
    convergence_tolerance: float = 1e-4
    policy_workers: int = 1

    def __post_init__(self) -> None:
        if self.horizon < 2:
            raise ValueError("Deep temporal inference requires horizon >= 2.")
        if self.message_passing_iterations < 1:
            raise ValueError("message_passing_iterations must be positive.")
        if self.convergence_tolerance <= 0:
            raise ValueError("convergence_tolerance must be positive.")
        if self.policy_workers < 1:
            raise ValueError("policy_workers must be positive.")

    def infer_states(
        self,
        agent: Any,
        time_step: int,
    ) -> DeepStateInferenceResult:
        """Run deep temporal state inference with this configuration."""
        return infer_deep_temporal_states(
            agent,
            time_step,
            convergence_tolerance=self.convergence_tolerance,
            policy_workers=self.policy_workers,
        )

    def infer_policies(
        self,
        agent: Any,
        trial: int,
        time_step: int,
    ) -> DeepPolicyInferenceResult:
        """Evaluate deep categorical policies and update their posterior."""
        return infer_deep_temporal_policies(
            agent,
            trial,
            time_step,
            policy_workers=self.policy_workers,
        )
