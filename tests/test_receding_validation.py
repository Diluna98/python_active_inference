from types import SimpleNamespace

import numpy as np
import pytest

from PyAIF.inference.receding import validate_agent


def _original_validate(agent):
    """The per-policy validator before vectorisation (reference)."""
    for policy in agent.policies:
        values = np.asarray(policy)
        if values.shape != (agent.temporal_horizon - 1, agent.num_factors):
            raise ValueError("shape")
        if not np.all(np.isfinite(values)) or np.any(values != values.astype(int)):
            raise ValueError("integers")
        for factor, controls in enumerate(agent.controls_dim):
            if np.any(values[:, factor] < 0) or np.any(values[:, factor] >= controls):
                raise ValueError("range")
            if factor not in agent.controlable_states and np.any(values[:, factor]):
                raise ValueError("uncontrolled")
    if len(agent.policies) == 0:
        raise ValueError("empty")


def _agent(policies, horizon=3, controls=(3, 1, 4), controllable=(0, 2)):
    return SimpleNamespace(
        policies=policies,
        temporal_horizon=horizon,
        num_factors=len(controls),
        controls_dim=list(controls),
        controlable_states=list(controllable),
    )


def _accepts(check, agent):
    try:
        check(agent)
        return True
    except ValueError:
        return False


def _cases():
    rng = np.random.default_rng(0)
    good = [
        np.stack(
            [rng.integers(0, 3, 2), np.zeros(2, int), rng.integers(0, 4, 2)], axis=1
        )
        for _ in range(50)
    ]
    yield "valid", good
    yield "valid lists", [p.tolist() for p in good]
    yield "valid floats", [p.astype(float) for p in good]
    yield "empty", []
    for name, edit in [
        ("too large", lambda p: p.__setitem__((1, 2), 4)),
        ("negative", lambda p: p.__setitem__((0, 0), -1)),
    ]:
        policies = [p.copy() for p in good]
        edit(policies[17])
        yield name, policies
    bad = [p.astype(float) for p in good]
    bad[3][0, 0] = 0.5
    yield "fractional", bad
    bad = [p.astype(float) for p in good]
    bad[40][1, 2] = np.nan
    yield "nan", bad
    bad = [p.astype(float) for p in good]
    bad[40][1, 2] = np.inf
    yield "inf", bad
    bad = [p.copy() for p in good]
    bad[9] = bad[9][:1]
    yield "short policy", bad
    bad = [p.copy() for p in good]
    bad[9] = np.zeros((2, 2), int)
    yield "missing factor", bad


@pytest.mark.parametrize("name, policies", list(_cases()))
def test_vectorised_validation_matches_original(name, policies):
    agent = _agent(policies)
    assert _accepts(validate_agent, agent) == _accepts(_original_validate, agent), name


def test_uncontrolled_factor_must_stay_zero():
    policies = [np.zeros((2, 3), int) for _ in range(4)]
    policies[2][1, 1] = 0
    assert _accepts(validate_agent, _agent(policies))
    policies[2] = policies[2].copy()
    policies[2][1, 1] = 0
    agent = _agent(policies, controls=(3, 2, 4))
    policies[3][0, 1] = 1
    assert not _accepts(validate_agent, agent)
    assert not _accepts(_original_validate, agent)
