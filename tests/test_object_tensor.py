import itertools

import numpy as np
import pytest

from PyAIF import ActiveInfAgent


class _Shapes:
    """Just enough of an agent for create_object_tensor's defaults."""

    policies = [0, 1, 2]
    temporal_horizon = 3
    num_factors = 2


def _make():
    agent = object.__new__(ActiveInfAgent)
    for name, value in vars(_Shapes).items():
        if not name.startswith("__"):
            setattr(agent, name, value)
    return agent


def _elements(array):
    if not (isinstance(array, np.ndarray) and array.dtype == object):
        return [((), array)]
    return [(index, array[index]) for index in np.ndindex(array.shape)]


CASES = [
    ((), None),
    ((4,), None),
    ((1,), 3),
    ((1,), [5]),
    ((3,), [2, 3, 4]),
    ((2, 3), [4]),
    ((5, 2, 3), [3, 1, 7]),
    ((7, 4, 3, 2), [6, 2]),
    ((3, 0), [2]),
]


@pytest.mark.parametrize("dist", ["uniform", "ones", "zeros", "NaN"])
@pytest.mark.parametrize("dims, last_dim", CASES)
def test_filled_tensor_matches_elementwise_construction(dist, dims, last_dim):
    agent = _make()
    fast = agent.create_object_tensor(dist, *dims, last_dim=last_dim)

    # Reference: the original element-by-element construction.
    full_dims = dims or (len(agent.policies), agent.temporal_horizon, agent.num_factors)
    sizes = last_dim or [1]
    if isinstance(sizes, int):
        sizes = [sizes]
    if len(sizes) == 1:
        sizes = sizes * full_dims[-1]
    reference = agent._create_object_tensor_elementwise(dist, full_dims, sizes)
    if len(full_dims) == 1 and full_dims[0] == 1:
        reference = reference[0]

    assert type(fast) is type(reference)
    assert np.shape(fast) == np.shape(reference)
    for (index, a), (_, b) in zip(_elements(fast), _elements(reference)):
        assert isinstance(a, np.ndarray), index
        assert a.dtype == b.dtype and a.shape == b.shape, index
        assert np.array_equal(a, b, equal_nan=True), index


def test_filled_elements_are_independent():
    agent = _make()
    tensor = agent.create_object_tensor("zeros", 6, 3, 2, last_dim=[4, 5])
    before = [element.copy() for _, element in _elements(tensor)]
    tensor[2, 1, 0] += 1.0
    tensor[2, 1, 0][1] = 7.0
    for (index, element), old in zip(_elements(tensor), before):
        if index == (2, 1, 0):
            assert np.array_equal(element, [1.0, 7.0, 1.0, 1.0])
        else:
            assert np.array_equal(element, old), index
    for (i, a), (j, b) in itertools.combinations(_elements(tensor), 2):
        assert not np.shares_memory(a, b), (i, j)


def test_random_and_unknown_distributions_are_unchanged():
    agent = _make()
    np.random.seed(3)
    first = agent.create_object_tensor("random", 2, 3, last_dim=[2, 3, 4])
    np.random.seed(3)
    expected = [np.random.rand(size) for _ in range(2) for size in (2, 3, 4)]
    for (_, element), value in zip(_elements(first), expected):
        assert np.array_equal(element, value)
    with pytest.raises(ValueError):
        agent.create_object_tensor("gaussian", 2, 2)
