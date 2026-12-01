
import numpy as np
import pytest

from autonomous_navigation.core.exploration.hedac_sampler import HEDACSampler


class MockHeatMap:
    def __init__(self, temperatures):
        self.temperatures = temperatures

    def get_temperature(self, x, y):
        return self.temperatures[(x, y)]


def test_empty_candidates():
    heat_map = MockHeatMap({})
    sampler = HEDACSampler(heat_map)

    with pytest.raises(ValueError):
        sampler.select_sample(np.empty((0, 2)))


def test_invalid_candidate_shape():
    heat_map = MockHeatMap({})
    sampler = HEDACSampler(heat_map)

    with pytest.raises(ValueError):
        sampler.select_sample(np.array([1, 2, 3]))


def test_negative_gamma():
    heat_map = MockHeatMap({})

    with pytest.raises(ValueError):
        HEDACSampler(heat_map, gamma=-1.0)


def test_zero_gamma_samples_uniformly():
    heat_map = MockHeatMap({
        (0, 0): 0.0,
        (1, 0): 100.0,
    })

    sampler = HEDACSampler(heat_map, gamma=0.0)

    candidates = np.array([
        [0, 0],
        [1, 0],
    ])

    np.random.seed(42)

    selections = [
        sampler.select_sample(candidates)
        for _ in range(1000)
    ]

    first_probability = np.mean([
        selection == (0.0, 0.0)
        for selection in selections
    ])

    assert first_probability == pytest.approx(0.5, abs=0.05)


def test_lower_temperature_is_favored():
    heat_map = MockHeatMap({
        (0, 0): 0.0,
        (1, 0): 5.0,
    })

    sampler = HEDACSampler(heat_map, gamma=0.5)

    candidates = np.array([
        [0, 0],
        [1, 0],
    ])

    np.random.seed(42)

    selections = [
        sampler.select_sample(candidates)
        for _ in range(1000)
    ]

    low_temperature_probability = np.mean([
        selection == (0.0, 0.0)
        for selection in selections
    ])

    assert low_temperature_probability > 0.9


def test_equal_temperatures():
    heat_map = MockHeatMap({
        (0, 0): 10.0,
        (1, 0): 10.0,
    })

    sampler = HEDACSampler(heat_map, gamma=2.0)

    candidates = np.array([
        [0, 0],
        [1, 0],
    ])

    np.random.seed(42)

    selections = [
        sampler.select_sample(candidates)
        for _ in range(1000)
    ]

    first_probability = np.mean([
        selection == (0.0, 0.0)
        for selection in selections
    ])

    assert first_probability == pytest.approx(0.5, abs=0.05)


def test_large_temperatures_remain_valid():
    heat_map = MockHeatMap({
        (0, 0): 250.0,
        (1, 0): 300.0,
    })

    sampler = HEDACSampler(heat_map, gamma=2.0)

    candidates = np.array([
        [0, 0],
        [1, 0],
    ])

    selected = sampler.select_sample(candidates)

    assert selected in [(0.0, 0.0), (1.0, 0.0)]


def test_invalid_temperatures():
    heat_map = MockHeatMap({
        (0, 0): np.nan,
        (1, 0): 10.0,
    })

    sampler = HEDACSampler(heat_map)

    candidates = np.array([
        [0, 0],
        [1, 0],
    ])

    with pytest.raises(ValueError):
        sampler.select_sample(candidates)
