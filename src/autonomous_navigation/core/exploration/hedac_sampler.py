
import numpy as np

from autonomous_navigation.core.exploration.heat_map import HeatMap


class HEDACSampler:
    """
    Heat Equation Driven Area Coverage (HEDAC) sampler.

    Selects exploration samples according to the current
    heat distribution. Lower-temperature regions receive
    higher sampling probabilities.
    """

    def __init__(
        self,
        heat_map: HeatMap,
        gamma: float = 2.0,
    ):
        if gamma < 0:
            raise ValueError("gamma must be nonnegative.")

        self.heat_map = heat_map
        self.gamma = gamma

    def select_sample(
        self,
        candidates: np.ndarray,
    ) -> tuple[float, float]:
        """
        Select a candidate point using HEDAC weighting.

        Parameters
        ----------
        candidates : np.ndarray
            Candidate points with shape (N, 2).

        Returns
        -------
        tuple[float, float]
            Selected (x, y) sample.
        """

        candidates = np.asarray(candidates, dtype=float)

        if candidates.ndim != 2 or candidates.shape[1] != 2:
            raise ValueError("Candidates must have shape (N, 2).")

        if len(candidates) == 0:
            raise ValueError("Candidate list cannot be empty.")

        temperatures = np.array([
            self.heat_map.get_temperature(
                int(x),
                int(y),
            )
            for x, y in candidates
        ])

        if not np.all(np.isfinite(temperatures)):
            raise ValueError("Heat map returned invalid temperature values.")

        # Numerically stable HEDAC weighting
        shifted_temperatures = temperatures - np.min(temperatures)

        weights = np.exp(
            -self.gamma * shifted_temperatures
        )

        probabilities = weights / np.sum(weights)

        index = np.random.choice(
            len(candidates),
            p=probabilities,
        )

        selected = candidates[index]

        return float(selected[0]), float(selected[1])
