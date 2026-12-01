import numpy as np

from autonomous_navigation.core.environment.occupancy_grid import OccupancyGrid


class HeatMap:
    """
    Heat-equation-based exploration map.

    The occupancy grid defines the environment extent. The heat map uses
    an independently specified spatial resolution over the same extent.

    Temperature is increased around the robot through a spatially distributed
    heat source and subsequently diffuses according to the heat equation.
    """
    def __init__(
        self,
        occupancy_grid: OccupancyGrid,
        heat_resolution: float = 0.5,
        diffusion_coefficient: float = 1.6,
        internal_dt: float = 0.025,
        source_strength: float = 3.0,
        heat_cap: float = 300.0,
    ):
        self.internal_dt = internal_dt

        self.occupancy_grid = occupancy_grid

        self.width = occupancy_grid.width
        self.height = occupancy_grid.height

        self.heat_resolution = heat_resolution
        self.kappa = diffusion_coefficient
        self.source_strength = source_strength
        self.heat_cap = heat_cap

        if heat_resolution <= 0:
            raise ValueError("Heat resolution must be positive.")

        if diffusion_coefficient < 0:
            raise ValueError("Diffusion coefficient cannot be negative.")

        if internal_dt <= 0:
            raise ValueError("Internal time step must be positive.")

        if source_strength < 0:
            raise ValueError("Source strength cannot be negative.")

        if heat_cap <= 0:
            raise ValueError("Heat cap must be positive.")

        # Heat-grid dimensions.
        self.heat_width = int(np.ceil(self.width / heat_resolution)) + 1
        self.heat_height = int(np.ceil(self.height / heat_resolution)) + 1

        # Physical coordinates of heat-grid cells.
        self.x = np.arange(self.heat_width) * heat_resolution
        self.y = np.arange(self.heat_height) * heat_resolution

        self.X, self.Y = np.meshgrid(self.x, self.y)

        self.obstacle_mask = self._create_obstacle_mask()

        # Temperature field.
        self.temperature = np.zeros(
            (self.heat_height, self.heat_width),
            dtype=float,
        )

    def get_temperature(self, x: float, y: float) -> float:
        """
        Get temperature at the heat-grid cell corresponding to a
        physical-world coordinate.
        """
        ix, iy = self._world_to_heat_index(x, y)

        return self.temperature[iy, ix]

    def set_temperature(
        self,
        x: float,
        y: float,
        value: float,
    ):
        """
        Set temperature at the heat-grid cell corresponding to a
        physical-world coordinate.
        """
        ix, iy = self._world_to_heat_index(x, y)

        self.temperature[iy, ix] = value

    def apply_heat_source(
        self,
        robot_x: float,
        robot_y: float,
        source_radius: float,
        dt: float,
    ):
        """
        Apply continuous heat around the robot.

        Heat follows a linear spatial falloff:

            weight = 1 - distance / source_radius

        and is accumulated according to:

            delta_T = source_strength * dt * weight

        Temperature is capped at heat_cap.
        """

        if source_radius <= 0:
            raise ValueError("Source radius must be positive.")

        if dt < 0:
            raise ValueError("Time increment cannot be negative.")

        d2 = (
            (self.X - robot_x) ** 2
            + (self.Y - robot_y) ** 2
        )

        mask = (
            (d2 <= source_radius ** 2 )
            & (~self.obstacle_mask)
        )

        if not np.any(mask):
            return

        distance = np.sqrt(d2[mask])

        weight = 1.0 - distance / source_radius
        weight = np.maximum(weight, 0.0)

        delta = (
            self.source_strength
            * dt
            * weight
        )

        self.temperature[mask] += delta

        self.temperature[
            self.temperature > self.heat_cap
        ] = self.heat_cap

    def _diffuse_substep(self, dt: float):
        """
        Perform one explicit heat-diffusion substep.

        Obstacles and map boundaries impose zero-flux (adiabatic)
        boundary conditions. Heat only diffuses between adjacent
        free cells.
        """

        T = self.temperature
        free = ~self.obstacle_mask

        # Neighboring free-cell masks.
        up = np.roll(free, 1, axis=0)
        down = np.roll(free, -1, axis=0)
        left = np.roll(free, 1, axis=1)
        right = np.roll(free, -1, axis=1)

        # Disable wraparound connections at map boundaries.
        up[0, :] = False
        down[-1, :] = False
        left[:, 0] = False
        right[:, -1] = False

        # Temperature differences across valid free-space connections.
        laplacian = np.zeros_like(T)

        laplacian += np.where(
            free & up,
            np.roll(T, 1, axis=0) - T,
            0.0,
        )

        laplacian += np.where(
            free & down,
            np.roll(T, -1, axis=0) - T,
            0.0,
        )

        laplacian += np.where(
            free & left,
            np.roll(T, 1, axis=1) - T,
            0.0,
        )

        laplacian += np.where(
            free & right,
            np.roll(T, -1, axis=1) - T,
            0.0,
        )

        laplacian /= self.heat_resolution**2

        T_new = T + self.kappa * dt * laplacian

        # Obstacles cannot contain or receive heat.
        T_new[self.obstacle_mask] = 0.0

        # Prevent small negative numerical values.
        T_new[T_new < 0.0] = 0.0

        self.temperature = T_new

    def diffuse(self, elapsed_time: float):
        """
        Diffuse the heat field over elapsed_time using stable
        internal numerical substeps.
        """
        if elapsed_time < 0:
            raise ValueError("Elapsed time cannot be negative.")

        if elapsed_time == 0:
            return

        num_substeps = max(
            1,
            int(np.ceil(elapsed_time / self.internal_dt)),
        )

        dt_sub = elapsed_time / num_substeps

        stability = (
            self.kappa * dt_sub
            / self.heat_resolution**2
        )

        if stability > 0.25:
            raise ValueError("Diffusion timestep is unstable.")

        for _ in range(num_substeps):
            self._diffuse_substep(dt_sub)

    def update(
        self,
        robot_x: float,
        robot_y: float,
        source_radius: float,
        elapsed_time: float,
    ):
        """
        Evolve the heat field over elapsed_time.

        Heat deposition and diffusion are integrated together
        using small internal time steps.
        """
        if elapsed_time < 0:
            raise ValueError("Elapsed time cannot be negative.")

        if elapsed_time == 0:
            return

        num_substeps = max(
            1,
            int(np.ceil(elapsed_time / self.internal_dt)),
        )

        dt_sub = elapsed_time / num_substeps

        stability = (
            self.kappa * dt_sub
            / self.heat_resolution**2
        )

        if stability > 0.25:
            raise ValueError("Diffusion timestep is unstable.")

        for _ in range(num_substeps):
            self._diffuse_substep(dt_sub)

        for _ in range(num_substeps):

            self.apply_heat_source(
                robot_x=robot_x,
                robot_y=robot_y,
                source_radius=source_radius,
                dt=dt_sub,
            )

            self._diffuse_substep(dt_sub)

    def interpolate_temperature(
        self,
        x: float,
        y: float,
    ) -> float:
        """
        Bilinearly interpolate temperature at a world coordinate.

        Returns zero outside the heat-map bounds.
        """
        if (
            x < self.x[0]
            or x > self.x[-1]
            or y < self.y[0]
            or y > self.y[-1]
        ):
            return 0.0

        return float(
            np.interp(
                y,
                self.y,
                np.array([
                    np.interp(x, self.x, row)
                    for row in self.temperature
                ]),
            )
        )

    def reset(self):
        """Reset the heat field to zero."""
        self.temperature.fill(0.0)

    def _world_to_heat_index(
        self,
        x: float,
        y: float,
    ) -> tuple[int, int]:
        """Convert world coordinates to heat-grid indices."""
        ix = int(round(x / self.heat_resolution))
        iy = int(round(y / self.heat_resolution))

        if not (
            0 <= ix < self.heat_width
            and 0 <= iy < self.heat_height
        ):
            raise ValueError(
                f"Position ({x}, {y}) is outside the heat map."
            )

        return ix, iy

    def _create_obstacle_mask(self) -> np.ndarray:
        """
        Map occupancy-grid obstacles onto the heat grid.

        Heat-grid coordinates are mapped to the nearest occupancy-grid
        cell. Coordinates outside the occupancy grid are clamped to
        its boundary.
        """

        occupancy_x = np.clip(
            np.floor(self.x + 0.5).astype(int),
            0,
            self.occupancy_grid.width - 1,
        )

        occupancy_y = np.clip(
            np.floor(self.y + 0.5).astype(int),
            0,
            self.occupancy_grid.height - 1,
        )

        return (
            self.occupancy_grid.grid[
                np.ix_(occupancy_y, occupancy_x)
            ] == 1
        )
'''
One correction to the proposed implementation above: 
diffuse() should be a single-time-interval operation with internal 
substeps, and update() should call it for each deposition interval. 
Do not have diffuse() independently divide the interval again 
unnecessarily. A clean implementation is to have a 
private _diffuse_substep(dt) method containing the five-point stencil, 
with update() calling that method after each heat deposition. 
That avoids duplicated time integration and makes the class easier to 
maintain.
The key design decision is now clear: the heat map evolves based on 
elapsed execution time and robot position, not on the planner's 
path-generation or execution-cycle structure.
'''