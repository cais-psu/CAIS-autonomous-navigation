import numpy as np
import pytest

from autonomous_navigation.core.environment.occupancy_grid import OccupancyGrid
from autonomous_navigation.core.exploration.heat_map import HeatMap


@pytest.fixture
def heat_map():
    """Create a HeatMap with the default simulation parameters."""
    occupancy_grid = OccupancyGrid(width=100, height=100)

    return HeatMap(
        occupancy_grid=occupancy_grid,
        heat_resolution=0.5,
        diffusion_coefficient=1.6,
        internal_dt=0.025,
        source_strength=3.0,
        heat_cap=300.0,
    )


def test_initialization(heat_map):
    """Test that the heat map initializes with the correct dimensions."""

    assert heat_map.temperature.shape == (
        heat_map.heat_height,
        heat_map.heat_width,
    )

    assert np.all(heat_map.temperature == 0.0)

    assert heat_map.heat_resolution == 0.5
    assert heat_map.kappa == 1.6
    assert heat_map.internal_dt == 0.025


def test_heat_source_deposition(heat_map):
    """Test heat deposition and spatial falloff."""

    heat_map.apply_heat_source(
        robot_x=10.0,
        robot_y=10.0,
        source_radius=2.0,
        dt=0.1,
    )

    # Maximum heat deposition occurs at the robot position.
    center_temperature = heat_map.get_temperature(10.0, 10.0)

    assert center_temperature == pytest.approx(0.3)

    # Heat decreases with distance from the robot.
    half_radius_temperature = heat_map.get_temperature(11.0, 10.0)

    assert half_radius_temperature == pytest.approx(0.15)

    # No heat is deposited at the source radius.
    edge_temperature = heat_map.get_temperature(12.0, 10.0)

    assert edge_temperature == pytest.approx(0.0)


def test_heat_cap(heat_map):
    """Test that temperature cannot exceed the specified heat cap."""

    for _ in range(2000):
        heat_map.apply_heat_source(
            robot_x=10.0,
            robot_y=10.0,
            source_radius=2.0,
            dt=1.0,
        )

    assert np.max(heat_map.temperature) <= heat_map.heat_cap

    assert heat_map.get_temperature(10.0, 10.0) == pytest.approx(
        heat_map.heat_cap
    )


def test_diffusion(heat_map):
    """Test that heat spreads from a localized temperature source."""

    heat_map.set_temperature(10.0, 10.0, 10.0)

    initial_center = heat_map.get_temperature(10.0, 10.0)

    heat_map.diffuse(elapsed_time=0.025)

    # Heat spreads to neighboring cells.
    assert heat_map.get_temperature(10.5, 10.0) > 0.0
    assert heat_map.get_temperature(9.5, 10.0) > 0.0
    assert heat_map.get_temperature(10.0, 10.5) > 0.0
    assert heat_map.get_temperature(10.0, 9.5) > 0.0

    # The original heat concentration decreases.
    assert heat_map.get_temperature(10.0, 10.0) < initial_center


def test_diffusion_stability(heat_map):
    """Test that diffusion remains numerically stable over time."""

    heat_map.set_temperature(10.0, 10.0, 100.0)

    for _ in range(1000):
        heat_map.diffuse(elapsed_time=0.1)

    assert np.all(np.isfinite(heat_map.temperature))
    assert np.all(heat_map.temperature >= 0.0)


def test_update_deposition_and_diffusion(heat_map):
    """Test that update performs both deposition and diffusion."""

    heat_map.update(
        robot_x=10.0,
        robot_y=10.0,
        source_radius=2.0,
        elapsed_time=0.1,
    )

    # Heat has been deposited.
    assert heat_map.get_temperature(10.0, 10.0) > 0.0

    # Heat has also diffused to neighboring cells.
    assert heat_map.get_temperature(10.5, 10.0) > 0.0

    assert np.all(np.isfinite(heat_map.temperature))
    assert np.max(heat_map.temperature) <= heat_map.heat_cap


def test_temperature_interpolation(heat_map):
    """Test bilinear interpolation between heat-grid cells."""

    heat_map.set_temperature(10.0, 10.0, 0.0)
    heat_map.set_temperature(10.5, 10.0, 10.0)
    heat_map.set_temperature(10.0, 10.5, 20.0)
    heat_map.set_temperature(10.5, 10.5, 30.0)

    # Exact grid coordinates.
    assert heat_map.interpolate_temperature(10.0, 10.0) == pytest.approx(0.0)
    assert heat_map.interpolate_temperature(10.5, 10.0) == pytest.approx(10.0)

    # Midpoint between four cells.
    assert heat_map.interpolate_temperature(10.25, 10.25) == pytest.approx(15.0)


def test_interpolation_outside_map(heat_map):
    """Test that interpolation returns zero outside the heat map."""

    assert heat_map.interpolate_temperature(-1.0, 10.0) == 0.0
    assert heat_map.interpolate_temperature(10.0, -1.0) == 0.0
    assert heat_map.interpolate_temperature(heat_map.x[-1] + 1.0, 10.0) == 0.0


def test_reset(heat_map):
    """Test that reset clears the entire temperature field."""

    heat_map.update(
        robot_x=10.0,
        robot_y=10.0,
        source_radius=2.0,
        elapsed_time=0.1,
    )

    assert np.any(heat_map.temperature > 0.0)

    heat_map.reset()

    assert np.all(heat_map.temperature == 0.0)


def test_invalid_parameters():
    """Test that invalid constructor parameters raise exceptions."""

    occupancy_grid = OccupancyGrid(width=100, height=100)

    with pytest.raises(ValueError):
        HeatMap(occupancy_grid, heat_resolution=0.0)

    with pytest.raises(ValueError):
        HeatMap(occupancy_grid, diffusion_coefficient=-1.0)

    with pytest.raises(ValueError):
        HeatMap(occupancy_grid, internal_dt=0.0)

    with pytest.raises(ValueError):
        HeatMap(occupancy_grid, source_strength=-1.0)

    with pytest.raises(ValueError):
        HeatMap(occupancy_grid, heat_cap=0.0)


def test_invalid_heat_source(heat_map):
    """Test that invalid heat-source parameters raise exceptions."""

    with pytest.raises(ValueError):
        heat_map.apply_heat_source(10.0, 10.0, source_radius=0.0, dt=0.1)

    with pytest.raises(ValueError):
        heat_map.apply_heat_source(10.0, 10.0, source_radius=2.0, dt=-0.1)


def test_invalid_diffusion_time(heat_map):
    """Test that negative diffusion time raises an exception."""

    with pytest.raises(ValueError):
        heat_map.diffuse(elapsed_time=-0.1)

def test_heat_source_does_not_deposit_inside_obstacles():
    occupancy_grid = OccupancyGrid(20, 20)

    for y in range(5, 15):
        occupancy_grid.set_obstacle(10, y)

    heat_map = HeatMap(
        occupancy_grid,
        heat_resolution=0.5,
    )

    heat_map.apply_heat_source(
        robot_x=9,
        robot_y=10,
        source_radius=5,
        dt=1.0,
    )

    assert np.all(
        heat_map.temperature[heat_map.obstacle_mask] == 0.0
    )


def test_heat_does_not_diffuse_through_obstacle_wall():
    occupancy_grid = OccupancyGrid(20, 20)

    # Create a wall spanning the entire map height.
    for y in range(20):
        occupancy_grid.set_obstacle(10, y)

    heat_map = HeatMap(
        occupancy_grid,
        heat_resolution=0.5,
    )

    # Initialize heat on the left side of the wall.
    heat_map.set_temperature(8, 10, 10.0)

    heat_map.diffuse(elapsed_time=1.0)

    # Heat must not appear on the right side.
    right_side = heat_map.temperature[:, heat_map.x > 10]

    assert np.all(right_side == 0.0)

    # Obstacle cells must remain at zero temperature.
    assert np.all(
        heat_map.temperature[heat_map.obstacle_mask] == 0.0
    )