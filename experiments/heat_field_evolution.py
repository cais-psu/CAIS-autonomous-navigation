
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from autonomous_navigation.core.environment.occupancy_grid import OccupancyGrid
from autonomous_navigation.core.exploration.heat_map import HeatMap


# ------------------------------------------------------------
# Experiment configuration
# ------------------------------------------------------------


GRID_WIDTH = 100
GRID_HEIGHT = 100

HEAT_RESOLUTION = 0.5
SOURCE_RADIUS = 5.0

SIMULATION_DT = 0.1
ANIMATION_DT = 0.5

DIFFUSION_COEFFICIENT = 1.6
SOURCE_STRENGTH = 40.0
HEAT_CAP = 300.0

WAYPOINTS = [
    (15, 20, 5),
    (30, 20, 5),
    (38, 40, 5),
    (55, 47, 5),
    (65, 47, 5),
    (75, 35, 5),
    (80, 20, 5),
]

ROBOT_SPEED = 2.0


# ------------------------------------------------------------
# Robot trajectory
# ------------------------------------------------------------

def generate_trajectory():
    """
    Generate a trajectory consisting of linear motion between
    waypoints and stationary periods at each waypoint.

    Returns:
        trajectory: list of (x, y) robot positions
    """

    trajectory = []

    for i, (x, y, dwell_time) in enumerate(WAYPOINTS):

        # Remain stationary at the current waypoint.
        dwell_steps = int(dwell_time / SIMULATION_DT)

        for _ in range(dwell_steps):
            trajectory.append((x, y))

        # Move toward the next waypoint.
        if i < len(WAYPOINTS) - 1:

            next_x, next_y, _ = WAYPOINTS[i + 1]

            dx = next_x - x
            dy = next_y - y

            distance = np.sqrt(dx**2 + dy**2)

            travel_time = distance / ROBOT_SPEED
            travel_steps = max(
                1,
                int(np.ceil(travel_time / SIMULATION_DT))
            )

            for step in range(1, travel_steps + 1):

                fraction = step / travel_steps

                robot_x = x + fraction * dx
                robot_y = y + fraction * dy

                trajectory.append((robot_x, robot_y))

    return trajectory


# ------------------------------------------------------------
# Initialize environment and heat map
# ------------------------------------------------------------

occupancy_grid = OccupancyGrid(
    width=GRID_WIDTH,
    height=GRID_HEIGHT,
)

# Vertical obstacle wall with a passage.
for x in range(45, 48):
    for y in range(10, 81):

        # Leave an opening between y = 42 and y = 52.
        if not (42 <= y <= 52):
            occupancy_grid.set_obstacle(x, y)

heat_map = HeatMap(
    occupancy_grid=occupancy_grid,
    heat_resolution=HEAT_RESOLUTION,
    diffusion_coefficient=DIFFUSION_COEFFICIENT,
    internal_dt=0.025,
    source_strength=SOURCE_STRENGTH,
    heat_cap=HEAT_CAP,
)

trajectory = generate_trajectory()

simulation_steps_per_frame = int(
    round(ANIMATION_DT / SIMULATION_DT)
)

num_frames = int(
    np.ceil(len(trajectory) / simulation_steps_per_frame)
)


# ------------------------------------------------------------
# Visualization
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 8))

ax.set_facecolor("#555555")

heat_image = ax.imshow(
    np.ma.masked_where(
        heat_map.obstacle_mask,
        heat_map.temperature,
    ),
    origin="lower",
    extent=[
        heat_map.x[0],
        heat_map.x[-1],
        heat_map.y[0],
        heat_map.y[-1],
    ],
    cmap="inferno",
    vmin=0,
    vmax=50.0,
    interpolation="bilinear",
    aspect="equal",
)

colorbar = fig.colorbar(heat_image, ax=ax)
colorbar.set_label("Temperature")

# Robot position.
robot_marker, = ax.plot(
    [],
    [],
    "co",
    markersize=9,
    markeredgecolor="white",
    label="Robot",
)

# Waypoint markers.
waypoint_x = [point[0] for point in WAYPOINTS]
waypoint_y = [point[1] for point in WAYPOINTS]

ax.plot(
    waypoint_x,
    waypoint_y,
    "w^",
    markersize=7,
    markeredgecolor="black",
    label="Waypoints",
)

ax.set_xlim(0, GRID_WIDTH)
ax.set_ylim(0, GRID_HEIGHT)

ax.set_xlabel("X Position")
ax.set_ylabel("Y Position")
ax.set_title("Heat Equation Driven Area Coverage")

ax.legend(loc="upper right")

time_text = ax.text(
    0.02,
    0.97,
    "",
    transform=ax.transAxes,
    color="white",
    verticalalignment="top",
    fontsize=11,
    bbox=dict(facecolor="black", alpha=0.5),
)


# ------------------------------------------------------------
# Animation update
# ------------------------------------------------------------

current_step = 0


def update_animation(frame):

    global current_step

    # Advance the simulation between displayed frames.
    for _ in range(simulation_steps_per_frame):

        if current_step >= len(trajectory):
            break

        robot_x, robot_y = trajectory[current_step]

        heat_map.update(
            robot_x=robot_x,
            robot_y=robot_y,
            source_radius=SOURCE_RADIUS,
            elapsed_time=SIMULATION_DT,
        )

        current_step += 1

    # Update the displayed heat field.
    heat_image.set_data(
        np.ma.masked_where(
        heat_map.obstacle_mask,
        heat_map.temperature,
    )

    )

    # Update robot marker.
    if current_step > 0:

        robot_x, robot_y = trajectory[
            min(current_step - 1, len(trajectory) - 1)
        ]

        robot_marker.set_data([robot_x], [robot_y])

    elapsed_time = current_step * SIMULATION_DT

    time_text.set_text(
        f"Simulation time: {elapsed_time:.1f} s"
    )

    return heat_image, robot_marker, time_text


animation = FuncAnimation(
    fig,
    update_animation,
    frames=num_frames,
    interval=50,
    blit=False,
    repeat=False,
)

plt.tight_layout()
plt.show()
