import random
import math
from typing import List, Tuple

class WaypointGenerator:
    """Generates waypoints starting from self.point.

    - Starts at (0,0,0) by default (stored in self.point)
    - Default cube is 200 x 200 x 200
    - Default step distance between consecutive points is 20
    """

    Point = Tuple[float, float, float]

    def __init__(self, start: Point = (0.0, 0.0, 0.0)):
        # the current/origin point is stored on the instance as requested
        self.point: WaypointGenerator.Point = start

    def random_unit_vector(self) -> Point:
        x, y, z = random.gauss(0, 1), random.gauss(0, 1), random.gauss(0, 1)
        norm = math.sqrt(x * x + y * y + z * z)
        # defensive: if norm is extremely small, retry
        if norm == 0:
            return self.random_unit_vector()
        return (x / norm, y / norm, z / norm)

    def add_scaled(self, a: Point, v: Point, scale: float) -> Point:
        return (a[0] + v[0] * scale,
                a[1] + v[1] * scale,
                a[2] + v[2] * scale)

    def inside_cube(self, p: Point, size: float) -> bool:
        # cube spans [0, size] along each axis
        return 0.0 <= p[0] <= size and 0.0 <= p[1] <= size and 0.0 <= p[2] <= size

    def generate_waypoints_exact(
        self,
        n: int = 6,
        cube_size: float = 200.0,
        step: float = 20.0,
        max_attempts_per_step: int = 10000
    ) -> List[Point]:

        if n <= 0:
            return []

        waypoints: List[WaypointGenerator.Point] = []

        # start at the instance's point (e.g. (0,0,0))
        waypoints.append(self.point)

        for i in range(1, n):
            attempts = 0
            while attempts < max_attempts_per_step:
                u = self.random_unit_vector()
                cand = self.add_scaled(waypoints[-1], u, step)
                if self.inside_cube(cand, cube_size):
                    waypoints.append(cand)
                    break
                attempts += 1
            else:
                raise RuntimeError(
                    f"Could not place point {i} exactly {step}m away within cube "
                    f"after {max_attempts_per_step} attempts. Last point: {waypoints[-1]}"
                )
            
        waypoints.pop(0)

        return waypoints


# Example usage
if __name__ == "__main__":
    # fix seed for reproducible examples
    random.seed(0)

    gen = WaypointGenerator(start=(0.0, 0.0, 0.0))
    waypoints = gen.generate_waypoints_exact(n=6, cube_size=200.0, step=20.0)

    for i, p in enumerate(waypoints):
        dist = math.dist(waypoints[i - 1], p) if i > 0 else 0.0
        print(f"{i}: {p}  dist_from_prev = {dist:.2f}")
