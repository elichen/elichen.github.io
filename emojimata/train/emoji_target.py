"""Make the unordered point cloud used to score the emoji during training and tests.

The last column marks white lights. The simulator never reads this file.
"""

import json
import math


def sculpture():
    # Height, radius, sideways bend and sample count along each elliptical
    # cross section. The narrowing hoops at the top curl over to the left.
    hoops = (
        (-3.06, 3.40, 0, 20),
        (-2.49, 4.22, 0, 24),
        (-1.66, 4.24, 0, 24),
        (-0.95, 3.44, 0, 20),
        (-0.20, 3.59, -0.03, 20),
        (0.65, 3.49, -0.03, 20),
        (1.33, 2.58, 0, 16),
        (2.04, 2.67, 0.04, 16),
        (2.85, 2.28, 0.16, 14),
        (3.42, 1.48, 0.32, 10),
        (4.06, 0.78, 0.24, 5),
        (4.61, 0.00, -0.30, 1),
    )
    points = []
    for i, (z, radius, bend, n) in enumerate(hoops):
        for j in range(n):
            angle = math.tau * (j + 0.5 * (i % 2)) / n
            x = bend + radius * math.sin(angle)
            y = -0.75 * radius * math.cos(angle)
            height = z + 0.028 * x
            # Leave room for the eyes and mouth on the front of the shell.
            eye = math.hypot(abs(x) - 1.31, height - 0.31) < 1.32
            mouth = abs(x) < 2 and abs(height + 1.98 - 0.35 * x * x) < 0.71
            if y < 0 and (eye or mouth):
                continue
            points.append((x, y, height, 0))
    points.append((-1.03, 0.04, 4.91, 0))

    for side in (-1, 1):
        for i in range(8):
            angle = math.tau * i / 8
            x = 1.31 + 0.797 * math.sin(angle)
            z = 0.31 + 0.82 * math.cos(angle)
            points.append((side * x, -2.92 + 0.093 * x * x, z, 1))
    for x in (-1.52, -0.98, -0.335, 0.335, 0.98, 1.52):
        points.append((x, -3.39 + 0.085 * x * x, -1.98 + 0.35 * x * x, 1))

    cx, cy, cz = (sum(p[c] for p in points) / len(points) for c in range(3))
    return [(x - cx, y - cy, z - cz, white) for x, y, z, white in points]


if __name__ == "__main__":
    print(json.dumps(sculpture()))
