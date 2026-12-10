"""Thermal de-arrest metrics of the runs H0, H1w, HAw and Hcw (paper Section 5.2).

For each run in results/thermal this writes thermal_metrics.csv next to the
run files, with one row per recorded time:
  Umax, YieldedFraction    maximal nodal speed and yielded area fraction
  T3                       ternary mode of the phase mass (phase separation)
  R_A, R_B, R_C            radii from the phase barycenter to the vertices of
                           the initial triangle, along the phi=0 contour
  ThetaMin, ThetaMax       nodal temperature extremes
  TausFactorMin            minimal ratio of the yield stress to its value at theta_c
  YieldedArea_*, Umax_*    yielded area and maximal nodal speed in disks around
                           the three vertices

Usage:
  python plots/thermal_metrics.py --results results
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.tri as mtri

from vtu import (cell_areas, cell_yielded, fluid_fractions, max_velocity,
                 read_metadata, read_series, run_paths)

THERMAL_RUNS = ("H0", "H1w", "HAw", "Hcw")

METRIC_HEADER = (
    "Time", "Umax", "YieldedFraction", "T3", "R_A", "R_B", "R_C",
    "ThetaMin", "ThetaMax", "TausFactorMin",
    "YieldedArea_A", "YieldedArea_B", "YieldedArea_C",
    "Umax_A", "Umax_B", "Umax_C",
)

# Vertices of the initial triangle of the structure benchmark.
_SQRT3 = np.sqrt(3.0)
TRIANGLE_VERTICES = np.array([
    (0.25, 0.5 - _SQRT3 / 12.0),
    (0.75, 0.5 - _SQRT3 / 12.0),
    (0.50, 0.5 + _SQRT3 / 6.0),
])

# Radius of the disks around each vertex. It exceeds the softening width
# of the heat pulse (about 0.096) and the mesh size.
DISK_RADIUS = 0.15


def lumped_nodal_weights(record):
    """P1 mass-lumped weight of each node: one third of each adjacent triangle."""
    points = record["points"]
    triangles = record["triangles"]
    areas = cell_areas(points, triangles)
    weights = np.zeros(len(points), dtype=float)
    for local_vertex in range(3):
        np.add.at(weights, triangles[:, local_vertex], areas / 3.0)
    return weights


def ternary_mode(record):
    """Ternary mode T3 of the phase mass, with lumped nodal weights."""
    points = np.asarray(record["points"], dtype=float)
    phi = np.asarray(record["fields"]["phi"], dtype=float)
    concentration = 0.5 * (1.0 + np.clip(phi, -1.0, 1.0))
    mass = lumped_nodal_weights(record) * concentration
    if float(mass.sum()) <= 0.0:
        raise ValueError("T3 requires positive phase mass")
    center = np.sum(points * mass[:, None], axis=0) / mass.sum()
    z = (points[:, 0] - center[0]) + 1j * (points[:, 1] - center[1])
    numerator = abs(np.sum(mass * z ** 3))
    denominator = float(np.sum(mass * np.abs(z) ** 3))
    if denominator == 0.0:
        return 0.0
    return float(numerator / denominator)


def _interpolate_phi(record, point, trifinder):
    """Linear interpolation of nodal phi in the triangle containing ``point``."""
    triangle_index = trifinder(float(point[0]), float(point[1]))
    if np.ma.is_masked(triangle_index):
        return np.nan
    triangle_index = int(triangle_index)
    if triangle_index < 0:
        return np.nan
    tri = record["triangles"][triangle_index]
    vertices = record["points"][tri]
    values = np.asarray(record["fields"]["phi"], dtype=float)[tri]
    matrix = np.vstack((vertices.T, np.ones(3)))
    rhs = np.array([point[0], point[1], 1.0])
    barycentric = np.linalg.solve(matrix, rhs)
    return float(np.dot(barycentric, values))


def _ray_radius(record, center, direction):
    """Distance from ``center`` to the first phi=0 crossing along a ray.

    The ray is sampled, and the first sign change is refined by bisection.
    """
    triangulation = mtri.Triangulation(
        record["points"][:, 0], record["points"][:, 1],
        record["triangles"])
    trifinder = triangulation.get_trifinder()
    samples = np.linspace(0.0, 2.0, 4097)
    previous_t = samples[0]
    previous_value = _interpolate_phi(
        record, center + previous_t * direction, trifinder)
    for current_t in samples[1:]:
        current_value = _interpolate_phi(
            record, center + current_t * direction, trifinder)
        if not np.isfinite(current_value):
            break
        if current_value == 0.0:
            return float(current_t)
        if (np.isfinite(previous_value)
                and previous_value * current_value < 0.0):
            lo, hi = previous_t, float(current_t)
            flo = previous_value
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                fmid = _interpolate_phi(
                    record, center + mid * direction, trifinder)
                if not np.isfinite(fmid):
                    break
                if abs(fmid) < 1.0e-14:
                    return float(mid)
                if flo * fmid <= 0.0:
                    hi = mid
                else:
                    lo, flo = mid, fmid
            return float(0.5 * (lo + hi))
        previous_t = float(current_t)
        previous_value = current_value
    raise ValueError("ray from phase barycenter did not cross phi=0")


def vertex_radii(record):
    """Radii from the phase barycenter to the three vertices of the initial triangle."""
    phi = np.asarray(record["fields"]["phi"], dtype=float)
    concentration = 0.5 * (1.0 + np.clip(phi, -1.0, 1.0))
    mass = lumped_nodal_weights(record) * concentration
    center = np.sum(record["points"] * mass[:, None], axis=0) / mass.sum()
    radii = []
    for vertex in TRIANGLE_VERTICES:
        direction = vertex - center
        direction /= np.linalg.norm(direction)
        radii.append(_ray_radius(record, center, direction))
    return tuple(radii)


def vertex_disk_metrics(record, radius=DISK_RADIUS):
    """Yielded area and maximal nodal speed in a disk around each vertex.

    A triangle belongs to a disk when its centroid does. The yielded area
    uses the cell rule of vtu.cell_yielded, so the disk areas can be compared
    with the total yielded area.
    """
    points = record["points"]
    triangles = record["triangles"]
    areas = cell_areas(points, triangles)
    yielded = cell_yielded(record)
    centroids = points[triangles].mean(axis=1)
    speed = np.linalg.norm(
        np.asarray(record["fields"]["u"], dtype=float)[:, :2], axis=1)
    disk_areas = []
    disk_speeds = []
    for vertex in TRIANGLE_VERTICES:
        in_disk = np.linalg.norm(centroids - vertex, axis=1) < radius
        disk_areas.append(float(np.sum(areas[in_disk & yielded])))
        near = np.linalg.norm(points - vertex, axis=1) < radius
        disk_speeds.append(float(speed[near].max()) if near.any() else 0.0)
    return tuple(disk_areas), tuple(disk_speeds)


def thermal_metrics(record, params):
    """One output row for one record; ``params`` are the model parameters."""
    theta = np.asarray(record["fields"]["theta"], dtype=float)
    theta_c = float(params["theta_c"])
    beta_tau = float(params["beta_tau"])
    taus_factor = np.exp(beta_tau * (theta_c - theta) / theta_c)
    radii = vertex_radii(record)
    disk_areas, disk_speeds = vertex_disk_metrics(record)
    return {
        "Time": float(record["time"]),
        "Umax": max_velocity(record),
        "YieldedFraction": fluid_fractions(record)[0],
        "T3": ternary_mode(record),
        "R_A": radii[0],
        "R_B": radii[1],
        "R_C": radii[2],
        "ThetaMin": float(theta.min()),
        "ThetaMax": float(theta.max()),
        "TausFactorMin": float(taus_factor.min()),
        "YieldedArea_A": disk_areas[0],
        "YieldedArea_B": disk_areas[1],
        "YieldedArea_C": disk_areas[2],
        "Umax_A": disk_speeds[0],
        "Umax_B": disk_speeds[1],
        "Umax_C": disk_speeds[2],
    }


def write_metrics(pvd_path, metadata_path, output_path):
    """Compute the metric rows of one run and write them as CSV."""
    records = read_series(pvd_path)
    params = read_metadata(metadata_path)["params"]
    rows = [thermal_metrics(record, params) for record in records]
    with open(output_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=METRIC_HEADER)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", default="results",
                        help="results root (default: results)")
    args = parser.parse_args()

    for label in THERMAL_RUNS:
        pvd_path, metadata_path = run_paths(args.results, "thermal", label)
        output = Path(pvd_path).parent / "thermal_metrics.csv"
        write_metrics(pvd_path, metadata_path, output)
        print("wrote", output)


if __name__ == "__main__":
    main()
