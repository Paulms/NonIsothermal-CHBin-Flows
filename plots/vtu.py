"""Reading of ParaView PVD/VTU series and the mesh quantities used by the plots.

A run is a PVD collection of P1 triangular meshes on one fixed mesh. The
yielded indicator is stored as ``yielded`` (+1 yielded, -1 rigid); the
older archives call it ``rz_h``, and both names are accepted.
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import matplotlib.tri as mtri
import vtk
from vtk.util.numpy_support import vtk_to_numpy

REQUIRED_ARRAYS = ("phi", "mu", "u", "p", "theta", "rho")
YIELD_ARRAYS = ("yielded", "rz_h")


def run_paths(results, group, label):
    """Return the PVD and metadata paths of one run in the results layout."""
    run_dir = Path(results) / group / label
    return run_dir / f"{label}.pvd", run_dir / f"{label}_metadata.json"


def read_metadata(path):
    """Read a run metadata JSON file."""
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def pvd_datasets(pvd_path):
    """Return the sorted (time, VTU path) entries of a PVD collection."""
    pvd_path = Path(pvd_path).absolute()
    root = ET.parse(pvd_path).getroot()
    collection = root.find("Collection")
    if collection is None:
        raise ValueError(f"PVD file has no Collection element: {pvd_path}")
    entries = []
    for item in collection.findall("DataSet"):
        if "timestep" not in item.attrib or "file" not in item.attrib:
            raise ValueError(f"Incomplete DataSet entry in {pvd_path}")
        entries.append((float(item.attrib["timestep"]),
                        pvd_path.parent / item.attrib["file"]))
    entries.sort(key=lambda pair: pair[0])
    return entries


def read_vtu(vtu_path, geometry=None):
    """Read one VTU file; its mesh must match ``geometry`` when given."""
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(vtu_path))
    reader.Update()
    grid = reader.GetOutput()
    if grid is None or grid.GetNumberOfPoints() == 0:
        raise ValueError(f"Could not read VTU data from {vtu_path}")

    points = vtk_to_numpy(grid.GetPoints().GetData())[:, :2].astype(float)
    cells = []
    for cell_index in range(grid.GetNumberOfCells()):
        cell = grid.GetCell(cell_index)
        if cell.GetNumberOfPoints() != 3:
            raise ValueError(f"Non-triangular cell in {vtu_path}")
        cells.append([cell.GetPointId(k) for k in range(3)])
    triangles = np.asarray(cells, dtype=np.int64)

    pd = grid.GetPointData()
    arrays = {
        pd.GetArrayName(i): vtk_to_numpy(pd.GetArray(i)).copy()
        for i in range(pd.GetNumberOfArrays())
    }
    yield_name = next((name for name in YIELD_ARRAYS if name in arrays), None)
    if yield_name is None:
        raise ValueError(
            f"No yield indicator ({' or '.join(YIELD_ARRAYS)}) in {vtu_path}")
    arrays["rz_h"] = arrays[yield_name]
    missing = [name for name in REQUIRED_ARRAYS if name not in arrays]
    if missing:
        raise ValueError(f"Missing point arrays in {vtu_path}: {missing}")

    if geometry is not None:
        if not np.array_equal(points, geometry["points"]):
            raise ValueError(f"Mesh points changed in series: {vtu_path}")
        if not np.array_equal(triangles, geometry["triangles"]):
            raise ValueError(f"Mesh connectivity changed in series: {vtu_path}")
    return {"points": points, "triangles": triangles, "fields": arrays}


def read_series(pvd_path):
    """Read every entry of a PVD collection, sorted by time."""
    geometry = None
    records = []
    for time, vtu_path in pvd_datasets(pvd_path):
        if not vtu_path.is_file():
            raise FileNotFoundError(vtu_path)
        record = read_vtu(vtu_path, geometry=geometry)
        if geometry is None:
            geometry = {"points": record["points"],
                        "triangles": record["triangles"]}
        records.append({"time": time, **record})
    return records


def record_at(records, time):
    """Return the record at a requested time; the time must be in the series."""
    record = min(records, key=lambda item: abs(item["time"] - time))
    if abs(record["time"] - time) > 1.0e-10:
        raise ValueError(f"Requested time {time} is absent from the series")
    return record


def triangulation(record):
    """Matplotlib triangulation of a record."""
    return mtri.Triangulation(record["points"][:, 0],
                              record["points"][:, 1],
                              record["triangles"])


def max_velocity(record):
    """Nodal maximum of the three-component velocity norm."""
    velocity = np.asarray(record["fields"]["u"], dtype=float)
    return float(np.linalg.norm(velocity, axis=1).max())


def cell_areas(points, triangles):
    """Geometric area of every triangle."""
    vertices = points[triangles]
    vectors = vertices[:, 1:] - vertices[:, :1]
    return 0.5 * np.abs(vectors[:, 0, 0] * vectors[:, 1, 1]
                        - vectors[:, 0, 1] * vectors[:, 1, 0])


def cell_yielded(record):
    """Boolean per triangle: the mean of the yield indicator over its vertices is positive."""
    rz_h = np.asarray(record["fields"]["rz_h"], dtype=float)
    return rz_h[record["triangles"]].mean(axis=1) > 0.0


def fluid_fractions(record):
    """Yielded area fraction (cell rule) and yielded nodal fraction."""
    areas = cell_areas(record["points"], record["triangles"])
    indicator = cell_yielded(record)
    area_fraction = float(np.sum(areas * indicator) / np.sum(areas))
    nodal_fraction = float(np.mean(
        np.asarray(record["fields"]["rz_h"], dtype=float) > 0.0))
    return area_fraction, nodal_fraction
