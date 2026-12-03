"""Table-referenced geometry for a fixed-dimension Duplo model."""

from dataclasses import dataclass

import numpy as np

from grasp_vision.table_geometry import table_basis


@dataclass(frozen=True)
class DuploTablePose:
    """Resolved Duplo model and top-down grasp geometry in the base frame."""

    center: np.ndarray
    rotation: np.ndarray
    grasp_center: np.ndarray
    grasp_rotation: np.ndarray
    placement: str
    observed_height: float
    vertical_dimension: float


def dominant_plane_table_angle(
    points,
    table_normal,
    distance_threshold: float = 0.0025,
    max_trials: int = 120,
):
    """Return the dominant surface angle to the table normal and its ratio."""
    samples = np.asarray(points, dtype=np.float64)
    samples = samples[np.isfinite(samples).all(axis=1)]
    normal = np.asarray(table_normal, dtype=np.float64)
    normal_norm = float(np.linalg.norm(normal))
    if len(samples) < 3 or normal_norm < 1e-9:
        return None
    normal /= normal_norm

    rng = np.random.default_rng(17)
    best_inliers = None
    best_count = 0
    for _ in range(max_trials):
        indices = rng.choice(len(samples), size=3, replace=False)
        first, second, third = samples[indices]
        candidate = np.cross(second - first, third - first)
        candidate_norm = float(np.linalg.norm(candidate))
        if candidate_norm < 1e-9:
            continue
        candidate /= candidate_norm
        distances = np.abs((samples - first) @ candidate)
        inliers = distances <= distance_threshold
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 3:
        return None
    plane_points = samples[best_inliers]
    covariance = np.cov(
        plane_points - np.mean(plane_points, axis=0), rowvar=False
    )
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    plane_normal = eigenvectors[:, int(np.argmin(eigenvalues))]
    cosine = abs(float(np.clip(
        np.dot(plane_normal, normal), -1.0, 1.0
    )))
    angle_degrees = float(np.degrees(np.arccos(cosine)))
    return angle_degrees, best_count / len(samples)


def is_canonical_surface_angle(
    angle_degrees: float, tolerance_degrees: float
) -> bool:
    """Accept surfaces parallel or perpendicular to the table normal."""
    return min(angle_degrees, abs(90.0 - angle_degrees)) <= tolerance_degrees


def canonical_surface_angle_error(angle_degrees: float) -> float:
    """Return distance in degrees from a parallel/perpendicular surface."""
    return min(abs(float(angle_degrees)), abs(90.0 - float(angle_degrees)))


def pca_surface_table_angle(points, table_normal):
    """Return the full-cloud PCA surface-normal angle to the table normal."""
    samples = np.asarray(points, dtype=np.float64)
    samples = samples[np.isfinite(samples).all(axis=1)]
    normal = np.asarray(table_normal, dtype=np.float64)
    normal_norm = float(np.linalg.norm(normal))
    if len(samples) < 3 or normal_norm < 1e-9:
        return None
    covariance = np.cov(samples - np.mean(samples, axis=0), rowvar=False)
    if not np.isfinite(covariance).all():
        return None
    _, eigenvectors = np.linalg.eigh(covariance)
    surface_normal = eigenvectors[:, 0]
    cosine = abs(float(np.clip(
        np.dot(surface_normal, normal / normal_norm), -1.0, 1.0
    )))
    return float(np.degrees(np.arccos(cosine)))


def orient_normal_toward_camera(normal, surface_center, camera_position):
    """Orient a normal toward a camera expressed in the same frame."""
    result = np.asarray(normal, dtype=np.float64).copy()
    view = (
        np.asarray(camera_position, dtype=np.float64)
        - np.asarray(surface_center, dtype=np.float64)
    )
    if result.shape != (3,) or view.shape != (3,):
        return None
    normal_norm = float(np.linalg.norm(result))
    view_norm = float(np.linalg.norm(view))
    if (normal_norm < 1e-9 or view_norm < 1e-9
            or not np.isfinite(result).all() or not np.isfinite(view).all()):
        return None
    result /= normal_norm
    if np.dot(result, view) < 0.0:
        result = -result
    return result


def visible_surface_box_center(
    points, rotation, thickness: float, surface_percentile: float = 90.0
):
    """Estimate a box center from its camera-facing surface and known depth."""
    samples = np.asarray(points, dtype=np.float64)
    samples = samples[np.isfinite(samples).all(axis=1)]
    model_rotation = np.asarray(rotation, dtype=np.float64)
    if (len(samples) < 3 or model_rotation.shape != (3, 3)
            or not np.isfinite(model_rotation).all()
            or not np.isfinite(thickness) or thickness <= 0.0
            or not 50.0 < surface_percentile < 100.0):
        return None
    orthogonal = np.allclose(
        model_rotation.T @ model_rotation, np.eye(3), atol=1e-5
    )
    if (not orthogonal
            or not np.isclose(np.linalg.det(model_rotation), 1.0, atol=1e-5)):
        return None
    local = samples @ model_rotation
    planar_bounds = np.percentile(local[:, :2], [2.0, 98.0], axis=0)
    planar_center = np.mean(planar_bounds, axis=0)
    visible_surface = float(np.percentile(local[:, 2], surface_percentile))
    local_center = np.array([
        planar_center[0], planar_center[1], visible_surface - thickness * 0.5
    ])
    return model_rotation @ local_center


def _planar_rectangle(points_xy: np.ndarray):
    """Estimate robust center and principal rectangle axes in table XY."""
    # A vertical side produces many 3D samples at almost identical XY. Collapse
    # those samples into 1.5 mm cells so it cannot bias the planar yaw merely
    # because it contains more depth pixels than the top face.
    grid = np.round(points_xy / 0.0015).astype(np.int64)
    _, unique_indices = np.unique(grid, axis=0, return_index=True)
    planar_samples = points_xy[unique_indices]
    center = np.mean(planar_samples, axis=0)
    covariance = np.cov(planar_samples - center, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    major = eigenvectors[:, int(np.argmax(eigenvalues))]
    dominant_component = int(np.argmax(np.abs(major)))
    if major[dominant_component] < 0.0:
        major = -major
    minor = np.array([-major[1], major[0]])

    centered = points_xy - center
    major_projection = centered @ major
    minor_projection = centered @ minor
    major_bounds = np.percentile(major_projection, [2.0, 98.0])
    minor_bounds = np.percentile(minor_projection, [2.0, 98.0])
    rectangle_center = (
        center
        + major * float(np.mean(major_bounds))
        + minor * float(np.mean(minor_bounds))
    )
    return rectangle_center, major, minor


def classify_duplo_placement(
    observed_height: float,
    dimensions: np.ndarray,
    tolerance: float,
    ambiguity_margin: float = 0.002
):
    """Return the model-axis index vertical to the table and its label."""
    differences = np.abs(dimensions - observed_height)
    vertical_index = int(np.argmin(differences))
    if float(differences[vertical_index]) > tolerance:
        return None
    ordered = np.sort(differences)
    if len(ordered) > 1 and ordered[1] - ordered[0] < ambiguity_margin:
        return None
    labels = {0: 'end', 1: 'side', 2: 'flat'}
    return vertical_index, labels[vertical_index]


def estimate_duplo_table_pose(
    points_base: np.ndarray,
    table_normal: np.ndarray,
    table_height: float,
    dimensions,
    height_tolerance: float,
    height_ambiguity_margin: float = 0.002,
    diagnostics=None,
):
    """Estimate fixed model axes without fitting roll/pitch to visible sides."""
    if diagnostics is not None:
        diagnostics.clear()
    points = np.asarray(points_base, dtype=np.float64)
    dimensions = np.asarray(dimensions, dtype=np.float64)
    if len(points) < 3 or dimensions.shape != (3,):
        return None

    normal = np.asarray(table_normal, dtype=np.float64)
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm < 1e-9:
        return None
    normal /= normal_norm
    if normal[2] < 0.0:
        normal = -normal

    table_rotation = table_basis(normal)
    table_origin = np.array([0.0, 0.0, float(table_height)])
    points_table = (points - table_origin) @ table_rotation
    finite = np.isfinite(points_table).all(axis=1)
    points_table = points_table[finite]
    if len(points_table) < 3:
        return None

    # The upper percentile represents the visible top surface even when the
    # oblique camera also sees a vertical side extending down to the table.
    observed_height = float(np.percentile(points_table[:, 2], 90.0))
    if diagnostics is not None:
        diagnostics['observed_height'] = observed_height
    placement = classify_duplo_placement(
        observed_height,
        dimensions,
        height_tolerance,
        height_ambiguity_margin
    )
    if placement is None:
        if diagnostics is not None:
            diagnostics['placement'] = None
        return None
    vertical_index, placement_name = placement
    if diagnostics is not None:
        diagnostics['placement'] = placement_name
        diagnostics['vertical_index'] = vertical_index

    rectangle_center, major_2d, _ = _planar_rectangle(points_table[:, :2])
    major_base = table_rotation[:, :2] @ major_2d
    major_base /= np.linalg.norm(major_base)

    horizontal_indices = [
        index for index in range(3) if index != vertical_index
    ]
    major_model_index = max(
        horizontal_indices, key=lambda index: dimensions[index]
    )
    minor_model_index = min(
        horizontal_indices, key=lambda index: dimensions[index]
    )

    model_rotation = np.zeros((3, 3), dtype=np.float64)
    model_rotation[:, vertical_index] = normal
    model_rotation[:, major_model_index] = major_base
    minor_base = np.cross(normal, major_base)
    minor_base /= np.linalg.norm(minor_base)
    model_rotation[:, minor_model_index] = minor_base
    if np.linalg.det(model_rotation) < 0.0:
        model_rotation[:, minor_model_index] *= -1.0

    contact_center = (
        table_origin
        + table_rotation[:, 0] * rectangle_center[0]
        + table_rotation[:, 1] * rectangle_center[1]
    )
    vertical_dimension = float(dimensions[vertical_index])
    object_center = contact_center + normal * (vertical_dimension * 0.5)

    # Preserve the old flat-placement grasp depth: 3/4 of object height above
    # the contact plane.  This keeps the user's measured Z calibration valid.
    grasp_center = contact_center + normal * (vertical_dimension * 0.75)
    grasp_x = model_rotation[:, minor_model_index]
    grasp_z = -normal
    grasp_y = np.cross(grasp_z, grasp_x)
    grasp_y /= np.linalg.norm(grasp_y)
    grasp_x = np.cross(grasp_y, grasp_z)
    grasp_rotation = np.column_stack((grasp_x, grasp_y, grasp_z))

    return DuploTablePose(
        center=object_center,
        rotation=model_rotation,
        grasp_center=grasp_center,
        grasp_rotation=grasp_rotation,
        placement=placement_name,
        observed_height=observed_height,
        vertical_dimension=vertical_dimension,
    )
