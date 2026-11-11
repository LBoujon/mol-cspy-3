import io
from pathlib import Path
import numpy as np
import iotbx.cif
import iotbx.reflection_file_reader
import scipy.spatial.distance
from cctbx.xray.structure_factors.manager import managed_calculation_base
from libtbx import adopt_init_args
import logging
from scipy.spatial import ConvexHull
from itertools import product

LOG = logging.getLogger(__name__)

class StructureMatch:
    # Monkey patch the structure factor calculation method to remove the check for metric symmetry.
    managed_calculation_base.__init__ = lambda self, manager, xray_structure, miller_set, algorithm: adopt_init_args(self, locals(), hide=True)

    @staticmethod
    def unit_cell_matrix(cif_file):
        cif_data = iotbx.cif.reader(file_path=cif_file).model()

        for block in cif_data.values():
            a = float(block["_cell_length_a"])
            b = float(block["_cell_length_b"])
            c = float(block["_cell_length_c"])
            alpha = np.radians(float(block["_cell_angle_alpha"]))
            beta = np.radians(float(block["_cell_angle_beta"]))
            gamma = np.radians(float(block["_cell_angle_gamma"]))
            # Compute unit cell matrix
            ax, ay, az = a, 0, 0
            bx, by, bz = b * np.cos(gamma), b * np.sin(gamma), 0
            cx = c * np.cos(beta)
            cy = c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
            cz = np.sqrt(c**2 - cx**2 - cy**2)

            matrix = np.array([
                [ax, bx, cx],
                [ay, by, cy],
                [az, bz, cz]
            ])
            return matrix

    @staticmethod
    def calculate_unit_cell_intersection_volume(A, B, method='analytic'):
        def get_unit_cell_vertices(matrix):
            # Generate all combinations of coordinates (0,0,0), (0,0,1), ..., (1,1,1)
            unit_coords = list(product([0, 1], repeat=3))
            # Transform unit coordinates to actual coordinates using the basis vectors
            vertices = [matrix @ np.array(coord) for coord in unit_coords]
            #print("vertices", vertices)
            return np.array(vertices)

        # Generate vertices for both unit cells
        vertices_A = get_unit_cell_vertices(A)
        #print("vertices_A", vertices_A)
        vertices_B = get_unit_cell_vertices(B)
        #print("vertices_B", vertices_B)

        # Compute the volume of the first unit cell
        volume_A = abs(np.linalg.det(A))
        # Compute the volume of the second unit cell
        volume_B = abs(np.linalg.det(B))
        # Check if either cell has zero volume.
        if volume_A <= 1e-10 or volume_B <= 1e-10:
            return 0.0
        # Analytical method. Use scipy halfspace intersection from scipy
        analytic_result = None
        if method in ['analytic', 'both']:
            try:
                from scipy.spatial import HalfspaceIntersection
                # Get half-spaces for both unit cells
                def get_halfspaces(vertices):
                    hull = ConvexHull(vertices)
                    return hull.equations
                halfspaces_A = get_halfspaces(vertices_A)
                halfspaces_B = get_halfspaces(vertices_B)
                # Combine halfspaces to get intersection of cells A and B
                all_halfspaces = np.vstack([halfspaces_A, halfspaces_B])
                # Find a point inside the intersection (feasible point)
                centroid_A = np.mean(vertices_A, axis=0)
                centroid_B = np.mean(vertices_B, axis=0)
                feasible_point = (centroid_A + centroid_B) / 2
                # Create the half-space intersection
                try:
                    hs_intersection = HalfspaceIntersection(all_halfspaces, feasible_point)
                    intersection_vertices = hs_intersection.intersections
                    hull = ConvexHull(intersection_vertices)
                    analytic_result = hull.volume
                    #print("analytic_result", analytic_result)
                except:
                    analytic_result = None
                    if method == 'analytic':
                        #print("Analytic method failed, using Monte Carlo method instead...")
                        method = 'monte_carlo'
            except ImportError:
                analytic_result = None
                if method == 'analytic':
                    print("HalfspaceIntersection not available, using Monte Carlo method instead")
                    method = 'monte_carlo'
        # Monte Carlo method
        monte_carlo_result = None
        if method in ['monte_carlo', 'both'] or (method == 'analytic' and analytic_result is None):
            # Find the bounding box containing both unit cells
            min_coords = np.min(np.vstack([vertices_A, vertices_B]), axis=0)
            max_coords = np.max(np.vstack([vertices_A, vertices_B]), axis=0)
            # Inverse matrices for point-in-cell tests
            A_inv = np.linalg.inv(A)
            B_inv = np.linalg.inv(B)
            def point_in_unit_cell(point, M_inv):
                # Transform point to unit cell coordinates
                unit_coords = M_inv @ point
                # Check if coordinates are within [0,1]^3
                return np.all(unit_coords >= -1e-10) and np.all(unit_coords <= 1 + 1e-10)
            # Monte Carlo integration
            num_samples = 50000
            count_in_intersection = 0
            for _ in range(num_samples):
                # Generate random point in the bounding box
                random_point = min_coords + np.random.random(3) * (max_coords - min_coords)
                # Check if point is in both unit cells
                if point_in_unit_cell(random_point, A_inv) and point_in_unit_cell(random_point, B_inv):
                    count_in_intersection += 1
            # Calculate volume ratio and multiply by bounding box volume
            bounding_box_volume = np.prod(max_coords - min_coords)
            monte_carlo_result = (count_in_intersection / num_samples) * bounding_box_volume
        # Return results based on requested method
        larger_volume = max(volume_A, volume_B)
        if method == 'both':
            return {'analytic': analytic_result/larger_volume, 'monte_carlo': monte_carlo_result/larger_volume}
        elif method == 'analytic':
            return analytic_result/larger_volume if analytic_result is not None else monte_carlo_result/larger_volume
        else:  # monte_carlo
            return monte_carlo_result/larger_volume

    @staticmethod
    def structure_comparison(sf1, sf2, reference_cif, comparison_cif):
        """Computes: 1. the cosine distance between HKLs and 2. the volume intersection between unit cells."""
        # Compute HKL similarity
        hkl_cos_d = scipy.spatial.distance.cosine(*[i.data() for i in sf1.common_sets(sf2)])
        hkl_similarity = 1 - hkl_cos_d
        #print("hkl_similarity", hkl_similarity)
        # Compute intersecting volume
        A = StructureMatch.unit_cell_matrix(reference_cif)
        B = StructureMatch.unit_cell_matrix(comparison_cif)
        volume_intersection_result = StructureMatch.calculate_unit_cell_intersection_volume(A, B, method='analytic')
        volume_difference = 1 - volume_intersection_result
        #print("volume_intersection_result", volume_intersection_result)
        if volume_intersection_result is None:  # Both mathods failed
            print("Warning: Intersection volume could not be calculated. Setting to 0.0")
            volume_intersection_result = 0.0  # Default to 0.0 to avoid errors
        hkl_and_volume_similarity = hkl_similarity * volume_intersection_result
        #print("hkl_and_volume_similarity", hkl_and_volume_similarity)
        hkl_and_volume_distance = 1 - hkl_and_volume_similarity
        #print("hkl_and_volume_distance", hkl_and_volume_distance)

        return hkl_and_volume_distance, hkl_cos_d, volume_difference

    @staticmethod
    def compare_cif_to_hkl(reference_hkl_file, reference_cif_file, comparison_cif_file, resolution_limit=(999, 1)):
        reference = {}
        with open(reference_cif_file, 'r') as f:
            with io.StringIO() as tmp:
                f.seek(0)
                tmp.write(f.read())
                f.seek(0)
                if '_atom_site_label' not in f.read():
                    tmp.write('''
loop_
  _atom_site_label
  _atom_site_type_symbol
  _atom_site_fract_x
  _atom_site_fract_y
  _atom_site_fract_z
  _atom_site_U_iso_or_equiv
  O O 0.0 0.0 0.0 1
''')
                tmp.seek(0)
                reference['name'], reference['structure'] = iotbx.cif.reader(file_object=tmp).build_crystal_structures().popitem()

        reference['reflections'] = (iotbx.reflection_file_reader
            .any_reflection_file(str(reference_hkl_file) + '=hklf4')
            .as_miller_arrays(reference['structure'])[0]
            .as_amplitude_array().resolution_filter(*resolution_limit))
        comparison = {}
        comparison["name"], comparison["structure"] = (
            iotbx.cif.reader(str(comparison_cif_file)).build_crystal_structures().popitem()
        )

        is_similar = reference['reflections'].is_similar_symmetry(comparison['structure'], absolute_angle_tolerance=90, absolute_length_tolerance=100)
        is_similar = True  # Force comparison

        if is_similar:
            comparison['reflections'] = reference['reflections'].structure_factors_from_scatterers(comparison['structure']).f_calc().as_amplitude_array()
            distance, hkl_cos_d, volume_difference = StructureMatch.structure_comparison(reference['reflections'], comparison['reflections'], reference_cif_file, comparison_cif_file)
            return distance, hkl_cos_d, volume_difference

        return None, None, None

    @staticmethod
    def process_all_references(ref_list_file, comparison_cif_file):
        best_reference = None
        min_total_distance = float('inf')

        with open(ref_list_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue  # Skip invalid lines
                reference_cif_file, reference_hkl_file = parts[0], parts[1]
                #print("reference_cif_file", reference_cif_file)
                #print("reference_hkl_file", reference_hkl_file)
                LOG.debug("reference_cif_file", reference_cif_file)

                if Path(reference_cif_file).exists() and Path(reference_hkl_file).exists():
                    distance, hkl_cos_d, volume_difference = StructureMatch.compare_cif_to_hkl(reference_hkl_file, reference_cif_file, comparison_cif_file)
                    #print("distance", distance)
                    if distance is not None and distance < min_total_distance:
                        min_total_distance = distance
                        best_reference = reference_cif_file
                        least_hkl_distance = hkl_cos_d
                        least_volume_distance = volume_difference
        #print("Best Reference CIF File:", best_reference)
        #print("Minimum Cosine Distance:", min_total_distance)
        return best_reference, min_total_distance, least_hkl_distance, least_volume_distance


