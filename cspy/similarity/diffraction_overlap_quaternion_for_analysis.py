import numpy as np
import iotbx.cif
import iotbx.reflection_file_reader
import io
from scipy.optimize import minimize
from cctbx import miller
import cctbx.array_family.flex as flex

# GLOBAL PARAMETERS
INTENSITY_THRESHOLD = 0.00001
MAX_REFLECTIONS = 100
CUTOFF_SIGMA = 3.0
PREVIOUS_QUATERNION = None
# RECIPROCAL MATRIX
def reciprocal_lattice_matrix(unit_cell):
    a, b, c, alpha, beta, gamma = unit_cell.parameters()
    alpha, beta, gamma = np.radians([alpha, beta, gamma])

    G = np.array([
        [a*a, a*b*np.cos(gamma), a*c*np.cos(beta)],
        [a*b*np.cos(gamma), b*b, b*c*np.cos(alpha)],
        [a*c*np.cos(beta), b*c*np.cos(alpha), c*c]
    ])

    G_star = np.linalg.inv(G)
    return np.linalg.cholesky(G_star).T

def read_cif_safe(cif_file):
    with open(cif_file, 'r') as f:
        content = f.read()
    
    with io.StringIO() as tmp:
        tmp.write(content)
        if '_atom_site_label' not in content:
            tmp.write('\nloop_\n _atom_site_label\n _atom_site_type_symbol\n '
                      '_atom_site_fract_x\n _atom_site_fract_y\n _atom_site_fract_z\n '
                      '_atom_site_U_iso_or_equiv\n O O 0.0 0.0 0.0 1\n')
        tmp.seek(0)
        structures = iotbx.cif.reader(file_object=tmp).build_crystal_structures()
        name, structure = list(structures.items())[0]
    return structure

# FILTER REFLECTIONS
def filter_reflections(hkl, I):
    if len(I) == 0:
        return hkl, I

    I_norm = I / np.max(I)
    mask = I_norm > INTENSITY_THRESHOLD
    hkl, I = hkl[mask], I[mask]

    if len(I) > MAX_REFLECTIONS:
        idx = np.argsort(I)[-MAX_REFLECTIONS:]
        hkl, I = hkl[idx], I[idx]

    return hkl, I

# HKL to q
def compute_q(structure, hkl, I):
    B = reciprocal_lattice_matrix(structure.unit_cell())
    q = np.dot(hkl, B)
    
    if len(I) > 0 and np.max(I) > 0:
        I = I / np.max(I)
    return q, I

# EULER ROTATION (coarse search)
def rotation_matrix(a, b, g):
    ca, cb, cg = np.cos(a), np.cos(b), np.cos(g)
    sa, sb, sg = np.sin(a), np.sin(b), np.sin(g)

    Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]])
    Ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    Rx = np.array([[1, 0, 0], [0, cg, -sg], [0, sg, cg]])

    return Rz @ Ry @ Rx

# QUATERNION ROTATION
def quaternion_to_matrix(q):
    q = q / np.linalg.norm(q)
    w, x, y, z = q

    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)]
    ])

# OVERLAP (memory-efficient)
def rms_q_difference(ref_q, rotated_trial_q):
    """
    RMS distance between corresponding q-points.
    """
    diff = ref_q - rotated_trial_q
    return np.sqrt(np.mean(np.sum(diff**2, axis=1)))


def intensity_difference(ref_I, trial_I):
    """
    RMS difference between normalized intensity vectors.
    """
    ref_I = ref_I / np.max(ref_I)
    trial_I = trial_I / np.max(trial_I)

    return np.sqrt(np.mean((ref_I - trial_I)**2))


def quaternion_angle_difference(q1, q2):
    """
    Angular difference (degrees) between two quaternions.
    Useful for comparing consecutive MC steps.
    """
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)

    dot = np.abs(np.dot(q1, q2))
    dot = np.clip(dot, -1.0, 1.0)

    return np.degrees(2.0 * np.arccos(dot))
def compute_overlap(ref_q, ref_I, trial_q, trial_I, sigma):
    cutoff2 = (CUTOFF_SIGMA * sigma)**2
    total = 0.0

    for i in range(len(ref_q)):
        diff = trial_q - ref_q[i]
        dist2 = np.sum(diff**2, axis=1)

        mask = dist2 < cutoff2
        if not np.any(mask):
            continue

        weights = ref_I[i] * trial_I[mask]
        total += np.sum(weights * np.exp(-dist2[mask] / (4 * sigma**2)))

    return total

# NORMALIZED OVERLAP
def normalized_overlap(ref_q, ref_I, trial_q, trial_I, sigma, S_rr, S_tt):
    S_rt = compute_overlap(ref_q, ref_I, trial_q, trial_I, sigma)
    denom = np.sqrt(S_rr * S_tt)
    return S_rt / denom if denom > 0 else 0.0
def overlap_with_given_quaternion(
        ref_q,
        ref_I,
        trial_q,
        trial_I,
        q,
        sigma=0.2):

    R = quaternion_to_matrix(q)
    rotated_trial_q = trial_q @ R.T

    S_rr = compute_overlap(
        ref_q,
        ref_I,
        ref_q,
        ref_I,
        sigma
    )

    S_tt = compute_overlap(
        trial_q,
        trial_I,
        trial_q,
        trial_I,
        sigma
    )

    return normalized_overlap(
        ref_q,
        ref_I,
        rotated_trial_q,
        trial_I,
        sigma,
        S_rr,
        S_tt
    )

# FIND BEST OVERLAP
def find_best_overlap(ref_q, ref_I, trial_q, trial_I):
    global PREVIOUS_QUATERNION
    sigma_coarse = 1.0
    sigma_fine = 0.05 

    S_rr_coarse = compute_overlap(ref_q, ref_I, ref_q, ref_I, sigma_coarse)
    S_tt_coarse = compute_overlap(trial_q, trial_I, trial_q, trial_I, sigma_coarse)

    # --- coarse search (unchanged) ---
    best_score = -np.inf
    best_angles = (0, 0, 0)
    angles = np.linspace(0, 2*np.pi, 10)

    for a in angles:
        for b in angles:
            for g in angles:
                R = rotation_matrix(a, b, g)
                rotated = trial_q @ R.T
                
                score = normalized_overlap(ref_q, ref_I, rotated, trial_I, 
                                           sigma_coarse, S_rr_coarse, S_tt_coarse)
                if score > best_score:
                    best_score = score
                    best_angles = (a, b, g)

    # --- convert Euler to quaternion ---
    a, b, g = best_angles
    qw = np.cos(a/2)*np.cos(b/2)*np.cos(g/2) + np.sin(a/2)*np.sin(b/2)*np.sin(g/2)
    qx = np.sin(a/2)*np.cos(b/2)*np.cos(g/2) - np.cos(a/2)*np.sin(b/2)*np.sin(g/2)
    qy = np.cos(a/2)*np.sin(b/2)*np.cos(g/2) + np.sin(a/2)*np.cos(b/2)*np.sin(g/2)
    qz = np.cos(a/2)*np.cos(b/2)*np.sin(g/2) - np.sin(a/2)*np.sin(b/2)*np.cos(g/2)

    q0 = np.array([qw, qx, qy, qz])

    # --- fine stage ---
    S_rr_fine = compute_overlap(ref_q, ref_I, ref_q, ref_I, sigma_fine)
    S_tt_fine = compute_overlap(trial_q, trial_I, trial_q, trial_I, sigma_fine)
    overlap_prev_q = None

    if PREVIOUS_QUATERNION is not None:
        overlap_prev_q = overlap_with_given_quaternion(
        ref_q,
        ref_I,
        trial_q,
        trial_I,
        PREVIOUS_QUATERNION,
        sigma=sigma_fine
    )

    def objective(q):
        q = q / np.linalg.norm(q)
        R = quaternion_to_matrix(q)
        rotated = trial_q @ R.T

        return -normalized_overlap(ref_q, ref_I, rotated, trial_I, 
                                   sigma_fine, S_rr_fine, S_tt_fine)

    result = minimize(objective, q0, method='L-BFGS-B')
    best_q = result.x / np.linalg.norm(result.x)

    PREVIOUS_QUATERNION = best_q.copy()

    R_best = quaternion_to_matrix(best_q)
    rotated_trial_q = trial_q @ R_best.T

    best_overlap = -result.fun

    dq = rms_q_difference(ref_q, rotated_trial_q)

    di = intensity_difference(ref_I, trial_I)

    return {
    "overlap": best_overlap,
    "overlap_prev_q": overlap_prev_q,
    "quaternion": best_q,
    "dq": dq,
    "di": di
}

# MAIN API FUNCTION
def compute_diffraction_overlap(reference_hkl_file, reference_cif_file, comparison_cif_file):
    ref_structure = read_cif_safe(reference_cif_file)
    trial_structure = read_cif_safe(comparison_cif_file)

    ref_file = iotbx.reflection_file_reader.any_reflection_file(str(reference_hkl_file) + '=hklf4')
    ref_miller = ref_file.as_miller_arrays(ref_structure)[0].as_intensity_array()
    
    ref_hkl = np.array(ref_miller.indices())
    ref_I_raw = np.array(ref_miller.data())

    ref_hkl_filt, ref_I_filt = filter_reflections(ref_hkl, ref_I_raw)

    hkl_as_tuples = [tuple(map(int, hkl)) for hkl in ref_hkl_filt]
    miller_indices = flex.miller_index(hkl_as_tuples)

    shared_miller_set = miller.set(
        crystal_symmetry=ref_structure.crystal_symmetry(),
        indices=miller_indices,
        anomalous_flag=False
    )
    
    trial_miller = shared_miller_set.structure_factors_from_scatterers(trial_structure).f_calc().as_intensity_array()
    trial_I_raw = np.array(trial_miller.data())
    trial_hkl_filt = np.array(trial_miller.indices()) 

    ref_q, ref_I = compute_q(ref_structure, ref_hkl_filt, ref_I_filt)
    trial_q, trial_I = compute_q(trial_structure, trial_hkl_filt, trial_I_raw)
    
    result = find_best_overlap(
    ref_q,
    ref_I,
    trial_q,
    trial_I
)

    return result


