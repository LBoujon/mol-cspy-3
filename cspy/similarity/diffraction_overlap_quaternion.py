import numpy as np
import iotbx.cif
import iotbx.reflection_file_reader
import io
from scipy.optimize import minimize, linear_sum_assignment
from cctbx import miller
import cctbx.array_family.flex as flex

# GLOBAL PARAMETERS
INTENSITY_THRESHOLD = 0.00001
NUM_REFLECTIONS = 100
HKL_MAX = 6 # HKL from -12 to 12
CUTOFF_SIGMA = 1 # Where you stop evaluating the Gaussians
PREVIOUS_QUATERNION = None
SIGMA_Q = 0.05 # width of Gaussian (How fuzzy each diffraction peak is)
SIGMA_I = 3

def reset_overlap_cache():
    global PREVIOUS_QUATERNION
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
    if len(I) > NUM_REFLECTIONS:
        idx = np.argsort(I)[-NUM_REFLECTIONS:]
        hkl, I = hkl[idx], I[idx]

    return hkl, I
    
def generate_trial_reflections(structure):
    """
    Calculate structure factors for all Miller indices
    from -HKL_MAX to HKL_MAX.
    """

    indices = []

    for h in range(-HKL_MAX, HKL_MAX + 1):
        for k in range(-HKL_MAX, HKL_MAX + 1):
            for l in range(-HKL_MAX, HKL_MAX + 1):

                if h == 0 and k == 0 and l == 0:
                    continue

                indices.append((h, k, l))

    miller_indices = flex.miller_index(indices)

    miller_set = miller.set(
        crystal_symmetry=structure.crystal_symmetry(),
        indices=miller_indices,
        anomalous_flag=False
    )

    trial_array = (
        miller_set
        .structure_factors_from_scatterers(structure)
        .f_calc()
        .as_intensity_array()
    )

    hkl = np.array(trial_array.indices())
    I = np.array(trial_array.data())
    if len(I) == 0:
        return hkl, I

    return hkl, I

# HKL to q
def compute_reciprocal_vectors(structure, hkl, I):
    B = reciprocal_lattice_matrix(structure.unit_cell())
    q_vectors = np.dot(hkl, B.T)  # or q_vectors = np.dot(hkl, B)??
    
    return q_vectors, I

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
    q = q / np.linalg.norm(q) # norm computes the length (magnitude) of a vector = sqrt(w**2 + x**2 + y**2 + z**2)
    w, x, y, z = q

    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)]
    ])

# OVERLAP
def compute_overlap(ref_q_vectors, ref_I, trial_q_vectors, trial_I, sigma):

    cutoff2 = (CUTOFF_SIGMA * sigma) ** 2
    total = 0.0

    for i in range(len(ref_q_vectors)):

        diff = trial_q_vectors - ref_q_vectors[i]
        dist2 = np.sum(diff**2, axis=1) # np.sum means sum across each row (x, y, z of each simulated peak)

        mask = dist2 < cutoff2

        if not np.any(mask):
            continue

        gaussian_q = np.exp(-dist2[mask] / (4 * sigma**2))
        intensity_penalty = np.exp(-((ref_I[i] - trial_I[mask])**2) /(2 * SIGMA_I**2)) #As deltaI increases, the penalty increases.
        weights = ref_I[i] * trial_I[mask]
        total += np.sum(weights * gaussian_q * intensity_penalty)

    return total

# NORMALIZED OVERLAP
def normalized_overlap(ref_q_vectors, ref_I, trial_q_vectors, trial_I, sigma, S_rr, S_tt):
    S_rt = compute_overlap(ref_q_vectors, ref_I, trial_q_vectors, trial_I, sigma)
    denom = np.sqrt(S_rr * S_tt)
    return S_rt / denom if denom > 0 else 0.0

# FIND BEST OVERLAP
def find_best_overlap(ref_q_vectors, ref_I, trial_q_vectors, trial_I, previous_q=None, reuse_quaternion=False):
    sigma_coarse = 40.0 * SIGMA_Q
    sigma_fine = SIGMA_Q

    S_rr_coarse = compute_overlap(ref_q_vectors, ref_I, ref_q_vectors, ref_I, sigma_coarse)
    S_tt_coarse = compute_overlap(trial_q_vectors, trial_I, trial_q_vectors, trial_I, sigma_coarse)

    # --- coarse search ---
    # Reuse previous quaternion
    if reuse_quaternion and previous_q is not None:
        initial_quaternion = previous_q / np.linalg.norm(previous_q)
    # Full Euler search
    else:
        best_score = -np.inf  # the first "best_score" is -infinity
        best_angles = (0, 0, 0)
        angles = np.linspace(0, 2*np.pi, 12)

        for a in angles:
            for b in angles:
                for g in angles:
                    R = rotation_matrix(a, b, g)
                    rotated = trial_q_vectors @ R.T
                    score = normalized_overlap(ref_q_vectors, ref_I, rotated, trial_I, sigma_coarse, S_rr_coarse, S_tt_coarse)
                    if score > best_score:
                        best_score = score
                        best_angles = (a, b, g)

        # --- convert Euler to quaternion ---
        a, b, g = best_angles
        cy = np.cos(a/2)
        sy = np.sin(a/2)

        cp = np.cos(b/2)
        sp = np.sin(b/2)

        cr = np.cos(g/2)
        sr = np.sin(g/2)

        qw = cr*cp*cy + sr*sp*sy
        qx = sr*cp*cy - cr*sp*sy
        qy = cr*sp*cy + sr*cp*sy
        qz = cr*cp*sy - sr*sp*cy

        initial_quaternion = np.array([qw,qx,qy,qz])

    # --- fine stage ---
    S_rr_fine = compute_overlap(ref_q_vectors, ref_I, ref_q_vectors, ref_I, sigma_fine)
    S_tt_fine = compute_overlap(trial_q_vectors, trial_I, trial_q_vectors, trial_I, sigma_fine)

    def objective(q):
        q = q / np.linalg.norm(q) # norm computes the length (magnitude) of a vector = sqrt(w**2 + x**2 + y**2 + z**2)
        R = quaternion_to_matrix(q)
        rotated = trial_q_vectors @ R.T

        return -normalized_overlap(ref_q_vectors, ref_I, rotated, trial_I, sigma_fine, S_rr_fine, S_tt_fine)

    result = minimize(objective, initial_quaternion, method='Powell') # L-BFGS-B

    best_quaternion = result.x / np.linalg.norm(result.x)
    return {"overlap": -result.fun, "quaternion": best_quaternion}

def match_reflections(ref_q_vectors, ref_I, trial_q_vectors, trial_I, quaternion, sigma):

    R = quaternion_to_matrix(quaternion)
    rotated_trial_q_vectors = trial_q_vectors @ R.T

    cutoff2 = (CUTOFF_SIGMA * sigma) ** 2

    n_ref = len(ref_q_vectors)
    n_trial = len(rotated_trial_q_vectors)

    # Large cost for impossible matches
    BIG = 1e6

    cost = np.full((n_ref, n_trial), BIG)

    for i in range(n_ref):

        diff = rotated_trial_q_vectors - ref_q_vectors[i]
        dist2 = np.sum(diff**2, axis=1)

        mask = dist2 < cutoff2

        if np.any(mask):
            cost[i, mask] = dist2[mask]

    row_ind, col_ind = linear_sum_assignment(cost)

    matched_ref_idx = []
    matched_trial_idx = []

    for r, c in zip(row_ind, col_ind):

        if cost[r, c] < BIG:
            matched_ref_idx.append(r)
            matched_trial_idx.append(c)

    return matched_ref_idx, matched_trial_idx, rotated_trial_q_vectors


def renormalize_matched_intensities(ref_I, trial_I, matched_ref_idx, matched_trial_idx):

    ref_I_matched = ref_I[matched_ref_idx].copy()
    trial_I_matched = trial_I[matched_trial_idx].copy()

    #if len(ref_I_matched) > 0:
    #    ref_I_matched /= np.max(ref_I_matched)

    if len(trial_I_matched) > 0:
        trial_I_matched /= np.max(trial_I_matched)

    return ref_I_matched, trial_I_matched

# MAIN API FUNCTION
def compute_diffraction_overlap(reference_hkl_file, reference_cif_file, comparison_cif_file, previous_q=None, reuse_quaternion=False):
    ref_structure = read_cif_safe(reference_cif_file)
    trial_structure = read_cif_safe(comparison_cif_file)

    ref_file = iotbx.reflection_file_reader.any_reflection_file(str(reference_hkl_file) + '=hklf4')
    ref_miller = ref_file.as_miller_arrays(ref_structure)[0].as_intensity_array()
    
    ref_hkl = np.array(ref_miller.indices())
    ref_I_raw = np.array(ref_miller.data())

    ref_hkl_filt, ref_I_filt = filter_reflections(ref_hkl, ref_I_raw)
    ref_q_vectors, ref_I = compute_reciprocal_vectors(ref_structure, ref_hkl_filt, ref_I_filt)
    if len(ref_I) > 0 and np.max(ref_I) > 0:
        ref_I = ref_I / np.max(ref_I)

    trial_hkl, trial_I_raw = generate_trial_reflections(trial_structure)

    trial_q_vectors, trial_I = compute_reciprocal_vectors(trial_structure, trial_hkl, trial_I_raw)
    if len(trial_I) > 0 and np.max(trial_I) > 0:
        trial_I = trial_I / np.max(trial_I)

    result = find_best_overlap(ref_q_vectors, ref_I, trial_q_vectors, trial_I, previous_q=previous_q, reuse_quaternion=reuse_quaternion)
    
    # Rotate trial using optimal quaternion
    R = quaternion_to_matrix(result["quaternion"])
    rotated_trial_q_vectors = trial_q_vectors @ R.T

    # (Optional diagnostics only — NOT used for scoring)
    matched_ref_idx, matched_trial_idx, _ = match_reflections(ref_q_vectors, ref_I, trial_q_vectors, trial_I, result["quaternion"], sigma=SIGMA_Q)
    # Safeguard: no reflections matched
    if len(matched_ref_idx) == 0:
        result["overlap"] = 0.0
        result["matched_reflections"] = (matched_ref_idx, matched_trial_idx)
        return result

    ref_I_match, trial_I_match = renormalize_matched_intensities(ref_I, trial_I, matched_ref_idx, matched_trial_idx)

    matched_ref_q_vectors = ref_q_vectors[matched_ref_idx]
    matched_trial_q_vectors = rotated_trial_q_vectors[matched_trial_idx]

    S_rr_match = compute_overlap(matched_ref_q_vectors, ref_I_match, matched_ref_q_vectors, ref_I_match, SIGMA_Q)
    S_tt_match = compute_overlap(matched_trial_q_vectors, trial_I_match, matched_trial_q_vectors, trial_I_match, SIGMA_Q)
    matched_overlap = normalized_overlap(matched_ref_q_vectors, ref_I_match, matched_trial_q_vectors, trial_I_match, SIGMA_Q, S_rr_match, S_tt_match)
    result["n_matched"] = len(matched_ref_idx)

    result["overlap"] = matched_overlap
    result["matched_reflections"] = (matched_ref_idx, matched_trial_idx)
    return result

