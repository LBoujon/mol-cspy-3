import warnings

warnings.filterwarnings(
    "ignore",
    message="Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD detected.*",
    category=UserWarning,
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message="DataFrame.applymap has been deprecated.*",
)
from cspy.configuration import CONFIG, CspyConfiguration
from mpi4py import MPI
import argparse
from cspy.distributed import QuasiRandomCSP
from cspy.cspympi import MCSAWorker
from cspy import Crystal
import logging
from cspy.apps.dma import generate_combined_name
from cspy.distributed import MCSA
from cspy.util.path import Path
from cspy.chem import Molecule
from rdkit import Chem
from rdkit.Chem import AllChem
import subprocess
from cspy.cspympi.mcsa_tasks import predict_shifts
import numpy as np
from pathlib import Path
from cspy.apps.setup_app import CspyApp, AppHeader
import sys

config = CspyConfiguration()
LOG = logging.getLogger(__name__)

spe_kind = CONFIG.get('mc').get('spe_kind')
mc_steps = CONFIG.get('mc').get('num_steps')
# coefficients missing from cspy.toml are None; treat them as disabled terms
alpha = CONFIG.get('mc').get('ENG_coefficient') or 0.0
beta = CONFIG.get('mc').get('PXRD_coefficient') or 0.0
gamma = CONFIG.get('mc').get('NMR_coefficient') or 0.0
delta = CONFIG.get('mc').get('similarity_coefficient') or 0.0
epsilon = CONFIG.get('mc').get('diffraction_overlap_coefficient') or 0.0

def generate_conformers(input, minimise=True):
    # Rigid-molecule searches should keep the supplied geometry (e.g. the
    # conformer of an existing landscape) instead of an RDKit/MMFF re-embedding
    if CONFIG.get('mc').get('use_input_conformer'):
        LOG.info("Using the input geometry of %s as the only conformer", input)
        return [Molecule.load(input)]
    # Generate .mol file with Obabel for input to RDKit
    from cspy.executable.obabel import Obabel
    ident=input.split(".")[0]
    exe = Obabel(input, f"{ident}.mol", timeout=120)
    exe.run()

    molecule = Chem.MolFromMolFile("{}.mol".format(ident), sanitize=True, removeHs=False)
    LOG.info(molecule)
    pt = Chem.GetPeriodicTable()
    for atom in molecule.GetAtoms():
        atomic_num = atom.GetAtomicNum()
        explicit_valence = atom.GetExplicitValence()
        default_valence = pt.GetDefaultValence(atomic_num)
        charge = default_valence - explicit_valence
        atom.SetFormalCharge(charge)
    Chem.SanitizeMol(molecule)
    #AllChem.EmbedMolecule(molecule, randomSeed=42)

    # Calculate the number of conformers to generate based on the number of rotatable bonds
    # RotatableBond = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")
    # rot_bonds = molecule.GetSubstructMatches(RotatableBond)
    # print(n_rot_bonds)
    try:
        torsion_atoms = CONFIG.get('mc').get('move')[0][3].split(' ')
        torsions = [torsion_atoms[x:x+4] for x in range(0, len(torsion_atoms),4)]
        confs_to_generate = 3 ** len(torsions)
    except:
        confs_to_generate = 1
  
    cids = AllChem.EmbedMultipleConfs(molecule, numConfs=confs_to_generate, numThreads=1)
 
    if minimise == True:
        res = AllChem.MMFFOptimizeMoleculeConfs(molecule, numThreads=1)

    # Find new atom ordering
    
    conformer = molecule.GetConformers()[0]
    xyz_string = f"{len(molecule.GetAtoms())}\n"
    xyz_string += f"conformer_test\n"
    for atom in molecule.GetAtoms():
        position = conformer.GetAtomPosition(atom.GetIdx())
        xyz_string += "{} {} {} {}\n".format(atom.GetAtomicNum(), position.x, position.y, position.z)
        mol = Molecule.from_xyz_string(xyz_string)
    original = Molecule.load(input)
    _, order, _ = original.overlay(mol)

    # Generate a list of conformers
    mol_conformers = []
    for i, conformer in enumerate(molecule.GetConformers()):
        xyz_string = f"{len(molecule.GetAtoms())}\n"
        xyz_string += f"{ident}_{i+1}\n"
        atoms = molecule.GetAtoms()
        for j in order:
            j = int(j)
            position = conformer.GetAtomPosition(atoms[j].GetIdx())
            xyz_string += "{} {} {} {}\n".format(atoms[j].GetAtomicNum(), position.x, position.y, position.z)
        mol = Molecule.from_xyz_string(xyz_string)
        mol_conformers.append(mol)

    # Return a list of cspy molecule objects
    return mol_conformers

def main():
    import argparse
    from cspy.configuration import CONFIG

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "xyz_files",
        type=str,
        nargs="+",
        help="xyz files containing molecules for generation",
    )
    parser.add_argument(
        "-g",
        "--spacegroups",
        type=str,
        default=CONFIG.get("csp.spacegroups"),
        help="Spacegroup set for structure generation",
    )
    parser.add_argument(
        "-n",
        "--number-structures",
        type=int,
        default=CONFIG.get("csp.number_structures"),
        help="Number of structures for structure generation",
    )
    parser.add_argument(
        "--status-file",
        default=CONFIG.get("csp.status_file"),
        type=str,
        help="Specify output status file",
    )
    parser.add_argument(
        "--clg-old",
        action="store_true",
        help="Use the old version of the CLG",
    )
    parser.add_argument(
        "--log-level",
        default=CONFIG.get("csp.log_level"),
        help="Log level"
    )
    parser.add_argument(
        "--experimental_cif",
        type=str,
        help="Cif file of target structure."
    )

    parser.add_argument(
        "--experimental_hkl",
        type=str,
        help="the experimental HKL file"
    )

    parser.add_argument(
        "--pxrd_pattern",
        default = None,
        help="pxrd pattern file in ASCI format"
    )
    parser.add_argument(
        "--nmr_data",
        default = None,
        help="NMR data file in x format"
    )
    parser.add_argument(
        "--sleep_every_n_cores",
        type=int,
        default = 0,
        help="Sleep every n cores to increase memory per core."
    )
    parser.add_argument(
        "--start_from_files",
        type=str,
        default = None,
        help="Start the MCSA using a structure as a starting postition instead of generating. List of res or cif files in "
    )

    parser.add_argument(
        "--ref_unit_cells",
        type=str,
        default = None,
        help="good"
    )

    args = parser.parse_args()
    logging.basicConfig(
        level=args.log_level,
        format='%(asctime)s - %(levelname)s - %(module)s %(lineno)d - '
            '%(message)s'
    )
    
    size = comm.Get_size()
    app_name = sys.argv[0].split('/')[-1]
    app = CspyApp(app_name=app_name, args=args, rank=rank, size=size)
    app.configure_app(mc=True, skip_header=True)
    if rank > 0:
        logging.disable(logging.NOTSET)
    if rank==0:
        app_header = AppHeader()
        app_header.print_header()
        app_header.print_app_info(app_name=app_name, arguments=args)
        app_header.print_raw_inputs()
    worker_data = app.worker_data
    
    if rank == 0:
        LOG.info("Setting up worker data.")
        if args.ref_unit_cells:
            LOG.info("Reading reference unit cell data from ref_unit_cells.txt...")
            ref_data = []
            unit_cells_file = Path(args.ref_unit_cells)
            if unit_cells_file.exists():
                with open(unit_cells_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        reference_cif_file, reference_hkl_file = parts[0], parts[1]
                        if Path(reference_cif_file).exists() and Path(reference_hkl_file).exists():
                            ref_data.append((reference_cif_file, reference_hkl_file))
                        else:
                            LOG.warning(f"Missing files: {reference_cif_file} or {reference_hkl_file}")
                if ref_data:
                    LOG.info(f"Successfully loaded {len(ref_data)} reference CIF/HKL pairs.")
                else:
                    LOG.error("No valid reference CIF/HKL pairs found in ref_unit_cells.txt.")
            else:
                LOG.error(f"Reference unit cells file not found: {args.ref_unit_cells}")
            #unit_cells_file = Path(args.ref_unit_cells) 
            target_cif_file = None
            target_crystal = None
            target_hkl_file = None
        else:
            if args.experimental_cif:
                target_cif_file = Path(args.experimental_cif)
                target_crystal = Crystal.load(args.experimental_cif)
                try:
                    with open(target_cif_file, 'r') as f:
                        LOG.info(f"Experimental CIF file loaded: {target_cif_file}")
                        LOG.info("First few lines of the CIF file:")
                        for _ in range(5):
                            LOG.info(f.readline().strip())
                #target_crystal = Crystal.load(args.experimental_cif)
                except Exception as e:
                    LOG.error(f"Error loading CIF file: {e}")
                    target_crystal = None
            else:
                target_cif_file = None
                target_crystal = None
        
            if delta != 0.0:
                LOG.info("Collecting experimental hkl information.")
                if args.experimental_hkl:
                    target_hkl_file = Path(args.experimental_hkl)
                    try:
                       with open(target_hkl_file, 'r') as hkl_file:
                           LOG.info(f"Successfully loaded hkl file: {target_hkl_file}")
                       #first_line = hkl_file.readline().strip()
                       #LOG.info(f"First line of the file: {first_line}")
                    except FileNotFoundError:
                        LOG.error(f"hkl file not found: {target_hkl_file}")
                    except Exception as e:
                        LOG.error(f"Error while reading hkl file: {e}")
                else:
                    LOG.error("Argument --experimental_hkl is required but not provided.")
            else:
                LOG.info("delta is zero, no need to provide experimental hkl file.")
                target_hkl_file = None

            if epsilon != 0.0:
                LOG.info("Collecting experimental hkl information.")
                if args.experimental_hkl:
                    target_hkl_file = Path(args.experimental_hkl)
                    try:
                       with open(target_hkl_file, 'r') as hkl_file:
                           LOG.info(f"Successfully loaded hkl file: {target_hkl_file}")
                       #first_line = hkl_file.readline().strip()
                       #LOG.info(f"First line of the file: {first_line}")
                    except FileNotFoundError:
                        LOG.error(f"hkl file not found: {target_hkl_file}")
                    except Exception as e:
                        LOG.error(f"Error while reading hkl file: {e}")
                else:
                    LOG.error("Argument --experimental_hkl is required but not provided.")
            else:
                LOG.info("epsilon is zero, no need to provide experimental hkl file.")
                target_hkl_file = None


        if beta != 0.0:
            LOG.info("Collecting PXRD information.")
            two_theta_range = tuple(CONFIG.get('mc').get('two_theta_range'))
            comp_pattern_sep = 0.02
            if args.pxrd_pattern:
                from cspy.ml.descriptors import PowderPattern
                try:
                    ref_pattern = PowderPattern.from_raw_data_file(args.pxrd_pattern)
                    # Patterns computed in PLATON have fixed separation of 0.02

                    lower_2theta = max(ref_pattern.tt_range[0], two_theta_range[0])
                    upper_2theta = min(ref_pattern.tt_range[1], two_theta_range[1])
                    new_tt_range = (lower_2theta, upper_2theta)
                    new_sep = max(ref_pattern.separation, comp_pattern_sep)
                    new_bins = np.arange(lower_2theta, upper_2theta, new_sep)

                    ref_tt_subset, ref_intens_subset = ref_pattern.get_subset_of_pattern(new_tt_range)
                    ref_sub_hist = np.histogram(ref_tt_subset, 
                                                weights=ref_intens_subset,
                                                bins=new_bins,
                                                density=False)

                    target_pxrd = PowderPattern(ref_sub_hist[0], two_theta_range=new_tt_range, separation=new_sep)

                except:
                    LOG.error("Something went wrong importing PXRD experimental data. Check .xy file.")
            else:
                try:
                    wavelength = CONFIG.get('mc').get('wavelength')
                    target_pxrd = target_crystal.calculate_powder_pattern(wavelength=wavelength, two_theta_range=two_theta_range)
                    new_tt_range = two_theta_range
                    new_sep = comp_pattern_sep
                except:
                    LOG.error("Could not find file for experimental structure. When setting beta > 0, please use experimental_cif or pxrd_pattern flags.")
        else:
            LOG.info("beta is zero, no need to provide experimental pxrd file.")
            target_pxrd = None
            new_tt_range = None
            new_sep = None

        # defaults so a failed or skipped NMR setup cannot leave these unbound
        target_nmr = X_train = ftr_inds_train = n_train = W = soap = zeta = y_offset = y_std = None
        if args.nmr_data:
            LOG.error("From NMR data not yet implemented.")
            target_nmr = None
            # add processing of NMR data here - not yet implemented.
        elif gamma != 0.0:
            LOG.info("Collecting NMR infomation.")
            try:
                import ShiftML2 as sml
                X_train, ftr_inds_train, n_train, W, soap, zeta, y_offset, y_std, alpha = sml.load_model("H")
                # NMR_crystal = reorder(target_crystal, molecules) # this might be needed, but perhaps not for experimental data.
                # target_shifts = predict_shifts(NMR_crystal)
                target_shifts = predict_shifts(target_crystal)
            except:
                LOG.error("Could not find file for experimental structure. No experimental structure provided or invalid.")
        else:
            target_nmr = None
            X_train = None
            ftr_inds_train = None
            n_train = None
            W = None
            soap = None
            zeta = None
            y_offset = None
            y_std = None
            alpha = None

        if args.start_from_files:
            LOG.info("Loading starting structures from file.")
            with open(args.start_from_files, 'r') as structures_file:
                file_list = [Crystal.load(structure.split('\n')[0]) for structure in structures_file.readlines()]
            all_spacegroups = [str(crystal.space_group.international_tables_number) for crystal in file_list]
            unique_spacegroups = set(all_spacegroups)
            unique_list = list(unique_spacegroups)

            sg_num = {} 
            for sg in unique_list:
                sg_num[int(sg)] = int(all_spacegroups.count(sg))

            conformer_lists = None
            spacegroups = " ".join(unique_spacegroups)

        else:
            conformer_lists = [generate_conformers(xyz) for xyz in args.xyz_files]
            file_list = None
            spacegroups = args.spacegroups
            sg_num = None
            number_structures = args.number_structures

        default_name = generate_combined_name(args.xyz_files)

        LOG.info("Structures loaded.")

        worker_data = {
            "name": default_name,
            "mc_keywords": CONFIG.get('mc'),
            "spe_keywords": CONFIG.get(spe_kind),
            "gulp_keywords": CONFIG.get('gulp'),
            "dftb_keywords": CONFIG.get('dftb'),
            "mace_keywords": CONFIG.get('mace'),
            "experimental_data": {
                'target_crystal': target_crystal,
                'target_cif_file': target_cif_file,
                'target_PXRD': target_pxrd,
                'target_ttrange': new_tt_range,
                'pxrd_pattern_sep': new_sep,
                'target_NMR': target_nmr,
                'target_hkl_file': target_hkl_file,
                'from_raw': args.pxrd_pattern,
                'H_Model_NMR': {
                    "X_train": X_train,
                    "ftr_inds_train": ftr_inds_train,
                    "n_train": n_train, 
                    "W": W,
                    "soap": soap,
                    "zeta": zeta, 
                    "y_offset": y_offset,
                    "y_std": y_std,
                    "alpha": alpha
                }
            },
            "start_from_files": file_list,
            #"ref_unit_cells": unit_cells_file,
            "clg_old": args.clg_old,
            "asymmetric_unit": [Path(x).read_text() for x in args.xyz_files],
            "conformer_lists": conformer_lists
        }

        LOG.info("Worker data collected.")

    # args.sleep_every_n_cores != 0 and

    else:
        worker_data = None

    worker_data = comm.bcast(worker_data, root=0)
    
    if rank == 0:
        LOG.info("Starting manager.")
        comm.Split(0)
        csp_manager = MCSA(
            workers=range(1, MPI.COMM_WORLD.Get_size()),
            name=default_name,
            spacegroups=spacegroups,
            number_structures=args.number_structures,
            max_mc_steps=mc_steps,
            status_file=args.status_file,
            start_from_files=args.start_from_files,
            sg_num=sg_num
        )
        csp_manager.run()
    else:
        LOG.info(f"Starting worker: {rank}.")
        comm.Split(1)
        MCSAWorker(worker_data).run()
    

if __name__ == "__main__":
    main()
