import copy
import logging
import time
from collections import namedtuple
from enum import IntEnum
from cspy import Molecule
from cspy.crystal import Crystal
from cspy.crystal.generate_crystal import CrystalGenerator
from cspy.db.key import CspDatabaseId
from cspy.ml.descriptors import PowderPattern
from cspy.minimize import GulpMinimizer
from cspy.minimize import dftb_calculator
from cspy.db import CspDataStore
from cspy.sample.mc.mc_change import MC
from cspy.db.clustering_loops import cdtw_distance
from cspy.minimize.dftb_minimizer import DftbMinimizer
from cspy.configuration import CONFIG
from cspy.util.constants import KB, NA
from .worker import Worker
from ase.spacegroup import crystal
from ase import Atom, Atoms
from math import sqrt, isnan, exp
import csv
import argparse
from numpy import linspace
import random
import numpy as np
import os
import tracemalloc
import ast
import re 
import tempfile
from ast import literal_eval
import subprocess
from pathlib import Path
LOG = logging.getLogger(__name__)

GeneratedStructure = namedtuple(
    "GeneratedStructure", "name spacegroup trial_number file_content"
)
MinimizedStructure = namedtuple(
    "MinimizedStructure",
    "id spacegroup trial_number minimization_step energy density file_content xrd time distance_cdtw best_reference min_difference hkl_cos_d volume_difference diffraction_differecne pseudo_energy mc_moves_made total_mc_moves_made accepted_moves_per_frequency move_size")

class CSPyTaskTag(IntEnum):
    QR = 1
    OPT = 2
    PER_OPT = 3
    RESTART = 4
class MCSAWorker(Worker):

    def __init__(self, data):
        """The MCSA worker class.

        Parameters
        ----------
        data: dict
            Dictionary containing all the data required to run the
            structure generation or minimisation tasks.
        """
        super().__init__()
        self.data = data
        self.task_name = "MCSA"
        self.R_kJ = KB # gas constant (kJ/K mol)
        self.Avogadro = NA
        mc_keywords = self.data.get('mc_keywords', {})
        self.random_seed = int(mc_keywords.get('random_seed', 42))
        random.seed(self.random_seed)
        self.max_steps = int(mc_keywords.get('num_steps', 4000))

    def calculate(self, data):
        """Override of the calculate method for CSPy tasks.

        Parameters
        ----------
        data: tuple
            Tuple containing the task tag to be done and args for
            that task.

        Returns
        -------
        tuple
            Tuple of the results which contains the task tag, results
            and time taken.
        """

        mc_keywords = self.data.get('mc_keywords', {})
        random_seed = int(mc_keywords.get('random_seed'))
        random.seed(random_seed)
        
        task, args = data
        results = None

        if task == CSPyTaskTag.QR and not self.data["clg_old"]:
            results = self.structure_generation(args)
        elif task == CSPyTaskTag.RESTART:
            results = self.restart(args)
        elif task == CSPyTaskTag.OPT:
            results = self.monte_carlo(args)
        return results
    def structure_generation(self, args):

        t1 = time.time()
        spacegroup, (min_seed, max_seed), name = args
        LOG.info(f"Getting structures for spacegroup {spacegroup}")
        LOG.debug("min seed: %d, max seed: %d", min_seed, max_seed)
        
        file_list = self.data.get("start_from_files", [])
        
        crystals = []

        if file_list:

            sg_crystals = []
            for crystal in file_list:
                    if int(crystal.space_group.international_tables_number) == int(spacegroup):
                        sg_crystals.append(crystal)


            struture_number = 0
            for seed in range(min_seed, max_seed):
                struture_number += 1
                crystal=sg_crystals[seed-1]
                spacegroup = crystal.space_group.international_tables_number
                res = crystal.to_shelx_string(titl=str(crystal.titl))
                crystals.append(GeneratedStructure(
                            name=crystal.titl, trial_number=struture_number, spacegroup=spacegroup,
                            file_content=res
                ))
                LOG.info(f"Successfully loaded {crystal.titl}")

        else:
            conformer_lists = self.data.get('conformer_lists', [])
            for seed in range(min_seed, max_seed):
                molecules = [random.choice(conformer_list) for conformer_list in conformer_lists]
                
                clg = CrystalGenerator(molecules, spacegroup)
                generated = clg.generate(seed)
                if generated is None:
                    crystals.append(None)
                    continue
                res = generated.to_shelx_string(titl=str(
                    CspDatabaseId.from_components(name, self.task_name, spacegroup, seed, 0)
                ))
                crystals.append(GeneratedStructure(
                        name=name, trial_number=seed, spacegroup=spacegroup,
                        file_content=res
                ))
        
        return CSPyTaskTag.QR, (spacegroup, crystals), time.time() - t1

    def perturb_structure(self, crystal_in, keywords, scale, tol=1e-3):
        res_in = crystal_in.to_shelx_string("Initial_crystal")

        mc_control = MC(
            keywords.get('move'),
            keywords.get('auto_prob'),
            keywords.get('auto_cutoff'),
            keywords.get('move_all'),
            keywords.get('sat_expand'),
            cut_off_scale=scale
        )
        
        mc_control.update_sg(res_in)

        bonds = []

        crys_old = Crystal.from_shelx_string(res_in)
        for mol in crys_old.asym_mols():
            if mol.bonds is None:
                mol.guess_bonds()
            bonds.append(mol.bonds.todense())

        while True:
            res_new, move = mc_control.mc_move(res_in)
            crys_tmp = Crystal.from_shelx_string(res_new)
            molecules = crys_tmp.symmetry_unique_molecules()
            if sum(len(x) for x in molecules) != len(crys_tmp.asymmetric_unit):
                continue
            valid = True
            for mol in molecules:
                for bond in bonds:
                    try:
                        if np.allclose(mol.bonds.todense(), bond, atol=tol):
                            break
                    except ValueError:
                        continue
                else:
                    valid = False # PB - This needs to be changed for threshold as bonds are expected to change

            if valid:
                return crys_tmp
    
    def calc_cdtw_distance(self, target_pattern, crystal2, tt_warp_limit, normalise=True):

        comp_pattern = crystal2.calculate_powder_pattern(wavelength=self.wavelength, two_theta_range=self.two_theta_range)
        if self.from_raw:
            # Get sub-pattern for this candidate
            new_bins = np.arange(self.target_ttrange[0], self.target_ttrange[1], self.pxrd_pattern_sep)
            comp_tt_subset, comp_intens_subset = comp_pattern.get_subset_of_pattern(self.target_ttrange)
            comp_sub_hist = np.histogram(comp_tt_subset, weights=comp_intens_subset, bins=new_bins, density=False)
            perturbed_pattern = PowderPattern(comp_sub_hist[0], two_theta_range=self.target_ttrange, separation=self.pxrd_pattern_sep)
        else:
            perturbed_pattern = comp_pattern

        if normalise == True:
            p1_max = max(perturbed_pattern.pattern)
            p2_max = max(target_pattern.pattern)
            if p1_max > p2_max:
                target_pattern.pattern = np.array([p2_intensity * (p1_max/p2_max) for p2_intensity in target_pattern.pattern])
            elif p1_max < p2_max:
                perturbed_pattern.pattern = np.array([p1_intensity * (p2_max/p1_max) for p1_intensity in perturbed_pattern.pattern])

        band_limit = int(np.floor(tt_warp_limit/self.pxrd_pattern_sep))
        distance_cdtw = cdtw_distance(np.ascontiguousarray(target_pattern.pattern)/max(target_pattern.pattern), np.ascontiguousarray(perturbed_pattern.pattern)/max(perturbed_pattern.pattern), band_limit)

        return distance_cdtw

    def rms(self, list1, list2, reorder_by_size=False):

        if len(list1) != len(list2):
            LOG.error(f"Cannot calculate RMS error because the input lists have different lengths")

        if reorder_by_size:
            list1.sort()
            list2.sort()

        dif_squared = []
        for i in range(len(list1)):
            dif = list1[i] - list2[i]
            dif_squared.append(dif**2)
            
        mean_squared=sum(dif_squared)/len(dif_squared)
        root_mean_squared=sqrt(mean_squared)
        return root_mean_squared
    def lattice_energy(self, structure, bw):
        if self.basin_hopping == True:
            result = dftb_calculator(structure, single_point=False)
            energy = float(result.properties["final_energy"])
            time_elapsed = (float(result.properties['minimization_time']))
        else:
            if self.energy_evaluation == 'gulp':
                minimizer = GulpMinimizer(**self.gulp_keywords)
                result = minimizer(structure)
                density = float(result.properties.get('density', structure.density)) # just added
                energy = (float(result.properties['lattice_energy']) / len(result.unit_cell_molecules()))
                time_elapsed = (float(result.properties['minimization_time']))

            elif self.energy_evaluation == 'dftb':
                dftb_keywords = CONFIG.get('dftb').copy()
                dftb_keywords['single_point'] = True
                minimizer = DftbMinimizer(**dftb_keywords)
                result = minimizer(structure)
                density = float(result.properties.get('density', structure.density))
                energy = (float(result.properties['energy']) * 2625.5) / len(result.unit_cell_molecules())
                time_elapsed = float(result.properties.get('spe_time', 0.0))

            elif self.energy_evaluation == 'mace':
                import toml
                from cspy.minimize import ASEMinimizer

                config = toml.load("cspy.toml")
                self.mace_keywords = dict(config.get("ase", {}).get("mace", {}))
                if "mace_model" not in self.mace_keywords:
                    self.mace_keywords["mace_model"] = "mace_mp"  # Default to mace_mp
                
                mace_settings = dict(self.mace_keywords)
                mace_settings["model"] = mace_settings.pop("mace_model")

                minimizer = ASEMinimizer(mace=mace_settings)
                output_crys = minimizer.single_point(structure)

                energy = output_crys.properties['final_energy']
                time_elapsed = output_crys.properties.get('spe_time', None)
                density = structure.density

        return energy, density, time_elapsed

    def evaluate_pseudo(self, crystal, bw, reuse_quaternion=False):
        import time
        t1 = time.time()
        pseudo_energy = 0.0
        if self.ENG_coefficient == 0.0:
            Lattice_energy = 0.0
            density = None
        else:
            Lattice_energy, density, mtime = self.lattice_energy(crystal, bw)
            pseudo_energy += Lattice_energy * self.ENG_coefficient

        if self.PXRD_coefficient == 0.0:
            PXRD_energy = 0.0
            distance_cdtw = None
        else:
            distance_cdtw = self.calc_cdtw_distance(self.target_PXRD, crystal, bw)
            PXRD_energy = self.PXRD_coefficient * distance_cdtw
            pseudo_energy += PXRD_energy
            LOG.info(f"PXRD Energy contribution: {PXRD_energy}")

        if self.similarity_coefficient == 0.0:
            Cosine_energy = 0.0
            min_difference = None
        else:
            CIF_structure = crystal.to_cif_string()
            with tempfile.NamedTemporaryFile(suffix='.cif', delete=False) as temp_cif_file:
                temp_cif_file.write(CIF_structure.encode())  
                temp_cif_file_path = temp_cif_file.name  
            res_file_path = temp_cif_file_path.replace('.cif', '_pl.res')
            command = f"echo 'CALC ADDSYM SHELX NOSF' | platon -o {temp_cif_file_path} > {res_file_path}"
            subprocess.run(command, shell=True, check=True)
            import re
            cleaned_lines = []
            with open(res_file_path, 'r') as res_file:
                for line in res_file:
                    if not line.startswith("DISP"):
                        cleaned_lines.append(line)
            with open(res_file_path, 'w') as res_file:
                res_file.writelines(cleaned_lines)
            with open(res_file_path, 'r') as res_file:
                res_structure = res_file.read()
                res = Crystal.from_shelx_string(res_structure)
                # Niggli reduction / standardization
                #niggli_structure = res.standardized()
                #CIF_structure_new = niggli_structure.to_cif_string()
                CIF_structure_new = res.to_cif_string()
            with tempfile.NamedTemporaryFile(suffix='.cif', delete=False) as temp_cif_file:
                temp_cif_file.write(CIF_structure_new.encode())  
                temp_cif_file_path_new = temp_cif_file.name  

            with open(temp_cif_file_path_new, 'r') as file:
                lines = file.readlines()
            cif_name = lines[0].split()[0]  
            lines[0] = f"data_{cif_name}\n"  # Replace the first line with just the name
            with open(temp_cif_file_path_new, 'w') as file:
                file.writelines(lines)
            try:
                unit_cells_file = Path("ref_unit_cells.txt")
                from cspy.similarity.structure_match_SF_Volume import StructureMatch
                best_reference, min_difference, hkl_cos_d, volume_difference = StructureMatch.process_all_references(unit_cells_file, temp_cif_file_path_new)
                Cosine_energy = self.similarity_coefficient * min_difference
                LOG.info(f"Minimum value of (1 - (HKL Similarity * Volume Intersection)): {Cosine_energy}")
                pseudo_energy += Cosine_energy
            finally:
                if os.path.exists(temp_cif_file_path):
                    os.remove(temp_cif_file_path)
                if os.path.exists(temp_cif_file_path_new):
                    os.remove(temp_cif_file_path_new)

        if self.diffraction_overlap_coefficient == 0.0:
            overlap_energy = 0.0
            diffraction_differecne = None

        else:
            CIF_structure = crystal.to_cif_string()
            with tempfile.NamedTemporaryFile(suffix='.cif', delete=False) as temp_cif_file:
                temp_cif_file.write(CIF_structure.encode())
                temp_cif_file_path = temp_cif_file.name
            try:
                with open("ref_unit_cells.txt", "r") as f:
                    line = f.readline().strip()
                    ref_cif_file, ref_hkl_file = line.split()
                from cspy.similarity.diffraction_overlap_quaternion import compute_diffraction_overlap
                result = compute_diffraction_overlap(reference_hkl_file=ref_hkl_file, reference_cif_file=ref_cif_file, comparison_cif_file=temp_cif_file_path, previous_q=self.previous_q, reuse_quaternion=reuse_quaternion)
                overlap = result["overlap"]
                self.previous_q = result["quaternion"]
                overlap = min(1.0, max(0.0, overlap))
                diffraction_differecne = 1 - overlap
                LOG.info(f"diffraction_differecne: {diffraction_differecne}")
                overlap_energy = self.diffraction_overlap_coefficient * (diffraction_differecne)
                pseudo_energy += overlap_energy
                LOG.info(f"Overlap energy: {overlap_energy}")
            finally:
                if os.path.exists(temp_cif_file_path):
                    os.remove(temp_cif_file_path)

        if self.NMR_coefficient == 0.0:
            NMR_energy = 0.0
        else:
            perturbed_shifts = predict_shifts(crystal)
            NMR_energy = self.rms(self.target_shifts, perturbed_shifts)
            pseudo_energy += self.NMR_coefficient * NMR_energy

        if self.pressure == 0.0:
            p_energy = 0.0
        else:
            norm_volume = crystal.unit_cell.volume() * 1E-30 / len(crystal.unit_cell_molecules()) #volume per molecule
            pressure_energy = self.pressure * norm_volume * 1E-3 * self.Avogadro #energy associated with pressure in kJ/mol
            pseudo_energy += pressure_energy

        ttime = time.time() - t1
        if self.similarity_coefficient != 0.0:
            return pseudo_energy, Lattice_energy, density, distance_cdtw, best_reference, min_difference, hkl_cos_d, volume_difference, ttime
        elif self.PXRD_coefficient != 0.0:
            return pseudo_energy, Lattice_energy, density, distance_cdtw, ttime
        elif self.diffraction_overlap_coefficient != 0.0:
            return pseudo_energy, Lattice_energy, density, diffraction_differecne, distance_cdtw, ttime

    def reorder(self, structure, ref_mols): # Reorders the asymmetric unit molecules with xyz_files
        asym_molecules = structure.asym_mols()
        overlayed_list = []
        for i in range(len(asym_molecules)):
            xyz_mol = ref_mols[i]
            cryst_mol = asym_molecules[i]
            overlayed, order, rmsd = xyz_mol.overlay(cryst_mol)
            overlayed_list.append(Molecule.from_xyz_string(overlayed.to_xyz_string()))
        overlayed_crystal = structure.replace_molecules(overlayed_list,reorder_to='other')
        return overlayed_crystal

    def monte_carlo(self, structure):
        mc_keywords = self.data.get('mc_keywords', {})
        spe_keywords = self.data.get('spe_keywords', {})
        self.gulp_keywords = self.data.get('gulp_keywords', {})
        dftb_keywords = self.data.get('dftb', {})
        #self.mace_keywords = self.data.get('mace', {})
        self.mace_keywords = self.data.get('ase', {}).get('mace', {})
        name = self.data.get('name')
        experimental_keywords = self.data.get('experimental_data', {})
        self.save_frequency = int(mc_keywords.get('save_frequency'))
        self.save_selection = int(mc_keywords.get('save_selection'))
        max_steps = int(mc_keywords.get('num_steps'))
        self.previous_q = None
        temperature_profile = mc_keywords.get('temperature_profile')
        initial_temperature = mc_keywords.get('initial_temperature')
        final_temperature = mc_keywords.get('final_temperature')
        self.energy_evaluation = mc_keywords.get('spe_kind')
        # coefficients missing from cspy.toml are None; treat them as disabled terms
        self.ENG_coefficient = float(mc_keywords.get('ENG_coefficient') or 0.0)
        self.similarity_coefficient = float(mc_keywords.get('similarity_coefficient') or 0.0)
        self.PXRD_coefficient = float(mc_keywords.get('PXRD_coefficient') or 0.0)
        self.diffraction_overlap_coefficient = float(mc_keywords.get('diffraction_overlap_coefficient') or 0.0)
        self.NMR_coefficient = float(mc_keywords.get('NMR_coefficient') or 0.0)
        self.pressure = float(mc_keywords.get('pressure'))
        molecules = [Molecule.from_xyz_string(x) for x in self.data["asymmetric_unit"]]
        reject_count_limit = int(mc_keywords.get('reject_count_limit')) # Number of maximum rejections before giving up on step.
        self.basin_hopping = mc_keywords.get('basin_hopping')
        move_scale = mc_keywords.get("move_scale")
        self.two_theta_range = tuple(mc_keywords.get('two_theta_range')) # the range in which a pxrd pattern should be generated for comparison
        self.wavelength = mc_keywords.get("wavelength")
        self.target_ttrange = experimental_keywords.get("target_ttrange")
        self.pxrd_pattern_sep = experimental_keywords.get('pxrd_pattern_sep')
        self.from_raw = experimental_keywords.get('from_raw')
        self.max_move_scale = 5.0

        if self.basin_hopping == True:
            self.gulp_keywords["single_point"] = "true"
            LOG.info("USING BASIN HOPPING")
        elif self.basin_hopping == False:
            LOG.info('Do not use basin hopping.')
        else:
            LOG.info('BASIN HOPPING NOT DEFINED. Will assume BASIN HOPPING is set to FALSE.')

        self.move_type = str(mc_keywords.get("move_type")) # static, dynamic, adaptive
        if self.move_type == "static":
            self.move_size_profile = [move_scale for i in range(max_steps)]
        elif self.move_type == "dynamic":
            move_start = move_scale
            move_end = 0.5
            self.move_size_profile = [move_start * ((move_end/move_start)**(max_steps/(max_steps-1))) for step in range(max_steps)]
        elif self.move_type == "adaptive":
            move_update_frequency = mc_keywords.get('move_update_frequency')
            target_acceptance_rate = mc_keywords.get('target_acceptance_rate')
            self.move_size_profile = "adaptive"
        else:
            LOG.error("Move type not yet implemented: {self.move_type}")

        # Create temperature profile: provides temperature depending on step number
        if temperature_profile == 'linear':
            self.step_temperature = linspace(initial_temperature, final_temperature, num=max_steps)
        elif temperature_profile == 'exponential':
            self.step_temperature = [initial_temperature * ((final_temperature/initial_temperature)**(step/(max_steps-1))) for step in range(max_steps)]
        elif temperature_profile == 'static':
            self.step_temperature = [initial_temperature for _ in range(max_steps)]
        else:
            LOG.error('Profile not implemented:', temperature_profile)

        # Create a maximum time warping distance profile for PXRD comparisons
        self.variable_bw = mc_keywords.get('variable_bw')
        self.warping_limit = mc_keywords.get('warping_limit')

        if self.variable_bw == True:
            self.step_bw = linspace(1.0, 0.5, num=max_steps)
        elif self.variable_bw == False:
            self.step_bw = [self.warping_limit for i in range(max_steps)]

        # Load Structure information
        import time
        t1 = time.time()
        # t1 = None
        if isinstance(structure, list):
            structure = structure[0]
        try:
            structure_name = structure.name
        except:
            structure_name = "-".join(structure.id.split("-")[0:-2])
        
        sg = structure.spacegroup
        trial_number = structure.trial_number
        try:
            minimization_step = structure.minimization_step
            total_mc_moves_made = structure.total_mc_moves_made
            accepted_moves_per_frequency = structure.accepted_moves_per_frequency
            move_size = structure.move_size
            if isnan(structure.pseudo_energy):
                old_structure = Crystal.from_shelx_string(structure.file_content)
                if self.similarity_coefficient != 0.0:
                    pseudo_energy, Lattice_energy, density, distance_cdtw, best_reference, min_difference, hkl_cos_d, volume_difference, mtime = self.evaluate_pseudo(old_structure, self.step_bw[minimization_step-1])
                elif self.PXRD_coefficient != 0.0:
                    pseudo_energy, Lattice_energy, density, distance_cdtw, mtime = self.evaluate_pseudo(old_structure, self.step_bw[minimization_step-1])
                elif self.diffraction_overlap_coefficient != 0.0:
                    pseudo_energy, Lattice_energy, density, diffraction_differecne, distance_cdtw, mtime = self.evaluate_pseudo(old_structure, self.step_bw[minimization_step-1], reuse_quaternion=False)
            else:
                pseudo_energy = structure.pseudo_energy
                Lattice_energy =  structure.energy
                density = structure.density
                distance_cdtw = structure.distance_cdtw
                min_difference = structure.min_difference
                mtime = structure.time
        except:
            minimization_step = 0
            total_mc_moves_made = 0
            move_size = move_scale
            accepted_moves_per_frequency = 0


        # Load experimental data (simulate experimental data from experimental structure if not provided.)
        self.target_PXRD = experimental_keywords.get('target_PXRD')
        self.target_hkl_file = experimental_keywords.get('target_hkl_file')
        self.target_cif_file = experimental_keywords.get('target_cif_file')
        self.target_NMR = experimental_keywords.get('target_NMR')
        #self. = experimental_keywords.get('')
        
        # Set up NMR model(s) - only H working currently
        if self.NMR_coefficient != 0.0:
            if not self.target_NMR:
                try:            
                    self.target_cif_file = experimental_keywords.get('target_cif_file')
                except:
                    LOG.error("Could not find file for experimental structure. No experimental structure provided or invalid.")

        structure = Crystal.from_shelx_string(structure.file_content)
        if self.diffraction_overlap_coefficient != 0.0:
            from cspy.similarity.diffraction_overlap_quaternion import reset_overlap_cache
            reset_overlap_cache()
        # MCSA_loop
        reject_count = 0
        cancel = False
        valid = False

        if minimization_step == 0:
            pp = PowderPattern.from_cif_string(structure.to_cif_string())

            if pp is not None:
                xrd = pp.pattern
            else:
                xrd = None
            if self.data.get("start_from_files", False):
                start_from_files_path = self.data.get("start_from_files")
                structure_id = f"{structure_name}-{self.task_name}-0"
                res = structure.to_shelx_string(titl=structure_id)
                try:
                    if self.similarity_coefficient != 0.0:
                        pseudo_energy, Lattice_energy, density, distance_cdtw, best_reference, min_difference, hkl_cos_d, volume_difference, mtime = self.evaluate_pseudo(structure, self.step_bw[0])
                    elif self.PXRD_coefficient != 0.0:
                        pseudo_energy, Lattice_energy, density, distance_cdtw, mtime = self.evaluate_pseudo(structure, self.step_bw[0])
                    elif self.diffraction_overlap_coefficient != 0.0:
                        pseudo_energy, Lattice_energy, density, diffraction_differecne, distance_cdtw, mtime = self.evaluate_pseudo(structure, self.step_bw[0], reuse_quaternion=False)
                except:
                    LOG.info("Could not calculate pseudoenergy of initial structure.")
                    raise
            else:
                structure_id = CspDatabaseId.from_components(name, self.task_name, sg, trial_number, 0)
                res = structure.to_shelx_string(titl=structure_id)
                try:
                    if self.similarity_coefficient != 0.0:
                        pseudo_energy, Lattice_energy, density, distance_cdtw, best_reference, min_difference, hkl_cos_d, volume_difference, mtime = self.evaluate_pseudo(structure, self.step_bw[0])
                    elif self.PXRD_coefficient != 0.0:
                        pseudo_energy, Lattice_energy, density, distance_cdtw, mtime = self.evaluate_pseudo(structure, self.step_bw[0])
                    elif self.diffraction_overlap_coefficient != 0.0:
                        pseudo_energy, Lattice_energy, density, diffraction_differecne, distance_cdtw, mtime = self.evaluate_pseudo(structure, self.step_bw[0], reuse_quaternion=False)
                except:
                    LOG.info("Could not calculate pseudoenergy of initial structure.")
                    raise
                    empty = [
                        MinimizedStructure(
                            id=structure_id,
                            energy=None,
                            density=None,
                            spacegroup=sg,
                            trial_number=trial_number,
                            time=0,
                            xrd=xrd,
                            file_content=res,
                            minimization_step=max_steps,
                            distance_cdtw=None,
                            min_difference=None,
                            pseudo_energy=None,
                            mc_moves_made=0,
                            total_mc_moves_made=0,
                            move_size=move_scale,
                            accepted_moves_per_frequency=0
                        )
                    ]
                    return CSPyTaskTag.OPT, (False, empty), time.time() - t1
            kwargs = dict(
                    id=structure_id,
                    energy=Lattice_energy,
                    density=density,
                    spacegroup=sg,
                    trial_number=trial_number,
                    time=mtime,
                    xrd=xrd,
                    file_content=res,
                    minimization_step=0,
                    distance_cdtw=distance_cdtw,
                    pseudo_energy=pseudo_energy,
                    mc_moves_made=0,
                    total_mc_moves_made=0,
                    move_size=move_scale,
                    accepted_moves_per_frequency=0)
            if self.similarity_coefficient != 0.0:
                kwargs.update(
                    best_reference=best_reference, 
                    min_difference=min_difference, 
                    hkl_cos_d=hkl_cos_d, 
                    volume_difference=volume_difference)
            else:
                kwargs.update(
                    best_reference=None,
                    min_difference=None,
                    hkl_cos_d=None,
                    volume_difference=None)

            if self.diffraction_overlap_coefficient != 0.0:
                kwargs.update(
                    diffraction_differecne = diffraction_differecne)
            else:
                kwargs.update(
                    diffraction_differecne=None)  
            crystals = [MinimizedStructure(**kwargs)]
            step_number = 0
        
        else:
            crystals = []
            step_number = minimization_step

        accepted_moves = 0
        step_number += 1

        while step_number <= max_steps and cancel == False:

            # Provide initial pseudo energy before perturbation and get temperature
            old_pseudo_energy = pseudo_energy

           
            random.seed(step_number)

            # Getting temperature, maximum warping distance and move scale for this step.
            temp = self.step_temperature[step_number-1]
            bw = self.step_bw[step_number-1]
            mc_moves_made = 0
            reuse_quaternion = (step_number % 5 != 0)

            LOG.info(f"\nStep: {step_number}/{max_steps} at {round(temp, 2)} K")
            LOG.info(f"Using move scale {move_size}.")
            accept = False
            
            while not accept:
                if self.move_type == "adaptive":
                    if total_mc_moves_made%move_update_frequency == 0 and total_mc_moves_made > 0:
                        LOG.info(f"{accepted_moves_per_frequency} steps were accepted in the last {move_update_frequency} monte carlo attempted moves")
                        acceptance_rate = accepted_moves_per_frequency / move_update_frequency
                        LOG.info(f"Acceptance rate is {acceptance_rate}.")
                        if acceptance_rate > target_acceptance_rate:
                            LOG.info(f"Acceptance rate is above {target_acceptance_rate} move scale from {move_size} to {move_size * 1.2}")
                            move_size = move_size * 1.2
                        elif acceptance_rate < target_acceptance_rate:
                            LOG.info(f"Acceptance rate is below {target_acceptance_rate} move scale from {move_size} to {move_size * 0.95}")
                            move_size = move_size * 0.95
                        else:
                            LOG.info("Acceptance rate is at target 40 %.")
                        accepted_moves_per_frequency = 0
                    if move_size < 0.0001:
                        valid = True
                        cancel = True
                        step_number = max_steps
                        break
                    if move_size > self.max_move_scale:
                        move_size = self.max_move_scale
                else:
                    move_size = self.move_size_profile[step_number-1]

                try:
                    # Reset pseudo energy and perturb structure
                    mc_moves_made += 1
                    total_mc_moves_made += 1
                    perturbed_crystal = self.perturb_structure(structure, mc_keywords, move_size)
                    if self.similarity_coefficient != 0.0:
                        pseudo_energy, Lattice_energy, density, distance_cdtw, best_reference, min_difference, hkl_cos_d, volume_difference, mtime = self.evaluate_pseudo(perturbed_crystal, bw)
                    elif self.PXRD_coefficient != 0.0:
                        pseudo_energy, Lattice_energy, density, distance_cdtw, mtime = self.evaluate_pseudo(perturbed_crystal, bw)
                    elif self.diffraction_overlap_coefficient != 0.0:
                        pseudo_energy, Lattice_energy, density, diffraction_differecne, distance_cdtw, mtime = self.evaluate_pseudo(perturbed_crystal, bw, reuse_quaternion=reuse_quaternion)
                    # Calculate acceptance based on change in energy and temperature
                    delta_E = pseudo_energy - old_pseudo_energy # change in pseudo energy
                    if delta_E <= 0:
                        accept_probability = 1.0
                    else:
                        if temp > 0.0:
                            exponent = -1 * (delta_E / (self.R_kJ * temp)) #energy in kJ/mol
                            accept_probability = exp(exponent)
                            LOG.info(f"ACCEPTANCE PROBABILITY: {accept_probability}")
                        else:
                            accept_probability = 0.0


                    if random.random() <= accept_probability:
                        structure = perturbed_crystal
                        accept = True
                    else:
                        reject_count += 1
                        LOG.info(f"Move rejected ({reject_count}/{reject_count_limit}), trying new MC move.")
                        if reject_count == reject_count_limit:
                            pseudo_energy = old_pseudo_energy
                            valid = True
                            cancel = True
                            step_number = max_steps
                            break
                except:
                    reject_count += 1
                    LOG.info(f"Move rejected ({reject_count}/{reject_count_limit}), trying new MC move.")
                    if reject_count == reject_count_limit:
                        pseudo_energy = old_pseudo_energy
                        valid = True
                        cancel = True
                        step_number = max_steps
                        break
          
            reject_count = 0
            accepted_moves_per_frequency += 1
            LOG.info(f"NUMBER OF ACCEPTED STEPS SINCE LAST MOVE SIZE UPDATE: {accepted_moves_per_frequency}")

            if self.data.get("start_from_files", False):
                structure_id = f"{structure_name}-{self.task_name}-{step_number}"
            else:
                structure_id = CspDatabaseId.from_components(name, self.task_name, sg, trial_number, step_number)
            
            res = structure.to_shelx_string(titl=f"{structure_id} {Lattice_energy} {density}")
            pp = PowderPattern.from_cif_string(structure.to_cif_string())
            if pp is not None:
                xrd = pp.pattern
            else:
                xrd=None
            
            LOG.info(f"The pseudo energy for step {step_number} is {pseudo_energy}")

            kwargs = dict(
                    id=structure_id,
                    energy=Lattice_energy,
                    density=density,
                    spacegroup=sg,
                    trial_number=trial_number,
                    time=mtime,
                    xrd=xrd,
                    file_content=res,
                    minimization_step=step_number,
                    distance_cdtw=distance_cdtw,
                    pseudo_energy=pseudo_energy,
                    mc_moves_made=mc_moves_made,
                    total_mc_moves_made=total_mc_moves_made,
                    accepted_moves_per_frequency=accepted_moves_per_frequency,
                    move_size=move_size
                )
            if self.similarity_coefficient != 0.0:
                kwargs.update(
                    best_reference=best_reference,
                    min_difference=min_difference,
                    hkl_cos_d=hkl_cos_d,
                    volume_difference=volume_difference
    )
            else:
                kwargs.update(
                    best_reference=None,
                    min_difference=None,
                    hkl_cos_d=None,
                    volume_difference=None
    )
            if self.diffraction_overlap_coefficient != 0.0:
                kwargs.update(
                    diffraction_differecne=diffraction_differecne
)
            else:
                kwargs.update(
                    diffraction_differecne=None
)

            crystals.append(MinimizedStructure(**kwargs))

            LOG.info(f"Found {structure_id}.")

            accepted_moves += 1
            step_number += 1

            if accepted_moves == self.save_frequency:
                valid = True
                break


        if step_number > max_steps:
            LOG.info(f"Completed MCSA simulation for {structure_id}.")
            valid = True

        
        crystals_to_return = crystals[::self.save_selection]

        if not crystals[-1] in crystals_to_return:
            crystals_to_return.append(crystals[-1])
            
        LOG.info(f"Saving {len(crystals_to_return)} crystals to database.")

        LOG.info(f"Valid: {valid}")

        return CSPyTaskTag.OPT, (valid, crystals_to_return), time.time() - t1#, CIF_structure

    def restart(self, data):
        t1 = time.time()
        (filename, sg, seed, required_seeds) = data
        LOG.info(f"FINDING LAST STEP FOR SEED {seed} in {filename}")
        ds = CspDataStore(filename)
        (step, ) = ds.query(f"select max(minimization_step) from trial_structure where trial_number={seed}").fetchall()[0]
        if step != self.max_steps:
            # build last crystal, need minimisation_step and file_content
            (structure_id, meta) = ds.query(f"select id, metadata from trial_structure where trial_number={seed} AND minimization_step={step}").fetchall()[0]
            #metadata = ast.literal_eval(meta)
            metadata = literal_eval(meta.replace('null', 'None'))
            (res,) = ds.query(f"select file_content from crystal where id='{structure_id}'").fetchall()[0]

            crystal = MinimizedStructure(
                    id=structure_id,
                    energy=float("nan"),
                    density=float("nan"),
                    spacegroup=sg,
                    trial_number=seed,
                    time=float("nan"),
                    xrd=None,
                    file_content=res,
                    minimization_step=step,
                    distance_cdtw=metadata["cdtw_distance"],
                    best_reference=metadata["best_reference"],
                    min_difference=metadata["min_difference"],
                    hkl_cos_d=metadata["hkl_cos_d"],
                    volume_difference=metadata["volume_difference"],
                    diffraction_differecne=metadata["diffraction_differecne"],
                    pseudo_energy=metadata["pseudo_energy"],
                    mc_moves_made=metadata["mc_moves_for_step"],
                    total_mc_moves_made=metadata["total_mc_moves"],
                    accepted_moves_per_frequency=metadata["accepted_moves_per_frequency"],
                    move_size=metadata["move_size"]
                )
            
        else:
            crystal = None

        return CSPyTaskTag.RESTART, (crystal, required_seeds), time.time() - t1

def predict_shifts(cspy_res, X_train, ftr_inds_train, n_train, W, soap, zeta, y_offset, y_std, alpha, element="H"):
    spacegroup = cspy_res.space_group.international_tables_number
    res_string = cspy_res.to_shelx_string("tmp_crys")
    res_lines = res_string.split('\n')
    Atoms_list = []
    for line in res_lines:
        words = line.split(' ')
        if words[0] == "TITL":
            TITL = str(words[1:])
            continue
        if words[0] == "CELL":
            CELL = words[1:]
            continue
        if words[0] == "LATT":
            LATT = str(words[1:])
            continue
        if words[0] == "SYMM":
            SYMM = str(words[1:])
            continue
        if words[0] == "SFAC":
            SFAC = str(words[1:])
            continue

        else:
            line = str(line)
            line = line.strip()
            line = ' '.join(line.split())
            # check is digit
            atom_type = line.split(' ')[0]
            positions = line.split(' ')[-3:]
            element = ""
            for character in atom_type:
                if character.isalpha():
                    element += character

            Atoms_list.append(Atom(element, positions))

    struct = Atoms(symbols=Atoms_list, cell=CELL[1:], pbc=True)
    atom_struc = crystal(symbols=struct,spacegroup=spacegroup,setting=1,pbc=True) # 'setting' needs changing for spacegroups beyond top 10. 
    X_test, ftr_inds_test, n_test = sml.build_representation(atom_struc, element, self.soap)
    y_pred, y_err = sml.predict(X_train, ftr_inds_train, n_train,
                                X_test, ftr_inds_test, n_test,
                                W, y_offset, y_std, zeta=zeta, alpha=alpha)

    #convert to shifts
    a = 30.36
    b = -1
    shifts = [float(a + (b * shielding)) for shielding in y_pred]
    return shifts



