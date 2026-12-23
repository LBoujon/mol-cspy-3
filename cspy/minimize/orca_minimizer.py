from cspy import Molecule
from cspy.executable.orca import ORCA
from cspy.executable import ReturnCodeError, TimeoutExpired
from cspy.util.path import Path

import copy
import logging
import re
from tempfile import TemporaryDirectory

import numpy as np


LOG = logging.getLogger(__name__)

energy_regex = re.compile(
    r"FINAL SINGLE POINT ENERGY\s+([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)"
)


def find_energies(stdout):
    matches = energy_regex.findall(stdout)
    if not matches:
        return np.nan, np.nan
    return float(matches[0]), float(matches[-1])


class OrcaMinimizer:
    def __init__(self, method="B97-3c", basis_set="def2-TZVP", **kwargs):
        LOG.debug("Initializing OrcaMinimizer: %s/%s", method, basis_set)

        self.name = kwargs.get("name", "orca_opt")
        self.threads = kwargs.get("threads", 1)
        self.memory = kwargs.get("memory", None)
        self.additional_sections = kwargs.get("additional_sections", [])
        self.opt = kwargs.get("opt", True)
        self.opt_keyword = kwargs.get("opt_keyword", "Opt")
        self.route_commands = kwargs.get("route_commands", "")
        self.small_print = kwargs.get("small_print", False)

        self.kwargs = kwargs

        self.last_log_contents = None
        self.last_xyz_contents = None
        self.last_gbw_contents = None

        self.method = method
        self.basis_set = basis_set

    def generate_input_file(self, molecule, **kwargs):
        charge = kwargs.get("charge", 0)
        multiplicity = kwargs.get("multiplicity", 1)

        route_commands = []

        if self.method:
            route_commands.append(self.method)

        if self.basis_set:
            route_commands.append(self.basis_set)

        if self.opt:
            route_commands.append(self.opt_keyword)

        if self.small_print:
            route_commands.append("SmallPrint")

        if self.route_commands:
            if isinstance(self.route_commands, str):
                route_commands.append(self.route_commands)
            else:
                route_commands.extend(self.route_commands)

        input_file = "! " + " ".join(route_commands) + "\n\n"

        if self.threads > 1:
            input_file += "%pal\n"
            input_file += f"    nprocs {self.threads}\n"
            input_file += "end\n\n"

        if self.memory:
            memory = self.memory

            if isinstance(memory, str):
                match = re.match(
                    r"\s*(\d+(?:\.\d+)?)\s*(MB|GB)?\s*",
                    memory,
                    re.IGNORECASE,
                )

                if not match:
                    raise ValueError(
                        f"Invalid ORCA memory specification: {memory}"
                    )

                memory = float(match.group(1))
                units = match.group(2)

                if units and units.upper() == "GB":
                    memory *= 1024

            input_file += f"%maxcore {int(memory)}\n\n"

        constraints = kwargs.get("constraints", [])

        if constraints:
            if not self.opt:
                raise ValueError(
                    "ORCA constraints can only be used during an optimization"
                )

            input_file += "%geom\n"
            input_file += "    Constraints\n"

            coordinate_types = {
                1: "C",
                2: "B",
                3: "A",
                4: "D",
            }

            for constraint in constraints:
                atoms = [
                    int(atom) - 1
                    for atom in str(constraint).split()
                ]

                if len(atoms) not in coordinate_types:
                    raise ValueError(
                        "ORCA constraints must contain 1 to 4 atom indices"
                    )

                coordinate_type = coordinate_types[len(atoms)]

                input_file += (
                    "        { "
                    + coordinate_type
                    + " "
                    + " ".join(map(str, atoms))
                    + " C }\n"
                )

            input_file += "    end\n"
            input_file += "end\n\n"

        for section in self.additional_sections:
            input_file += section.rstrip() + "\n\n"

        geometry = molecule.to_xyz_string(header=False)

        input_file += f"* xyz {charge} {multiplicity}\n"
        input_file += geometry
        input_file += "\n*\n"

        return input_file

    def generate_gbw(self, molecule, **kwargs):
        mol = self.minimize_molecule(molecule, **kwargs)
        return self.last_gbw_contents

    def minimize_molecule(self, molecule, **kwargs):
        name = kwargs.get("name", molecule.molecular_formula)
        log_file = kwargs.get("log_file", "")
        xyz_file = kwargs.get("xyz_file", "")
        gbw_file = kwargs.get("gbw_file", "")

        LOG.info(
            "%s molecule %s with ORCA",
            "Optimizing" if self.opt else "Single point energy for",
            molecule,
        )

        input_file = self.generate_input_file(molecule, **kwargs)

        with TemporaryDirectory() as tmpdirname:
            orca = ORCA(
                input_file,
                name=name,
                working_directory=tmpdirname,
                keep_gbw=True,
                keep_xyz=True,
            )

            try:
                returncode = orca.run()

            except ReturnCodeError as e:
                returncode = orca.returncode

                LOG.error("Error running ORCA input:\n%s", input_file)

                raise RuntimeError(
                    f"ORCA exited with return code: {returncode}"
                ) from e

            except TimeoutExpired as e:
                LOG.error("ORCA calculation timed out for %s", name)

                raise RuntimeError(
                    "ORCA calculation timed out"
                ) from e

        self.last_log_contents = orca.log_contents
        self.last_xyz_contents = orca.xyz_contents
        self.last_gbw_contents = orca.gbw_contents

        if log_file:
            Path(log_file).write_text(self.last_log_contents)

        if xyz_file and self.last_xyz_contents is not None:
            Path(xyz_file).write_text(self.last_xyz_contents)

        if gbw_file and self.last_gbw_contents is not None:
            Path(gbw_file).write_bytes(self.last_gbw_contents)

        if not self.opt:
            return copy.deepcopy(molecule)

        return Molecule.from_xyz_string(self.last_xyz_contents)

    def minimize(self, obj, **kwargs):
        if isinstance(obj, Molecule):
            return self.minimize_molecule(obj, **kwargs)
        else:
            raise NotImplementedError(
                "OrcaMinimizer only implemented for mol-CSPy Molecule objects"
            )

    def __call__(self, obj, **kwargs):
        return self.minimize(obj, **kwargs)

    def __repr__(self):
        resources = []

        if self.threads:
            resources.append(f"nprocs={self.threads}")

        if self.memory:
            resources.append(f"memory={self.memory}")

        resources = ",".join(resources)

        if resources:
            resources = f" ({resources})"

        basis = f"/{self.basis_set}" if self.basis_set else ""

        return f"<OrcaMinimizer: {self.method}{basis}{resources}>"
