import logging
from cspy.flex.flex_molecule import create_flex_database, add_to_flex_database, FlexMolecule
from cspy.db import CspDataStoreFlex
import argparse
from cspy.apps.setup_app import CspyApp, add_common_arguments, add_gaussian_arguments, add_orca_arguments
import sys
import numpy as np

LOG = logging.getLogger(__name__)

def main(arguments=None):
    parser = argparse.ArgumentParser(
        description="An application for generating conformational databases for flexible-molecule CSP",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    shared = argparse.ArgumentParser(add_help=False)

    shared.add_argument(
        "filenames",
        type=str,
        nargs="*",
        help="Names of the files containing molecular coordinates. These can be .xyz, .fchk,"\
        "or a mixture of both file types. Alternatively, you can specify conformational databases" \
        "along with the --jointdb to combine these into  one (see jointdb flag)",
    )
    shared.add_argument(
        "--scan_sobol",
        type=int,
        default=0,
        help="Uses a Sobol vector for the DOF scan. Specify the number of scan points required.",
    )
    shared.add_argument(
        "--scan_dofs",
        nargs="+",
        default="",
        help="A list containing the coordinates to scan. Please see documentation for information. " \
        "Atoms should be indexed starting from 1.",
    )
    shared.add_argument(
        "--coupled_scan_dofs",
        "--coupled-scan-dofs",
        action="store_true",
        default=False,
        help="Advance all scan DOFs with one shared coordinate instead of "
        "sampling their Cartesian product. Step signs control the relative "
        "numerical direction of each coordinate.",
    )
    shared.add_argument(
        "--constraints",
        nargs="+",
        default=[],
        help=(
            "A list of atom numbers you wish to constrain during a gaussian or orca optimisation." \
            "Atoms should be indexed starting from 1."
            "e.g --constraints '1 2 3' '5 6 7 8' '9' would lead to the fixing of the angle between" \
            "atoms 1,2, and 3, the dihedral angle between atoms 5, 6, 7 and 8, and the atomic" \
            "position of atom '9'."
        ),
    )
    shared.add_argument(
        "--charges",
        default="0",
        help="Charge of each molecule given in args.filenames as a single Python string in the same order as the filenames."\
        "(e.g. '0 -1 1') Note: If all molecules are neutral, then there is no need to specify "\
        "this flag.",
    )
    shared.add_argument(
        "--potential",
        default="F",
        choices=["F", "W"],
        help="Intermolecular potential type.",
    )
    shared.add_argument(
        "--multiplicities",
        default="1",
        help="Multiplicty of each molecule given in args.filenames as a single Python string "\
        "(e.g. '1 3 1') Note: If all molecules have a multiplicty of 1, then there is no need to "\
        "specify this flag.",
    )

    shared.add_argument(
        "--multipole-energy-window",
        type=float,
        default=None,
        help=(
            "Run GDMA only for conformations within a threshold (in kJ/mol) of the GM conformer."
            "By default GDMA is run for all conformations."
        ),
    )

    shared.add_argument(
        "--multipole-functional",
        default=None,
        help=(
            "Gaussian functional used to generate the FCHK for GDMA. Defaults "
            "to --functional for Gaussian scans and B3LYP for ORCA scans."
        ),
    )

    shared.add_argument(
        "--multipole-basis-set",
        default=None,
        help=(
            "Gaussian basis used to generate the FCHK for GDMA. Defaults to "
            "--basis-set for Gaussian scans and 6-311G** for ORCA scans."
        ),
    )    

    shared = add_common_arguments(shared)

    commands = parser.add_subparsers(
        dest="software",
        required=True,
        metavar="{gaussian,orca,jointdb}",
        help="Software used for multipole calculation."
        "Alternatively, provide \"jointdb\" to merge databases.",
    )

    gaussian = commands.add_parser(
        "gaussian", parents=[shared]
    )
    gaussian = add_gaussian_arguments(gaussian)

    orca = commands.add_parser(
        "orca", parents=[shared]
    )
    orca = add_orca_arguments(orca)

    jointdb = commands.add_parser(
        "jointdb", parents=[shared]
    )

    args = parser.parse_args(arguments)

    # Importing mpi4py initializes the MPI runtime on some installations.  Keep
    # it behind argument parsing so serial operations such as ``--help`` work on
    # login nodes and machines without an active MPI fabric.
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    app_name = sys.argv[0].split('/')[-1]
    app = CspyApp(app_name=app_name, args=args, rank=rank, size=size)
    app.configure_app(skip_header=args.skip_header)

    redundant = 'opt=ModRedundant' if args.constraints else ""

    if args.software == "jointdb":
        try:
            assert len(args.filenames) > 1
            for file in args.filenames:
                assert file.rsplit(".", 1)[-1] == "db"
        except AssertionError:
            raise (
                "Please make sure you have specified multiple database files (.db) to join when using the --joint-db flag"
            )
        if rank == 0:
            molecules = {}
            columns = [
                "id",
                "energy",
                "xyz_coordinates",
                "mults",
                "axes",
                "charges",
                "res",
            ]
            for file in args.filenames:
                db = CspDataStoreFlex(file)
                for row in db.select("distorted_molecules", columns):
                    molecules[row[0]] = [row[2], row[1], row[3], row[4], row[5], row[6]]
                db.disconnect()
            create_flex_database("jointDB")
            add_to_flex_database(molecules, "jointDB")

    else:
        if rank == 0:
            LOG.info(f"Using the following files: {', '.join(args.filenames)}")

        if len(args.filenames) > 1:
            if args.charges == "0":
                args.charges = ' '.join(["0" for mol in args.filenames])
            if args.multiplicities == "1":
                args.multiplicities = ' '.join(["1" for mol in args.filenames])
                
        for idx, file in enumerate(args.filenames):
            mymol = FlexMolecule()
            if file.rsplit(".", 1)[-1] == "xyz":
                mymol.init_from_xyz(file)
            elif file.rsplit(".", 1)[-1] == "fchk":
                mymol.init_from_fchk(file)
            else:
                raise TypeError(
                    "Invalid input file type: Please supply .xyz or .fchk files."
                )
            flex_label = file.rsplit(".", 1)[0]
            mymol.name = file
            charge = args.charges.split(" ")[idx]
            multiplicity = args.multiplicities.split(" ")[idx]
            internals = mymol.eval_user_dofs_str(args.scan_dofs)

            if args.software == "orca":
                orca_keywords = " ".join(
                    value
                    for value in (
                           args.dispersion_correction,
                        args.additional_args,
                    )
                    if value
                )
                orca_settings = {
                    "threads": args.orca_cpus,
                    "maxcore": args.orca_memory,
                    "route_commands": orca_keywords,
                    "opt_keyword": args.orca_opt,
                }
                g09_settings = {
                    "nprocshared": 1,
                    "mem": "2GB",
                    "pcm": None,
                }
                mymol.orca_scan(
                    internals=internals,
                    comm=comm,
                    filename_prefix=flex_label,
                    orca_args=orca_settings,
                    gaussian_args=g09_settings,
                    method=args.functional,
                    charges=charge,
                    potential=args.potential,
                    multiplicities=multiplicity,
                    basis_set=args.basis_set,
                    sobol_points=args.scan_sobol,
                    coupled_scan_dofs=args.coupled_scan_dofs,
                    constraints=args.constraints,
                    redundant=redundant,
                    multipole_energy_window=args.multipole_energy_window,
                    multipole_method=args.multipole_functional,
                    multipole_basis_set=args.multipole_basis_set,
                )
            elif args.software == "gaussian":
                g09_settings = {
                    "nprocshared": args.gaussian_cpus,
                    "mem": args.gaussian_memory,
                    "pcm": args.polarizable_continuum,
                }
                mymol.gaussian_scan(
                    internals=internals,
                    comm=comm,
                    filename_prefix=flex_label,
                    gaussian_args=g09_settings,
                    method=args.functional,
                    charges=charge,
                    potential=args.potential,
                    multiplicities=multiplicity,
                    basis_set=args.basis_set,
                    sobol_points=args.scan_sobol,
                    coupled_scan_dofs=args.coupled_scan_dofs,
                    constraints=args.constraints,
                    redundant=redundant,
                    multipole_energy_window=args.multipole_energy_window,
                    multipole_method=args.multipole_functional,
                    multipole_basis_set=args.multipole_basis_set,
                )

        if rank == 0:
            for idx, file in enumerate(args.filenames):
                dbname = file.rsplit(".", 1)[0] + "_flex.db"
                flexdb = CspDataStoreFlex(dbname)
                energies = list(flexdb.select("distorted_molecules", ["energy"]))
                energy_array = np.asarray([float(energy[0]) for energy in energies])

                num_confs = len(energy_array)
                if num_confs == 0:
                    LOG.error("Database " + dbname + " is empty. Is there a problem with your DOFs?")
                else:
                    min_en_conf = np.min(energy_array)
                    max_en_conf = np.max(energy_array)
                    dif_en_confs = max_en_conf - min_en_conf
                    LOG.info("Database " + dbname + " contains " + str(num_confs) + " conformations spanning " + str(dif_en_confs) + " kJ/mol.")


if __name__ == "__main__":
    main()
