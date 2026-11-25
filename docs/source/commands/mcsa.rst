.. _mcsa-app:

cspy-mcsa command
=================

The ``cspy-mcsa`` command performs experimentally guided Monte Carlo simulated annealing (MCSA) for molecular crystal structure prediction (CSP) and refinement. Candidate structures are sampled using a pseudo-energy that combines a lattice
energy with a bias towards reference diffraction data and, where configured, crystallographic information.

Two workflows are supported:

* **Quasi-random MCSA:** generate initial structures from molecular XYZ files and run an MCSA trajectory for each structure.
* **MCSA refinement:** use existing CIF or RES structures as starting configurations.

Reference diffraction data can be supplied as an experimental powder X-ray diffraction (PXRD) pattern or as crystallographic reflection data. A CIF can also be used to calculate reference information.

Command-line usage
------------------

.. code:: bash

   mpiexec -np <num_processes> cspy-mcsa [options] xyz_files [xyz_files ...]

Positional arguments
~~~~~~~~~~~~~~~~~~~~

* ``xyz_files`` — one or more molecular XYZ files. These are used to define the molecule(s) for structure generation.

Options
~~~~~~~

* ``-h``, ``--help`` — show the help message and exit.
* ``-g``, ``--spacegroups`` — space group or space-group set used for structure generation.
* ``-n``, ``--number-structures`` — number of structures requested for generation.
* ``--experimental_cif`` — CIF containing the reference crystal structure.
* ``--experimental_hkl`` — reference crystallographic reflection data in HKL format.
* ``--pxrd_pattern`` — measured PXRD pattern in ASCII format.
* ``--start_from_files`` — text file listing initial structures in CIF or RES format, one path per line.
* ``--ref_unit_cells`` — text file listing paired reference CIF and HKL files.
* ``--nmr_data`` — NMR data input. This option is available in the command line, but its workflow is not described here.
* ``--status-file`` — output status file.
* ``--clg-old`` — use the older crystal lattice generator.
* ``--log-level`` — set the logging level.
* ``--sleep_every_n_cores`` — sleep every *n* cores to increase memory available per active core.

Workflow
--------

Method
~~~~~~

Each MCSA trajectory explores candidate crystal configurations through trial moves, which may include molecular translations and rotations, unit-cell changes, and intramolecular degrees of freedom where applicable. A trial configuration is evaluated using a pseudo-energy of the form

.. math::

   E_\\mathrm{pseudo} = E_\\mathrm{lattice} + E_\\mathrm{bias}

The bias favours agreement with the supplied reference data. Trial moves are accepted or rejected using a Metropolis-type criterion while the annealing temperature is varied according to the configured temperature profile. The precise bias expression, move definitions, and acceptance schedule depend on the implementation and configuration.

Reference data
~~~~~~~~~~~~~~

PXRD guidance
^^^^^^^^^^^^^

To compare candidate structures with a measured PXRD pattern, provide the pattern using ``--pxrd_pattern``. A reference CIF must be supplied using ``--experimental_cif`` when the measured pattern is not supplied. In this case the application calculates a reference PXRD pattern from the CIF.

Structure-factor and unit-cell guidance
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Provide a reference CIF using ``--experimental_cif`` and reflection data using ``--experimental_hkl``. Alternative reference cells and reindexed reflection files can be supplied through ``--ref_unit_cells``. Each HKL file must correspond to the indexing of the CIF paired with it. 

Quasi-random MCSA
-----------------

The quasi-random workflow generates starting crystal structures from molecular XYZ geometry in the requested space group and then performs MCSA trajectories.

PXRD guidance with a measured pattern
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   mpiexec -np <num_processes> cspy-mcsa structure.xyz --pxrd_pattern structure.xy -g <space_group> -n <number_of_trajectories>

PXRD guidance with a pattern calculated from a CIF
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   mpiexec -np <num_processes> cspy-mcsa structure.xyz --experimental_cif structure.cif -g <space_group> -n <number_of_trajectories>

When ``--pxrd_pattern`` is omitted, ``--experimental_cif`` must be provided, so the reference PXRD pattern is calculated from the CIF.

Structure-factor and unit-cell guidance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   mpiexec -np <num_processes> cspy-mcsa structure.xyz --experimental_cif structure.cif --experimental_hkl structure.hkl -g <space_group> -n <number_of_trajectories>

Alternative reference unit cells
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Create a text file named, for example, ``ref_unit_cells.txt``. Each line contains a reference CIF followed by the HKL file indexed against that CIF:

.. code:: bash

   alternative_cell_1.cif reindexed_1.hkl
   alternative_cell_2.cif reindexed_2.hkl
   alternative_cell_3.cif reindexed_3.hkl

Run MCSA using the paired reference files:

.. code:: bash

   mpiexec -np <num_processes> cspy-mcsa structure.xyz --ref_unit_cells ref_unit_cells.txt -g <space_group> -n <number_of_trajectories>

MCSA refinement of an existing CSP landscape
--------------------------------------------

To refine an existing landscape, provide a text file to ``--start_from_files``. The file should contain one input structure path per line and may list CIF or RES files:

.. code:: bash

   candidate_001.res
   candidate_002.res
   candidate_003.res
   candidate_004.res

PXRD-guided refinement
~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   mpiexec -np <num_processes> cspy-mcsa structure.xyz --experimental_cif structure.cif --start_from_files list.txt

The CIF is used to calculate a reference PXRD pattern. To use a measured PXRD pattern, supply ``--pxrd_pattern structure.xyz`` instead.

Structure-factor and unit-cell-guided refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   mpiexec -np <num_processes> cspy-mcsa structure.xyz --experimental_cif structure.cif --experimental_hkl structure.hkl --start_from_files list.txt

If measured diffraction data is not avaialble, it can be calculated using the provided CIF file.

Multiple reference CIF/HKL pairs can alternatively be supplied:

.. code:: bash

   mpiexec -np <num_processes> cspy-mcsa structure.xyz --ref_unit_cells ref_unit_cells.txt --start_from_files list.txt

Configuration
-------------

MCSA parameters are configured in the ``[mc]`` section of ``cspy.toml``.
The following example records the settings supplied for the quasi-random workflow. 

Example ``cspy.toml``
~~~~~~~~~~~~~~~~~~~~~

.. code:: toml

   [mc]
   ENG_coefficient = 1
   PXRD_coefficient = 10
   similarity_coefficient = 0
   diffraction_overlap_coefficient = 0
   temperature_profile = "linear"
   num_steps = 1000
   initial_temperature = 2500
   final_temperature = 0
   reject_count_limit = 100
   save_frequency = 42
   save_selection = 15
   random_seed = 42
   warping_limit = 0.5
   two_theta_range = [0, 40]
   move_scale = 1.0
   move_type = "adaptive"
   spe_kind = "mace"
   move = [
       ["tra", "0.0", "0.5"],
       ["rot", "0.0", "0.05"],
       ["u_a", "0.0", "0.5"],
       ["u_l", "0.0", "0.5"],
       ["vol", "0.0", "25"],
   ]

   [dftb]
   skf_path = "/path/to/dftb/slater-koster/files/"

   [ase.mace]
   mace_model = "/path/to/your/mace_model.model"

The paths are examples and must be replaced with paths valid on the system where the calculation is run. In this example, ``spe_kind = "mace"`` selects MACE for energy evaluation; the DFTB Slater–Koster path is relevant only when the DFTB backend is selected.

Configuration parameters
~~~~~~~~~~~~~~~~~~~~~~~~

* ``ENG_coefficient`` — coefficient for the lattice-energy contribution.
* ``PXRD_coefficient`` — coefficient for the PXRD-related contribution. A value of zero disables this weighted term, subject to the implementation.
* ``similarity_coefficient`` — coefficient for the structure-factor and unit-cell contribution.
* ``diffraction_overlap_coefficient`` — coefficient for the contribution from the overlap between unindexed scattering data in reciprocal space. This methos is under development.
* ``temperature_profile`` — annealing schedule; the supplied example uses ``"linear"``. The original configuration also identifies ``"exponential"`` as an alternative.
* ``num_steps`` — number of Monte Carlo steps per trajectory.
* ``initial_temperature`` and ``final_temperature`` — starting and ending temperatures for the annealing schedule.
* ``reject_count_limit`` — rejection threshold or limit; the exact effect on termination depends on the implementation.
* ``save_frequency`` and ``save_selection`` — control saving and selection of configurations.
* ``random_seed`` — seed used for reproducibility.
* ``warping_limit`` — parameter used by the PXRD pattern comparison or warping procedure.
* ``two_theta_range`` — 2θ interval, in degrees, used for PXRD comparison.
* ``move_scale`` — global scaling factor for Monte Carlo perturbations.
* ``move_type`` — move-selection strategy.
* ``move`` — enabled move types and their two associated numerical settings.
  The listed move types are ``tra`` (translation), ``rot`` (rotation), ``u_a`` (unit-cell angles), ``u_l`` (unit-cell lengths), and ``vol`` (volume). The precise meaning of the numerical settings is defined by the move implementation.
* ``spe_kind`` — energy-evaluation backend; the example uses ``"mace"``.
* ``skf_path`` — DFTB Slater–Koster parameter directory, used with the DFTB backend.
* ``mace_model`` — path or identifier for the MACE model used for energy evaluation.

Refinement settings
~~~~~~~~~~~~~~~~~~~

For refinement, the supplied configuration uses a starting temperature of zero and a smaller move scale:

.. code:: toml

   [mc]
   initial_temperature = 0
   move_scale = 0.1

These are overrides for the ``[mc]`` section, not a complete replacement for the configuration file. At zero temperature, uphill moves are generally rejected under the standard Metropolis criterion; this setting is therefore closer to local Monte Carlo refinement than finite-temperature annealing. Ensure that ``final_temperature`` and ``temperature_profile`` are consistent with the intended refinement strategy.

Output and post-processing
--------------------------

After the configured Monte Carlo steps, final structures from the trajectories can be analysed using the stored energies, diffraction agreement, unit-cell agreement, and structural similarity, where these quantities are available. 

MCSA database contents can be exported using:

.. code:: bash

   cspy-db dump -mcsa *.db