# Streamlines preparation and equilibration of molecular complex for MD simulations

Whether the atomic coordinates come from experimentally determined complex structures or from co-folding AI models, they often require adjustments such as correcting ligand stereochemistry or fixing other structural details needed for molecular dynamics. `mdworks` streamlines this process by making it easy to prepare a valid protein-ligand complex and setup up and run equilibrium MD simulations with OpenMM.

# Install

## pixi

```sh
# For more details, visit https://pixi.prefix.dev/latest/installation/
$ curl -fsSL https://pixi.sh/install.sh | sh
```

## mdworks

```sh
$ git clone https://github.com/sunghunbae/mdworks.git
$ cd mdworks
$ pixi install
```

`pixi install` also installs Open Babel (the conda-forge `openbabel` package), which
`mdworks guess-smiles` uses through its Python bindings. A system `obabel` in PATH is
not used. If you install mdworks without pixi (e.g. with pip), install Open Babel with
its Python bindings into the same environment, e.g. `conda install -c conda-forge openbabel`.

## Jupyter Notebook

```sh
# Add `mdworks` environment to JupyterLab
$ python -m ipykernel install --user --name='mdworks'

# Start the Jupyter lab
$ jupyter lab
```

# Usage

## Ligand SMILES policy

Supply a correct, independently verified ligand SMILES whenever a ligand is prepared.
PDB coordinates cannot reliably determine bond orders, formal charges or stereochemistry.
`ready --ligand-name` requires nonblank `--ligand-smiles`, even when Open Babel is installed.
The Python APIs `ReadyPipeline` and `Editor.set_as_ligand` enforce the same rule.
Receptor-only preparation is unchanged.

PDB-to-SMILES inference is set aside in an optional, experimental command:

```bash
# uses the Open Babel installed by pixi; writes input_UNL_guess.smi only
$ mdworks guess-smiles input.pdb --ligand-name UNL
```

The guess is for review only and `ready` never reads it. Check it against a trusted source
(e.g. the PDB Chemical Component Dictionary), correct it, and then pass it with
`--ligand-smiles`. For the GTP of the toy test system, for example, Open Babel guesses the
wrong guanine tautomer although every heavy atom matches. The command only warns about
mismatched heavy-atom elements, multiple ligand copies, or a SMILES RDKit cannot parse.

Related code:
* `editor.guess_smiles_from_pdb_block` / `editor.ligand_residue_pdb_block`: used by
  `guess-smiles`.
* `LigandFixer._ligand_convert_pdb_to_smiles`: experimental, explicit-only legacy hook;
  it invokes Open Babel only when explicitly called without a SMILES and warns that its
  output needs expert review.
* `LigandFixer._ligand_prepare_from_smiles`: normal preparation using a supplied template;
  this is not PDB-to-SMILES inference. `set_as_ligand` calls only this method.
* `SimFileIO.load_SMILES` serializes a bond-ordered SDF molecule, not PDB coordinates;
  it is unaffected. Template-based PDB coordinate loading is also retained.

Do not treat a guessed SMILES as chemically validated or feed it into production
preparation without checking it independently.

## Command-line interface workflow

2RAP (The small G protein RAP2A in complex with GTP)

```bash
$ mdworks --help

$ mdworks ready --help

# fix input PDB using PDBFixer and PDB2PQR; the ligand (residue name UNL) is extracted,
# its bond orders are assigned from REQUIRED, verified --ligand-smiles and it is merged back
# -> input_complex.cif (also input_UNL.pdb / .sdf / .smi)
$ mdworks ready input.pdb --ligand-name UNL --ligand-smiles "$(cat input_UNL.smi)"

# optional: keep only selected residues to reduce system size for MD
# (--invert deletes everything that is NOT selected)
$ mdworks delete input_complex.cif A:1-46,A:288-298,C --invert

$ mdworks relax --help

# run restrained energy minimization (with implicit solvent)
# ligand partial charges: --charge nagl (default), am1bcc, gasteiger, mmff94, mmff94s
$ mdworks relax input_complex.cif

# build a MD system with explicit solvent (use the structure written by relax)
$ mdworks build input_complex_relaxed.pdb.gz

# run multi-stage equilibration MD simulations
$ mdworks equi input_complex_relaxed.pdb.gz

# run production MD simulations
$ mdworks prod --time 5.0 input_complex_relaxed.pdb.gz

# extend production MD simulations
$ mdworks prod --time 10.0 input_complex_relaxed.pdb.gz
# Since 5.0 ns production simulation has been already completed,
# only remaining 5.0 ns production simulation will be conducted.
# The trajectories will be appended to the production .dcd file.
```

## Python package

```py
from mdworks import ValidComplex
from mdworks.protocol import Equilibrium

# e.g. the input_complex.cif written by `mdworks ready`
vc = ValidComplex('protein_ligand_complex.cif')

# ligand partial charges ('nagl', 'am1bcc', 'gasteiger', 'mmff94', 'mmff94s')
vc.assign_ligand_charges(partial_charge_method='nagl')

# build openmm system
vc.build()

# run multi-stage equilibrium MD simulations
md = Equilibrium(vc)
md.run()
```

# Built-in Protocols

## `Relax` (Restrained Energy Minimization)

Energy minimization with positional restraints on heavy atoms (`k=1000`) in implicit solvent (`gbn2`). Similar protocol is also known as Amber Relaxation. AlphaFold’s relaxation protocol uses OpenMM with an Amber force field (typically amber99sb) and implicit solvent to perform iterative, restrained energy minimization. It resolves steric clashes and stereochemical violations by progressively weakening harmonic restraints on the backbone while minimizing the potential energy.

## `Equilibrium` (Multi-stage Equilibrium)

| Stage               | Temperature (K) | Posres (kJ/mol/nm**2) | Friction (1/ps) | Time (ps) | Timestep (fs) | Tag | 
| :------------------ | :-------------- | :-------------------- | :-------------- | :-------- | :------------ | :-- |
| Energy Minimization |                 |                 1000  |                 |           |   | _0_min |
| NVT cold            | 10              |                 1000  |              5  |      100  | 1 | _1_nvt_cold |
| NVT warm            | 10 ⟶ 300       |                 1000  |              1  |      145  | 2 | _2_nvt_warm |
| NPT posres          | 300             |            1000 ⟶ 0  |              1  |      300  | 2 | _3_npt_posres |
| NPT free            | 300             |                    0  |              1  |      500  | 2 | _4_npt_free |

## `Desmond` (Schrodinger Desmond Default Equilibrium)

1. Energy Minimization
1. Brownian Dynamics NVT, T = 10 K, small timesteps, and restraints on solute heavy atoms, 100ps, k=50
1. NVT, T = 10 K, small timesteps, and restraints on solute heavy atoms, 12ps, k=50
1. NPT, T = 10 K, and restraints on solute heavy atoms, 12ps, k=50
1. NPT and restraints on solute heavy atoms, 12ps, k=50
1. NPT and no restraints, 24ps 

Notes on positional restraint force constant, `k`: 

- `k=50` (kcal/mol/A^2) is equal to 20,920 (kJ/mol/nm^2) (1 kcal/mol/A^2 = 418.4 kJ/mol/nm^2)
- `k` is scaled down to the typically used positional restraint force constant (1000 kJ/mol/nm^2) in the current protocol


| Stage               | Temperature (K) | Posres (kJ/mol/nm**2) | Friction (1/ps) | Time (ps) | Timestep (fs) | Tag |
| :------------------ | :-------------- | :-------------------- | :-------------- | :-------- | :------------ | :-- |
| Energy Minimization |                 |                 1000  |                 |           |   | _0_min |
| Brownian            | 10              |                 1000  |         **50**  |      100  | 1 | _1_brownian |
| NVT cold            | 10              |                 1000  |              1  |       12  | 2 | _2_nvt_cold |
| NPT cold            | 10              |                  200  |              1  |       12  | 2 | _3_npt_cold |
| NPT warm            | 10 ⟶ 300       |                   40  |              1  |       12  | 2 | _4_npt_warm |
| NPT free            | 300             |                    0  |              1  |       24  | 2 | _5_npt_free |


Brownian dynamics corresponds to:

- Motion dominated by friction + random force
- Inertia negligible
- Overdamped limit of Langevin dynamics
- Langevin dynamics with very high friction and small timestep
- Use with positional restraints is recommended
- When to use:
    - Initial solvent relaxation
    - Ion placement adjustment
    - Avoids solute distortion
    - Prevents pressure spikes later

## `Production` (Production MD)

HMR (hydrogen mass repartitioning) is used by default to enable 4 femtosecond timestep.

# Tests

`test/test_cli.py` runs every command-line workflow on a tiny toy system, `test/toy.pdb`
(the 2RAP P-loop, chain A residues 10-18, with its GTP ligand; 81 heavy atoms).
The MD commands (`relax`, `build`, `equi`, `prod`) run on the CPU platform with very short
simulations (`mdworks equi --time-scale 0.001`) and are skipped when OpenMM, openff-toolkit,
openmmforcefields or openmmtools are not installed.

```sh
$ pixi run pytest test -v
```