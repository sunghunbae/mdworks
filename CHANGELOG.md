## 0.30.1
* Open Babel (`openbabel`, conda-forge) is now a pixi dependency. `guess-smiles` uses
  its Python bindings in the mdworks environment instead of an `obabel` executable in PATH.
* **Breaking** removed the `--obabel` option from `ready` and `guess-smiles`, and the
  `obabel` argument from `ReadyPipeline`, `Editor.set_as_ligand`,
  `editor.guess_smiles_from_pdb_block` and `LigandFixer._ligand_convert_pdb_to_smiles`.
* Removed the commented-out legacy obabel conversion code from `editor.py`.
* README: Open Babel install notes.

## 0.30.0
* **Breaking** [`ready`] ligand preparation now requires a correct user-supplied SMILES
  (`--ligand-smiles`); missing or blank SMILES fails even when Open Babel is available,
  instead of silently guessing it. Receptor-only preparation is unchanged. The same
  applies to `ReadyPipeline` and `Editor.set_as_ligand`.
* Separated template-based preparation from the preserved experimental PDB-to-SMILES
  hook.
* [`guess-smiles`] new optional, experimental command: guesses a ligand SMILES from its
  PDB coordinates with Open Babel and writes `<prefix>_<ligand>_guess.smi` for review only
  (never used by `ready`); warns about heavy-atom mismatches and multiple ligand copies.
* Kept obabel arguments as ignored compatibility options in normal preparation.

## 0.29.0
- [CLI] faster startup: heavy libraries are imported lazily, only by the command that needs them (`mdworks --help` ~1.3 s -> ~0.4 s)
- [`cifinfo`/`cif2seq`] mmCIF helpers use gemmi instead of Biopython (same results; reads .cif.gz); `biopython` is no longer a dependency
- [`cif2seq`] missing N/C-terminal residues are shown as `-` too (Biopython's local alignment dropped them)
- [`equi`] added `--time-scale` to scale all stage times (e.g. 0.001 for a quick test)
- [`relax`/`equi`/`prod`] `--platform CPU`, or a missing CUDA/OpenCL platform, now uses the OpenMM CPU platform instead of Reference
- [`build`] the ligand SDF is found when building from the relaxed structure (`x_complex_relaxed.pdb.gz`)
- [`split`] fixed crash; gzipped output files get a `.gz` extension
- [`pdb2cif`/`cif2pdb`] output names no longer end with `_` (`x.cif.gz` instead of `x_.cif.gz`)
- [`ready`] added `--ligand-max-displacement` (default 0.2 A) for the restrained MMFF ligand optimization
- [`ready`] fixed ligand atom mapping that scrambled ligand coordinates, kept ligand bond orders/charges, ligand step without obabel when a SMILES is given, receptor written from the PDBFixer result, no duplicated log lines
- [`Editor`] `merge()` renames clashing chain ids
- [`ValidComplex`/protocols] fixes for state/complex loading, logger handlers, barostat temperature, stage settings, positional restraints and clash check
- [`Diagnosis`/`MDAnalyzer`] fixed crashes (close contacts, FEL, complete analysis) and frame times
- docstrings for all modules, classes and functions; README examples fixed
- tests: `test/test_cli.py` runs every CLI workflow on the toy system `test/toy.pdb` (2RAP P-loop + GTP); `pytest` added to the pixi dependencies
- notebook `equilibrium-md-alanine`: writes to `notebooks/alanine_run`, passes the platform to `Production`

## 0.26.2
- [`ready`] automatically correct non-standard chaid id (ex. A-2 to B)
- [`ready`] set `--separate-hetgen` as False by default
- [`ready`] fixer saves fixed receptor instead of fixed complex
- [`ready`] handles presence of multiple ligands (ex. two ligands in each protomer in a dimer)
- [`ready`] fixing ligand is performed within Editor
- [`relax`] charge assignment for multiple ligands
- 
   
## 0.17.0
- added `--desmond` option to `mdworks equi` command
- added `relax` protocol
- added `mdworks relax` command

## 0.12.0
- added CLI `equi` to run equilibrium MD simulation
  
## 0.11.1
- added implicit solvent option (`gbn2`, `obc2`)
- Zn, Mg and other ions are not supported by implicit solvent model and requires explicit solvent model
- Hydrogen mass partioning is only for explicit solvent model
  
## 0.10.0
- added CLI `guess_smiles` to get SMILES string from a ligand PDB file

## 0.9.0
- added CLI `ready` to prepare receptor which isolates and merges ligand after processing

## 0.2.0
- added CustomMinimizationReporter

## 0.1.0
- ValidComplex class
    - Handles protein-ligand complex in .cif format
    - Protein only in .cif format
    - Issues with OpenFold3
        - OpenFold3 generates flat geometries instead of tetrahedral for undefined chiral center(s)
        - OpenFold3 does not generate hydrogen atoms
    - Issues with OpenEye Spruce
        - Spruce cannot assign either (S) nor (R) to these flat carbon atoms
        - Spruce arbitrarily assigns double bond when inferring structures from coordinates
    - Issue with OpenForceField `Molecule.from_pdb_and_smiles()`
        - not robust enough
- emulating Schrodinger Desmond default protocol with OpenMM
    - Brownian dynamics after energy minimization
    - NPT at 10 K