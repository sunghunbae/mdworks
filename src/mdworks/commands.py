"""Command-line interface of mdworks (``mdworks`` entry point, built with cyclopts).

Heavy dependencies (RDKit, Gemmi, OpenMM, PDBFixer, PDB2PQR, OpenFF, openmmtools) are
imported inside each command, so ``mdworks --help`` and light commands start quickly
and only the libraries a command actually needs are loaded.
"""

import shutil
import cyclopts


def _get_version() -> str:
    """Return the installed mdworks version (used by ``mdworks --version``)."""
    from mdworks import __version__
    return __version__


# Cyclopts ships a built-in --version handler, so there's no need for a
# manual version_callback / @app.callback() the way Typer required.

app = cyclopts.App(name="mdworks", help="mdworks", version=_get_version)

# def command(posistional_only, /, standard(both), *, key_words_only):

@app.command
def cifinfo(filename: str, /):
    """Get information from mmCIF

    Parameters
    ----------
    filename: str
        Input .cif filename.
    """
    from mdworks import mmcif

    mmcif.info(filename)


@app.command
def cif2seq(filename: str, /):
    """Get missing residue(s) and sequence from mmCIF

    - Full sequence
    - Coordinate sequence with missing residues (`-`)

    Parameters
    ----------
    filename: str
        Input .cif filename.
    """
    import gemmi
    from mdworks import mmcif

    coor_seq = mmcif.get_residue_poly_sequences(filename)
    auth_seq = mmcif.get_entity_poly_sequences(filename)

    # Align the full (entity) sequence with the coordinate sequence of each chain.
    # Both dicts are keyed by chain id; get_entity_poly_sequences falls back to
    # entity ids when _entity_poly.pdbx_strand_id is missing.
    for chain_id, seq in coor_seq.items():
        if chain_id not in auth_seq or not seq:
            print(f'chain {chain_id}: no full sequence to align')
            continue
        # Gemmi pairwise alignment (Needleman-Wunsch with free end gaps); unlike the
        # former Biopython local alignment it keeps the termini, so missing N/C-terminal
        # residues are shown as '-' as well.
        full_seq = auth_seq[chain_id]
        result = gemmi.align_string_sequences(list(full_seq), list(seq), [])
        print(f'chain {chain_id}')
        print(result.add_gaps(full_seq, 1))
        print(result.add_gaps(seq, 2))
        print(f'  cigar={result.cigar_str()}')
        print(f'  length={len(full_seq)} matches={result.match_count} '
              f'identity={result.calculate_identity():.1f}%')

    ligand = mmcif.get_nonpoly_chains_and_residues(filename)
    print(ligand)


@app.command
def cif2pdb(filename: str, /):
    """Convert mmCIF to PDB

    Parameters
    ----------
    filename: str
        Input .cif filename.
    """
    print(f'converting {filename} to .pdb')
    from mdworks.editor import Editor

    Editor.load(filename).write(format='pdb')


@app.command
def pdb2cif(filename: str, /):
    """Convert PDB to mmCIF

    Parameters
    ----------
    filename: str
        Input .cif filename.
    """
    print(f'converting {filename} to .cif')
    from mdworks.editor import Editor

    Editor.load(filename).write(format='cif')


@app.command
def peek(filename: str, /):
    """Peek and show summary of model(s) and chain(s)

    Parameters
    ----------
    filename: str
        Input .pdb or .cif filename.
    """
    from mdworks.editor import Editor

    Editor.load(filename).summary()



@app.command
def delete(filename: str, selection: str = "", /, *, tag: str = 'del', invert: bool = False):
    """Delete chain(s) and residue(s)

    Parameters
    ----------
    filename: str
        Input .pdb or .cif filename.
    selection: str
        Select chain:residues to remove: ex. A:1-30,A:200-230,B:1-10,C,D:1
    tag: str
        Output tag
    invert: bool
        Invert selection
    """
    from mdworks.editor import Editor

    Editor.load(filename).select(expr=selection).delete(invert=invert).write(tag=tag,compress=True)




@app.command
def reorder(filename: str, /, *, tag: str = 'ord'):
    """Reorder chain(s) by chain id

    Parameters
    ----------
    filename: str
        Input .pdb or .cif filename.
    tag: str
        Output tag
    """
    from mdworks.editor import Editor

    Editor.load(filename).reorder_chains().write(tag=tag)


@app.command
def rename(filename: str, subs: str, /, *, tag: str = 'ren'):
    """Rename chain id(s) and residue(s)

    Parameters
    ----------
    filename: str
        Input .pdb or .cif filename.
    subs: str
        Rename chain id or residues seqid. ex. A/B,B/C (A->B, B->C), A:1/A:100 (A:1 -> A:100)
    tag: str
        Output tag
    """
    from mdworks.editor import Editor

    Editor.load(filename).rename(subs= subs).write(tag=tag)


@app.command
def split(filename: str, /):
    """Split and write individual model(s)

    Parameters
    ----------
    filename: str
        Input .pdb or .cif filename.
    """
    from mdworks.editor import Editor

    Editor.load(filename).write(split=True)


@app.command
def ready(
    filename: str,
    /,
    *,
    ligand_name: str = "",
    ligand_smiles: str = "",
    ligand_max_displacement: float = 0.2,
    remove_altloc: bool = True,
    keep_waters: bool = False,
    separate_hetgens: bool = False,
    zinc: bool = True,
    keep_terminals: bool = True,
    obabel: str | None = shutil.which("obabel"),
    ph: float = 7.4,
):
    """Ready the structure for relax

    Parameters
    ----------
    filename: str
        Input .pdb or .cif filename.
    ligand_name: str
        Ligand residue name
    ligand_smiles: str
        Correct, verified ligand SMILES (required with --ligand-name; never inferred).
    ligand_max_displacement: float
        Distance (A) each ligand heavy atom may move from the input position without
        penalty during the restrained MMFF optimization. Smaller keeps the input pose
        closer; larger lets MMFF fix poor input geometry.
    remove_altloc: bool
        Remove alternative conformation (altloc)
    keep_waters: bool
        Keep waters or not
    separate_hetgens: bool
        Separate chains for hetgens (Zn, ligand, ...)
    zinc: bool
        Handle zinc related issue
    keep_terminals: bool
        Keep input N/C-terminals or add missing residues at N/C-terminals
    obabel: str
        Ignored compatibility option; PDB-to-SMILES inference is disabled in ready.
    ph: float
        Target pH for protonation
    """
    from mdworks.ready import ReadyPipeline

    ReadyPipeline(
        in_file= filename,
        ligand_resname= ligand_name,
        ligand_smiles= ligand_smiles,
        ligand_max_displacement= ligand_max_displacement,
        remove_altloc= remove_altloc,
        keep_waters= keep_waters,
        separate_hetgens= separate_hetgens,
        zinc= zinc,
        keep_terminals= keep_terminals,
        obabel= obabel,
        target_ph= ph,
    ).run()


@app.command
def guess_smiles(
    filename: str,
    /,
    *,
    ligand_name: str,
    obabel: str | None = None,
    output: str = "",
):
    """EXPERIMENTAL: guess a ligand SMILES from its PDB coordinates (Open Babel), for review

    Bond orders, formal charges, tautomers and stereochemistry perceived from
    coordinates are often wrong. The guess is only written to a `_guess.smi` file;
    `ready` never uses it. Check it against a trusted source (e.g. the PDB Chemical
    Component Dictionary or the ligand's registration record), correct it, and pass the
    verified SMILES to `mdworks ready --ligand-smiles`.

    Parameters
    ----------
    filename: str
        Input .pdb or .cif filename.
    ligand_name: str
        Ligand residue name (the first copy is used).
    obabel: str
        Path to the obabel executable. Defaults to obabel in PATH.
    output: str
        Output .smi filename. Defaults to `<prefix>_<ligand_name>_guess.smi`.
    """
    from collections import Counter
    from pathlib import Path
    from rdkit import Chem
    from mdworks.editor import ligand_residue_pdb_block, guess_smiles_from_pdb_block

    in_path = Path(filename)
    prefix = in_path.name.removesuffix("".join(in_path.suffixes))
    out_path = Path(output) if output else in_path.parent / f"{prefix}_{ligand_name}_guess.smi"

    pdb_block, n_copies = ligand_residue_pdb_block(in_path, ligand_name)
    smiles = guess_smiles_from_pdb_block(pdb_block, obabel)

    # sanity check: heavy-atom elements of the guess vs. the input residue
    pdb_mol = Chem.MolFromPDBBlock(pdb_block, removeHs=True, sanitize=False)
    guess_mol = Chem.MolFromSmiles(smiles)
    heavy = lambda m: Counter(a.GetSymbol() for a in m.GetAtoms() if a.GetAtomicNum() > 1)
    notes = []
    if n_copies > 1:
        notes.append(f"{n_copies} copies of {ligand_name}; the first one was used")
    if guess_mol is None:
        notes.append("RDKit cannot parse the guessed SMILES")
    elif pdb_mol is not None and heavy(guess_mol) != heavy(pdb_mol):
        notes.append(f"heavy atoms differ from the input residue: "
                     f"guess {dict(heavy(guess_mol))} vs input {dict(heavy(pdb_mol))}")

    out_path.write_text(f"{smiles}\n")
    print(f"GUESSED (unverified) SMILES of {ligand_name}: {smiles}")
    for note in notes:
        print(f"WARNING: {note}")
    print(f"written to {out_path}")
    print("Verify bond orders, formal charges, tautomer and stereochemistry before using it "
          "with `mdworks ready --ligand-smiles`.")


@app.command
def relax(
    filename: str,
    /,
    *,
    charge: str = "nagl",
    ff_ligand: str = "openff-2.2.1.offxml",
    ff_protein: str = "amber/protein.ff14SB.xml",
    solvent: str = "gbn2",
    posres: float = 1000.0,
    maxiter: int = 5000,
    tolerance: float = 0.1,
    workdir: str = ".",
    platform: str = "CUDA",
    devices: str = "0",
):
    """Build and relax valid complex system by restrained energy minimization in implicit solvent

    Parameters
    ----------
    filename: str
        Input .pdb or .cif filename
    smiles: str
        Ligand SMILES
    ligand: str
        Ligand residue name
    charge: str
        Partial charge method for ligand [nagl/am1bcc/gasteiger/mmff94/mmff94s].
    ff_ligand: str
        Force field for ligand
    ff_protein: str
        Force field for protein
    solvent: str
        Solvent model (gbn2/obc2/gbn1/obc1).
    posres: float
        Force constant for positional restraints
    maxiter: int
        Max. iteration
    tolerance: float
        Tolerance
    workdir: str
        Working directory for the simulation
    platform: str
        Platform for the simulation (e.g., CUDA, OpenCL, CPU)
    devices: str
        GPU devices for the simulation (e.g., '0', '0,1')
    """
    from mdworks.validcomplex import ValidComplex
    from mdworks.protocol.relax import Relax

    vc = ValidComplex(filename)
    vc.assign_ligand_charges(partial_charge_method=charge)
    # if we use 'import' for ligand charges, ligand chain id and residue number are unknown and will be
    # set to 'UNK' and '0', respectively.
    vc.build(ff_ligand=ff_ligand, ff_protein=ff_protein, solvent=solvent, posres=posres)
    em = Relax(
        vc,
        maxiter=maxiter,
        tolerance=tolerance,
        workdir=workdir,
        platform=platform,
        devices=devices,
    )
    em.run()


@app.command
def build(
    filename: str,
    /,
    *,
    charge: str = "nagl",
    ff_ligand: str = "openff-2.2.1.offxml",
    ff_protein: str = "amber/protein.ff14SB.xml",
    ff_water: str = "amber/tip3p_standard.xml",
    solvent: str = "tip3p",
    box_padding: float = 1.0,
    salt_conc: float = 0.15,
    positive_ion: str = "Na+",
    negative_ion: str = "Cl-",
    h_mass_factor: float = 3.0,
    
):
    """Build a MD system with explicit/implicit water box

    Parameters
    ----------
    filename: str
        Input .pdb or .cif filename
    charge: str
        Partial charge method for ligand [nagl/am1bcc/gasteiger/mmff94/mmff94s].
    ff_ligand: str
        Force field for ligand
    ff_protein: str
        Force field for protein
    ff_water: str
        Force field for water.
    solvent: str
        Solvent model (tip3p/gbn2/obc2/gbn1/obc1).
    box_padding: float
        Box padding in Nanometer.
    salt_conc: float
        Salt concentration in Molar.
    positive_ion: str
        Positive ion type.
    negative_ion: str
        Negative ion type.
    h_mass_factor: float
        Hydrogen mass factor.
    """    

    from mdworks.validcomplex import ValidComplex

    vc = ValidComplex(filename)
    vc.assign_ligand_charges(partial_charge_method= charge)
    # vc.save_protein()
    vc.build(
        ff_ligand=ff_ligand,
        ff_protein=ff_protein,
        ff_water=ff_water,
        solvent=solvent,
        box_padding=box_padding,
        salt_conc=salt_conc,
        positive_ion=positive_ion,
        negative_ion=negative_ion,
        h_mass_factor=h_mass_factor,
    )


@app.command
def equi(
    filename: str,
    /,
    *,
    desmond: bool = False,
    time_scale: float = 1.0,
    temperature: float = 300.0,
    pressure: float = 1.0,
    workdir: str = ".",
    platform: str = "CUDA",
    devices: str = "0",
):
    """Run multi-stage equilibration MD

    Parameters
    ----------
    filename: str
        Filename (.pdb, .pdb.gz, .cif, .cif.gz) for prefix
    desmond: bool
        Use Desmond-like protocol
    time_scale: float
        Multiply every stage time by this factor (e.g. 0.001 for a quick test)
    temperature: float
        Temperature in Kelvin
    pressure: float
        Pressure in Bar
    workdir: str
        Working directory for the simulation
    platform: str
        Platform for the simulation (e.g., CUDA, OpenCL, CPU)
    devices: str
        GPU devices for the simulation (e.g., '0', '0,1')
    """
    if desmond:
        from mdworks.protocol.desmond import Desmond

        md = Desmond(
            filename,
            temperature=temperature,
            pressure=pressure,
            workdir=workdir,
            platform=platform,
            devices=devices,
            time_scale=time_scale,
        )
    else:
        from mdworks.protocol.equilibrium import Equilibrium

        md = Equilibrium(
            filename,
            temperature=temperature,
            pressure=pressure,
            workdir=workdir,
            platform=platform,
            devices=devices,
            time_scale=time_scale,
        )
    md.run()


@app.command
def prod(
    filename: str,
    /,
    *,
    temperature: float = 300.0,
    pressure: float = 1.0,
    time: float = 10.0,
    timestep: float = 2.0,
    hmr: bool = True,
    state_data_interval: float = 100.0,
    trajectory_interval: float = 100.0,
    checkpoint_interval: float = 100.0,
    workdir: str = ".",
    platform: str = "CUDA",
    devices: str = "0",
):
    """Run production MD

    Parameters
    ----------
    filename: str
        Filename (.pdb, .pdb.gz, .cif, .cif.gz) for prefix
    temperature: float
        Temperature in Kelvin
    pressure: float
        Pressure in Bar
    time: float
        Simulation time in ns
    timestep: float
        Simulation timestep in fs
    hmr: bool
        Use HMR (Hydrogen Mass Repartitioning).
    state_data_interval: float
        State data interval in ps
    trajectory_interval: float
        Trajectory interval in ps
    checkpoint_interval: float
        Checkpoint interval in ps
    workdir: str
        Working directory for the simulation
    platform: str
        Platform for the simulation (e.g., CUDA, OpenCL, CPU)
    devices: str
        GPU devices for the simulation (e.g., '0', '0,1')
    """
    from mdworks.protocol.production import Production

    md = Production(
        filename,
        temperature=temperature,
        pressure=pressure,
        time=time,
        timestep=timestep,
        hmr=hmr,
        state_data_interval=state_data_interval,
        trajectory_interval=trajectory_interval,
        checkpoint_interval=checkpoint_interval,
        workdir=workdir,
        platform=platform,
        devices=devices,
    )
    md.run()


if __name__ == '__main__':
    app()
