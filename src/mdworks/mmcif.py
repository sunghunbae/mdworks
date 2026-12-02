"""mmCIF helpers: sequences, non-polymer residues and quick information (Gemmi based).

These functions used to rely on Biopython (MMCIFParser, MMCIF2Dict, seq1); they now use
Gemmi only, which also reads gzipped files (.cif.gz) directly.
"""

from pathlib import Path
from collections import defaultdict
import logging

import gemmi


logger = logging.getLogger(__name__)


# Three-letter -> one-letter codes, equivalent to Biopython's
# Bio.Data.PDBData.protein_letters_3to1_extended (used by Bio.SeqUtils.seq1).
_PROTEIN_3TO1_EXTENDED = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "ASX": "B", "GLX": "Z", "XAA": "X", "XLE": "J", "SEC": "U", "PYL": "O",
}

# Mapping used for coordinate (ATOM record) sequences; same as the former
# seq1(resname, custom_map={"SEC": "C", "MSE": "M"}).
_COORD_3TO1 = {**_PROTEIN_3TO1_EXTENDED, "SEC": "C", "MSE": "M"}

# Mapping used for _entity_poly_seq (full) sequences.
_ENTITY_3TO1 = {**_PROTEIN_3TO1_EXTENDED, "MSE": "M"}


def convert_to_pdb(infile: str, find_missing_residues: bool = False) -> None:
    """Fix, solvate and minimize a protein with PDBFixer/OpenMM and save it without solvent.

    Missing heavy atoms and hydrogens are added, the system is solvated (1 nm padding,
    0.15 M salt), and minimized with Amber14 and 1000 kJ/mol/nm^2 heavy-atom restraints.
    The result is written to `<parent>/<prefix>_minimized.pdb`. Ligands are not handled.

    Args:
        infile (str): input .pdb or .cif filename.
        find_missing_residues (bool, optional): also build missing residues. Defaults to False.
    """
    from pdbfixer import PDBFixer
    from openmm import app, unit, LangevinIntegrator, CustomExternalForce

    fixer = PDBFixer(infile)

    prefix = Path(infile).stem
    parent = Path(infile).parent

    if find_missing_residues:
        fixer.findMissingResidues()
    else:
        fixer.missingResidues = {}  # bypass logic

    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens()

    # solvate
    fixer.addSolvent(
        padding= 1.0 * unit.nanometer,
        ionicStrength= 0.15 * unit.molar
    )

    # TODO: what about ligand?

    # Create OpenMM system
    forcefield = app.ForceField(
        "amber14-all.xml",
        "amber14/tip3pfb.xml"
    )

    system = forcefield.createSystem(
        fixer.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1 * unit.nanometer,
        constraints=app.HBonds
    )

    # heavy-atom restraints
    restraint = CustomExternalForce("k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    restraint.addGlobalParameter("k", 1000 * unit.kilojoule_per_mole/unit.nanometer**2)

    for p in ["x0", "y0", "z0"]:
        restraint.addPerParticleParameter(p)

    atoms = list(fixer.topology.atoms())
    for i, pos in enumerate(fixer.positions):
        if atoms[i].element.symbol != "H":
            restraint.addParticle(i, pos.value_in_unit(unit.nanometer))
    system.addForce(restraint)

    integrator = LangevinIntegrator(
        300 * unit.kelvin,
        1 / unit.picosecond,
        0.002 * unit.picoseconds
    )

    simulation = app.Simulation(
        fixer.topology,
        system,
        integrator
    )

    simulation.context.setPositions(fixer.positions)

    logger.info("energy minimization...")
    simulation.minimizeEnergy(
        tolerance = 0.1 * unit.kilojoule_per_mole / unit.nanometer,
        maxIterations= 2000
    )
    state = simulation.context.getState(getPositions=True)

    # Save minimized structure (without solvent)
    modeller = app.Modeller(simulation.topology, 
                            state.getPositions())

    # remove solvent/ions
    to_delete = []
    for res in modeller.topology.residues():
        if res.name in ["HOH", "WAT", "TIP3", "TIP3P", "NA", "CL", "K"]:
            to_delete.append(res)
    modeller.delete(to_delete)

    outfile = parent / f"{prefix}_minimized.pdb"
    with open(outfile, "w") as f:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, f)

    logger.info(f"energy minimization completed - {outfile}")

    # # Short relaxation MD
    # print("Short relaxation MD")
    # simulation.context.setVelocitiesToTemperature(300*unit.kelvin)
    # for i, k in enumerate([1000.0, 100.0, 10.0, 1.0]):
    #     print(f"NVT with k={k} kJ/mol/nm**2")
    #     restraint.setGlobalParameterDefaultValue(
    #         0, 
    #         k * unit.kilojoule_per_mole/unit.nanometer**2,
    #         )
    #     simulation.step(10000)  # ~20 ps
    #     state = simulation.context.getState(getPositions=True)
    #     with open(f"relaxed_{i}.pdb", "w") as f:
    #         app.PDBFile.writeFile(
    #             simulation.topology,
    #             state.getPositions(),
    #             f
    #         )
        

"""
    On chain ID:

    🔹 _atom_site.label_asym_id : PDB-assigned (standardized) chain ID

    Generated by the wwPDB during deposition/validation.
    Designed to be unique, consistent, and unambiguous.
    Ensures that every entity (polymer, ligand, ion, water) gets a clean chain identifier.
    Used by downstream software and many standardized pipelines.
    Stable even when authors use duplicate or non-standard chain IDs.
    This is the canonical chain ID within the mmCIF data model.

    🔹 _atom_site.auth_asym_id - Author-provided chain ID

    Comes exactly as the experimentalists wrote it in their original model or PDB file.
    May contain:
    Duplicate chain IDs
    Empty chain IDs
    Non-alphanumeric characters
    Chain IDs that differ from PDB conventions
    Useful for matching original publications, manuscripts, or deposited scripts.
    This is the raw chain ID as the authors intended.

    🔍 Why mmCIF stores both?
    PDB format (old .pdb files) allowed only a single-letter chain ID and had many legacy constraints. Authors often used quirky identifiers or had structural reasons for using duplicates.
    mmCIF removes the ambiguity by storing both:
    auth_asym_id → for historical and scientific reproducibility
    label_asym_id → for clean programmatic use
"""

def test_chain_id(path: str | Path) -> None:
    """Print whether the mmCIF has `_atom_site.auth_asym_id` and `_atom_site.label_asym_id`.

    Args:
        path (str | Path): input .cif or .cif.gz filename.
    """
    block = gemmi.cif.read(str(path))[0]
    print(len(block.find_values("_atom_site.auth_asym_id")) > 0)   # True/False
    print(len(block.find_values("_atom_site.label_asym_id")) > 0)  # True/False


def get_nonpoly_chains_and_residues(path: str | Path, model_index: int = 0) -> dict:
    """Return the non-polymer residues (HETATM records: ligands, ions, waters) per chain.

    Residues are grouped by `_atom_site.label_asym_id` (Gemmi subchain), falling back
    to the author chain id when it is missing.

    Output Example:
        {'B': [{'name': 'MG', 'resseq': 181}], 'C': [{'name': 'GTP', 'resseq': 180}], ...}

    Args:
        path (str | Path): input .cif or .cif.gz filename.
        model_index (int, optional): index of the model to read. Defaults to 0.

    Returns:
        dict: {chain id: [{'name': residue name, 'resseq': author residue number}, ...]}
    """
    structure = gemmi.read_structure(str(path))

    nonpoly_residues = defaultdict(list)
    for mi, model in enumerate(structure):
        if mi != model_index:
            continue
        for chain in model:
            for residue in chain:
                # group_PDB HETATM (ligands, ions, modified residues, waters) -> 'H'
                # group_PDB ATOM -> 'A'
                if residue.het_flag == 'H':
                    chainId = residue.subchain or chain.name
                    nonpoly_residues[chainId].append({
                        "name": residue.name,    # three-letter code
                        "resseq": residue.seqid.num,
                    })

    return dict(nonpoly_residues)


def get_residue_poly_sequences(path: str | Path, model_index: int = 0) -> dict:
    """Return sequences per chain from ATOM records as one-letter strings.

    Output Example:
        {'A': 'MTEYKLVVVGADGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTASAMRDQYMRTGEGFLCV
        FAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRKHKEK'}

    Only ATOM records are used (HETATM records such as waters, ligands and
    HETATM-modified residues are skipped); unknown residue names become 'X'.

    Args:
        path (str | Path): input .cif, .cif.gz or .pdb filename.
        model_index (int, optional): index of the model to read. Defaults to 0.

    Returns:
        dict: {author chain id: one-letter sequence}
    """
    structure = gemmi.read_structure(str(path))
    model = structure[model_index]

    letters = {}
    seen_resseq_ins = defaultdict(set)
    for chain in model:
        chainId = chain.name  # author chain id (auth_asym_id)
        seq = letters.setdefault(chainId, [])
        for res in chain:
            # skip HETATM groups (water, ligands); 'A' = ATOM, 'H' = HETATM
            if res.het_flag != 'A':
                continue
            # use resseq+icode to avoid duplicates from microheterogeneity
            key = (res.seqid.num, res.seqid.icode)
            if key in seen_resseq_ins[chainId]:
                continue
            seen_resseq_ins[chainId].add(key)
            seq.append(_COORD_3TO1.get(res.name.upper(), "X"))

    return {k: "".join(v) for k, v in letters.items()}


def get_entity_poly_sequences(path: str | Path) -> dict:
    """Return the full (deposited) polymer sequence of each chain from `_entity_poly_seq`.

    Entities are expanded to chains with `_entity_poly.pdbx_strand_id`; when that item is
    missing, the entity id is used as the key. Unknown monomers become 'X'.

    Args:
        path (str | Path): input .cif or .cif.gz filename.

    Returns:
        dict: {chain id (or entity id): one-letter sequence}. Empty if the file has no
            `_entity_poly_seq` category.
    """
    block = gemmi.cif.read(str(path))[0]

    # Group by entity_id and order by .num (residue index within the polymer)
    per_entity = {}
    for row in block.find("_entity_poly_seq.", ["entity_id", "mon_id", "num"]):
        per_entity.setdefault(row.str(0), []).append((int(row.str(2)), row.str(1)))

    for e in per_entity:
        per_entity[e].sort(key=lambda x: x[0])

    # Convert to one-letter
    per_entity_seq = {e: "".join(_ENTITY_3TO1.get(mon, "X") for _, mon in rows)
                      for e, rows in per_entity.items()}

    # Map entity → chain(s) using _entity_poly.pdbx_strand_id (can be comma-separated)
    chains_by_entity = {}
    for row in block.find("_entity_poly.", ["entity_id", "pdbx_strand_id"]):
        # strands can be like "A,B" or "A"
        chains_by_entity[row.str(0)] = [s.strip() for s in row.str(1).split(",")]

    # Expand entity sequences to per-chain sequences
    per_chain_seq = {}
    for e, seq in per_entity_seq.items():
        chains = chains_by_entity.get(e, [e])  # fall back to entity id
        for ch in chains:
            per_chain_seq[ch] = seq

    return per_chain_seq



def info(path: str | Path) -> None:
    """Print the polymer sequences and the non-polymer residues of an mmCIF file.

    Args:
        path (str | Path): input .cif or .cif.gz filename.
    """
    print("gemmi version:", gemmi.__version__)
    poly = get_residue_poly_sequences(path)
    non_poly = get_nonpoly_chains_and_residues(path)
    for k, v in poly.items():
        print(f'id: {k}\nsequence: {v}')

    for k, arr in non_poly.items():
        print(f'\nid: {k}')
        for w in arr:
            for kk, vv in w.items():
                print(f'  {kk}: {vv}', end=" ")
        print()