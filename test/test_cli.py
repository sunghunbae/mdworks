"""Tests for every mdworks command-line workflow, using the toy system test/toy.pdb.

The toy system is the 2RAP P-loop (chain A residues 10-18) with its GTP ligand,
heavy atoms only (81 atoms).

* Structure commands (peek, pdb2cif, cif2pdb, cifinfo, cif2seq, delete, reorder, rename,
  split) need gemmi only.
* ready also needs RDKit, PDBFixer and PDB2PQR.
* relax, build, equi and prod also need OpenMM, openff-toolkit, openmmforcefields and
  openmmtools; these tests are skipped when any of them is missing. They run on the CPU
  platform with very short simulations, so they check that each step runs and writes its
  outputs, not the physics.

Run with:  pytest test/test_cli.py -v
"""

import importlib
import shutil
from pathlib import Path

import gemmi
import pytest

from mdworks.commands import app


HERE = Path(__file__).parent
TOY = HERE / "toy.pdb"
RAP = HERE / "2RAP.cif"
GTP_SMILES = ("c1nc2c(n1[C@H]3[C@@H]([C@@H]([C@H](O3)CO[P@](=O)(O)O[P@](=O)(O)OP(=O)(O)O)O)O)"
              "N=C(NC2=O)N")
TOY_ATOMS = 81


def _have(*modules: str) -> bool:
    """Return True if all `modules` can be imported."""
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception:
            return False
    return True


needs_ready = pytest.mark.skipif(
    not _have("rdkit", "pdbfixer", "pdb2pqr", "openmm"),
    reason="ready needs rdkit, pdbfixer, pdb2pqr and openmm")

needs_md = pytest.mark.skipif(
    not _have("rdkit", "pdbfixer", "pdb2pqr", "openmm", "openff.toolkit",
              "openmmforcefields.generators", "openmmtools.testsystems"),
    reason="MD commands need openmm, openff-toolkit, openmmforcefields and openmmtools")


def mdworks(*args) -> None:
    """Run `mdworks <args>` in-process; fail if it exits with a non-zero code."""
    tokens = [str(a) for a in args]
    try:
        app(tokens)
    except SystemExit as e:
        assert e.code in (0, None), f"mdworks {' '.join(tokens)} exited with {e.code}"


def read(path: str | Path) -> gemmi.Structure:
    """Read a structure file (pdb/cif, optionally gzipped) with gemmi."""
    assert Path(path).exists(), f"{path} was not written"
    return gemmi.read_structure(str(path))


def n_atoms(st: gemmi.Structure) -> int:
    """Number of atoms in the first model."""
    return sum(len(r) for c in st[0] for r in c)


def residues(st: gemmi.Structure) -> list[tuple[str, str, int]]:
    """[(chain, residue name, residue number), ...] of the first model."""
    return [(c.name, r.name, r.seqid.num) for c in st[0] for r in c]


@pytest.fixture
def work(tmp_path, monkeypatch):
    """Empty working directory (CWD) with a copy of the toy system."""
    shutil.copy(TOY, tmp_path / "toy.pdb")
    monkeypatch.chdir(tmp_path)
    return tmp_path


# --------------------------------------------------------------------------- #
# general
# --------------------------------------------------------------------------- #

def test_toy_system():
    """The toy system has 9 receptor residues and one GTP ligand."""
    st = read(TOY)
    assert n_atoms(st) == TOY_ATOMS
    names = [name for _, name, _ in residues(st)]
    assert names == ["GLY", "SER", "GLY", "GLY", "VAL", "GLY", "LYS", "SER", "ALA", "GTP"]


def test_help_lists_all_commands(capsys):
    """`mdworks --help` shows every command."""
    mdworks("--help")
    out = capsys.readouterr().out
    for command in ("cifinfo", "cif2seq", "cif2pdb", "pdb2cif", "peek", "delete", "reorder",
                    "rename", "split", "ready", "guess-smiles", "relax", "build", "equi",
                    "prod"):
        assert command in out


def test_version(capsys):
    """`mdworks --version` prints the installed version."""
    from importlib.metadata import version
    mdworks("--version")
    assert version("mdworks") in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# structure commands
# --------------------------------------------------------------------------- #

def test_peek(work, capsys):
    """peek summarizes chains and reports the non-standard GTP residue."""
    mdworks("peek", "toy.pdb")
    out = capsys.readouterr().out
    assert "chain A" in out and "( 10 residues)" in out
    assert "non-standard residue" in out and "GTP" in out


def test_pdb2cif_and_cif2pdb(work):
    """PDB -> mmCIF -> PDB keeps every atom and residue."""
    mdworks("pdb2cif", "toy.pdb")
    cif = read("toy.cif.gz")
    assert n_atoms(cif) == TOY_ATOMS

    mdworks("cif2pdb", "toy.cif.gz")
    pdb = read("toy.pdb.gz")
    assert n_atoms(pdb) == TOY_ATOMS
    assert residues(pdb) == residues(read(TOY))


def test_cifinfo(work, capsys):
    """cifinfo prints the receptor sequence and the GTP ligand."""
    mdworks("pdb2cif", "toy.pdb")
    capsys.readouterr()
    mdworks("cifinfo", "toy.cif.gz")
    out = capsys.readouterr().out
    assert "sequence: GSGGVGKSA" in out
    assert "name: GTP" in out and "resseq: 180" in out


def test_cif2seq_toy(work, capsys):
    """cif2seq handles an mmCIF without a full (_entity_poly_seq) sequence."""
    mdworks("pdb2cif", "toy.pdb")
    capsys.readouterr()
    mdworks("cif2seq", "toy.cif.gz")
    out = capsys.readouterr().out
    assert "chain A: no full sequence to align" in out
    assert "GTP" in out


def test_cif2seq_shows_missing_residues(tmp_path, monkeypatch, capsys):
    """cif2seq aligns the full sequence with the coordinates and marks gaps with '-'."""
    monkeypatch.chdir(tmp_path)
    # remove residues 1-3 (N-terminus) and 60-65 (internal gap) of 2RAP chain A
    doc = gemmi.cif.read(str(RAP))
    table = doc[0].find("_atom_site.", ["auth_asym_id", "auth_seq_id", "group_PDB"])
    drop = set(range(1, 4)) | set(range(60, 66))
    rows = [i for i, row in enumerate(table)
            if row.str(0) == "A" and row.str(2) == "ATOM" and int(row.str(1)) in drop]
    for i in reversed(rows):
        table.remove_row(i)
    doc.write_file("gapped.cif")

    mdworks("cif2seq", "gapped.cif")
    lines = capsys.readouterr().out.splitlines()
    i = lines.index("chain A")
    full, coords = lines[i + 1], lines[i + 2]
    assert len(full) == len(coords) == 167
    assert coords.startswith("---") and coords[59:65] == "------"
    assert coords.count("-") == 9
    assert "cigar=3I56M6I102M" in lines[i + 3]


def test_delete(work):
    """delete removes the selected residues; --invert keeps only the selection."""
    mdworks("delete", "toy.pdb", "A:10-12")
    st = read("toy_del.cif.gz")
    assert [num for _, _, num in residues(st)] == [13, 14, 15, 16, 17, 18, 180]

    mdworks("delete", "toy.pdb", "A:180", "--invert", "--tag", "lig")
    st = read("toy_lig.cif.gz")
    assert [name for _, name, _ in residues(st)] == ["GTP"]
    assert n_atoms(st) == 32


def test_rename_and_reorder(work):
    """rename changes chain ids / residue numbers; reorder sorts chains by id."""
    mdworks("rename", "toy.pdb", "A:180/A:1")
    st = read("toy_ren.cif.gz")
    assert ("A", "GTP", 1) in residues(st)

    # put the ligand into its own chain Z and the receptor into chain B
    mdworks("pdb2cif", "toy.pdb")
    st = read("toy.cif.gz")
    st.setup_entities()
    from mdworks.editor import Editor
    ed = Editor(st, prefix="two")
    ed.new_chains_for_non_std_residues().write("two.pdb")
    mdworks("rename", "two.pdb", "A/Z", "--tag", "ren")
    renamed = read("two_ren.cif.gz")
    assert "Z" in [c.name for c in renamed[0]]

    mdworks("reorder", "two_ren.cif.gz")
    ordered = read("two_ren_ord.cif.gz")
    names = [c.name for c in ordered[0]]
    assert names == sorted(names)
    assert n_atoms(ordered) == TOY_ATOMS


def test_split(work):
    """split writes one file per model."""
    st = read(TOY)
    model = st[0].clone()           # make a 2-model file
    model.num = 2
    st.add_model(model)
    st.write_pdb("two_models.pdb")
    mdworks("split", "two_models.pdb")
    for i in (1, 2):
        model = read(f"two_models_{i}.cif.gz")
        assert len(model) == 1 and n_atoms(model) == TOY_ATOMS


# --------------------------------------------------------------------------- #
# ready
# --------------------------------------------------------------------------- #

@needs_ready
def test_ready(work):
    """ready fixes/protonates the receptor and merges back the ligand with hydrogens."""
    from rdkit import Chem

    mdworks("ready", "toy.pdb", "--ligand-name", "GTP", "--ligand-smiles", GTP_SMILES)
    for name in ("toy_X.pdb", "toy_H.pdb", "toy_GTP.pdb", "toy_GTP.sdf", "toy_GTP.smi",
                 "toy_complex.cif"):
        assert (work / name).exists(), name

    st = read("toy_complex.cif")
    chains = {c.name: [r.name for r in c] for c in st[0]}
    assert len(chains) == 2
    receptor = [c for c, names in chains.items() if "GTP" not in names][0]
    ligand = [c for c, names in chains.items() if names == ["GTP"]][0]
    assert len(chains[receptor]) == 9
    hydrogens = {c.name: sum(a.is_hydrogen() for r in c for a in r) for c in st[0]}
    assert hydrogens[receptor] > 0 and hydrogens[ligand] == 16   # GTP C10H16N5O14P3

    mol = Chem.MolFromMolFile(str(work / "toy_GTP.sdf"))
    assert mol is not None
    flat = lambda m: Chem.MolToSmiles(m, isomericSmiles=False)
    assert flat(mol) == flat(Chem.MolFromSmiles(GTP_SMILES))


@needs_ready
@pytest.mark.parametrize("smiles", ["", "   "])
def test_ready_requires_user_smiles(work, monkeypatch, smiles):
    """No automatic inference with a missing or blank SMILES."""
    from mdworks.editor import LigandFixer

    def forbidden(*args, **kwargs):
        """Fail if the experimental hook or Open Babel is invoked."""
        pytest.fail("Automatic PDB-to-SMILES inference was invoked")

    monkeypatch.setattr(LigandFixer, "_ligand_convert_pdb_to_smiles", forbidden)
    monkeypatch.setattr("mdworks.editor._openbabel_pdb_to_smi", forbidden)
    with pytest.raises(ValueError, match="SMILES"):
        mdworks("ready", "toy.pdb", "--ligand-name", "GTP", "--ligand-smiles", smiles)
    assert not list(work.glob("*.smi"))
    assert not (work / "toy_X.pdb").exists()


@needs_ready
@pytest.mark.parametrize("smiles", [None, "", "   "])
def test_editor_requires_user_smiles(work, monkeypatch, smiles):
    """The Python Editor API cannot silently fall back to inference either."""
    from mdworks.editor import Editor

    def forbidden(*args, **kwargs):
        """Fail if Open Babel is invoked."""
        pytest.fail("Open Babel was invoked")

    monkeypatch.setattr("mdworks.editor._openbabel_pdb_to_smi", forbidden)
    with pytest.raises(ValueError, match="SMILES"):
        Editor.load("toy.pdb").select(expr="GTP").extract().set_as_ligand("GTP", smiles=smiles)
    assert not list(work.glob("*.smi"))


@needs_ready
def test_experimental_inference_is_explicit(work, monkeypatch):
    """The preserved hook is callable explicitly and warns that review is required."""
    from mdworks.editor import LigandFixer

    fixer = LigandFixer()
    fixer.prefix, fixer.mol_resname = "toy", "GTP"
    fixer.mol_pdb_block = gemmi.read_structure(str(TOY)).make_pdb_string()
    calls = []

    def converter(pdb_block):
        """Return a known SMILES instead of running a chemical inference engine."""
        calls.append(pdb_block)
        return GTP_SMILES + "\tGTP\n"

    monkeypatch.setattr("mdworks.editor._openbabel_pdb_to_smi", converter)
    monkeypatch.setattr(fixer, "_ligand_prepare_from_smiles", lambda smiles: calls.append(smiles))
    fixer._ligand_convert_pdb_to_smiles()
    assert calls[0] == fixer.mol_pdb_block
    assert calls[1] == GTP_SMILES


# --------------------------------------------------------------------------- #
# guess-smiles (optional, experimental)
# --------------------------------------------------------------------------- #

needs_rdkit = pytest.mark.skipif(not _have("rdkit"), reason="guess-smiles needs rdkit")


@needs_rdkit
def test_guess_smiles_writes_guess_only(work, monkeypatch, capsys):
    """guess-smiles sends only the ligand to Open Babel and writes only the _guess.smi file."""
    seen = {}

    def converter(pdb_block):
        """Stand-in for Open Babel: record the input and return a known SMILES."""
        seen["input"] = pdb_block
        return GTP_SMILES + "\t\n"

    monkeypatch.setattr("mdworks.editor._openbabel_pdb_to_smi", converter)
    mdworks("guess-smiles", "toy.pdb", "--ligand-name", "GTP")
    records = [l for l in seen["input"].splitlines() if l.startswith(("ATOM", "HETATM"))]
    assert len(records) == 32 and all(l[17:20] == "GTP" for l in records)
    assert (work / "toy_GTP_guess.smi").read_text().strip() == GTP_SMILES
    assert sorted(p.name for p in work.iterdir()) == ["toy.pdb", "toy_GTP_guess.smi"]
    out = capsys.readouterr().out
    assert "GUESSED (unverified)" in out and "Verify" in out and "WARNING" not in out


@needs_rdkit
def test_guess_smiles_warns_on_element_mismatch(work, monkeypatch, capsys):
    """A guess whose heavy atoms differ from the residue is flagged."""
    monkeypatch.setattr("mdworks.editor._openbabel_pdb_to_smi", lambda pdb_block: "CCO\n")
    mdworks("guess-smiles", "toy.pdb", "--ligand-name", "GTP", "--output", "x.smi")
    assert (work / "x.smi").read_text().strip() == "CCO"
    assert "WARNING: heavy atoms differ" in capsys.readouterr().out


@needs_rdkit
def test_guess_smiles_unknown_ligand(work, monkeypatch):
    """An unknown ligand name fails without calling Open Babel or writing a file."""
    monkeypatch.setattr("mdworks.editor._openbabel_pdb_to_smi",
                        lambda pdb_block: pytest.fail("Open Babel was invoked"))
    with pytest.raises(ValueError, match="no residue named XYZ"):
        mdworks("guess-smiles", "toy.pdb", "--ligand-name", "XYZ")
    assert not list(work.glob("*.smi"))


@needs_rdkit
def test_guess_smiles_without_openbabel(work, monkeypatch):
    """Without the openbabel package it fails clearly, even if an obabel is in PATH."""
    import sys
    monkeypatch.setitem(sys.modules, "openbabel", None)  # makes the import fail
    monkeypatch.setenv("PATH", "/must-not-be-used")
    with pytest.raises(ValueError, match="Open Babel"):
        mdworks("guess-smiles", "toy.pdb", "--ligand-name", "GTP")
    assert not list(work.glob("*.smi"))


@pytest.mark.parametrize("command", [
    ["ready", "toy.pdb", "--ligand-name", "GTP", "--ligand-smiles", GTP_SMILES],
    ["guess-smiles", "toy.pdb", "--ligand-name", "GTP"],
])
def test_obabel_option_removed(work, command):
    """--obabel (a system obabel path) is no longer accepted by ready or guess-smiles."""
    from cyclopts.exceptions import UnknownOptionError
    with pytest.raises(UnknownOptionError):
        app([*command, "--obabel", "/usr/bin/obabel"], exit_on_error=False, print_error=False)
    assert sorted(p.name for p in work.iterdir()) == ["toy.pdb"]


@needs_rdkit
@pytest.mark.skipif(not _have("openbabel"), reason="openbabel not installed")
def test_guess_smiles_real_obabel(work):
    """With real Open Babel the guess parses and has GTP's heavy atoms (it may still be wrong)."""
    from collections import Counter
    from rdkit import Chem
    mdworks("guess-smiles", "toy.pdb", "--ligand-name", "GTP")
    mol = Chem.MolFromSmiles((work / "toy_GTP_guess.smi").read_text().split()[0])
    assert mol is not None
    elements = lambda m: Counter(a.GetSymbol() for a in m.GetAtoms())
    assert elements(mol) == elements(Chem.MolFromSmiles(GTP_SMILES))


# --------------------------------------------------------------------------- #
# MD workflow: ready -> relax -> build -> equi -> prod
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def md_dir(tmp_path_factory):
    """Run ready, relax and build once on the toy system and return the directory."""
    d = tmp_path_factory.mktemp("md")
    shutil.copy(TOY, d / "toy.pdb")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(d)
        mdworks("ready", "toy.pdb", "--ligand-name", "GTP", "--ligand-smiles", GTP_SMILES)
        mdworks("relax", "toy_complex.cif", "--charge", "gasteiger", "--platform", "CPU",
                "--maxiter", "200")
        mdworks("build", "toy_complex_relaxed.pdb.gz", "--charge", "gasteiger",
                "--box-padding", "0.8")
    return d


@needs_md
def test_relax(md_dir):
    """relax writes the minimized complex and its completion marker."""
    for name in ("toy_complex_relaxed.pdb.gz", "toy_complex_relaxed.cif.gz", "toy_complex_RELAXED"):
        assert (md_dir / name).exists(), name
    st = read(md_dir / "toy_complex_relaxed.pdb.gz")
    assert "GTP" in [r.name for c in st[0] for r in c]


@needs_md
def test_build(md_dir):
    """build writes the solvated system (structure and OpenMM system XML)."""
    prefix = "toy_complex_relaxed"
    assert list(md_dir.glob(f"{prefix}_system.xml*")), "system XML not written"
    assert list(md_dir.glob(f"{prefix}_system_hmr.xml*")), "HMR system XML not written"
    structures = list(md_dir.glob(f"{prefix}_system.cif*")) + list(md_dir.glob(f"{prefix}_system.pdb*"))
    assert structures, "solvated complex not written"
    st = read(structures[0])
    names = {r.name for c in st[0] for r in c}
    assert "GTP" in names and "HOH" in names


@needs_md
def test_equi_and_prod(md_dir, monkeypatch):
    """equi (time-scaled) and prod (short, then extended) run and write their outputs."""
    monkeypatch.chdir(md_dir)
    prefix = "toy_complex_relaxed"
    mdworks("equi", f"{prefix}.pdb.gz", "--platform", "CPU", "--time-scale", "0.001")
    assert (md_dir / f"{prefix}_EQUILIBRATED").exists()
    assert (md_dir / f"{prefix}_equilibrated.pdb.gz").exists()
    assert (md_dir / f"{prefix}_4_npt_free.cpt").exists()

    intervals = ("--state-data-interval", "0.1", "--trajectory-interval", "0.1",
                 "--checkpoint-interval", "0.1")
    mdworks("prod", f"{prefix}.pdb.gz", "--platform", "CPU", "--time", "0.0004", *intervals)
    assert (md_dir / f"{prefix}_DONE").exists()
    dcd = md_dir / f"{prefix}_prod.dcd"
    size = dcd.stat().st_size
    assert size > 0

    # extending the run appends to the trajectory
    mdworks("prod", f"{prefix}.pdb.gz", "--platform", "CPU", "--time", "0.0008", *intervals)
    assert dcd.stat().st_size > size


@needs_md
def test_equi_desmond(md_dir, tmp_path, monkeypatch):
    """equi --desmond runs the Desmond-like protocol (in a copy without checkpoints)."""
    d = tmp_path / "desmond"
    shutil.copytree(md_dir, d, ignore=shutil.ignore_patterns("*.cpt", "*EQUILIBRATED", "*_DONE"))
    monkeypatch.chdir(d)
    prefix = "toy_complex_relaxed"
    mdworks("equi", f"{prefix}.pdb.gz", "--desmond", "--platform", "CPU", "--time-scale", "0.001")
    assert (d / f"{prefix}_EQUILIBRATED").exists()
    assert (d / f"{prefix}_5_npt_free.cpt").exists()
