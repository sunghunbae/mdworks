"""ReadyPipeline: prepare a receptor (and ligand) for relax with Gemmi, PDBFixer and PDB2PQR."""

from pathlib import Path
from io import StringIO
from importlib.metadata import version

from pdbfixer import PDBFixer
from openmm import app
from pdb2pqr.main import main_driver, build_main_parser

import shutil
import logging
import gemmi

from .editor import Editor
from .utils import setup_logger


logger = logging.getLogger(__name__)


       
class ReadyPipeline:
    """Clean, fix and protonate an input structure, optionally with a ligand.

    Steps of run(): standardize chain ids, remove altlocs/waters, (1) extract and fix the
    ligand, (2) fix the receptor with PDBFixer (`<prefix>_X.pdb`), (3) protonate it with
    PDB2PQR (`<prefix>_H.pdb`), and (4) merge receptor and ligand (`<prefix>_complex.cif`).
    """

    def __init__(self, 
                 in_file: str | Path,
                 ligand_resname: str | None = None,
                 ligand_smiles: str | None = None,
                 ligand_max_displacement: float | None = None,
                 remove_altloc: bool = True,
                 keep_waters: bool = False,
                 separate_hetgens: bool = False,
                 zinc: bool = True,
                 keep_terminals: bool = True,
                 obabel: str | None = shutil.which("obabel"),
                 target_ph: float = 7.4,         
                 workdir: Path | str | None = None, 
                 quiet: bool = False):
        """Load the input structure and store the pipeline options.

        Args:
            in_file (str | Path): input .pdb or .cif(.gz) file (must exist).
            ligand_resname (str | None, optional): ligand residue name. Defaults to None (no ligand).
            ligand_smiles (str | None, optional): ligand SMILES used as bond-order template.
                Defaults to None (perceived with obabel).
            ligand_max_displacement (float | None, optional): free displacement (A) of ligand
                heavy atoms in the restrained MMFF optimization. Defaults to None (Editor default).
            remove_altloc (bool, optional): remove alternative conformations. Defaults to True.
            keep_waters (bool, optional): keep waters. Defaults to False.
            separate_hetgens (bool, optional): new chains for hetero groups. Defaults to False.
            zinc (bool, optional): handle zinc-coordinating cysteines. Defaults to True.
            keep_terminals (bool, optional): do not add missing N/C-terminal residues. Defaults to True.
            obabel (str | None, optional): path to the obabel executable. Defaults to the one in PATH.
            target_ph (float, optional): protonation pH for PDB2PQR. Defaults to 7.4.
            workdir (Path | str | None, optional): log directory. Defaults to the input file directory.
            quiet (bool, optional): log to file only. Defaults to False.
        """
        assert isinstance(in_file, str) or isinstance(in_file, Path)
        in_path = Path(in_file)
        assert in_path.exists()

        self.ligand_resname : str = ligand_resname
        self.ligand_smiles : str | None = ligand_smiles
        self.ligand_max_displacement : float | None = ligand_max_displacement
        self.remove_altloc : bool = remove_altloc
        self.keep_waters : bool = keep_waters
        self.separate_hetgens : bool = separate_hetgens
        self.zinc : bool = zinc
        self.target_ph : float = target_ph
        self.keep_terminals : bool = keep_terminals
        self.obabel = obabel

        # setup prefix and workdir
        # remove all extensions and get the true stem: ex. x.cif.gz -> x 
        self.prefix : str = in_path.name.removesuffix("".join(in_path.suffixes))
        if isinstance(workdir, str) or isinstance(workdir, Path):
            self.workdir = Path(workdir)
            self.workdir.mkdir(exist_ok=True)
        else:
            self.workdir = in_path.parent
        self.quiet = quiet

        logging.getLogger().handlers.clear()
        setup_logger(logger, self.workdir, self.prefix, quiet=self.quiet)
        
        logger.info(f"mdworks {version('mdworks')}")
        logger.info(f"pdbfixer {version('pdbfixer')}")
        logger.info(f"rdkit {version('rdkit')}")
        logger.info(f"workdir= {self.workdir}")
        logger.info(f"prefix= {self.prefix}")

        self.editor = Editor.load(str(in_path))
        self.ligand = None
        self.receptor = None
        self.zn_cys = set()
        self.fixer = None

    
    def run(self):
        """Run the whole pipeline and write the output files (see the class docstring).

        Raises:
            ValueError: if a ligand name is given without SMILES and obabel is not available.
        """
        self.editor = self.editor.standardize_chain_id()
        # _atom_site.auth_asym_id is changed to standard chain id,
        # but _atom_site.label_asym_id is not changed, so we need to update it to match the new chain id.
        # st = st.update_label_asym_id()

        if self.remove_altloc:
            self.editor = self.editor.remove_alternative_conformations()

        if not self.keep_waters:
            self.editor = self.editor.remove_waters()

        if self.separate_hetgens:
            self.editor = self.editor.new_chains_for_non_std_residues()

        if self.zinc:
            self.zn_cys = self.editor.find_zn_coord_cys(model_idx=0)

        if self.ligand_resname and not (self.ligand_smiles or self.obabel):
            # the ligand would otherwise be left in the receptor without bond orders
            raise ValueError(
                f"ligand {self.ligand_resname}: give its SMILES (--ligand-smiles) "
                f"or install Open Babel (obabel) to perceive it")

        if self.ligand_resname:
            # a user SMILES is used as the bond-order template; obabel is only
            # needed to perceive the SMILES when none is given
            logger.info(f"Step 1 - Gemmi extracting ligand {self.ligand_resname} ...")
            self.editor = self.editor.select(expr=self.ligand_resname)
            self.ligand = self.editor.extract().set_as_ligand(
                resname=self.ligand_resname, smiles=self.ligand_smiles, obabel=self.obabel,
                max_displacement=self.ligand_max_displacement)
            # set_as_ligand() will call LigandFixer._ligand_convert_pdb_to_smiles()
            # to fix the ligand, and will save the fixed ligand to .pdb and .smi files
            self.receptor = self.editor.delete() # remaining receptor after ligand extraction
        else:
            self.receptor = self.editor
            
        self._pdbfixer()
        self._pdb2pqr()

        if self.ligand:
            receptor_pdb = f"{self.prefix}_H.pdb" # pdb2pqr generated receptor
            complex_cif  = f"{self.prefix}_complex.cif"
            logger.info(f"Step 4 - Gemmi merging receptor and ligand {self.ligand_resname} ...")
            Editor.load(receptor_pdb).merge(self.ligand).write(complex_cif)


    def _pdbfixer(self) -> None:
        """Fix the receptor with PDBFixer and write heavy atoms to `<prefix>_X.pdb`.

        Finds missing residues/atoms and replaces nonstandard residues; terminal missing
        residues are skipped when keep_terminals is set, and Zn/spurious S-S bonds are
        removed when zinc-coordinating cysteines were found. Hydrogens are not added.
        """
        logger.info(f"Step 2 - PDBFixer fixing receptor ...")
        # OpenMM/PDBFixer reads chain ids from _atom_site.label_asym_id. For PDB input
        # Gemmi names polymer subchains like 'Axp', so PDBFixer chain ids would not match
        # the author chain ids used by zn_cys. Use the author chain id for polymer residues
        # (hetero groups keep their own subchain, i.e. stay separate chains).
        for model in self.receptor.structure:
            for chain in model:
                for residue in chain:
                    if residue.entity_type == gemmi.EntityType.Polymer:
                        residue.subchain = chain.name
        cif_string = self.receptor.to_mmcif_str()
        self.fixer = PDBFixer(pdbxfile= StringIO(cif_string))
        
        # PDBFixer uses geometry template to fill in missing residues and atoms, 
        # and to replace nonstandard residues with standard ones.
        self.fixer.findMissingResidues()
        self.fixer.findNonstandardResidues()
        self.fixer.replaceNonstandardResidues()
        self.fixer.findMissingAtoms()
        
        # By default, when you run fixer.findMissingAtoms(), PDBFixer automatically 
        # calculates proximity between all cysteine sulfur atoms. 
        # If a cysteine has multiple partners within a standard distance cutoff, 
        # it logs the warning and picks one, which can lead to incorrect topology generation.
        # The missingResidues dictionary stores missing residues as: 
        # (chainIndex, residueIndex): [list of residue names]
        # example:
        # {
        #   (0, 0): ['MET', 'GLU', ..., 'PRO', 'SER']), 
        #   (0, 108): ['PRO', 'VAL', ... , 'VAL'], 
        #   (0, 232): ['VAL', ..., 'ARG', 'LEU']
        # }

        if self.keep_terminals:
            self._do_not_add_missing_atoms_at_terminals()
            logger.info(f"  Skipping to add missing atoms at terminals")

        if self.zn_cys:
            logger.info(f"  Stripping spurious S-S bonds around a zinc")
            self._remove_Zn_bonds()
            self._strip_spurious_SS_bonds()
            
        # Add missing heavy atoms (but do not add hydrogens yet; PDB2PQR will do that)
        self.fixer.addMissingAtoms()

        fixed_receptor_pdb = f"{self.prefix}_X.pdb"
        # write the PDBFixer result (not the unfixed Gemmi structure).
        # OpenMM also writes a complete CRYST1 record (with Z) that PDB2PQR can parse.
        with open(fixed_receptor_pdb, "w") as f:
            app.PDBFile.writeFile(self.fixer.topology, self.fixer.positions, f, keepIds=True)
        logger.info(f"  PDBFixer fixed heavy atoms and saved to {fixed_receptor_pdb}")

        
    def _pdb2pqr(self) -> None:
        """Protonate `<prefix>_X.pdb` with PDB2PQR (AMBER, target pH) to `<prefix>_H.pdb/.pqr`.

        Root logger handlers added by PDB2PQR are removed afterwards to avoid
        duplicated log lines.
        """
        logger.info(f"Step 3 - PDB2PQR protonating with target pH {self.target_ph} ...")
        # PDB2PQR automatically removes ligand if it is present in the input PDB file.
        fixed_receptor_pdb      = f"{self.prefix}_X.pdb"
        protonated_receptor_pqr = f"{self.prefix}_H.pqr"
        protonated_receptor_pdb = f"{self.prefix}_H.pdb"    

        pdb2pqr_args = [
            "--ff=AMBER", 
            f"--with-ph={self.target_ph}",
            f"--pdb-output={protonated_receptor_pdb}",
            fixed_receptor_pdb,
            protonated_receptor_pqr]

        parser = build_main_parser()
        parsed_pdb2pqr_args = parser.parse_args(pdb2pqr_args)
        # main_driver() calls logging.basicConfig(), which attaches a handler to the
        # root logger; mdworks loggers propagate to root, so every later message would
        # be printed twice. Keep PDB2PQR's output while it runs, then detach its handler.
        root_logger = logging.getLogger()
        root_handlers = list(root_logger.handlers)
        try:
            main_driver(parsed_pdb2pqr_args)
        finally:
            for handler in root_logger.handlers[:]:
                if handler not in root_handlers:
                    root_logger.removeHandler(handler)
                    handler.close()
        logger.info(f"  PDB2PQR saved protonated receptor to {protonated_receptor_pdb}")

        
    def _do_not_add_missing_atoms_at_terminals(self) -> None:
        """Drop N-/C-terminal entries from `fixer.missingResidues` and log all missing residues.

        Internal gaps are kept, so PDBFixer still builds them.
        """
        chains = list(self.fixer.topology.chains())
        skipped_missing_residues = {}

        for key, resnames in sorted(self.fixer.missingResidues.items()):
            (chain_idx, res_idx) = key
            # residues will be inserted at res_idx in chain_idx
            chain = chains[chain_idx]
            # res_idx is the index within the chain (PDBFixer inserts before it);
            # res_idx == number of residues means after the last residue (C-terminus)
            chain_residues = list(chain.residues())
            n_present = len(chain_residues)
            residue = chain_residues[min(res_idx, n_present - 1)]
            n = len(resnames)
            at = int(''.join(ch for ch in residue.id if ch.isdigit() or ch == '-') or 0)
            is_n_terminal = res_idx == 0
            is_c_terminal = res_idx == n_present
            if is_n_terminal or is_c_terminal:
                skipped_missing_residues[key] = self.fixer.missingResidues.pop(key)
                if is_n_terminal:
                    logger.info(f"missing {n:<2d} residues at {chain.id}:{at:<4d} {','.join(resnames[:3])}.. (N-ter; skipped)")
                if is_c_terminal:
                    logger.info(f"missing {n:<2d} residues at {chain.id}:{at:<4d} {','.join(resnames[:3])}.. (C-ter; skipped)")
            else:
                logger.info(f"missing {n:<2d} residues at {chain.id}:{at:<4d} {','.join(resnames[:3])}..")


    def _remove_Zn_bonds(self) -> None:
        """Remove every bond involving a zinc atom (atom name containing 'ZN') from the fixer topology."""
        # # Track down the Zinc atom index
        zinc_atom_indices = [atom.index for atom in self.fixer.topology.atoms() if "ZN" in atom.name.upper()]
        # Rebuild the bond network, explicitly excluding any bonds involving the Zinc atom
        clean_bonds = []
        for bond in self.fixer.topology.bonds():
            i, j = bond[0], bond[1]
            if i.index in zinc_atom_indices or j.index in zinc_atom_indices:
                logger.info(f"  Break Zn bond btw {i.residue.chain.id} {i.residue.id} and {j.residue.chain.id} {j.residue.id}")
                continue
            clean_bonds.append(bond)
        self.fixer.topology._bonds = clean_bonds


    def _strip_spurious_SS_bonds(self) -> None:
        """Strip any spurious disulfide bond (SG-SG) created between two zinc-coordinating cysteines

        Note:
            Real disulfid bonds between two non-zinc coordinating cysteines are left untouched.
            Keeping Zn-CYS bond is recommended because it stabilizes the structure during MD simulation.

        Args:
            fixer (PDBFixer): PDBFixer class instance
            zinc_cys (set): output from `find_zn_coord_cys()`, {(chain_id, resseq), ...}
        """
        kept_bonds = []
        for bond in self.fixer.topology.bonds():
            i, j = bond[0], bond[1]
            is_i_zn = i.name == 'ZN'
            is_i_zn_cys = i.name == 'SG' and i.residue.name == 'CYS' and (i.residue.chain.id, int(i.residue.id)) in self.zn_cys
            is_j_zn = j.name == 'ZN'
            is_j_zn_cys = j.name == 'SG' and j.residue.name == 'CYS' and (j.residue.chain.id, int(j.residue.id)) in self.zn_cys
            
            # handle CYS-CYS
            if is_i_zn_cys and is_j_zn_cys:
                logger.info(f"  Break S-S bond btw {i.residue.chain.id} {i.residue.id} and {j.residue.chain.id} {j.residue.id}")
                continue

            # inform Zn-CYS
            if (is_i_zn and is_j_zn_cys) or (is_i_zn_cys and is_j_zn):
                logger.info(f"  Zn-S bond btw {i.residue.chain.id} {i.residue.id} and {j.residue.chain.id} {j.residue.id}")

            kept_bonds.append(bond)
        self.fixer.topology._bonds = kept_bonds
        # rename zinc-coordinating cysteines: CYS to CYM
        # for res in zn_cys_residues:
        #     res.name = 'CYM'
