"""Mixin with save/load helpers for OpenMM complexes, systems, integrators and states."""

__all__ = ['SimFileIO',]

import logging
import gzip
import io

from pathlib import Path
from rdkit import Chem

try:
    from openmm import app, XmlSerializer
    from openff.toolkit.topology.molecule import Molecule
except ImportError:
    raise ImportError("install openmm and openff-toolkit from conda-forge.\n")

from .utils import setup_logger


logger = logging.getLogger(__name__)


class SimFileIO:
    """Mixin providing file I/O for simulation objects.

    Subclasses must define `workdir` (Path), `prefix` (str) and `quiet` (bool); default
    file names are `<workdir>/<prefix>_<tag>.<ext>`.
    """

    def __init__(self):
        """Set up the module logger in `self.workdir` with `self.prefix`."""
        setup_logger(logger, self.workdir, self.prefix, quiet=self.quiet)


    def save_protein(self, filename: str = "") -> None:
        """Save protein to a PDB file.

        Returns:
            None
        """
        if not filename:
            filename = self.workdir / f'{self.prefix}_protein.pdb'

        filename = Path(filename)
        
        with open(filename, "w") as f:
            app.PDBFile.writeFile(
                self.protein_modeller.topology,
                self.protein_modeller.positions,
                f,
                keepIds=True
            )


    def save_ligand(self, filename: str = "") -> None:
        """Save the optimized and charged ligand to an SDF file.
        
        Note:
            Atomic partial charges are saved as a property.

        Returns: 
            None
        """
        try:
            assert self.rdmolH
        except:
            raise ValueError("need to fix the ligand first. use fix_ligand()")
        
        if not filename:
            filename = self.workdir / f'{self.prefix}_ligand.sdf'
        
        filename = Path(filename)

        if len(self.mem_ligand_charges.getvalue()) > 0:
            self.off_mol.to_file(filename, file_format='sdf')
        else:
            off_mol = Molecule.from_rdkit(self.rdmolH)
            off_mol.to_file(filename, file_format='sdf')


    def load_SMILES(self, filename: str = "") -> str:
        """Load SMILES from the ligand SDF file."""
        if filename:
            ligand_sdf_path = Path(filename)
        else:
            ligand_sdf_path = self.workdir / f'{self.prefix}_ligand.sdf'
        smiles = ""
        with Chem.SDMolSupplier(ligand_sdf_path.as_posix()) as supplier:
            for mol in supplier:
                if mol is not None:
                    smiles = Chem.MolToSmiles(mol)
                    break
        return smiles


    def save_complex_string(self) -> str:
        """Return the current topology/positions as a PDB-format string."""
        with io.StringIO() as f:
            app.PDBFile.writeFile(self.topology, self.positions, f, keepIds=True)
            logger.info(f"complex saved to io.StringIO()")
            return f.getvalue()


    def load_complex_string(self, pdb_string: str) -> None:
        """Set `self.topology` and `self.positions` from a PDB-format string.

        Args:
            pdb_string (str): PDB-format text, e.g. from save_complex_string().
        """
        with io.StringIO(pdb_string) as f:
            pdb = app.PDBFile(f)
            self.topology = pdb.topology
            self.positions = pdb.positions
            logger.info(f"complex loaded from io.StringIO()")


    def save_complex(self, filename: str = "", mmcif: bool = True, compress: bool = True) -> None:
        """Write the current topology and positions to a PDB or mmCIF file.

        Args:
            filename (str, optional): output file; the format and compression are taken
                from its name (.cif / .gz). Defaults to
                `<prefix>_system[_implicit].<cif|pdb>[.gz]` in workdir.
            mmcif (bool, optional): write mmCIF when filename is not given. Defaults to True.
            compress (bool, optional): gzip when filename is not given. Defaults to True.
        """
        if not filename:
            try:
                assert self.solvent_implicit
                tag = 'system_implicit'
            except:
                tag = 'system'
            ext = 'cif' if mmcif else 'pdb'
            if compress:
                ext = ext + '.gz'
            filename = self.workdir / f'{self.prefix}_{tag}.{ext}'
        else:
            filename = Path(filename)
            mmcif = True if '.cif' in filename.name else False
            compress = True if '.gz' in filename.name else False
              
        if mmcif:
            if compress:
                with gzip.open(filename, "wt") as f:
                    app.PDBxFile.writeFile(self.topology, self.positions, f, keepIds=True)
            else:
                with open(filename, "w") as f:
                    app.PDBxFile.writeFile(self.topology, self.positions, f, keepIds=True)
        else:         
            if compress:
                with gzip.open(filename, "wt") as f:
                    app.PDBFile.writeFile(self.topology, self.positions, f, keepIds=True)
            else:
                with open(filename, "w") as f:
                    app.PDBFile.writeFile(self.topology, self.positions, f, keepIds=True)
        logger.info(f"complex saved - {filename}")


    def load_complex(self, filename: str = "") -> bool:
        """Read topology and positions from a .pdb/.pdb.gz/.cif/.cif.gz file.

        The given name is tried first, then the same stem with every other extension.

        Args:
            filename (str, optional): input file. Defaults to
                `<prefix>_system[_implicit].pdb` (and variants) in workdir.

        Returns:
            bool: True if a file was loaded, False otherwise.
        """
        if not filename:
            try:
                assert self.solvent_implicit
                filename = self.workdir / f'{self.prefix}_system_implicit.pdb'
            except:
                filename = self.workdir / f'{self.prefix}_system.pdb'
        
        filename = Path(filename)

        # save_complex() writes .cif.gz by default, so look for every variant.
        stem = filename.name
        for ext in ('.cif.gz', '.cif', '.pdb.gz', '.pdb'):
            if stem.endswith(ext):
                stem = stem[:-len(ext)]
                break
        candidates = [filename] + [filename.with_name(stem + ext)
                                   for ext in ('.pdb', '.pdb.gz', '.cif', '.cif.gz')]
        for path in candidates:
            if not path.exists():
                continue
            reader = app.PDBxFile if '.cif' in path.name else app.PDBFile
            opener = gzip.open if path.name.endswith('.gz') else open
            with opener(path, "rt") as f:
                structure = reader(f)
            self.topology = structure.topology
            self.positions = structure.positions
            logger.info(f"complex loaded - {path}")
            return True
        logger.info(f"cannot load complex {filename} (.pdb/.pdb.gz/.cif/.cif.gz)")
        return False
    

    def save_system(self, filename: str = "", hmr: bool = False, compress: bool = True) -> None:
        """Serialize the OpenMM system (`self.system` or `self.system_hmr`) to XML.

        Args:
            filename (str, optional): output .xml file (.xml.gz when compressed). Defaults to
                `<prefix>_system[_hmr|_implicit].xml` in workdir.
            hmr (bool, optional): save `self.system_hmr` instead of `self.system`. Defaults to False.
            compress (bool, optional): gzip the XML. Defaults to True.
        """
        # system contains positional restraints (CustomExternalForce)
        if not filename:
            if hmr:
                filename = self.workdir / f"{self.prefix}_system_hmr.xml"
            else:
                try:
                    assert self.solvent_implicit
                    filename = self.workdir / f"{self.prefix}_system_implicit.xml"
                except:
                    filename = self.workdir / f"{self.prefix}_system.xml"
        
        filename = Path(filename)
        
        if hmr:
            if compress:
                with gzip.open(filename.with_suffix(".xml.gz"), "wt") as f:
                    f.write(XmlSerializer.serialize(self.system_hmr))
                    logger.info(f"system saved - {filename.with_suffix('.xml.gz')}")
            else:
                with open(filename, "w") as f:
                    f.write(XmlSerializer.serialize(self.system_hmr))
                    logger.info(f"system saved - {filename}")
        else:
            if compress:
                with gzip.open(filename.with_suffix(".xml.gz"), "wt") as f:
                    f.write(XmlSerializer.serialize(self.system))
                    logger.info(f"system saved - {filename.with_suffix('.xml.gz')}")
            else:    
                with open(filename, "w") as f:
                    f.write(XmlSerializer.serialize(self.system))
                    logger.info(f"system saved - {filename}")

    
    def load_system(self, filename: str = "", hmr: bool = False) -> bool:
        """Deserialize an OpenMM system from .xml or .xml.gz into `self.system`.

        Args:
            filename (str, optional): input .xml file. Defaults to
                `<prefix>_system[_hmr|_implicit].xml` in workdir.
            hmr (bool, optional): use the HMR default file name. Defaults to False.

        Returns:
            bool: True if loaded, False if neither file exists.
        """
        if not filename:
            if hmr:
                filename = self.workdir / f"{self.prefix}_system_hmr.xml"
            else:
                try:
                    assert self.solvent_implicit
                    filename = self.workdir / f"{self.prefix}_system_implicit.xml"
                except:
                    filename = self.workdir / f"{self.prefix}_system.xml"
        
        filename = Path(filename)

        if filename.exists():
            with open(filename, "r") as f:
                self.system = XmlSerializer.deserialize(f.read())
                logger.info(f"system loaded - {filename}")
        elif filename.with_suffix(".xml.gz").exists():
            with gzip.open(filename.with_suffix(".xml.gz"), "rt") as f:
                self.system = XmlSerializer.deserialize(f.read())
                logger.info(f"system loaded - {filename.with_suffix('.xml.gz')}")
        else:
            logger.info(f"cannot load system {filename} or {filename.with_suffix('.xml.gz')}")
            return False
        return True


    def save_integrator(self, compress: bool = True) -> None:
        """Serialize `self.integrator` to `<prefix>_integrator.xml[.gz]` in workdir.

        Args:
            compress (bool, optional): gzip the XML. Defaults to True.
        """
        filename = self.workdir / f"{self.prefix}_integrator.xml"
        if compress:
            with gzip.open(filename.with_suffix(".xml.gz"), "wt") as f:
                f.write(XmlSerializer.serialize(self.integrator))
                logger.info(f"integrator saved - {filename.with_suffix('.xml.gz')}")
        else:
            with open(filename, "w") as f:
                f.write(XmlSerializer.serialize(self.integrator))
                logger.info(f"integrator saved - {filename}")


    def load_integrator(self) -> bool:
        """Deserialize `<prefix>_integrator.xml[.gz]` from workdir into `self.integrator`.

        Returns:
            bool: True if loaded, False if neither file exists.
        """
        filename = self.workdir / f"{self.prefix}_integrator.xml"
        if filename.exists():
            with open(filename, "r") as f:
                self.integrator = XmlSerializer.deserialize(f.read())
                logger.info(f"integrator loaded - {filename}")
        elif filename.with_suffix(".xml.gz").exists():
            with gzip.open(filename.with_suffix(".xml.gz"), "rt") as f:
                self.integrator = XmlSerializer.deserialize(f.read())
                logger.info(f"integrator loaded - {filename.with_suffix('.xml.gz')}")
        else:
            logger.info(f"cannot load integrator {filename} or {filename.with_suffix('.xml.gz')}")
            return False
        return True


    def save_state(self, tag: str, compress: bool = True) -> None:
        """Save the simulation state to `<prefix>_<tag>.xml[.gz]` in workdir.

        Args:
            tag (str): file name tag, e.g. a stage name.
            compress (bool, optional): gzip the XML. Defaults to True.
        """
        # Save the current state to an XML file (more portable than checkpoints)
        filename = self.workdir / f'{self.prefix}_{tag}.xml'
        if compress:
            with gzip.open(filename.with_suffix('.xml.gz'), 'wt') as f:
                self.simulation.saveState(f)
                logger.info(f"state saved - {filename.with_suffix('.xml.gz')}")
        else:
            with open(filename, 'w') as f:
                self.simulation.saveState(f)
                logger.info(f"state saved - {filename}")


    def load_state(self, tag: str) -> bool:
        """Load the simulation state from `<prefix>_<tag>.xml[.gz]` in workdir.

        Args:
            tag (str): file name tag used by save_state().

        Returns:
            bool: True if loaded, False if neither file exists.
        """
        filename = self.workdir / f'{self.prefix}_{tag}.xml'
        if filename.exists():
            with open(filename, 'r') as f:
                self.simulation.loadState(f)
                logger.info(f"state loaded - {filename}")
        elif filename.with_suffix('.xml.gz').exists():
            with gzip.open(filename.with_suffix('.xml.gz'), 'rt') as f:
                self.simulation.loadState(f)
                logger.info(f"state loaded - {filename.with_suffix('.xml.gz')}")
        else:
            logger.info(f"cannot load state {filename} or {filename.with_suffix('.xml.gz')}")
            return False        
        return True