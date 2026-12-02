"""Desmond-like multi-stage equilibration protocol (Schrodinger Desmond default relaxation)."""

__all__ = ['Desmond',]

from pathlib import Path
from functools import partial
from openmm import app, unit

from openmmtools.testsystems import TestSystem

from .multistage import MultiStage
from ..validcomplex import ValidComplex
from ..utils import setup_logger

import gzip
import logging

logger = logging.getLogger(__name__)


class Desmond(MultiStage):
    """6-stage Desmond-like equilibration: minimization, Brownian-like NVT, cold NVT/NPT, NPT heating, free NPT.

    Writes the same files as Equilibrium (`<prefix>_equilibrated.pdb.gz`, `<prefix>_EQUILIBRATED`).
    """

    def __init__(self, 
                 complex: TestSystem | ValidComplex | Path | str,
                 workdir: Path | str | None = None,
                 platform: str = 'CUDA', 
                 devices: str = '0',
                 temperature: float = 300.0,
                 pressure: float = 1.0,
                 quiet: bool = False,
                 time_scale: float = 1.0):
        """Set up the Desmond-like stages.

        Args:
            complex (TestSystem | ValidComplex | Path | str): system, or a file whose prefix
                locates the system saved by `mdworks build`.
            workdir (Path | str | None, optional): output path. Defaults to None.
            platform (str, optional): openmm platform. Defaults to 'CUDA'.
            devices (str, optional): GPU devices. Defaults to '0'.
            temperature (float, optional): final temperature in K. Defaults to 300.0.
            pressure (float, optional): pressure in bar. Defaults to 1.0.
            quiet (bool, optional): log to file only. Defaults to False.
            time_scale (float, optional): multiply every stage time by this factor. Defaults to 1.0.
        """
        super().__init__(complex, workdir, platform, devices, quiet)
        
        self.pressure = pressure * unit.bar
        self.stages = [
            {
                'tag': '0_min',
                'description': 'Energy minimization', 
                'maxiter': 5000, # or 0 for convergence
                'tolerance': 0.1, # default 10
                'interval': 10 },
            {
                'tag': '1_brownian',
                'description': 'Brownian dynamics', 
                't': (100., 1.0),
                'T': 10,
                'k': 1000,
                'friction': 50, 
                'interval': 1000 },
            {
                'tag': '2_nvt_cold',
                'description': 'NVT with high positional restraints',
                't': (12., 2.0),
                'T': 10,
                'k': 1000,
                'friction': 1, 
                'interval': 1000 },
            {
                'tag': '3_npt_cold',
                'description': 'NPT with medium positional restraints',
                't': (12., 2.0),
                'T': 10,
                'k': 200,
                'friction': 1, 
                'interval': 1000 },
            {
                'tag': '4_npt_warm',
                'description': 'NPT with weak positional restraints and gradual heating',
                't': (12., 2.0),
                'T': (10., temperature, 10.),
                'k': 40.,
                'friction': 1,
                'interval': 1000 },
            {
                'tag': '5_npt_free',
                'description': 'NPT with no positional restraint',
                't': (24., 2.0),
                'T': temperature,
                'k': 0.0,
                'friction': 1,
                'frequency': 50,
                'interval': 1000 },
        ]
        if time_scale != 1.0:
            self._scale_stage_times(time_scale)

        self.stage_partials = [
            partial(self._stage_energy_minimization, stage=0),
            partial(self._stage_NVT_cold, stage=1),
            partial(self._stage_NVT_cold, stage=2),
            partial(self._stage_NPT_cold, stage=3),
            partial(self._stage_NPT_warm, stage=4),
            partial(self._stage_NPT_free, stage=5),
        ]

        assert len(self.stage_partials) == len(self.stages)
        setup_logger(logger, self.workdir, self.prefix, quiet=quiet)


    def run(self) -> None:
        """Run multi-stage equilibrium MD simulation."""
        # check the last stage checkpoint
        # if no checkpoint exists, stage_cpt_idx ends up with -1
        stage_cpt_idx = len(self.stage_partials)-1
        while stage_cpt_idx >= 0 and not self.load_checkpoint(stage_cpt_idx):
            stage_cpt_idx -= 1
        
        # restart from the last stage checkpoint
        for i, stage_sim in enumerate(self.stage_partials):
            if i > stage_cpt_idx:
                stage_sim(**self.stages[i])
        
        # final update
        self.positions = self.simulation.context.getState(getPositions=True).getPositions()

        outfile = f"{self.prefix}_equilibrated.pdb.gz"
        with gzip.open(self.workdir / outfile, "wt") as f:
            app.PDBFile.writeFile(self.topology, self.positions, f)

        # create the empty file to mark completion
        (self.workdir / f"{self.prefix}_EQUILIBRATED").touch(exist_ok=True)

        logger.info(f"Equilibration complete!")
        logger.info(f"Structure saved to {outfile}")
