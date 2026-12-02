"""Multi-stage Molecular Dynamics: base class shared by the Relax/Equilibrium/Desmond/Production protocols."""

__all__ = ['MultiStage',]

from pathlib import Path
from importlib.metadata import version
from copy import deepcopy
from typing import Iterable

from openmm import (
    app, 
    unit,
    Platform,
    LangevinIntegrator,
    MonteCarloBarostat,
    MonteCarloAnisotropicBarostat,
    MonteCarloMembraneBarostat,
    CustomExternalForce,
    XmlSerializer,
    MinimizationReporter,
)

import logging

logger = logging.getLogger(__name__)

# pymbar is imported in the openmmtools
# below codes is to suppress pymbar user warnings
# on timeseries and JAX 64 bit use.
logging.getLogger('pymbar').setLevel(logging.ERROR)
from openmmtools.testsystems import TestSystem


from ..validcomplex import ValidComplex
from ..simfileio import SimFileIO
from ..utils import setup_logger


def is_cuda_available() -> bool:
    """Return True if the OpenMM CUDA platform is available."""
    for i in range(Platform.getNumPlatforms()):
        if Platform.getPlatform(i).getName() == 'CUDA':
            return True
    return False


def is_opencl_available() -> bool:
    """Return True if the OpenMM OpenCL platform is available."""
    for i in range(Platform.getNumPlatforms()):
        if Platform.getPlatform(i).getName() == 'OpenCL':
            return True
    return False


def getpar(kwargs: dict , key: str, default: float | tuple | None = None) -> float | tuple:
    """Read a stage parameter from `kwargs`.

    Args:
        kwargs (dict): stage keyword arguments.
        key (str): parameter name, e.g. 'T', 'k' or 't'.
        default (float | tuple | None, optional): value used when `key` is missing or None.

    Returns:
        float | tuple: a number, or a tuple for list/tuple values (e.g. ramps (start, end, step)).
    """
    value = kwargs.get(key)
    if value is None:
        return default
    elif isinstance(value, (tuple, list)):
        return tuple(value)
    elif isinstance(value, (float, int)):
        return value


def apply_hmr(system, topology, h_mass_factor: float = 3.0) -> None:
    """Apply HMR to a system.
    Assumes all bonds to H are constrained.
    Total mass is preserved.
    """
    h_mass_new = h_mass_factor * 1.008 * unit.amu
    for bond in topology.bonds():
        # Identify hydrogen (H) and its bonded atom (non-H, X)
        a1, a2 = bond[0], bond[1]
        # Determine which is hydrogen
        if a1.element == app.element.hydrogen:
            h, x = a1, a2
        elif a2.element == app.element.hydrogen:
            h, x = a2, a1
        else:
            continue
        # same rules as openmm ForceField.createSystem(hydrogenMass=...):
        # skip H-H bonds, virtual sites and rigid water
        if x.element in (app.element.hydrogen, None) or \
            h.residue.name in ValidComplex.std_solvent_residues:
            continue
        delta = h_mass_new - system.getParticleMass(h.index)
        # Apply new masses
        system.setParticleMass(h.index, h_mass_new)
        system.setParticleMass(x.index, system.getParticleMass(x.index) - delta)


class CustomMinimizationReporter(MinimizationReporter):
    """Write the potential energy during energy minimization to a CSV-like file.

    Columns: sequential step, L-BFGS restart count, native iteration, potential energy (kJ/mol).
    """

    def __init__(self, file: str | Path, reportInterval: int):
        """Open `file` and write the header.

        Args:
            file (str | Path): output file.
            reportInterval (int): write every `reportInterval`-th call.
        """
        super().__init__()
        self._out = open(file, 'w')
        self._reportInterval = reportInterval
        self._call_count = 0          # true sequential step counter
        self._restart_count = 0
        self._last_native_iter = -1
        self._out.write("Step, LBFGS_Restart, Native_Iteration, Potential Energy (kJ/mol)\n")

    def report(self, iteration, x, grad, args):
        """Called by OpenMM after each minimizer iteration; returns False to continue."""
        # Detect an internal L-BFGS restart: native iteration went backwards
        if iteration < self._last_native_iter:
            self._restart_count += 1
        self._last_native_iter = iteration

        if self._call_count % self._reportInterval == 0:
            energy = args['system energy']
            self._out.write(
                f"{self._call_count}, {self._restart_count}, {iteration}, {energy}\n"
            )
            self._out.flush()

        self._call_count += 1
        return False

    def close(self):
        """Close the output file."""
        if not self._out.closed:
            self._out.close()

# class CustomMinimizationReporter(MinimizationReporter):
#     def __init__(self, file: str | Path, reportInterval: int):
#         super().__init__()
#         self._out = open(file, 'w')
#         self._reportInterval = reportInterval
#         self._iterations_since_last_report = 0
#         # Write a header
#         self._out.write("Iteration, Potential Energy (kJ/mol)\n")

#     def report(self, iteration, x, grad, args):
#         # This method is called after each L-BFGS iteration
#         if self._iterations_since_last_report % self._reportInterval == 0: # 0, 10, 20, ...
#             # The objective function is not exactly potential energy due to constraints
#             # For basic reporting, potential energy might be an approximation or
#             # you can focus on the 'objective' value
#             potential_energy = args['system energy'] # This might not be directly available, check 'objective' in args
#             # A better way is to get the state from the context if needed, but 'args' has stats
#             self._out.write(f"{iteration}, {potential_energy}\n")
#             self._out.flush() # Ensure it writes to the file immediately
#         self._iterations_since_last_report += 1
#         # Return False to continue minimization (True to stop early)
#         return False

#     def __del__(self):
#         self._out.close()



class MultiStage(SimFileIO):
    """Base class for multi-stage OpenMM simulations with positional restraints.

    Builds the simulation from a ValidComplex, from files saved by `mdworks build`
    (`<prefix>_system.xml[.gz]` and the complex structure), or from an openmmtools
    TestSystem. Subclasses define `self.stages` and run them with the `_stage_*` methods;
    each stage saves a checkpoint so that a rerun skips completed stages.
    """

    def __init__(self, 
                 complex: TestSystem | ValidComplex | Path | str,
                 workdir: Path | str | None = None,
                 platform: str = 'CUDA', 
                 devices: str = '0',
                 quiet:  bool = False,
                 ) -> None:
        """Set up workdir, prefix, platform and the simulation.

        Args:
            complex (TestSystem | ValidComplex | Path | str): built ValidComplex, a file whose
                name gives the prefix of saved system files, or an openmmtools TestSystem.
            workdir (Path | str | None, optional): output directory. Defaults to the
                complex workdir, the file's directory, or '.'.
            platform (str, optional): 'CUDA', 'OpenCL', 'CPU' or 'Reference'. Defaults to 'CUDA'.
            devices (str, optional): GPU device indices, e.g. '0' or '0,1'. Defaults to '0'.
            quiet (bool, optional): log to file only. Defaults to False.

        Raises:
            FileNotFoundError: if a file is given but the saved system or complex is missing.
        """
        self.platform = None
        self.properties = {}
        
        self.topology = None
        self.positions = None
        self.system = None
        self.integrator = None
        self.simulation = None

        # below state values to be changed by stages
        self.temperature = None
        self.friction = None
        self.frequency = None
        self.timestep = None
        self.barostat = None

        # below state values to be defined by child class (e.g. protocol.Equilibrium)
        self.pressure = None
        self.stages = None

        # setup workdir
        self.workdir : Path | None = None
        if isinstance(workdir, Path) or isinstance(workdir, str):
            self.workdir = Path(workdir)
            self.workdir.mkdir(exist_ok=True)
        else:
            if isinstance(complex, ValidComplex):
                self.workdir = complex.workdir
            elif isinstance(complex, Path) or isinstance(complex, str):
                self.workdir = Path(complex).parent
            else: # including TestSystem
                self.workdir = Path('.')
        
        # set up prefix
        self.prefix : str | None = None
        if isinstance(complex, ValidComplex):
            self.prefix = complex.prefix
        elif isinstance(complex, Path) or isinstance(complex, str):
            p = Path(complex)
            self.prefix = p.name.removesuffix("".join(p.suffixes))
        elif isinstance(complex, TestSystem):
            self.prefix = complex.name # the name of the test system

        setup_logger(logger, self.workdir, self.prefix, quiet=quiet)

        logger.info(f"mdworks {version('mdworks')}")
        logger.info(f"openff-toolkit {version('openff-toolkit')}")
        
        self._set_platform(platform, devices)

        logger.info(f"workdir= {self.workdir}")
        logger.info(f"prefix= {self.prefix}")

        if isinstance(complex, ValidComplex):
            self.topology = complex.topology
            self.positions = complex.positions
            self.system = complex.system
            self._create_integrator()
            self._create_simulation()
            self.save_integrator()

        elif isinstance(complex, Path) or isinstance(complex, str):
            if not self.load_system():
                raise FileNotFoundError(".._system.xml file is required.")            
            if not self.load_complex():
                raise FileNotFoundError(".._complex.pdb file is required.")
            if not self.load_integrator():
                self._create_integrator()
                self.save_integrator()
            self._create_simulation()
        
        elif isinstance(complex, TestSystem):
            self.topology = complex.topology
            self.system = complex.system
            self.positions = complex.positions
            # positional restraints
            self._add_posres(k=1000.0)
            self._create_integrator()
            self._create_simulation()
            self.save_integrator()
            # hydrogen mass repartitioning (HMR)
            self.system_hmr = deepcopy(complex.system)
            # Apply to the copied system
            apply_hmr(self.system_hmr, complex.topology)
            filename = self.workdir / f"{self.prefix}_system_hmr.xml"
            with open(filename, "w") as f:
                f.write(XmlSerializer.serialize(self.system_hmr))


    def _add_posres(self, k: float = 1000.0) -> None:
        """Add periodic harmonic positional restraints on non-solvent, non-ion heavy atoms.

        Args:
            k (float, optional): force constant (global parameter 'k') in kJ/mol/nm^2.
                Defaults to 1000.0.
        """
        # create a positional restraint force
        force = CustomExternalForce("k*periodicdistance(x, y, z, x0, y0, z0)^2")
        force.addGlobalParameter("k", k * unit.kilojoules_per_mole / unit.nanometer**2)
        force.addPerParticleParameter("x0")
        force.addPerParticleParameter("y0")
        force.addPerParticleParameter("z0")

        restrained_non_protein_residues = set()
        restrained = []

        for atom in self.topology.atoms():
            resname = atom.residue.name
            if atom.element.symbol == 'H' or \
                resname in ValidComplex.std_solvent_residues or \
                resname in ValidComplex.std_divalent_ion_residues:
                continue
            i = atom.index
            restrained.append(i)
            pos = self.positions[i]
            force.addParticle(i, pos.value_in_unit(unit.nanometer))
            # just for reporting non-protein residues
            if resname not in ValidComplex.std_protein_residues:
                restrained_non_protein_residues.add(resname)
            
        self.system.addForce(force)


    def _set_platform(self, platform: str, devices: str) -> None:
        """Select the OpenMM platform and its properties.

        CUDA/OpenCL use mixed precision and deterministic forces; an unavailable GPU platform
        falls back to CPU, and Reference is used only if CPU is unavailable or requested.

        Args:
            platform (str): 'CUDA', 'OpenCL', 'CPU' or 'Reference'.
            devices (str): GPU device indices for CUDA/OpenCL.
        """
        if platform == 'CUDA' and is_cuda_available():
            self.platform = Platform.getPlatform('CUDA') 
            self.properties = {
                "DeviceIndex" : devices,
                "Precision" : "mixed", # single, mixed, double
                "DeterministicForces" : "true",
                }
        elif platform == 'OpenCL' and is_opencl_available():
            self.platform = Platform.getPlatform('OpenCL') 
            self.properties = {
                "DeviceIndex" : devices,
                "Precision" : "mixed", # single, mixed, double
                "DeterministicForces" : "true",
                }
        elif platform != 'Reference' and any(
                Platform.getPlatform(i).getName() == 'CPU' for i in range(Platform.getNumPlatforms())):
            # CPU is much faster than Reference; also used when the requested GPU platform is missing
            self.platform = Platform.getPlatformByName('CPU')
            self.properties = {}
        else:
            self.platform = Platform.getPlatformByName('Reference')
            self.properties = {}
        logger.info(f"OpenMM {version('openmm')} platform= {self.platform.getName()} devices= {devices}")


    def load_sim_env(self) -> bool:
        """Load the saved complex, system and integrator and create the simulation.

        Returns:
            bool: False if any of the files is missing.
        """
        if not self.load_complex():
            return False
        if not self.load_system():
            return False
        if not self.load_integrator():
            return False
        self._create_simulation()
        return True


    def save_checkpoint(self, stage: int) -> None:
        """Save a binary checkpoint `<prefix>_<tag>.cpt` of stage `stage`."""
        tag = self.stages[stage]['tag']
        # Save an immediate binary checkpoint
        filename = (self.workdir / f'{self.prefix}_{tag}.cpt').as_posix()
        self.simulation.saveCheckpoint(filename)


    def load_checkpoint(self, stage: int) -> bool:
        """Load the checkpoint of stage `stage` if it exists (positional restraints are not restored).

        Raises:
            FileNotFoundError: if the simulation cannot be set up to load it.

        Returns:
            bool: True if the checkpoint was loaded, i.e. the stage is already done.
        """
        tag = self.stages[stage]['tag']
        filename = self.workdir / f'{self.prefix}_{tag}.cpt'
        if not filename.exists():
            return False
        if not self.simulation and not self.load_sim_env():
            raise FileNotFoundError(f"cannot set up simulation to load checkpoint {filename}")
        # For loading a checkpoint(requires identical System/Platform/OpenMM)
        with open(filename, 'rb') as f:
            self.simulation.context.loadCheckpoint(f.read())
            # checkpoint does not remember positional restraints 
        return True
    

    def _create_integrator(self) -> None:
        """
        In OpenMM, the integrator friction factor (often denoted as gamma or frictionCoeff) 
        is a parameter (typically in 1/ps) used in Langevin or Brownian dynamics 
        to control how strongly the system couples to a heat bath. It determines the rate 
        of energy exchange, balancing damping (friction) and random noise to maintain a target temperature. 
        
        About OpenMM Friction Factors:
            - Purpose: It models the effect of an implicit solvent or external thermal bath, 
                affecting how quickly particles lose memory of their initial velocities.
            - Units: Measured in inverse picoseconds (1/ps).
            - Langevin Dynamics: A typical value is 1.0 or 0.1 (1/ps)
            - Effect: Higher values result in stronger coupling and faster thermalization, 
                while very low values approximate Hamiltonian (NVE) dynamics.
        """
        self.temperature = 10 * unit.kelvin
        self.friction = 1 / unit.picosecond
        self.timestep = 1 * unit.femtosecond
        self.integrator = LangevinIntegrator(
            self.temperature, 
            self.friction, 
            self.timestep)
        self.integrator.setConstraintTolerance(1e-5)  # default is 1e-5
            

    def _create_simulation(self) -> None:
        """
        The CUDA Platform supports parallelizing a simulation across multiple GPUs. 
        To do that, set the DeviceIndex property to a comma separated list of values. 
        For example,
            properties["DeviceIndex"] = "0,1";
        This tells it to use both devices 0 and 1, splitting the work between them.
        """
        # check if posres is already in the system
        if not self._is_posres_found():
            raise ValueError('posres info missing in the system')
            # posres should be added to system before creating simulation       

        self.simulation = app.Simulation(
                self.topology, 
                self.system, 
                self.integrator,
                self.platform,
                self.properties,
                )

        self.simulation.context.setPositions(self.positions)
        
        logger.info(
            f"Simulation created "
            f"Atoms: {self.topology.getNumAtoms()}, "
            f"Residues: {self.topology.getNumResidues()}, "
            f"Chains: {self.topology.getNumChains()}, "
            f"Constraints: {self.simulation.system.getNumConstraints()}"
            )
        params = ','.join(list(self.simulation.context.getParameters().keys()))
        if params:
            logger.info(f"Parameters: {params}")
        self.list_forces()


    def _is_posres_found(self) -> bool:
        """Return True if the system has the mdworks positional restraint force."""
        for force in self.system.getForces():
            if isinstance(force, CustomExternalForce) and \
                "k*periodicdistance" in force.getEnergyFunction():
                return True
        return False


    def list_forces(self) -> None:
        """Log the forces of the system (with the posres force constant)."""
        for i, force in enumerate(self.system.getForces()):
            if isinstance(force, CustomExternalForce) and \
                "k*periodicdistance" in force.getEnergyFunction():
                params = []
                try:
                    for j in range(force.getNumGlobalParameters()):
                        k = force.getGlobalParameterName(j)
                        v = force.getGlobalParameterDefaultValue(j)
                        params.append(f"{k}= {v:6.1f} KJ/mol/nm^2")
                except AttributeError:
                    continue
                logger.info(f"Force {i}: {force.__class__.__name__} posres ({' ,'.join(params)})")
            else:
                logger.info(f"Force {i}: {force.__class__.__name__}")


    def _scale_stage_times(self, time_scale: float) -> None:
        """Multiply the simulation time of every stage by `time_scale` (timesteps are kept).

        Args:
            time_scale (float): factor > 0, e.g. 0.001 for a quick smoke test.

        Raises:
            ValueError: if `time_scale` is not positive.
        """
        if time_scale <= 0:
            raise ValueError(f"time_scale must be > 0, got {time_scale}")
        for stage in self.stages:
            if 't' in stage:
                ps, dt = stage['t']
                stage['t'] = (ps * time_scale, dt)


    def _change_posres(self, k: float) -> None:
        """Set the positional restraint force constant `k` (kJ/mol/nm^2) in the context."""
        self.simulation.context.setParameter("k", k * unit.kilojoules_per_mole / unit.nanometer**2)
        # This directly updates the parameter value in the Context, 
        # which is where the simulation state is held. 
        # No further update is needed.
        logger.info(f"posres k= {self._get_posres_k():6.1f} KJ/mol/nm^2")
        

    def _get_posres_k(self) -> float:
        """Return the current positional restraint force constant (kJ/mol/nm^2)."""
        return self.simulation.context.getParameter("k")
    

    def _change_temperature(self, temperature: float, reset: bool = False) -> None:
        """Change the thermostat (and barostat) target temperature.

        Args:
            temperature (float): new temperature in K.
            reset (bool, optional): also reassign velocities at this temperature. Defaults to False.
        """
        self.temperature = temperature * unit.kelvin
        self.integrator.setTemperature(self.temperature)
        self._sync_barostat_temperature()
        # setTemperature() tells the thermostat the new target
        # Changes the thermostat target
        # Affects future dynamics
        # Does not modify current particle velocities

        if reset:
            self.simulation.context.setVelocitiesToTemperature(self.temperature)
            # setVelocitiesToTemperature() would erase physical velocity 
            # correlations and prevent a long relaxation period
            # Reassigns velocities from a Maxwell–Boltzmann distribution
            # Affects the instantaneous kinetic temperature
            # Has no memory: next step depends on integrator & forces
            logger.info(f"velocities set from a Maxwell-Boltzmann distribution at {temperature} K")


    def _sync_barostat_temperature(self) -> None:
        """Keep a barostat's temperature equal to the thermostat target."""
        if self.simulation is None:
            return
        T = self.temperature.value_in_unit(unit.kelvin)
        for force in self.system.getForces():
            if isinstance(force, (MonteCarloBarostat,
                                  MonteCarloAnisotropicBarostat,
                                  MonteCarloMembraneBarostat)):
                force.setDefaultTemperature(T)
                self.simulation.context.setParameter(force.Temperature(), T)


    def _change_integrator(self, temperature: float, friction: float, timestep: float) -> None:
        """Change integrator temperature (K), friction (1/ps) and timestep (fs)."""
        self.temperature = temperature * unit.kelvin
        self.friction = friction / unit.picosecond
        self.timestep = timestep * unit.femtosecond
        self.integrator.setTemperature(self.temperature)
        self._sync_barostat_temperature()
        self.integrator.setFriction(self.friction)
        self.integrator.setStepSize(self.timestep)


    def _get_integrator_steps(self, ps: float) -> int:
        """Return the number of integrator steps for `ps` picoseconds at the current timestep."""
        dt = self.integrator.getStepSize() # Quantity with units
        return int(ps * unit.picoseconds / dt + 0.5)
    

    def _add_barostat(self, frequency: int = 25) -> int | None:
        """Add barostat only if one does not already exist.

        In OpenMM, the barostat frequency is the interval, measured in simulation time steps, 
        at which the MonteCarloBarostat attempts to change the volume of the simulation box 
        to maintain a target pressure (typically used in NPT ensembles). It defines how often 
        volume-scaling moves are attempted. 

        Default Value: The default is commonly set to every 25 steps.
        Function: It determines the frequency of Monte Carlo volume changes.
        Disabling: Setting the frequency to 0 disables the barostat.
 
        A standard practice is to allow the system to reach equilibrium, which is why a frequency 
        like 25 steps is common to maintain stable pressure without excessive, 
        costly volume calculations.

        Args:
            frequency (int, optional): _description_. Defaults to 25.
        """
        barostat_exists = False
        for force in self.system.getForces():
            if isinstance(force, (MonteCarloBarostat, 
                                  MonteCarloAnisotropicBarostat,
                                  MonteCarloMembraneBarostat)):
                barostat_exists = True
                logger.info(f"Barostat ({type(force).__name__}) exists: not adding a new one.")
                self._sync_barostat_temperature()
                break

        if not barostat_exists:
            self.frequency = frequency
            self.barostat = self.system.addForce(
                MonteCarloBarostat(self.pressure, self.temperature, self.frequency))
            self.simulation.context.reinitialize(preserveState=True)
            logger.info(f"Barostat (MonteCarloBarostat, frequency= {frequency}) added")
        return self.barostat


    def _ramp_temperature(self, steps: int, start: float, end: float, dT: float = 10.0):
        """Run `steps` steps while raising the temperature from `start` to `end` K in `dT` increments."""
        num_ramps = max(1, int((end - start)/dT + 0.5))
        steps_ramp = steps // num_ramps
        for i in range(num_ramps): # 0..59
            T = min(start + (i+1)*dT, end)
            self._change_temperature(T)
            # the last ramp also runs the remainder so that all steps are simulated
            self.simulation.step(steps_ramp if i < num_ramps - 1 else steps - steps_ramp * i)

    
    def _ramp_posres(self, steps: int, start: float, end: float, dk: float = -1.0):
        """Run `steps` steps while changing posres k from `start` to `end` in `dk` increments."""
        num_ramps = max(1, int((end - start)/dk + 0.5))
        steps_ramp = steps // num_ramps
        for i in range(num_ramps): # 0..19
            k = max(start + (i+1)*dk, end)
            self._change_posres(k)
            # the last ramp also runs the remainder so that all steps are simulated
            self.simulation.step(steps_ramp if i < num_ramps - 1 else steps - steps_ramp * i)


    def _add_state_data_reporter(self, stage: int, steps: int, interval: int, eta: bool = False) -> None:
        """Add state data reporter.

        Args:
            stage (int): stage index
            steps (int): number of steps
            interval (int): reporting interval (steps)
            eta (bool, optional): whether to report remaining simulation time. Defaults to False.
        """
        tag = self.stages[stage]['tag']
        filename = (self.workdir / f"{self.prefix}_{tag}.ene").as_posix()

        if eta:
            progress = True
            remainingTime= True
            speed= True
            totalSteps= steps
        else:
            progress = False
            remainingTime = False
            speed = False
            totalSteps= steps
        
        self.simulation.reporters.append(
            app.StateDataReporter(
                filename, 
                interval,
                step=True,
                potentialEnergy=True,
                temperature=True,
                volume=True,
                density=True,
                progress=progress,
                remainingTime=remainingTime,
                speed=speed,
                totalSteps=totalSteps))
        

    def _del_reporter(self) -> None:
        """Remove the last reporter added to the simulation."""
        self.simulation.reporters.pop()


    def _stage_energy_minimization(self, stage: int, **kwargs) -> None:
        """Energy minimization stage (skipped if its checkpoint exists, unless relax).

        Keyword Args:
            relax (bool): minimize with the current posres and then without restraints;
                no checkpoint is read or written. Defaults to False.
            maxiter (int): maximum iterations. Defaults to 5000.
            tolerance (float): tolerance in kJ/mol/nm. Defaults to 0.1.
            interval (int): energy report interval. Defaults to 10.
        """
        relax = kwargs.get('relax', False) # positional restraints
        # If `relax` is True, 
        #   - ignore loading and saving checkpoint.
        #   - two energy minizations are performed: with posres and without posres.
        if (not relax) and self.load_checkpoint(stage):
            return

        maxiter = kwargs.get('maxiter', 5000) # openmm default 0 (until convergence is achived)
        tolerance = kwargs.get('tolerance', 0.1) # openmm default 10.0 KJ/mol
        interval = kwargs.get('interval', 10)

        k = self._get_posres_k()
        logger.info(f"({stage}) Energy Minimization (posres= {k} kJ/mol/nm**2)")
        # StateDataReporter does not work with simulataion.minimizeEnergy()
        # so a customized MinimizatinReporter is attached here
        # ... set up system, forcefield, simulation ...
        tag = self.stages[stage]['tag']
        filename = self.workdir / f'{self.prefix}_{tag}.ene'
        reporter = CustomMinimizationReporter(filename, reportInterval=interval)
        # Once the minimization process (simulation.minimizeEnergy()) is complete, 
        # the MinimizationReporter is no longer active.
        # The Simulation object's main reporters list, which is used during molecular dynamics (MD) steps 
        # (e.g., PDBReporter, StateDataReporter), is separate.
        
        try:
            self.simulation.minimizeEnergy(
                tolerance = tolerance * unit.kilojoule_per_mole / unit.nanometer,
                maxIterations= maxiter,
                reporter= reporter,
                )

            if relax:
                logger.info(f"({stage}) Energy Minimization (no positional constraints)")
                self._change_posres(0.0)
                self.simulation.minimizeEnergy(
                    tolerance = tolerance * unit.kilojoule_per_mole / unit.nanometer,
                    maxIterations= maxiter,
                    reporter= reporter,
                    )
        finally:
            reporter.close()

        if not relax:
            self.save_checkpoint(stage)


    def _stage_NVT_cold(self, stage: int, **kwargs) -> None:
        """Low-temperature restrained NVT stage.

        Keyword Args:
            T (float): temperature in K. Defaults to 10.
            k (float): posres k in kJ/mol/nm^2. Defaults to 1000.
            t (tuple): (time in ps, timestep in fs). Required.
            friction (float): 1/ps. Defaults to 5 (use 50 for Brownian-like dynamics).
            interval (int): report interval in steps. Defaults to 1000.
        """
        if self.load_checkpoint(stage):
            return
        T = getpar(kwargs, 'T', 10.0)
        k = getpar(kwargs, 'k', 1000.0)
        (ps, dt) = getpar(kwargs, 't')
        steps = int(1000 * ps / dt + 0.5)
        friction = kwargs.get('friction', 5.0) # use 50 for Brownian dynamics
        interval = kwargs.get('interval', 1000) # report interval
        logger.info(f'({stage}) NVT (T= {T} K, posres_k= {k} kJ/mol/nm**2, friction= {friction} 1/ps)')
        logger.info(f'    t= {ps} ps, dt= {dt} fs, steps= {steps/1000}K')
        # T=10-50K friction=1-5 dt=1 fs t=50-200 ps
        self._change_temperature(temperature=T, reset=True)
        self._change_integrator(temperature=T, friction=friction, timestep=dt)
        self._change_posres(k=k)
        self._add_state_data_reporter(stage, steps, interval=interval)
        self.simulation.step(steps)
        self._del_reporter()
        self.save_checkpoint(stage)


    def _stage_NPT_cold(self, stage: int, **kwargs) -> None:
        """Low-temperature restrained NPT stage (adds a barostat).

        Keyword Args:
            T (float): K. Defaults to 10. k (float): kJ/mol/nm^2. Defaults to 40.
            t (tuple): (ps, fs). Required. friction (float): 1/ps. Defaults to 1.
            interval (int): report interval. Defaults to 1000.
            frequency (int): barostat frequency. Defaults to 50.
        """
        if self.load_checkpoint(stage):
            return
        T = getpar(kwargs, 'T', 10.0)
        k = getpar(kwargs, 'k', 40.0)
        (ps, dt) = getpar(kwargs, 't')
        steps = int(1000 * ps / dt + 0.5)
        friction = kwargs.get('friction', 1.0)
        interval = kwargs.get('interval', 1000)
        frequency = kwargs.get('frequency', 50)
        logger.info(f'({stage}) NPT (T= {T} K, posres_k= {k} kJ/mol/nm**2, friction= {friction} 1/ps)')
        logger.info(f'    t= {ps} ps, dt= {dt} fs, steps= {steps/1000}K')
        # dt=2 fs t=500-1000 ps
        self._add_barostat(frequency=frequency)
        # reinitialize velocities
        self._change_temperature(temperature=T, reset=True)
        self._change_integrator(temperature=T, friction=friction, timestep=dt)
        self._change_posres(k=k)
        self._add_state_data_reporter(stage, steps, interval=interval)
        # gradually decrease posres (it runs simulation.step())
        # gradually heat up the system (it runs simulation.step())
        self.simulation.step(steps)
        self._del_reporter()
        self.save_checkpoint(stage)


    def _stage_NVT_warm(self, stage: int, **kwargs) -> None:
        """Restrained NVT heating stage.

        Keyword Args:
            T (tuple): (start K, end K, step K). Defaults to (10, 300, 10).
            t (tuple): (ps, fs). Required. k (float): kJ/mol/nm^2. Defaults to 1000.
            friction (float): 1/ps. Defaults to 1. interval (int): defaults to 1000.
        """
        if self.load_checkpoint(stage):
            return
        (T0, T1, dT) = getpar(kwargs, 'T', (10., 300., 10))
        (ps, dt) = getpar(kwargs, 't')
        steps = int(1000 * ps / dt + 0.5)
        k = getpar(kwargs, 'k', 1000.0)
        friction = kwargs.get('friction', 1.0)
        interval = kwargs.get('interval', 1000)
        logger.info(f'({stage}) NVT (T= {T0} -> {T1} K, posres_k= {k} kJ/mol/nm**2, friction= {friction} 1/ps)')
        logger.info(f'    t= {ps} ps, dt= {dt} fs, steps= {steps/1000}K')
        self._change_temperature(temperature=T0, reset=True)
        self._change_integrator(temperature=T0, friction=friction, timestep=dt)
        self._change_posres(k=k)
        self._add_state_data_reporter(stage, steps, interval=interval)
        # gradually heat up the system (it runs simulation.step())
        self._ramp_temperature(steps, start=T0, end=T1, dT=dT)
        self._del_reporter()
        self.save_checkpoint(stage)


    def _stage_NPT_warm(self, stage: int, **kwargs) -> None:
        """Restrained NPT heating stage (adds a barostat).

        Keyword Args:
            T (tuple): (start K, end K, step K). Defaults to (10, 300, 10).
            t (tuple): (ps, fs). Required. k (float): kJ/mol/nm^2. Defaults to 40.
            friction (float): 1/ps. Defaults to 1. interval (int): defaults to 1000.
            frequency (int): barostat frequency. Defaults to 50.
        """
        if self.load_checkpoint(stage):
            return
        (T0, T1, dT) = getpar(kwargs, 'T', (10., 300., 10))
        (ps, dt) = getpar(kwargs, 't')
        steps = int(1000 * ps / dt + 0.5)
        k = getpar(kwargs, 'k', 40.0)
        friction = kwargs.get('friction', 1.0)
        interval = kwargs.get('interval', 1000)
        frequency = kwargs.get('frequency', 50)
        logger.info(f'({stage}) NPT (T= {T0} -> {T1} K, posres_k= {k} kJ/mol/nm**2, friction= {friction} 1/ps)')
        logger.info(f'    t= {ps} ps, dt= {dt} fs, steps= {steps/1000}K')
        # dt=2 fs t=500-1000 ps
        self._add_barostat(frequency=frequency)
        # reinitialize velocities
        self._change_temperature(temperature=T0, reset=True)
        self._change_integrator(temperature=T0, friction=friction, timestep=dt)
        self._change_posres(k=k)
        self._add_state_data_reporter(stage, steps, interval=interval)
        # gradually decrease posres (it runs simulation.step())
        # gradually heat up the system (it runs simulation.step())
        self._ramp_temperature(steps, start=T0, end=T1, dT=dT)
        self._del_reporter()
        self.save_checkpoint(stage)


    def _stage_NPT_posres(self, stage: int, **kwargs) -> None:
        """NPT stage that gradually releases the positional restraints.

        Keyword Args:
            T (float): K. Defaults to 300.
            t (tuple): (ps, fs). Required.
            k (tuple): (start, end, step) in kJ/mol/nm^2. Defaults to (1000, 0, -20).
            friction (float): 1/ps. Defaults to 1. frequency (int): defaults to 50.
            interval (int): defaults to 1000.
        """
        if self.load_checkpoint(stage):
            return
        T = getpar(kwargs, 'T', 300)
        (ps, dt) = getpar(kwargs, 't')
        steps = int(1000 * ps / dt + 0.5)
        (k_start, k_end, dk) = getpar(kwargs, 'k', (1000., 0., -20))
        friction = kwargs.get('friction', 1.0)
        frequency = kwargs.get('frequency', 50)
        interval = kwargs.get('interval', 1000)
        logger.info(f'({stage}) NPT (T= {T} K, posres_k= {k_start} -> {k_end} kJ/mol/nm**2, friction= {friction} 1/ps)')
        logger.info(f'    t= {ps} ps, dt= {dt} fs, steps= {steps/1000}K')
        # add barostat only if one does not already exist.
        self._add_barostat(frequency=frequency)
        # reinitialize velocities
        self._change_temperature(temperature=T, reset=True)
        self._change_integrator(temperature=T, friction=friction, timestep=dt)
        self._change_posres(k=k_start)
        self._add_state_data_reporter(stage, steps, interval=interval)
        # gradually decrease posres (it runs simulation.step())
        self._ramp_posres(steps, start=k_start, end=k_end, dk=dk)
        self._del_reporter()
        self.save_checkpoint(stage)


    def _stage_NPT_free(self, stage: int, **kwargs)-> None:
        """Unrestrained NPT stage (final equilibration).

        Keyword Args:
            T (float): K. Defaults to 300.
            t (tuple): (ps, fs). Required.
            friction (float): 1/ps. Defaults to 1. frequency (int): defaults to 50.
            interval (int): defaults to 1000.
        """
        if self.load_checkpoint(stage):
            return
        T = getpar(kwargs, 'T', 300.0)
        (ps, dt) = getpar(kwargs, 't')
        steps = int(1000 * ps / dt + 0.5)
        friction = kwargs.get('friction', 1.0)
        frequency = kwargs.get('frequency', 50)
        interval = kwargs.get('interval', 1000)
        logger.info(f'({stage}) NPT (T= {T} K, posres_k= 0 kJ/mol/nm**2, friction= {friction} 1/ps)')
        logger.info(f'    t= {ps} ps, dt= {dt} fs, steps= {steps/1000}K')
        # dt=2 fs t=1000-5000 ps
        # add barostat only if one does not already exist.
        self._add_barostat(frequency=frequency)
        self._change_temperature(temperature=T)
        self._change_integrator(temperature=T, friction=friction, timestep=dt)
        self._change_posres(k=0.0)
        self._add_state_data_reporter(stage, steps, interval=interval, eta=True)
        self.simulation.step(steps)
        self._del_reporter()
        # Production (from file) resumes from the latest stage checkpoint
        self.save_checkpoint(stage)