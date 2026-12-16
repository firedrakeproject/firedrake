import functools
import pickle
from petsc4py.PETSc import ViewerHDF5
import finat.ufl
from pyop3.mpi import COMM_WORLD, MPI
from petsctools import OptionsManager
from firedrake.cython import hdf5interface as h5i
from firedrake.cython import dmcommon
from firedrake.petsc import PETSc
from firedrake.mesh import MeshTopology, ExtrudedMeshTopology, MeshSequenceGeometry, DEFAULT_MESH_NAME, make_mesh_from_coordinates, DistributedMeshOverlapType
from firedrake.functionspace import FunctionSpace
from firedrake import functionspaceimpl as impl
from firedrake.function import Function, CoordinatelessFunction
from firedrake import extrusion_utils as eutils
from firedrake.embedding import get_embedding_element_for_checkpointing, get_embedding_method_for_checkpointing
from firedrake.parameters import parameters
import firedrake.utils as utils
import firedrake
import numpy as np
import os
import h5py


__all__ = ["DumbCheckpoint", "HDF5File", "FILE_READ", "FILE_CREATE", "FILE_UPDATE", "CheckpointFile"]


FILE_READ = PETSc.Viewer.FileMode.READ
r"""Open a checkpoint file for reading.  Raises an error if file does not exist."""

FILE_CREATE = PETSc.Viewer.FileMode.WRITE
r"""Create a checkpoint file.  Truncates the file if it exists."""

FILE_UPDATE = PETSc.Viewer.FileMode.APPEND
r"""Open a checkpoint file for updating.  Creates the file if it does not exist, providing both read and write access."""


PREFIX = "firedrake"
r"""The prefix attached to the name of the Firedrake objects when saving them with CheckpointFile."""

PREFIX_EXTRUDED = "_".join([PREFIX, "extruded"])
r"""The prefix attached to the attributes associated with extruded meshes."""

PREFIX_IMMERSED = "_".join([PREFIX, "immersed"])
r"""The prefix attached to the attributes associated with immersed meshes."""

PREFIX_EMBEDDED = "_".join([PREFIX, "embedded"])
r"""The prefix attached to the DG function resulting from projecting the original function to the embedding DG space."""

PREFIX_TIMESTEPPING = "_".join([PREFIX, "timestepping"])
r"""The prefix attached to the attributes associated with timestepping."""

PREFIX_TIMESTEPPING_HISTORY = "_".join([PREFIX_TIMESTEPPING, "history"])
r"""The prefix attached to the attributes associated with timestepping history."""

# This is the distribution_parameters and reorder that one must use when
# distribution and permutation are loaded.
distribution_parameters_noop = {"partition": False,
                                "overlap_type": (DistributedMeshOverlapType.NONE, 0)}
reorder_noop = None


class DumbCheckpoint:

    r"""A very dumb checkpoint object.

    This checkpoint object is capable of writing :class:`firedrake.function.Function`\s
    to disk in parallel (using HDF5) and reloading them on the same
    number of processes and a :func:`~.Mesh` constructed identically.

    Parameters
    ----------
    basename : str
        The base name of the checkpoint file.
    single_file : bool
        Should the checkpoint object use only a single
        on-disk file (irrespective of the number of stored
        timesteps)?  See :meth:`~.DumbCheckpoint.new_file` for more
        details.
    mode : petsc4py.PETSc.Viewer.FileMode
        The access mode (one of :data:`~.FILE_READ`,
        :data:`~.FILE_CREATE`, or :data:`~.FILE_UPDATE`).
    comm : mpi4py.MPI.Comm | None
        An optional communicator the writes should be collective
        over.

    Notes
    -----
    This object can be used in a context manager (in which case it
    closes the file when the scope is exited).

    .. note::

       This object contains both a PETSc ``Viewer``, used for storing
       and loading :class:`firedrake.function.Function` data, and an :class:`h5py.File`
       opened on the same file handle.  *DO NOT* call
       :meth:`h5py.File.close` on the latter, this will cause
       breakages.

    .. warning::

       ``DumbCheckpoint`` is deprecated and will be removed soon.  Use
       :class:`~.CheckpointFile` instead.
    """
    def __init__(self, basename, single_file=True,
                 mode=FILE_UPDATE, comm=None):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('always', DeprecationWarning)
            warnings.warn("DumbCheckpoint is deprecated and will be removed soon; "
                          "use CheckpointFile instead.",
                          DeprecationWarning, stacklevel=2)
        self.comm = comm or COMM_WORLD
        self.mode = mode

        self._single = single_file
        self._made_file = False
        self._basename = basename
        self._time = None
        self._tidx = -1
        self._fidx = 0
        self.new_file()

    @PETSc.Log.EventDecorator()
    def set_timestep(self, t, idx=None):
        r"""Set the timestep for output.

        Parameters
        ----------
        t : float
            The timestep value.
        idx : int | None
            An optional timestep index to use, otherwise an
            internal index is used, incremented by 1 every time
            :meth:`set_timestep` is called.
        """
        if idx is not None:
            self._tidx = idx
        else:
            self._tidx += 1
        self._time = t
        if self.mode == FILE_READ:
            return
        indices = self.read_attribute("/", "stored_time_indices", [])
        new_indices = np.concatenate((indices, [self._tidx]))
        self.write_attribute("/", "stored_time_indices", new_indices)
        steps = self.read_attribute("/", "stored_time_steps", [])
        new_steps = np.concatenate((steps, [self._time]))
        self.write_attribute("/", "stored_time_steps", new_steps)

    @PETSc.Log.EventDecorator()
    def get_timesteps(self):
        r"""Return all the time steps (and time indices) in the current
        checkpoint file.

        This is useful when reloading from a checkpoint file that
        contains multiple timesteps and one wishes to determine the
        final available timestep in the file."""
        indices = self.read_attribute("/", "stored_time_indices", [])
        steps = self.read_attribute("/", "stored_time_steps", [])
        return steps, indices

    @PETSc.Log.EventDecorator()
    def new_file(self, name=None):
        r"""Open a new on-disk file for writing checkpoint data.

        Parameters
        ----------
        name : str | None
            An optional name to use for the file, an extension
            of ``.h5`` is automatically appended.

        Notes
        -----
        If ``name`` is not provided, a filename is generated from the
        ``basename`` used when creating the :class:`~.DumbCheckpoint`
        object.  If ``single_file`` is ``True``, then we write to
        ``BASENAME.h5`` otherwise, each time
        :meth:`~.DumbCheckpoint.new_file` is called, we create a new
        file with an increasing index.  In this case the files created
        are::

            BASENAME_0.h5
            BASENAME_1.h5
            ...
            BASENAME_n.h5

        with the index incremented on each invocation of
        :meth:`~.DumbCheckpoint.new_file` (whenever the custom name is
        not provided).
        """
        self.close()
        if name is None:
            if self._single:
                if self._made_file:
                    raise ValueError("Can't call new_file without name with 'single_file'")
                name = f"{self._basename}.h5"
                self._made_file = True
            else:
                name = f"{self._basename}_{self._fidx}.h5"
            self._fidx += 1
        else:
            name = f"{name}.h5"

        import os
        exists = os.path.exists(name)
        if self.mode == FILE_READ and not exists:
            raise IOError(f"File '{name}' does not exist, cannot be opened for reading")
        mode = self.mode
        if mode == FILE_UPDATE and not exists:
            mode = FILE_CREATE
        self._vwr = PETSc.ViewerHDF5().create(name, mode=mode,
                                              comm=self.comm)  # type: ignore [bad-argument-type]
        if self.mode == FILE_READ:
            nprocs = self.read_attribute("/", "nprocs")
            if nprocs != self.comm.size:
                raise ValueError(f"Process mismatch: written on {nprocs}, have {self.comm.size}")
        else:
            self.write_attribute("/", "nprocs", self.comm.size)

    @property
    def vwr(self):
        r"""Return the PETSc Viewer used to store and load function data."""
        if hasattr(self, '_vwr'):
            return self._vwr
        self.new_file()
        return self._vwr

    @property
    def h5file(self):
        r"""Return an h5py File object pointing at the open file handle."""
        if hasattr(self, '_h5file'):
            return self._h5file
        self._h5file = h5i.get_h5py_file(self.vwr)
        return self._h5file

    @PETSc.Log.EventDecorator()
    def close(self):
        r"""Close the checkpoint file (flushing any pending writes)."""
        if hasattr(self, "_vwr"):
            self._vwr.destroy()
            del self._vwr
        if hasattr(self, "_h5file"):
            self._h5file.flush()
            del self._h5file

    def _get_data_group(self):
        r"""Return the group name for function data.

        If a timestep is set, this incorporates the current timestep
        index.  See :meth:`.set_timestep`."""
        if self._time is not None:
            return f"/fields/{self._tidx}"
        return "/fields"

    def _write_timestep_attr(self, group):
        r"""Write the current timestep value (if it exists) to the
        specified group."""
        if self._time is not None:
            self.h5file.require_group(group)
            self.write_attribute(group, "timestep", self._time)

    @PETSc.Log.EventDecorator()
    def store(self, function, name=None):
        r"""Store a function in the checkpoint file.

        Parameters
        ----------
        function : firedrake.function.Function
            The function to store.
        name : str | None
            An (optional) name to store the function under.  If
            not provided, uses ``function.name()``.

        Notes
        -----
        This function is timestep-aware and stores to the appropriate
        place if :meth:`set_timestep` has been called.
        """
        if self.mode is FILE_READ:
            raise IOError("Cannot store to checkpoint opened with mode 'FILE_READ'")
        if not isinstance(function, firedrake.Function):
            raise ValueError("Can only store functions")
        name = name or function.name()
        group = self._get_data_group()
        self._write_timestep_attr(group)
        with function.dat.vec_ro as v:
            self.vwr.pushGroup(group)
            oname = v.getName()
            v.setName(name)
            v.view(self.vwr)
            v.setName(oname)
            self.vwr.popGroup()

    @PETSc.Log.EventDecorator()
    def load(self, function, name=None):
        r"""Load a function from the checkpoint file.

        Parameters
        ----------
        function : firedrake.function.Function
            The function to load values into.
        name : str | None
            An (optional) name used to find the function values.  If
            not provided, uses ``function.name()``.

        Notes
        -----
        This function is timestep-aware and reads from the appropriate
        place if :meth:`set_timestep` has been called.
        """
        if not isinstance(function, firedrake.Function):
            raise ValueError("Can only load functions")
        name = name or function.name()
        group = self._get_data_group()
        with function.dat.vec_wo as v:
            self.vwr.pushGroup(group)
            # PETSc replaces the array in the Vec, which screws things
            # up for us, so read into temporary Vec.
            tmp = v.duplicate()
            tmp.setName(name)
            tmp.load(self.vwr)
            tmp.copy(v)
            tmp.destroy()
            self.vwr.popGroup()

    def write_attribute(self, obj, name, val):
        r"""Set an HDF5 attribute on a specified data object.

        Parameters
        ----------
        obj : str
            The path to the data object.
        name : str
            The name of the attribute.
        val : typing.Any
            The attribute value.

        Raises
        ------
        AttributeError
            If writing the attribute fails.
        """
        try:
            self.h5file[obj].attrs[name] = val
        except KeyError:
            raise AttributeError(f"Object '{obj}' not found")

    def read_attribute(self, obj, name, default=None):
        r"""Read an HDF5 attribute on a specified data object.

        Parameters
        ----------
        obj : str
            The path to the data object.
        name : str
            The name of the attribute.
        default : typing.Any
            Optional default value to return.  If not
            provided an :exc:`AttributeError` is raised if the
            attribute does not exist.
        """
        try:
            return self.h5file[obj].attrs[name]
        except KeyError:
            if default is not None:
                return default
            raise AttributeError(f"Attribute '{name}' on '{obj}' not found")

    def has_attribute(self, obj, name):
        r"""Check for existence of an HDF5 attribute on a specified data object.

        Parameters
        ----------
        obj : str
            The path to the data object.
        name : str
            The name of the attribute.
        """
        try:
            return (name in self.h5file[obj].attrs)
        except KeyError:
            return False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()


class HDF5File:

    r"""An object to facilitate checkpointing.

    This checkpoint object is capable of writing :class:`firedrake.function.Function`\s
    to disk in parallel (using HDF5) and reloading them on the same
    number of processes and a :func:`~.Mesh` constructed identically.

    Parameters
    ----------
    filename : str | os.PathLike
        Filename (including suffix .h5) of checkpoint file.
    file_mode : str
        The access mode, passed directly to h5py, see
        :class:`h5py.File` for details on the meaning.
    comm : mpi4py.MPI.Comm | None
        Communicator the writes should be collective
        over.

    Notes
    -----
    This object can be used in a context manager (in which case it
    closes the file when the scope is exited).

    .. warning::

       HDF5File class will soon be deprecated.
       Use :class:`~.CheckpointFile` class instead.
    """
    def __init__(self, filename, file_mode, comm=None):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('always', DeprecationWarning)
            warnings.warn("HDF5File class will soon be deprecated; use CheckpointFile class instead.",
                          DeprecationWarning)
        self.comm = comm or COMM_WORLD

        self._filename = filename
        self._mode = file_mode

        exists = os.path.exists(filename)
        if file_mode == 'r' and not exists:
            raise IOError(f"File '{filename}' does not exist, cannot be opened for reading")

        # Create the directory if necessary
        dirname = os.path.dirname(filename)
        try:
            os.makedirs(dirname)
        except OSError:
            pass

        # Try to use MPI
        try:
            self._h5file = h5py.File(filename, file_mode, driver="mpio", comm=self.comm)
        except NameError:  # the error you get if h5py isn't compiled against parallel HDF5
            raise RuntimeError("h5py *must* be installed with MPI support")

        if file_mode == 'r':
            nprocs = self.attributes('/')['nprocs']
            if nprocs != self.comm.size:
                raise ValueError(f"Process mismatch: written on {nprocs}, have {self.comm.size}")
        else:
            self.attributes('/')['nprocs'] = self.comm.size

    def _set_timestamp(self, t):
        r"""Set the timestamp for storing.

        Parameters
        ----------
        t : float
            The timestamp value.
        """
        if self._mode == 'r':
            return
        attrs = self.attributes("/")
        timestamps = attrs.get("stored_timestamps", [])
        attrs["stored_timestamps"] = np.concatenate((timestamps, [t]))

    def get_timestamps(self):
        r"""Get the timestamps this HDF5File knows about."""

        attrs = self.attributes("/")
        timestamps = attrs.get("stored_timestamps", [])
        return timestamps

    def close(self):
        r"""Close the checkpoint file (flushing any pending writes)."""
        if hasattr(self, '_h5file'):
            self._h5file.flush()
            # Need to explicitly close the h5py File so that all
            # objects referencing it are cleaned up, otherwise we
            # close the file, but there are still open objects and we
            # get a refcounting error in HDF5.
            self._h5file.close()
            del self._h5file

    def flush(self):
        r"""Flush any pending writes."""
        self._h5file.flush()

    @PETSc.Log.EventDecorator()
    def write(self, function, path: str, timestamp: float | None = None):
        r"""Store a function in the checkpoint file.

        Parameters
        ----------
        function : firedrake.function.Function
            The function to store.
        path : str
            The path to store the function under.
        timestamp : float | None
            Timestamp associated with ``function``, or ``None`` for stationary data.

        Raises
        ------
        IOError
            If checkpoint mode is ``FILE_READ``.
        TypeError
            If ``function`` is not a ``Function``.
        CommMismatchError
            If ``function`` is not defined on the same MPI comm as this file.
        """
        if self._mode == 'r':
            raise IOError("Cannot store to checkpoint opened with mode 'FILE_READ'")
        if not isinstance(function, firedrake.Function):
            raise TypeError(f"Can only store functions not {type(function).__name__}")
        if MPI.Comm.Compare(function.comm, self.comm) not in {MPI.CONGRUENT, MPI.IDENT}:
            raise firedrake.CommMismatchError(
                "Function communicator does not match HDF5File communicator."
            )

        if timestamp is not None:
            suffix = f"/{timestamp:.15e}"
            path = path + suffix

        with function.dat.vec_ro as v:
            dset = self._h5file.create_dataset(path, shape=(v.getSize(),), dtype=function.dat.dtype)

            # Another MPI/non-MPI difference
            try:
                with dset.collective:
                    dset[slice(*v.getOwnershipRange())] = v.array_r
            except AttributeError:
                dset[slice(*v.getOwnershipRange())] = v.array_r

        if timestamp is not None:
            attr = self.attributes(path)
            attr["timestamp"] = timestamp
            self._set_timestamp(timestamp)

    @PETSc.Log.EventDecorator()
    def read(self, function, path: str, timestamp: float | None = None):
        r"""Load a function from the checkpoint file.

        Parameters
        ----------
        function : firedrake.function.Function
            The function to load values into.
        path : str
            The path under which the function is stored.
        timestamp : float | None
            Timestamp associated with ``function``, or ``None`` for stationary data.

        Raises
        ------
        TypeError
            If ``function`` is not a ``Function``.
        CommMismatchError
            If ``function`` is not defined on the same MPI comm as this file.
        """
        if not isinstance(function, firedrake.Function):
            raise TypeError(f"Can only load functions not {type(function).__name__}")
        if MPI.Comm.Compare(function.comm, self.comm) not in {MPI.CONGRUENT, MPI.IDENT}:
            raise firedrake.CommMismatchError(
                "Function communicator does not match HDF5File communicator."
            )
        if timestamp is not None:
            suffix = f"/{timestamp:.15e}"
            path = path + suffix

        with function.dat.vec_wo as v:
            dset = self._h5file[path]
            v.array[:] = dset[slice(*v.getOwnershipRange())]

    def attributes(self, obj):
        r"""Return the attributes of the group.

        Parameters
        ----------
        obj : str
            The path to the group.
        """
        return self._h5file[obj].attrs

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()


def _generate_function_space_name(V):
    """Return a unique function space name.

    Parameters
    ----------
    V : firedrake.functionspaceimpl.WithGeometryBase
        The function space to generate a name for.
    """
    V_names = [PREFIX + "_function_space"]
    for Vsub in V:
        elem = Vsub.ufl_element()
        if isinstance(elem, finat.ufl.RestrictedElement):
            # RestrictedElement.shortstr() contains '<>|{}'.
            elem_name = f"RestrictedElement({elem.sub_element().shortstr()},{elem.restriction_domain()})"
        elif isinstance(elem, finat.ufl.EnrichedElement):
            # EnrichedElement.shortstr() contains '<>+'.
            elem_name = f"EnrichedElement({','.join(e.shortstr() for e in elem._elements)})"
        else:
            elem_name = elem.shortstr()
            elem_name = elem_name.replace('?', 'None')
            # MixedElement, VectorElement, TensorElement
            # use '<' and '>' in shortstr(), but changing
            # these to '(' and ')' causes no confusion.
            elem_name = elem_name.replace('<', '(').replace('>', ')')
        mesh = Vsub.mesh()
        # Unwrap MeshSequenceGeometry to get the concrete mesh name.
        # CheckpointFile.save_function calls mesh.unique() before reaching
        # here, so this is a no-op on that path. But TemporaryFunctionCheckpointFile
        # calls _generate_function_space_name directly without prior unwrapping,
        # so we need to handle it here to produce consistent dataset names.
        if isinstance(mesh, MeshSequenceGeometry):
            mesh = mesh[-1]
        V_names.append("_".join([mesh.name, elem_name]))
    return "_".join(V_names)


class TemporaryFunctionCheckpointFile:
    """An HDF5 file for saving and loading :class:`firedrake.function.Function` data on a sub-communicator.

    This class has a deliberately narrow contract that differs from
    :class:`CheckpointFile` in several important ways:

    - It operates on any communicator, typically a sub-communicator of
      COMM_WORLD (e.g. ``COMM_SELF`` for per-rank files, or a node-local
      communicator for per-node files). All I/O is collective only on that
      communicator — no COMM_WORLD operations are performed.
    - It stores and retrieves :class:`firedrake.function.Function` *data* (the local Vec
      array) only. It has no knowledge of mesh topology, DM sections, or
      PETSc SF. This is why :meth:`load_function` takes a
      :class:`~.FunctionSpace` rather than a mesh: the caller already holds
      the function space and we simply fill in the values.
    - It is ephemeral: files are not intended to survive between programme
      runs. The communicator layout (partition) must be identical on save
      and restore.
    - The caller is responsible for assigning unique ``name``/``idx`` pairs
      on save and for restoring the correct ``name`` and ``count`` on the
      returned :class:`firedrake.function.Function` after load.

    These constraints are intentional. Using :class:`CheckpointFile` with a
    sub-communicator deadlocks on load because the mesh DM operations
    (``sectionLoad``, ``globalVectorLoad``) are collective on COMM_WORLD.
    This class deliberately bypasses that path.

    Parameters
    ----------
    comm : mpi4py.MPI.Intracomm
        The communicator on which I/O is collective. All ranks in this
        communicator must enter save/load together.
    filepath : str
        Path to the HDF5 file to open.
    mode : str
        File access mode: ``'r'`` for reading, ``'w'`` to create/truncate,
        ``'a'`` to append.
    """

    def __init__(self, comm, filepath, mode):
        self.comm = comm
        self.filepath = filepath
        self._viewer = PETSc.ViewerHDF5()
        self._viewer.create(filepath, mode=mode, comm=comm)

    def save_function(self, function, name=None, idx=None):
        """Save a Function's local data to this file.

        Parameters
        ----------
        function : firedrake.function.Function
            The function whose data to save.
        name : str | None
            Dataset name. The caller is responsible for uniqueness across
            saves to this file (see :class:`firedrake.adjoint_utils.checkpointing.CheckpointFunction`).
        idx : int | None
            Dataset index. Together with ``name`` this uniquely identifies
            the stored dataset.
        """
        vec_name = f"{name}_{idx}"

        with function.dat.vec_ro as v:
            local_array = v.array_r.copy()

        local_vec = PETSc.Vec().createWithArray(
            local_array, size=(len(local_array), PETSc.DECIDE), comm=self.comm
        )
        local_vec.setName(vec_name)
        local_vec.view(self._viewer)
        local_vec.destroy()

    def load_function(self, function_space, name, idx=None):
        """Load a Function's data from this file.

        Parameters
        ----------
        function_space : firedrake.functionspaceimpl.WithGeometry
            The function space for the returned Function.
        name : str
            Dataset name as passed to :meth:`save_function`.
        idx : int | None
            Dataset index as passed to :meth:`save_function`.

        Returns
        -------
        firedrake.function.Function
            A new Function with data loaded from disk. The caller is
            responsible for restoring the correct ``name`` and ``count``
            on the returned Function.
        """
        from firedrake import Function

        vec_name = f"{name}_{idx}"
        f = Function(function_space)

        with f.dat.vec_wo as v:
            local_size = v.getLocalSize()
            local_vec = PETSc.Vec().createMPI(
                (local_size, PETSc.DECIDE), comm=self.comm
            )
            local_vec.setName(vec_name)
            local_vec.load(self._viewer)
            v.setArray(local_vec.getArray())
            local_vec.destroy()

        return f

    def close(self):
        """Close the underlying HDF5 viewer."""
        if hasattr(self, '_viewer'):
            self._viewer.destroy()
            del self._viewer

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()


class CheckpointFile:

    r"""An HDF5 file for checkpointing meshes and :class:`firedrake.function.Function`\s.

    Parameters
    ----------
    filename : str
        The name of the HDF5 checkpoint file (.h5 or .hdf5).
    mode : str | petsc4py.PETSc.Viewer.FileMode
        The file access mode (:obj:`~.FILE_READ`, :obj:`~.FILE_CREATE`, :obj:`~.FILE_UPDATE`) or ('r', 'w', 'a').
    comm : mpi4py.MPI.Comm
        The communicator.

    Notes
    -----
    This object allows for a scalable and flexible checkpointing of states.
    One can save and load meshes and :class:`firedrake.function.Function`\s entirely in parallel
    without needing to gather them to or scatter them from a single process.
    One can also use different numbers of processes for saving and for loading.
    """

    latest_version = '3.0.0'

    def __init__(self, filename, mode, comm=COMM_WORLD):
        # parse mode into a string
        match mode:
            case PETSc.Viewer.FileMode.READ | PETSc.Viewer.FileMode.R:
                mode = "r"
            case PETSc.Viewer.FileMode.WRITE | PETSc.Viewer.FileMode.W:
                mode = "w"
            case PETSc.Viewer.FileMode.APPEND | PETSc.Viewer.FileMode.A:
                mode = "a"

        if mode in {"r", "a"} and not os.path.exists(filename):
            raise FileNotFoundError(f"'{filename}' does not exist")

        self.viewer = ViewerHDF5()
        self.filename = filename
        self.comm = comm
        self.viewer.create(filename, mode=mode, comm=self.comm)  # type: ignore [bad-argument-type]
        self.commkey = self.comm.py2f()
        assert self.commkey != MPI.COMM_NULL.py2f()
        self._function_spaces = {}
        self._function_load_utils = {}

        match mode:
            case "w":
                version = CheckpointFile.latest_version
                self.set_attr_byte_string("/", "dmplex_storage_version", version)
            case "a":
                if self.has_attr("/", "dmplex_storage_version"):
                    version = self.get_attr_byte_string("/", "dmplex_storage_version")
                else:
                    version = CheckpointFile.latest_version
                    self.set_attr_byte_string("/", "dmplex_storage_version", version)
            case "r":
                if not self.has_attr("/", "dmplex_storage_version"):
                    raise RuntimeError(f"Only files generated with CheckpointFile are supported: got an invalid file ({filename})")
                version = CheckpointFile.latest_version
            case _:
                raise NotImplementedError(f"Unsupported file mode: {mode} not in {'w', 'a', 'r'}")

        self.opts = OptionsManager({"dm_plex_view_hdf5_storage_version": version}, "")
        r"""DMPlex HDF5 version options."""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @PETSc.Log.EventDecorator("SaveMesh")
    def save_mesh(self, mesh, distribution_name=None, permutation_name=None):
        r"""Save a mesh.

        Parameters
        ----------
        mesh : firedrake.mesh.geometry.MeshGeometry
            The mesh to save.
        distribution_name : str | None
            The name under which distribution is saved; if `None`, auto-generated name will be used.
        permutation_name : str | None
            The name under which permutation is saved; if `None`, auto-generated name will be used.
        """
        # TODO: Add general MeshSequence support.
        mesh = mesh.unique()
        # Handle extruded mesh
        tmesh = mesh.topology
        if mesh.extruded:
            # -- Save mesh topology --
            base_tmesh = mesh.topology._base_mesh
            self._save_mesh_topology(base_tmesh)
            if tmesh.name not in self.require_group(self._path_to_topologies()):
                # The tmesh (an ExtrudedMeshTopology) is treated as if it was a first class topology object. It
                # shares the plex data with the base_tmesh, but those data are stored under base_tmesh's path,
                # so we here create a symbolic link:
                # topologies/{tmesh.name}/topology <- topologies/{base_tmesh.name}/topology
                # This is merely to make this group (topologies/{tmesh.name}) behave exactly like standard topology
                # groups (topologies/{some_non_extruded_topology_name}), and not necessary at the moment.
                path = self._path_to_topology(tmesh.name)
                self.require_group(path)
                self.h5pyfile[os.path.join(path, "topology")] = self.h5pyfile[os.path.join(self._path_to_topology(base_tmesh.name), "topology")]
                path = self._path_to_topology_extruded(tmesh.name)
                self.require_group(path)
                self.set_attr(path, PREFIX_EXTRUDED + "_base_mesh", base_tmesh.name)
                self.set_attr(path, PREFIX_EXTRUDED + "_periodic", tmesh.extruded_periodic)
                self.set_attr(path, PREFIX_EXTRUDED + "_layers", tmesh.layers)
            # -- Save mesh --
            path = self._path_to_meshes(tmesh.name)
            if mesh.name not in self.require_group(path):
                path = self._path_to_mesh(tmesh.name, mesh.name)
                self.require_group(path)
                self._save_ufl_element(path, PREFIX + "_coordinate_element", mesh._coordinates.function_space().ufl_element())
                self.set_attr(path, PREFIX + "_coordinates", mesh._coordinates.name())
                self._save_function_topology(mesh._coordinates)
                if hasattr(mesh, PREFIX + "_radial_coordinates"):
                    # Cannot do: self.save_function(mesh.radial_coordinates)
                    # This will cause infinite recursion.
                    self.set_attr(path, PREFIX + "_radial_coordinate_function", mesh.radial_coordinates.name())
                    radial_coordinates = mesh.radial_coordinates.topological
                    self._save_ufl_element(path, PREFIX + "_radial_coordinate_element", radial_coordinates.function_space().ufl_element())
                    self.set_attr(path, PREFIX + "_radial_coordinates", radial_coordinates.name())
                    self._save_function_topology(radial_coordinates)
                self._update_mesh_name_topology_name_map({mesh.name: tmesh.name})
                # The followings are conceptually redundant, but needed.
                path = os.path.join(self._path_to_mesh(tmesh.name, mesh.name), PREFIX_EXTRUDED)
                self.require_group(path)
                if mesh._base_mesh:
                    self.save_mesh(mesh._base_mesh)
                    self.set_attr(path, PREFIX_EXTRUDED + "_base_mesh", mesh._base_mesh.name)
        else:
            # -- Save mesh topology --
            self._save_mesh_topology(tmesh)
            # -- Save mesh --
            path = self._path_to_meshes(tmesh.name)
            if mesh.name not in self.require_group(path):
                path = self._path_to_mesh(tmesh.name, mesh.name)
                self.require_group(path)
                # Save Firedrake coodinates.
                self._save_ufl_element(path, PREFIX + "_coordinate_element", mesh._coordinates.function_space().ufl_element())
                self.set_attr(path, PREFIX + "_coordinates", mesh._coordinates.name())
                self._save_function_topology(mesh._coordinates)
                self._update_mesh_name_topology_name_map({mesh.name: tmesh.name})
                # Save cell_orientations for immersed meshes.
                if hasattr(mesh, "_cell_orientations"):
                    path = self._path_to_mesh_immersed(tmesh.name, mesh.name)
                    self.require_group(path)
                    self.set_attr(path, PREFIX_IMMERSED + "_cell_orientations", mesh._cell_orientations.name())
                    cell_orientations_tV = mesh._cell_orientations.function_space()
                    self._save_function_space_topology(cell_orientations_tV)
                    # Compute "canonical" cell_orientations array.
                    # This is the mesh._cell_orientations array (for manifold orientation) that the mesh would
                    # have if all cell orientations of the reference-physical cell mappings were "0" (matching
                    # plex cone ordering).
                    # This can be done by flipping values (0 <-> 1) for cells for which "reflection" have been
                    # introduced relative to orientation 0.
                    canonical_cell_orientations = np.copy(mesh._cell_orientations.dat.data_ro[:tmesh.cells.owned.local_size])
                    o_r_map = np.array(list(cell_orientations_tV.finat_element.cell.cell_orientation_reflection_map().values()), dtype=np.int32)
                    reflected = o_r_map[tmesh.entity_orientations[:tmesh.cells.owned.local_size, -1]]
                    reflected_indices = (reflected == 1)
                    canonical_cell_orientations[reflected_indices] = 1 - canonical_cell_orientations[reflected_indices]
                    cell_orientations_iset = PETSc.IS().createGeneral(canonical_cell_orientations, comm=tmesh.comm)  # type: ignore [arg-type]
                    cell_orientations_iset.setName("_".join([PREFIX_IMMERSED, "cell_orientations_iset"]))
                    self.viewer.pushGroup(path)
                    cell_orientations_iset.view(self.viewer)
                    self.viewer.popGroup()

    @PETSc.Log.EventDecorator("SaveMeshTopology")
    def _save_mesh_topology(self, tmesh):
        # -- Save DMPlex --
        if isinstance(tmesh, ExtrudedMeshTopology):
            topology_dm = tmesh._base_mesh.topology_dm
        else:
            topology_dm = tmesh.topology_dm
        tmesh_name = topology_dm.getName()
        distribution_name = tmesh._distribution_name
        permutation_name = tmesh._permutation_name
        if tmesh_name in self.require_group(self._path_to_topologies()):
            version_str = self.opts.parameters['dm_plex_view_hdf5_storage_version']
            version_major, version_minor, version_patch = tuple(int(ver) for ver in version_str.split('.'))
            # Check if the global number of DMPlex points and
            # the global sum of DMPlex cone sizes are consistent.
            cell_dim = topology_dm.getDimension()
            if version_major < 3:
                path = os.path.join(self._path_to_topology(tmesh_name), "topology", "cells")
            else:
                path = os.path.join(self._path_to_topology(tmesh_name), "topology")
            cell_dim1 = self.get_attr(path, "cell_dim")
            if cell_dim1 != cell_dim:
                raise ValueError(f"Mesh ({tmesh_name}) already exists in {self.filename}, but the topological dimension is inconsistent: {cell_dim1} ({self.filename}) != {cell_dim} ({tmesh_name})")
            order_array_size, ornt_array_size = dmcommon.compute_point_cone_global_sizes(topology_dm)
            if version_major < 3:
                compressed_order = False
                compressed_ornt = False
                path = os.path.join(self._path_to_topology(tmesh_name), "topology")
                order_array_size1 = self.h5pyfile[path]["order"].size
                ornt_array_size1 = self.h5pyfile[path]["orientation"].size
            else:
                order_array_size1 = 0
                ornt_array_size1 = 0
                compressed_order = False
                compressed_ornt = False
                for d in range(cell_dim + 1):
                    path = os.path.join(self._path_to_topology(tmesh_name), "topology", "strata", str(d))
                    compressed_order = compressed_order or self.has_attr(os.path.join(path, "cone_sizes"), "compressed")
                    order_array_size1 += self.h5pyfile[path]["cone_sizes"].size
                    compressed_ornt = compressed_ornt or self.has_attr(os.path.join(path, "cones"), "compressed")
                    ornt_array_size1 += self.h5pyfile[path]["cones"].size
            # Check sizes if IS has not been compressed.
            if not compressed_order:
                if order_array_size1 != order_array_size:
                    raise ValueError(f"Mesh ({tmesh_name}) already exists in {self.filename}, but the global number of DMPlex points is inconsistent: {order_array_size1} ({self.filename}) != {order_array_size} ({tmesh_name})")
            if not compressed_ornt:
                if ornt_array_size1 != ornt_array_size:
                    raise ValueError(f"Mesh ({tmesh_name}) already exists in {self.filename}, but the global sum of all DMPlex cone sizes is inconsistent: {ornt_array_size1} ({self.filename}) != {ornt_array_size} ({tmesh_name})")
            # We assume that each (conceptually the same) mesh topology (plex)
            # is uniquely named (this is users' responsibility).
            # With the current setup, "distributions" folder will always contain
            # one and only one distribution. This can be amended once we make
            # the global point numbers independent of the distributions.
            path = self._path_to_distributions(tmesh_name)
            if path not in self.h5pyfile:
                # backward campat.: old files do not have "distributions" folder.
                # Just save mesh + dist + perm.
                do_save = True
            else:
                # There should be one and only one distribution.
                _distribution_name, = self.h5pyfile[path].keys()
                if _distribution_name != distribution_name:
                    raise RuntimeError(f"Can only save one distribution: found {_distribution_name} in file, but trying to save {distribution_name}")
                else:
                    path = self._path_to_distribution(tmesh_name, distribution_name)
                    _comm_size = self.h5pyfile[path]["chart_sizes"].size
                    if _comm_size != topology_dm.comm.size:
                        raise RuntimeError(f"Trying to save distribution of the same name ({distribution_name}), but it was previously saved with {_comm_size} processes, and now you are using {topology_dm.comm.size} processes")
                path = self._path_to_permutations(tmesh_name, distribution_name)
                # There should be one and only one permutation.
                _permutation_name, = self.h5pyfile[path].keys()
                if _permutation_name != permutation_name:
                    raise RuntimeError(f"Can only save one permutation: found {_permutation_name} in file, but trying to save {permutation_name}")
                # Regard tmesh + distribution + permutation has already been saved.
                do_save = False
        else:
            do_save = True
        if do_save:
            self.viewer.pushFormat(format=ViewerHDF5.Format.HDF5_PETSC)
            with self.opts.inserted_options():
                topology_dm.distributionSetName(distribution_name)
                topology_dm.topologyView(viewer=self.viewer)
                topology_dm.coordinatesView(viewer=self.viewer)
                topology_dm.distributionSetName(None)
                topology_dm.labelsView(viewer=self.viewer)
            self.viewer.popFormat()
            path = self._path_to_permutation(tmesh_name, distribution_name, permutation_name)
            self.require_group(path)
            self.viewer.pushGroup(path)
            assert not isinstance(tmesh, ExtrudedMeshTopology)
            # The renumbering is local to each process but the viewer is global
            perm_is = dmcommon.is_on_comm(
                tmesh._new_to_old_point_numbering_is, self.comm
            )
            perm_is.setName("permutation")
            perm_is.view(self.viewer)
            perm_is.setName(None)
            self.viewer.popGroup()

    @PETSc.Log.EventDecorator("GetTimesteps")
    def get_timestepping_history(self, mesh, name):
        """
        Retrieve the timestepping history and indices for a specified function within a mesh.

        This method is primarily used in checkpointing scenarios during timestepping simulations.
        It returns the indices associated with each function stored in the timestepping mode,
        along with any additional timestepping-related information (like time or timestep values) if available.
        If the specified function has not been stored in timestepping mode, it returns an empty dictionary.

        Parameters
        ----------
        mesh : firedrake.mesh.geometry.MeshGeometry
            The mesh containing the function to be queried.
        name : str
            The name of the function whose timestepping history is to be retrieved.

        Returns
        -------
        dict
            - Returns an empty dictionary if the function `name` has not been stored in timestepping mode.
            - If the function `name` is stored in timestepping mode, returns a dictionary with the following contents:
                - 'indices': A list of all stored indices for the function.
                - Additional key-value pairs representing timestepping information, if available.

        Raises
        ------
        RuntimeError
            If the function `name` is not found within the given `mesh` in the current file.

        See Also
        --------
        CheckpointFile.save_function : Describes how timestepping information should be provided.

        Notes
        -----
        The function internally checks whether the specified function is mixed or exists in the file.
        It then retrieves the appropriate data paths and extracts the timestepping information
        as specified in the checkpoint file.
        """

        # check if the function is mixed, or even exists in file
        if name in self._get_mixed_function_name_mixed_function_space_name_map(mesh.name):
            V_name = self._get_mixed_function_name_mixed_function_space_name_map(mesh.name)[name]
            base_path = self._path_to_mixed_function(mesh.name, V_name, name)
            path = os.path.join(base_path, str(0))  # path to subfunction 0
            fsub_name = self.get_attr(path, PREFIX + "_function")
            return self.get_timestepping_history(mesh, fsub_name)
        elif name in self._get_function_name_function_space_name_map(self._get_mesh_name_topology_name_map()[mesh.name], mesh.name):
            tmesh_name = self._get_mesh_name_topology_name_map()[mesh.name]
            V_name = self._get_function_name_function_space_name_map(tmesh_name, mesh.name)[name]
            V = self._load_function_space(mesh, V_name)
            tV = V.topological
            path = self._path_to_function(tmesh_name, mesh.name, V_name, name)
            if PREFIX_EMBEDDED in self.h5pyfile[path]:
                path = self._path_to_function_embedded(tmesh_name, mesh.name, V_name, name)
                _name = self.get_attr(path, PREFIX_EMBEDDED + "_function")
                return self.get_timestepping_history(mesh, _name)
            else:
                tf_name = self.get_attr(path, PREFIX + "_vec")
                dm_name = self._get_dm_name_for_checkpointing(tV.mesh(), tV.ufl_element())
                timestepping_info = {}
                tpath = self._path_to_vec_timestepping(tV.mesh().name, dm_name, tf_name)
                path = self._path_to_function_timestepping(tmesh_name, mesh.name, V_name, name)
                if tpath in self.h5pyfile:
                    assert path in self.h5pyfile
                    timestepping_info["index"] = self.get_attr(tpath, PREFIX_TIMESTEPPING_HISTORY + "_index")
                    for key in self.h5pyfile[path].attrs.keys():
                        if key.startswith(PREFIX_TIMESTEPPING_HISTORY):
                            key_ = key.replace(PREFIX_TIMESTEPPING_HISTORY + "_", "", 1)
                            timestepping_info[key_] = self.get_attr(path, key)
                return timestepping_info
        else:
            raise RuntimeError(
                f"""Function ({name}) not found in {self.filename}""")

    @PETSc.Log.EventDecorator("SaveFunctionSpace")
    def _save_function_space(self, V):
        mesh = V.mesh()
        # TODO: Add general MeshSequence support.
        mesh = mesh.unique()
        if isinstance(V.topological, impl.MixedFunctionSpace):
            V_name = _generate_function_space_name(V)
            base_path = self._path_to_mixed_function_space(mesh.name, V_name)
            self.require_group(base_path)
            self.set_attr(base_path, PREFIX + "_num_sub_spaces", V.num_sub_spaces())
            for i, Vsub in enumerate(V):
                path = os.path.join(base_path, str(i))
                self.require_group(path)
                Vsub_name = _generate_function_space_name(Vsub)
                self.set_attr(path, PREFIX + "_function_space", Vsub_name)
                self._save_function_space(Vsub)
        else:
            # -- Save mesh --
            self.save_mesh(mesh)
            # -- Save function space topology --
            tV = V.topological
            self._save_function_space_topology(tV)
            # -- Save function space --
            tmesh = tV.mesh()
            element = tV.ufl_element()
            V_name = _generate_function_space_name(V)
            path = self._path_to_function_spaces(tmesh.name, mesh.name)
            if V_name not in self.require_group(path):
                # Save UFL element
                path = self._path_to_function_space(tmesh.name, mesh.name, V_name)
                self.require_group(path)
                self._save_ufl_element(path, PREFIX + "_ufl_element", element)
                # Test if the loaded UFL element matches the original element
                loaded_element = self._load_ufl_element(path, PREFIX + "_ufl_element")
                if loaded_element != element:
                    raise RuntimeError(f"Loaded UFL element ({loaded_element}) does not match the original element ({element})")

    @PETSc.Log.EventDecorator("SaveFunctionSpaceTopology")
    def _save_function_space_topology(self, tV):
        # -- Save mesh topology --
        tmesh = tV.mesh()
        self._save_mesh_topology(tmesh)
        # -- Save function space topology --
        element = tV.ufl_element()
        dm_name = self._get_dm_name_for_checkpointing(tmesh, element)
        path = self._path_to_dms(tmesh.name)
        if dm_name not in self.require_group(path):
            if element.family() == "Real":
                assert not isinstance(element, (finat.ufl.VectorElement, finat.ufl.TensorElement))
            else:
                dm = self._get_dm_for_checkpointing(tV)
                if isinstance(tmesh, ExtrudedMeshTopology):
                    topology_dm = tmesh._base_mesh.topology_dm
                else:
                    topology_dm = tmesh.topology_dm
                # If tmesh is an ExtrudedMeshTopology, it inherits plex from the base_tmesh ( = tmesh._base_mesh).
                # In that case we need to save (section) dm under tmesh.name instead of under base_tmesh.name, so
                # we need to switch names of the topology_dm.
                # We could in theory save the topology_dm under tmesh.name as well as under base_tmesh.name or
                # create a symbolic link as /topologies/tmesh.name/topology <- /topologies/base_tmesh.name/topology
                # to have a full structure under tmesh.name, but at least for now we don't need to.
                base_tmesh_name = topology_dm.getName()
                with self.opts.inserted_options():
                    topology_dm.setName(tmesh.name)
                    topology_dm.sectionView(self.viewer, dm)
                    topology_dm.setName(base_tmesh_name)

    @PETSc.Log.EventDecorator("SaveFunction")
    def save_function(self, f, idx=None, name=None, timestepping_info=None):
        r"""Save a :class:`firedrake.function.Function`.

        Parameters
        ----------
        f : firedrake.function.Function
            The :class:`firedrake.function.Function` to save.
        idx : int | None
            Optional timestepping index. A function can
            either be saved in timestepping mode or in normal
            mode (non-timestepping); for each function of interest,
            this method must always be called with the idx parameter
            set or never be called with the idx parameter set.
        name : str | None
            Optional alternative name to save the function under.
        timestepping_info : dict[str, float] | None
            Optional (requires idx) additional information
            such as time, timestepping that can be stored along a function for
            each index.
        """
        if timestepping_info is None:
            timestepping_info = {}

        V = f.function_space()
        if name:
            g = Function(V, val=f.dat, name=name)
            return self.save_function(g, idx=idx, timestepping_info=timestepping_info)
        mesh = V.mesh()
        # TODO: Add general MeshSequence support.
        mesh = mesh.unique()
        # -- Save function space --
        self._save_function_space(V)
        # -- Save function --
        V_name = _generate_function_space_name(V)
        if isinstance(V.topological, impl.MixedFunctionSpace):
            base_path = self._path_to_mixed_function(mesh.name, V_name, f.name())
            self.require_group(base_path)
            for i, fsub in enumerate(f.subfunctions):
                path = os.path.join(base_path, str(i))
                self.require_group(path)
                self.set_attr(path, PREFIX + "_function", fsub.name())
                self.save_function(fsub, idx=idx, timestepping_info=timestepping_info)
            self._update_mixed_function_name_mixed_function_space_name_map(mesh.name, {f.name(): V_name})
        else:
            tf = f.topological
            tV = tf.function_space()
            tmesh = tV.mesh()
            self._update_function_name_function_space_name_map(tmesh.name, mesh.name, {f.name(): V_name})
            # Embed if necessary
            element = V.ufl_element()
            _element = get_embedding_element_for_checkpointing(element, V.value_shape)
            if _element != element:
                path = self._path_to_function_embedded(tmesh.name, mesh.name, V_name, f.name())
                self.require_group(path)
                method = get_embedding_method_for_checkpointing(element)
                _V = FunctionSpace(mesh, _element)
                _name = "_".join([PREFIX_EMBEDDED, f.name()])
                _f = Function(_V, name=_name)
                self._project_function_for_checkpointing(_f, f, method)
                self.save_function(_f, idx=idx, timestepping_info=timestepping_info)
                self.set_attr(path, PREFIX_EMBEDDED + "_function", _name)
            else:
                # -- Save function topology --
                path = self._path_to_function(tmesh.name, mesh.name, V_name, f.name())
                self.require_group(path)
                self.set_attr(path, PREFIX + "_vec", tf.name())
                self._save_function_topology(tf, idx=idx)
                # store timstepping_info only if in timestepping mode
                if idx is not None:
                    path = self._path_to_function_timestepping(tmesh.name, mesh.name, V_name, f.name())
                    new = path not in self.h5pyfile
                    self.require_group(path)
                    # We make sure the provided timestepping_info is consistent all along timestepping.
                    if not new:
                        existing_keys = {key.replace(PREFIX_TIMESTEPPING_HISTORY + "_", "", 1)
                                         for key in self.h5pyfile[path].attrs.keys()
                                         if key.startswith(PREFIX_TIMESTEPPING_HISTORY)}
                        if timestepping_info.keys() != existing_keys:
                            raise RuntimeError(
                                r"Provided keys in timestepping_info must remain consistent")
                    # store items in timestepping_info accordingly
                    for ts_info_key, ts_info_value in timestepping_info.items():
                        if not isinstance(ts_info_value, float):
                            raise NotImplementedError(f"timestepping_info must have float values: got {type(ts_info_value)}")
                        old_items = [] if new else self.get_attr(path, PREFIX_TIMESTEPPING_HISTORY + f"_{ts_info_key}")
                        items = np.concatenate((old_items, [ts_info_value]))
                        self.set_attr(path, PREFIX_TIMESTEPPING_HISTORY + f"_{ts_info_key}", items)

    @PETSc.Log.EventDecorator("SaveFunctionTopology")
    def _save_function_topology(self, tf, idx=None):
        # -- Save function space topology --
        tV = tf.function_space()
        self._save_function_space_topology(tV)
        # -- Save function topology --
        if idx is not None:
            self.viewer.pushTimestepping()
            self.viewer.setTimestep(idx)
        tmesh = tV.mesh()
        element = tV.ufl_element()
        if element.family() == "Real":
            assert not isinstance(element, (finat.ufl.VectorElement, finat.ufl.TensorElement))
            dm_name = self._get_dm_name_for_checkpointing(tmesh, element)
            path = self._path_to_vec(tmesh.name, dm_name, tf.name())
            self.require_group(path)
            self.set_attr(path, "_".join([PREFIX, "value" if idx is None else "value_" + str(idx)]), float(tf))
        else:
            if isinstance(tmesh, ExtrudedMeshTopology):
                topology_dm = tmesh._base_mesh.topology_dm
            else:
                topology_dm = tmesh.topology_dm
            dm = self._get_dm_for_checkpointing(tV)
            dm_name = dm.name
            path = self._path_to_vec(tmesh.name, dm_name, tf.name())
            if path in self.h5pyfile:
                try:
                    timestepping = self.get_attr(os.path.join(path, tf.name()), "timestepping")
                except KeyError:
                    timestepping = False
                if timestepping:
                    assert idx is not None, "In timestepping mode: idx parameter must be set"
                else:
                    assert idx is None, "In non-timestepping mode: idx parameter msut not be set"
            with tf.dat.vec_ro as vec:
                vec.setName(tf.name())
                base_tmesh_name = topology_dm.getName()
                with self.opts.inserted_options():
                    topology_dm.setName(tmesh.name)
                    topology_dm.globalVectorView(self.viewer, dm, vec)
                    topology_dm.setName(base_tmesh_name)
        if idx is not None:
            self.viewer.popTimestepping()
            path = self._path_to_vec_timestepping(tmesh.name, dm_name, tf.name())
            new = path not in self.h5pyfile
            self.require_group(path)
            old_indices = [] if new else self.get_attr(path, PREFIX_TIMESTEPPING_HISTORY + "_index")
            indices = np.concatenate((old_indices, [idx]))
            self.set_attr(path, PREFIX_TIMESTEPPING_HISTORY + "_index", indices)

    @PETSc.Log.EventDecorator("LoadMesh")
    def load_mesh(self, name=DEFAULT_MESH_NAME, reorder=None, distribution_parameters=None, topology=None):
        r"""Load a mesh.

        Parameters
        ----------
        name : str
            The name of the mesh to load (default to `firedrake.mesh.DEFAULT_MESH_NAME`).
        reorder : bool | None
            Whether to reorder the mesh; see `firedrake.Mesh`.
        distribution_parameters : dict | None
            The `distribution_parameters` used for distributing the mesh; see `firedrake.Mesh`.
        topology : firedrake.mesh.topology.AbstractMeshTopology | None
            The underlying mesh topology if already known.

        Returns
        -------
        firedrake.mesh.geometry.MeshGeometry
            The loaded mesh.
        """
        tmesh_name = self._get_mesh_name_topology_name_map()[name]
        path = self._path_to_topology_extruded(tmesh_name)
        if path in self.h5pyfile:
            # -- Load mesh topology --
            base_tmesh_name = self.get_attr(path, PREFIX_EXTRUDED + "_base_mesh")
            base_tmesh = self._load_mesh_topology(base_tmesh_name, reorder, distribution_parameters)
            periodic = self.get_attr(path, PREFIX_EXTRUDED + "_periodic") if self.has_attr(path, PREFIX_EXTRUDED + "_periodic") else False
            layers = self.get_attr(path, PREFIX_EXTRUDED + "_layers")
            tmesh = ExtrudedMeshTopology(base_tmesh, layers, periodic=periodic, name=tmesh_name)
            # -- Load mesh --
            path = self._path_to_mesh(tmesh_name, name)
            coord_element = self._load_ufl_element(path, PREFIX + "_coordinate_element")
            coord_name = self.get_attr(path, PREFIX + "_coordinates")
            coordinates = self._load_function_topology(tmesh, coord_element, coord_name)
            mesh = make_mesh_from_coordinates(coordinates, name)
            if self.has_attr(path, PREFIX + "_radial_coordinates"):
                radial_coord_element = self._load_ufl_element(path, PREFIX + "_radial_coordinate_element")
                radial_coord_name = self.get_attr(path, PREFIX + "_radial_coordinates")
                radial_coordinates = self._load_function_topology(tmesh, radial_coord_element, radial_coord_name)
                tV_radial_coord = impl.FunctionSpace(tmesh, radial_coord_element)
                V_radial_coord = impl.WithGeometry(tV_radial_coord, mesh)
                radial_coord_function_name = self.get_attr(path, PREFIX + "_radial_coordinate_function")
                mesh.radial_coordinates = Function(V_radial_coord, val=radial_coordinates, name=radial_coord_function_name)
            # The followings are conceptually redundant, but needed.
            path = os.path.join(self._path_to_mesh(tmesh_name, name), PREFIX_EXTRUDED)
            try:
                base_mesh_name = self.get_attr(path, PREFIX_EXTRUDED + "_base_mesh")
            except KeyError:
                pass
            else:
                mesh._base_mesh = self.load_mesh(base_mesh_name, reorder=reorder, distribution_parameters=distribution_parameters, topology=base_tmesh)
        else:
            # -- Load mesh topology --
            if topology is None:
                tmesh = self._load_mesh_topology(tmesh_name, reorder, distribution_parameters)
            else:
                if topology.name != tmesh_name:
                    raise RuntimeError(f"Got wrong mesh topology (f{topology.name}): expecting f{tmesh_name}")
                tmesh = topology
            # -- Load coordinates --
            # tmesh.topology_dm has already been redistributed.
            path = self._path_to_mesh(tmesh_name, name)
            # Load firedrake coordinates directly.
            coord_element = self._load_ufl_element(path, PREFIX + "_coordinate_element")
            coord_name = self.get_attr(path, PREFIX + "_coordinates")
            coordinates = self._load_function_topology(tmesh, coord_element, coord_name)
            mesh = make_mesh_from_coordinates(coordinates, name)
            # Load cell_orientations for immersed meshes.
            path = self._path_to_mesh_immersed(tmesh.name, name)
            if path in self.h5pyfile:
                cell = tmesh.ufl_cell()
                element = finat.ufl.FiniteElement("DP" if cell.is_simplex else "DQ", cell, 0)
                cell_orientations_tV = self._load_function_space_topology(tmesh, element)
                tmesh_key = self._generate_mesh_key_from_names(tmesh.name,
                                                               tmesh._distribution_name,
                                                               tmesh._permutation_name)
                sd_key = self._get_shared_data_key_for_checkpointing(tmesh, element)
                _, _, lsf = self._function_load_utils[tmesh_key + sd_key]
                nroots, _, _ = lsf.getGraph()
                cell_orientations_a = np.empty(nroots, dtype=utils.IntType)
                cell_orientations_a_iset = PETSc.IS().createGeneral(cell_orientations_a, comm=self.comm)  # type: ignore [arg-type]
                cell_orientations_a_iset.setName("_".join([PREFIX_IMMERSED, "cell_orientations_iset"]))
                self.viewer.pushGroup(path)
                cell_orientations_a_iset.load(self.viewer)
                self.viewer.popGroup()
                cell_orientations_a = cell_orientations_a_iset.getIndices()
                cell_orientations = np.empty((tmesh.cells.local_size, ), dtype=utils.IntType)
                unit = MPI._typedict[np.dtype(utils.IntType).char]
                lsf.bcastBegin(unit, cell_orientations_a, cell_orientations, MPI.REPLACE)
                lsf.bcastEnd(unit, cell_orientations_a, cell_orientations, MPI.REPLACE)
                # Convert the loaded ("canonical") cell_orientations array for use on the loaded mesh
                # by flipping the values (0 <-> 1) for cells that are mapped "reflected" relative to orientation 0.
                o_r_map = np.array(list(cell_orientations_tV.finat_element.cell.cell_orientation_reflection_map().values()), dtype=np.int32)
                reflected = o_r_map[tmesh.entity_orientations[:, -1]]
                reflected_indices = (reflected == 1)
                cell_orientations[reflected_indices] = 1 - cell_orientations[reflected_indices]
                cell_orientations_name = self.get_attr(path, PREFIX_IMMERSED + "_cell_orientations")
                mesh._cell_orientations = CoordinatelessFunction(cell_orientations_tV, val=cell_orientations, name=cell_orientations_name, dtype=np.int32)
        return mesh

    @PETSc.Log.EventDecorator("LoadMeshTopology")
    def _load_mesh_topology(self, tmesh_name, reorder, distribution_parameters):
        """Load the :class:`~.MeshTopology`.

        Parameters
        ----------
        tmesh_name : str
            The name of the :class:`~.MeshTopology` to load.
        reorder : bool | None
            Whether to reorder the mesh (bool); see :func:`~.Mesh`.
        distribution_parameters : dict | None
            The `distribution_parameters` used for
            distributing the mesh; see :func:`~.Mesh`.

        Returns
        -------
        firedrake.mesh.topology.AbstractMeshTopology
            The loaded :class:`~.MeshTopology`.
        """
        # -- Load DMPlex --
        path = self._path_to_distributions(tmesh_name)
        load_distribution_permutation = False
        if path in self.h5pyfile:
            _distribution_name, = self.h5pyfile[path].keys()
            path = self._path_to_distribution(tmesh_name, _distribution_name)
            _comm_size = self.get_attr(path, "comm_size")
            if _comm_size == self.comm.size and \
               distribution_parameters is None and reorder is None:
                load_distribution_permutation = True
        if load_distribution_permutation:
            path = self._path_to_distributions(tmesh_name)
            distribution_name, = self.h5pyfile[path].keys()
            path = self._path_to_permutations(tmesh_name, distribution_name)
            permutation_name, = self.h5pyfile[path].keys()
            distribution_parameters = distribution_parameters_noop
            reorder = reorder_noop
        else:
            # Here mimic what Mesh function does.
            if reorder is None:
                reorder = parameters["reorder_meshes"]
            if distribution_parameters is None:
                distribution_parameters = {}
            distribution_name = None
            permutation_name = None
            perm_is = None
        plex = PETSc.DMPlex()
        plex.create(comm=self.comm)  # type: ignore [bad-argument-type]
        plex.setName(tmesh_name)
        # Check format
        path = os.path.join(self._path_to_topology(tmesh_name), "topology")
        format = ViewerHDF5.Format.HDF5_PETSC
        self.viewer.pushFormat(format=format)
        plex.distributionSetName(distribution_name)  # type: ignore[arg-type]
        sfXB = plex.topologyLoad(self.viewer)
        plex.coordinatesLoad(self.viewer, sfXB)
        plex.distributionSetName(None)  # type: ignore [arg-type]
        plex.labelsLoad(self.viewer, sfXB)
        self.viewer.popFormat()
        # These labels are distribution dependent.
        # We should be able to save/load labels selectively.
        plex.removeLabel("firedrake_is_ghost")
        if load_distribution_permutation:
            chart_size = np.empty(1, dtype=utils.IntType)
            chart_sizes_iset = PETSc.IS().createGeneral(chart_size, comm=self.comm)  # type: ignore [arg-type]
            chart_sizes_iset.setName("chart_sizes")
            path = self._path_to_distribution(tmesh_name, distribution_name)
            self.viewer.pushGroup(path)
            chart_sizes_iset.load(self.viewer)
            self.viewer.popGroup()
            chart_size = chart_sizes_iset.getIndices().item()
            perm = np.empty(chart_size, dtype=utils.IntType)
            path = self._path_to_permutation(tmesh_name, distribution_name, permutation_name)
            self.viewer.pushGroup(path)
            perm_is = PETSc.IS().createGeneral(perm, comm=self.comm)  # type: ignore [arg-type]
            perm_is.setName("permutation")
            perm_is.load(self.viewer)
            perm_is.setName(None)
            perm_is = dmcommon.is_on_comm(perm_is, MPI.COMM_SELF)
            self.viewer.popGroup()
        else:
            perm_is = None
        # -- Construct Mesh (Topology) --
        # Use public API so pass user comm (self.comm)
        tmesh = MeshTopology(plex, name=plex.getName(), reorder=reorder,
                             distribution_parameters=distribution_parameters, sfXB=sfXB, perm_is=perm_is,
                             distribution_name=distribution_name, permutation_name=permutation_name,
                             comm=self.comm)
        return tmesh

    @PETSc.Log.EventDecorator("LoadFunctionSpace")
    def _load_function_space(self, mesh, name):
        # TODO: Add general MeshSequence support.
        mesh = mesh.unique()
        mesh_key = self._generate_mesh_key_from_names(mesh.name,
                                                      mesh.topology._distribution_name,
                                                      mesh.topology._permutation_name)
        V_key = mesh_key + (name, )
        if V_key in self._function_spaces:
            return self._function_spaces[V_key]
        tmesh = mesh.topology
        if self._is_mixed_function_space(mesh.name, name):
            base_path = self._path_to_mixed_function_space(mesh.name, name)
            n = self.get_attr(base_path, PREFIX + "_num_sub_spaces")
            Vsub_list = []
            for i in range(n):
                path = os.path.join(base_path, str(i))
                Vsub_name = self.get_attr(path, PREFIX + "_function_space")
                Vsub = self._load_function_space(mesh, Vsub_name)
                Vsub_list.append(Vsub)
            V = functools.reduce(lambda a, b: a * b, Vsub_list)
        elif self._is_function_space(tmesh.name, mesh.name, name):
            # Load function space data
            path = self._path_to_function_space(tmesh.name, mesh.name, name)
            element = self._load_ufl_element(path, PREFIX + "_ufl_element")
            tV = self._load_function_space_topology(tmesh, element)
            # Construct function space
            V = impl.WithGeometry(tV, mesh)
        else:
            raise RuntimeError(f"""
                FunctionSpace ({name}) not found in either of the following path in {self.filename}:

                {self._path_to_mixed_function_space(mesh.name, name)}
                {self._path_to_function_space(tmesh.name, mesh.name, name)}
            """)
        self._function_spaces[V_key] = V
        return V

    @PETSc.Log.EventDecorator("LoadFunctionSpaceTopology")
    def _load_function_space_topology(self, tmesh, element):
        if element.family() == "Real":
            return impl.RealFunctionSpace(tmesh, element, "unused_name")
        tmesh_key = self._generate_mesh_key_from_names(tmesh.name,
                                                       tmesh._distribution_name,
                                                       tmesh._permutation_name)
        sd_key = self._get_shared_data_key_for_checkpointing(tmesh, element)
        if tmesh_key + sd_key not in self._function_load_utils:
            if isinstance(tmesh, ExtrudedMeshTopology):
                topology_dm = tmesh._base_mesh.topology_dm
                perm = tmesh._base_mesh._new_to_old_point_numbering_is
            else:
                topology_dm = tmesh.topology_dm
                perm = tmesh._new_to_old_point_numbering_is
            dm = PETSc.DMShell().create(comm=tmesh.comm)
            dm.setName(self._get_dm_name_for_checkpointing(tmesh, element))
            dm.setPointSF(topology_dm.getPointSF())
            section = PETSc.Section().create(comm=tmesh.comm)
            section.setPermutation(perm)
            dm.setLocalSection(section)
            base_tmesh = tmesh._base_mesh if isinstance(tmesh, ExtrudedMeshTopology) else tmesh
            sfXC = base_tmesh.sfXC
            topology_dm.setName(tmesh.name)
            gsf, lsf = topology_dm.sectionLoad(self.viewer, dm, sfXC)
            topology_dm.setName(base_tmesh.name)
            nodes_per_entity, real_tensorproduct, block_size = sd_key
            self._function_load_utils[tmesh_key + sd_key] = (dm, gsf, lsf)
        return impl.FunctionSpace(tmesh, element)

    @PETSc.Log.EventDecorator("LoadFunction")
    def load_function(self, mesh, name, idx=None):
        r"""Load a :class:`firedrake.function.Function` defined on `mesh`.

        Parameters
        ----------
        mesh : firedrake.mesh.geometry.MeshGeometry
            The mesh on which the function is defined.
        name : str
            The name of the :class:`firedrake.function.Function` to load.
        idx : int | None
            Optional timestepping index. A function can
            be loaded with idx only when it was saved with idx.

        Returns
        -------
        firedrake.function.Function
            The loaded :class:`firedrake.function.Function`.
        """
        # TODO: Add general MeshSequence support.
        mesh = mesh.unique()
        tmesh = mesh.topology
        if name in self._get_mixed_function_name_mixed_function_space_name_map(mesh.name):
            V_name = self._get_mixed_function_name_mixed_function_space_name_map(mesh.name)[name]
            V = self._load_function_space(mesh, V_name)
            base_path = self._path_to_mixed_function(mesh.name, V_name, name)
            dat = V.make_dat()
            for i, Vsub in enumerate(V):
                path = os.path.join(base_path, str(i))
                fsub_name = self.get_attr(path, PREFIX + "_function")
                fsub = self.load_function(mesh, fsub_name, idx=idx)
                dat_idx = V._labels[i] if len(V) > 1 else Ellipsis
                dat[dat_idx].assign(fsub.dat, eager=True)
            return Function(V, val=dat, name=name)
        elif name in self._get_function_name_function_space_name_map(self._get_mesh_name_topology_name_map()[mesh.name], mesh.name):
            # Load function space
            tmesh_name = self._get_mesh_name_topology_name_map()[mesh.name]
            V_name = self._get_function_name_function_space_name_map(tmesh_name, mesh.name)[name]
            V = self._load_function_space(mesh, V_name)
            # Load vec
            tV = V.topological
            # -- Embed if necessary
            path = self._path_to_function(tmesh_name, mesh.name, V_name, name)
            if PREFIX_EMBEDDED in self.h5pyfile[path]:
                path = self._path_to_function_embedded(tmesh_name, mesh.name, V_name, name)
                _name = self.get_attr(path, PREFIX_EMBEDDED + "_function")
                _f = self.load_function(mesh, _name, idx=idx)
                method = get_embedding_method_for_checkpointing(V.ufl_element())
                f = Function(V, name=name)
                self._project_function_for_checkpointing(f, _f, method)
                return f
            else:
                tf_name = self.get_attr(path, PREFIX + "_vec")
                tf = self._load_function_topology(tV.mesh(), tV.ufl_element(), tf_name, idx=idx)
                return Function(V, val=tf, name=name)
        else:
            raise RuntimeError(f"""
                Function ({name}) not found under either of the following path in {self.filename}:

                {self._path_to_mixed_mesh(mesh.name)}
                {self._path_to_mesh(tmesh.name, mesh.name)}
            """)

    @PETSc.Log.EventDecorator("LoadFunctionTopology")
    def _load_function_topology(self, tmesh, element, tf_name, idx=None):
        tV = self._load_function_space_topology(tmesh, element)
        if isinstance(tmesh, ExtrudedMeshTopology):
            topology_dm = tmesh._base_mesh.topology_dm
        else:
            topology_dm = tmesh.topology_dm
        dm_name = self._get_dm_name_for_checkpointing(tmesh, element)
        tf = CoordinatelessFunction(tV, name=tf_name)
        path = self._path_to_vec(tmesh.name, dm_name, tf_name)
        if idx is not None:
            self.viewer.pushTimestepping()
            self.viewer.setTimestep(idx)
        if element.family() == "Real":
            assert not isinstance(element, (finat.ufl.VectorElement, finat.ufl.TensorElement))
            value = self.get_attr(path, "_".join([PREFIX, "value" if idx is None else "value_" + str(idx)]))
            tf.dat.buffer._current_device_array[...] = value
        else:
            if path in self.h5pyfile:
                timestepping = self.has_attr(os.path.join(path, tf.name()), "timestepping")
                if timestepping:
                    assert idx is not None, "In timestepping mode: idx parameter must be set"
                else:
                    assert idx is None, "In non-timestepping mode: idx parameter must not be set"
            else:
                raise RuntimeError(f"Function {path} not found in {self.filename}")
            with tf.dat.vec_wo as vec:
                vec.setName(tf_name)
                sd_key = self._get_shared_data_key_for_checkpointing(tmesh, element)
                tmesh_key = self._generate_mesh_key_from_names(tmesh.name,
                                                               tmesh._distribution_name,
                                                               tmesh._permutation_name)
                dm, sf, _ = self._function_load_utils[tmesh_key + sd_key]
                base_tmesh_name = topology_dm.getName()
                topology_dm.setName(tmesh.name)
                topology_dm.globalVectorLoad(self.viewer, dm, sf, vec)
                topology_dm.setName(base_tmesh_name)
        if idx is not None:
            self.viewer.popTimestepping()
        return tf

    def _generate_mesh_key(self, mesh_name, distribution_name, permutation_name, reorder, distribution_parameters):
        dist_key = frozenset(distribution_parameters.items())
        return (self.filename, self.commkey, mesh_name, distribution_name, permutation_name, reorder, dist_key)

    def _generate_mesh_key_from_names(self, mesh_name, distribution_name, permutation_name):
        return (self.filename, self.commkey, mesh_name, distribution_name, permutation_name)

    def _generate_dm_name(self, nodes_per_entity, real_tensorproduct, block_size):
        return "_".join([PREFIX, "dm"]
                        + [str(n) for n in nodes_per_entity]
                        + [str(real_tensorproduct)]
                        + [str(block_size)])

    def _get_shared_data_key_for_checkpointing(self, mesh, ufl_element):
        finat_element = impl.create_element(ufl_element)
        real_tensorproduct = eutils.is_real_tensor_product_element(finat_element)
        entity_dofs = finat_element.entity_dofs()
        nodes_per_entity = tuple(mesh.make_dofs_per_plex_entity(entity_dofs))
        if isinstance(ufl_element, finat.ufl.TensorElement):
            shape = ufl_element.reference_value_shape
            block_size = np.prod(shape)
        elif isinstance(ufl_element, finat.ufl.VectorElement):
            block_size = ufl_element.reference_value_shape[0]
        else:
            block_size = 1
        return (nodes_per_entity, real_tensorproduct, block_size)

    def _get_dm_for_checkpointing(self, tV):
        sd_key = self._get_shared_data_key_for_checkpointing(tV.mesh(), tV.ufl_element())
        if isinstance(tV.mesh(), ExtrudedMeshTopology):
            topology_dm = tV.mesh()._base_mesh.topology_dm
            dm = PETSc.DMShell().create(tV.mesh().comm)
            dm.setPointSF(topology_dm.getPointSF())
            dm.setLocalSection(tV._base_mesh_section)
        else:
            dm = tV.dm
        dm.setName(self._generate_dm_name(*sd_key))
        return dm

    def _get_dm_name_for_checkpointing(self, tmesh, ufl_element):
        if ufl_element.family() == "Real":
            block_size = 1
            return "_".join([PREFIX, "dm", "real", str(block_size)])
        sd_key = self._get_shared_data_key_for_checkpointing(tmesh, ufl_element)
        return self._generate_dm_name(*sd_key)

    def _path_to_topologies(self):
        return "topologies"

    def _path_to_topology(self, tmesh_name):
        return os.path.join(self._path_to_topologies(), tmesh_name)

    def _path_to_topology_extruded(self, tmesh_name):
        return os.path.join(self._path_to_topology(tmesh_name), PREFIX_EXTRUDED)

    def _path_to_dms(self, tmesh_name):
        return os.path.join(self._path_to_topology(tmesh_name), "dms")

    def _path_to_dm(self, tmesh_name, dm_name):
        return os.path.join(self._path_to_dms(tmesh_name), dm_name)

    def _path_to_vecs(self, tmesh_name, dm_name):
        return os.path.join(self._path_to_dm(tmesh_name, dm_name), "vecs")

    def _path_to_vec(self, tmesh_name, dm_name, tf_name):
        return os.path.join(self._path_to_vecs(tmesh_name, dm_name), tf_name)

    def _path_to_vec_timestepping(self, tmesh_name, dm_name, tf_name):
        return os.path.join(self._path_to_vec(tmesh_name, dm_name, tf_name), PREFIX_TIMESTEPPING)

    def _path_to_meshes(self, tmesh_name):
        return os.path.join(self._path_to_topology(tmesh_name), PREFIX + "_meshes")

    def _path_to_mesh(self, tmesh_name, mesh_name):
        return os.path.join(self._path_to_meshes(tmesh_name), mesh_name)

    def _path_to_mesh_immersed(self, tmesh_name, mesh_name):
        return os.path.join(self._path_to_mesh(tmesh_name, mesh_name), PREFIX_IMMERSED)

    def _path_to_function_spaces(self, tmesh_name, mesh_name):
        return os.path.join(self._path_to_mesh(tmesh_name, mesh_name), PREFIX + "_function_spaces")

    def _path_to_function_space(self, tmesh_name, mesh_name, V_name):
        return os.path.join(self._path_to_function_spaces(tmesh_name, mesh_name), V_name)

    def _path_to_functions(self, tmesh_name, mesh_name, V_name):
        return os.path.join(self._path_to_function_space(tmesh_name, mesh_name, V_name), PREFIX + "_functions")

    def _path_to_function(self, tmesh_name, mesh_name, V_name, function_name):
        return os.path.join(self._path_to_functions(tmesh_name, mesh_name, V_name), function_name)

    def _path_to_function_timestepping(self, tmesh_name, mesh_name, V_name, function_name):
        return os.path.join(self._path_to_function(tmesh_name, mesh_name, V_name, function_name), PREFIX_TIMESTEPPING)

    def _path_to_function_embedded(self, tmesh_name, mesh_name, V_name, function_name):
        return os.path.join(self._path_to_function(tmesh_name, mesh_name, V_name, function_name), PREFIX_EMBEDDED)

    def _path_to_mixed_meshes(self):
        return os.path.join(self._path_to_topologies(), PREFIX + "_mixed_meshes")

    def _path_to_mixed_mesh(self, mesh_name):
        return os.path.join(self._path_to_mixed_meshes(), mesh_name)

    def _path_to_mixed_function_spaces(self, mesh_name):
        return os.path.join(self._path_to_mixed_mesh(mesh_name), PREFIX + "_mixed_function_spaces")

    def _path_to_mixed_function_space(self, mesh_name, V_name):
        return os.path.join(self._path_to_mixed_function_spaces(mesh_name), V_name)

    def _path_to_mixed_functions(self, mesh_name, V_name):
        return os.path.join(self._path_to_mixed_function_space(mesh_name, V_name), PREFIX + "_functions")

    def _path_to_mixed_function(self, mesh_name, V_name, function_name):
        return os.path.join(self._path_to_mixed_functions(mesh_name, V_name), function_name)

    def _path_to_distributions(self, tmesh_name):
        return os.path.join(self._path_to_topology(tmesh_name), "distributions")

    def _path_to_distribution(self, tmesh_name, distribution_name):
        return os.path.join(self._path_to_distributions(tmesh_name), distribution_name)

    def _path_to_permutations(self, tmesh_name, distribution_name):
        return os.path.join(self._path_to_distribution(tmesh_name, distribution_name), "permutations")

    def _path_to_permutation(self, tmesh_name, distribution_name, permutation_name):
        return os.path.join(self._path_to_permutations(tmesh_name, distribution_name), permutation_name)

    def _pickle(self, obj):
        return np.void(pickle.dumps(obj))

    def _unpickle(self, obj):
        return pickle.loads(obj.tobytes())

    def _write_pickled_dict(self, path, name, the_dict):
        """Pickle a dict and write it as an attribute.

        Parameters
        ----------
        path : str
            The path at which the attribute is to be written.
        name : str
            The name of the attribute.
        the_dict : dict
            The dict to pickle and write.
        """
        self.require_group(path)
        self.set_attr(path, name, self._pickle(the_dict))

    def _read_pickled_dict(self, path, name):
        """Read an attribute and unpickle it to get a dict.

        Parameters
        ----------
        path : str
            The path at which the attribute is found.
        name : str
            The name of the attribute.

        Returns
        -------
        dict
            The unpickled dict.
        """
        if path in self.h5pyfile and self.has_attr(path, name):
            return self._unpickle(self.get_attr(path, name))
        else:
            return {}

    def _update_pickled_dict(self, name, new_item, *args):
        the_dict = getattr(self, "_get_" + name)(*args)
        the_dict.update(new_item)
        getattr(self, "_set_" + name)(*args, the_dict)

    def _save_ufl_element(self, path, name, elem):
        self.set_attr(path, name + "_repr", repr(elem))

    def _load_ufl_element(self, path, name):
        if self.has_attr(path, name + "_repr"):
            globals = {}
            locals = {}
            exec("from ufl import *", globals, locals)
            exec("from finat.ufl import *", globals, locals)
            return eval(self.get_attr(path, name + "_repr"), globals, locals)
        else:
            return self._unpickle(self.get_attr(path, name))  # backward compat.

    def _set_mesh_name_topology_name_map(self, new_item):
        path = self._path_to_topologies()
        self._write_pickled_dict(path, PREFIX + "_mesh_name_topology_name_map", new_item)

    def _get_mesh_name_topology_name_map(self):
        path = self._path_to_topologies()
        return self._read_pickled_dict(path, PREFIX + "_mesh_name_topology_name_map")

    def _update_mesh_name_topology_name_map(self, new_item):
        self._update_pickled_dict("mesh_name_topology_name_map", new_item)

    def _set_function_name_function_space_name_map(self, tmesh_name, mesh_name, new_item):
        path = self._path_to_mesh(tmesh_name, mesh_name)
        self._write_pickled_dict(path, PREFIX + "_function_name_function_space_name_map", new_item)

    def _get_function_name_function_space_name_map(self, tmesh_name, mesh_name):
        path = self._path_to_mesh(tmesh_name, mesh_name)
        return self._read_pickled_dict(path, PREFIX + "_function_name_function_space_name_map")

    def _update_function_name_function_space_name_map(self, tmesh_name, mesh_name, new_item):
        self._update_pickled_dict("function_name_function_space_name_map", new_item, tmesh_name, mesh_name)

    def _set_mixed_function_name_mixed_function_space_name_map(self, mesh_name, new_item):
        path = self._path_to_mixed_mesh(mesh_name)
        self._write_pickled_dict(path, PREFIX + "_mixed_function_name_mixed_function_space_name_map", new_item)

    def _get_mixed_function_name_mixed_function_space_name_map(self, mesh_name):
        path = self._path_to_mixed_mesh(mesh_name)
        return self._read_pickled_dict(path, PREFIX + "_mixed_function_name_mixed_function_space_name_map")

    def _update_mixed_function_name_mixed_function_space_name_map(self, mesh_name, new_item):
        self._update_pickled_dict("mixed_function_name_mixed_function_space_name_map", new_item, mesh_name)

    def _is_function_space(self, tmesh_name, mesh_name, V_name):
        path = self._path_to_function_spaces(tmesh_name, mesh_name)
        if path in self.h5pyfile:
            if V_name in self.h5pyfile[path]:
                return True
        return False

    def _is_mixed_function_space(self, mesh_name, V_name):
        base_path = self._path_to_mixed_mesh(mesh_name)
        if base_path in self.h5pyfile:
            path = self._path_to_mixed_function_spaces(mesh_name)
            if V_name in self.h5pyfile[path]:
                return True
        return False

    def _project_function_for_checkpointing(self, f, _f, method):
        if method == "project":
            getattr(f, method)(_f, solver_parameters={"ksp_rtol": 1.e-16})
        elif method == "interpolate":
            getattr(f, method)(_f)
        else:
            raise ValueError(f"Unknown method for projecting: {method}")

    @property
    def h5pyfile(self):
        r"""Return an h5py File object pointing at the open file handle."""
        if hasattr(self, '_h5pyfile'):
            return self._h5pyfile
        self._h5pyfile = h5i.get_h5py_file(self.viewer)
        return self._h5pyfile

    def set_attr(self, path, key, val):
        r"""Set an HDF5 attribute at the specified path.

        Parameters
        ----------
        path : str
            The path at which the attribute is set.
        key : str
            The attribute key.
        val : typing.Any
            The attribute value.
        """
        self.h5pyfile[path].attrs[key] = val

    def get_attr(self, path, key):
        r"""Get an HDF5 attribute at the specified path.

        Parameters
        ----------
        path : str
            The path at which the attribute is found.
        key : str
            The attribute key.

        Returns
        -------
        typing.Any
            The attribute value.
        """
        return self.h5pyfile[path].attrs[key]

    def has_attr(self, path, key):
        r"""Check if an HDF5 attribute exists at the specified path.

        Parameters
        ----------
        path : str
            The path at which the attribute is sought.
        key : str
            The attribute key.

        Returns
        -------
        bool
            `True` if the attribute is found.
        """
        return key in self.h5pyfile[path].attrs

    def set_attr_byte_string(self, path, key, string):
        """Store a string as a byte string.

        Parameters
        ----------
        path : str
            Path.
        key : str
            Name of the attribute.
        string : str
            String to be stored as a byte string.

        """
        type_id = h5py.h5t.TypeID.copy(h5py.h5t.C_S1)
        type_id.set_size(len(string) + 1)
        type_id.set_strpad(h5py.h5t.STR_NULLTERM)
        space = h5py.h5s.create(h5py.h5s.SCALAR)
        grp = self.require_group(path)
        aid = h5py.h5a.create(grp.id, key.encode('utf-8'), type_id, space)
        aid.write(np.array(string.encode()))

    def get_attr_byte_string(self, path, key):
        """Return a string stored as a byte string.

        Parameters
        ----------
        path : str
            Path.
        key : str
            Name of the attribute.

        Returns
        -------
        str
            String stored as byte string.

        """
        return self.get_attr(path, key).decode()

    def close(self):
        r"""Close the checkpoint file."""
        if hasattr(self, "_h5pyfile"):
            self._h5pyfile.flush()
            del self._h5pyfile
        self.viewer.destroy()

    def create_group(self, name, track_order=None):
        r"""Mimic :meth:`h5py.Group.create_group`.

        Parameters
        ----------
        name : str | bytes
            The name of the group.
        track_order : bool | None
            Whether to track dataset/group/attribute creation order.

        Notes
        -----
        In this method we customise the :class:`h5py.h5p.PropGCID`
        object from which we create the `h5py.h5g.GroupID` object
        to avoid the "object header message is too large" error
        and/or "record is not in B-tree" error when storing many
        (hundreds of) attributes; see
        `this PR <https://github.com/firedrakeproject/firedrake/pull/2432>`_.

        TODO: Lift this to upstream somehow.
        """
        _self = self.h5pyfile
        if track_order is None:
            track_order = h5py.h5.get_config().track_order
        with h5py._hl.base.phil:
            name, lcpl = _self._e(name, lcpl=True)
            if track_order:
                firedrake.warning("track_order = True is known to cause 'record is not in B-tree' error when trying to store many attributes.")
                gcpl = h5py.Group._gcpl_crt_order
            else:
                gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
                # The following will remove the 64KiB limit for storing
                # attributes, but it makes checkpointing very slow and
                # actually seems not necessary to avoid the errors.
                # >>> gcpl.set_attr_phase_change(0, 0)
                gcpl.set_link_creation_order(h5py.h5p.CRT_ORDER_TRACKED)
                gcpl.set_attr_creation_order(h5py.h5p.CRT_ORDER_TRACKED)
                # The followings are supposed to improve performance, but
                # makes the program fail with "record is not in B-tree" error.
                # >>> gcpl.set_link_creation_order(h5py.h5p.CRT_ORDER_TRACKED | h5py.h5p.CRT_ORDER_INDEXED)
                # >>> gcpl.set_attr_creation_order(h5py.h5p.CRT_ORDER_TRACKED | h5py.h5p.CRT_ORDER_INDEXED)
            gid = h5py.h5g.create(_self.id, name, lcpl=lcpl, gcpl=gcpl)
            return h5py.Group(gid)

    def require_group(self, name):
        r"""Mimic :meth:`h5py.Group.require_group`.

        Parameters
        ----------
        name : str | bytes
            Name of the group.

        Notes
        -----
        This method uses :meth:`~.CheckpointFile.create_group`
        instead of :meth:`h5py.Group.create_group` to create
        an :class:`h5py.Group` object from an :class:`h5py.h5g.GroupID`
        constructed with a custom :class:`h5py.h5p.PropGCID` object
        (often named `gcpl`); see :meth:`h5py.Group.create_group`.

        TODO: Lift this to upstream somehow.
        """
        _self = self.h5pyfile
        with h5py._hl.base.phil:
            if name not in _self:
                return self.create_group(name)
            grp = _self[name]
            if not isinstance(grp, h5py.Group):
                raise TypeError(f"Incompatible object ({grp.__class__.__name__}) already exists")
            return grp
