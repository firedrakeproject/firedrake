import abc
import warnings

import petsctools

from firedrake.preconditioners.base import PCBase
from firedrake.petsc import PETSc
from firedrake.dmhooks import get_function_space
from firedrake.functionspaceimpl import WithGeometry
from firedrake.mesh import DistributedMeshOverlapType
from firedrake.logging import warning
from firedrake.exceptions import NonUniqueMeshSequenceError


class ASMPatchPC(PCBase):
    ''' PC for PETSc PCASM and PCTINYASM

    Subclasses implement :meth:`get_parameters` to select the patches.

    The default backend ``petscasm`` uses a KSP for each patch, or one per
    color with coloring. The ``tinyasm`` backend stores the dense inverse of
    each patch matrix. It does not support coloring and ignores
    ``mat_ordering_type``.
    '''

    _pc_prefix = "sub_"

    #: Map from the options of this class to the options of PCASM.
    _asm_options = {
        "construct_dim": "pc_asm_construct_dim",
        "use_coloring": "pc_asm_use_coloring",
        "mat_ordering_type": "pc_asm_construct_ordering_type",
    }

    @property
    @abc.abstractmethod
    def _prefix(self):
        """Return the options prefix for the solver (should end in an underscore)."""

    def get_parameters(self, V: WithGeometry, opts: PETSc.Options, extra_opts: dict | None = None) -> dict:
        """Return the options for the selected ASM backend.

        Parameters
        ----------
        V : firedrake.functionspaceimpl.WithGeometry
            The :class:`.FunctionSpace`.
        opts : petsc4py.PETSc.Options
            The options of this preconditioner.
        extra_opts : dict | None
            Additional PETSc options that override the backend defaults.

        Returns
        -------
        dict
            The PCASM options.
        """
        parameters = {}
        for name, asm_name in self._asm_options.items():
            if opts.hasName(name):
                parameters[asm_name] = opts.getString(name)
        backend = opts.getString("backend", default="petscasm").lower()
        if backend == "petscasm":
            parameters["pc_type"] = "asm"
            parameters["pc_asm_type"] = "basic"
            parameters["sub_pc_type"] = "lu"
            # Preserve the natural ordering to avoid zero pivots in saddle-point problems.
            parameters["sub_pc_factor_mat_ordering_type"] = "natural"
        elif backend == "tinyasm":
            if opts.getBool("use_coloring", default=False):
                raise ValueError("The tinyasm backend does not support use_coloring")
            parameters["pc_type"] = "tinyasm"
        else:
            raise ValueError(f"Unknown backend type {backend}")

        if extra_opts:
            parameters.update(extra_opts)
        return parameters

    def initialize(self, pc: PETSc.PC) -> None:
        """Set up the PETSc preconditioner that applies the patches.

        Parameters
        ----------
        pc : petsc4py.PETSc.PC
            The outer Python preconditioner.
        """
        V = get_function_space(pc.getDM())
        self.prefix = (pc.getOptionsPrefix() or "") + self._prefix
        parameters = self.get_parameters(V, PETSc.Options(self.prefix))
        asmpc = PETSc.PC().create(comm=pc.comm)
        asmpc.incrementTabLevel(1, parent=pc)
        asmpc.setOptionsPrefix(self.prefix + self._pc_prefix)
        asmpc.setOperators(*pc.getOperators())
        asmpc.setDM(V.dm)
        # Set up each PCASM while the options for its patch solvers are available.
        with petsctools.inserted_options(parameters=parameters, options_prefix=asmpc.getOptionsPrefix()):
            asmpc.setFromOptions()
            asmpc.setUp()
            if asmpc.getType() == "composite":
                asmpc.setUpOnBlocks()
        self.asmpc = asmpc

    # TODO: This function only exists to be a central place to catch deprecated behaviour.
    # We should be able to remove it when the deprecation cycle is complete.
    def _get_columns_option(self, opts, mesh) -> bool:
        """Return whether the patches cover full columns of an extruded mesh."""
        # NOTE: What if we extrude multiple times? How can we specify different column types?
        # Or is that just a bad idea?
        if opts.hasName("column"):
            columns = opts.getBool("column")
            if columns and not mesh.extruded:
                raise ValueError("Can only pass 'column' on an extruded mesh")
            return columns
        if mesh.extruded:
            warnings.warn(
                f"{type(self).__name__} constructs patches over full columns of an extruded mesh by "
                "default. In future releases the patches will only cover the DoFs that surround each mesh "
                f"entity. To keep the current behaviour pass the option {self._prefix}column=1.",
                FutureWarning,
            )
        return mesh.extruded

    def view(self, pc, viewer=None):
        self.asmpc.view(viewer=viewer)

    def update(self, pc):
        # Handled by PCSetUp_ASM or PCSetUp_TinyASM.
        pass

    def apply(self, pc, x, y):
        self.asmpc.apply(x, y)

    def applyTranspose(self, pc, x, y):
        self.asmpc.applyTranspose(x, y)

    def destroy(self, pc):
        if hasattr(self, "asmpc"):
            self.asmpc.destroy()


class ASMStarPC(ASMPatchPC):
    '''Patch-based PC using Star of mesh entities implemented as an
    :class:`ASMPatchPC`.

    ASMStarPC is an additive Schwarz preconditioner where each patch
    consists of all DoFs on the topological star of the mesh entity
    specified by ``pc_star_construct_dim``.

    Non-overlapping patches may be optionally grouped together via a
    coloring of the mesh entities. This is specified via the option
    ``pc_star_use_coloring``.

    The mesh entities in the patches may be reordered by applying a
    matrix reordering to the connectivity graph with the option
    ``pc_star_mat_ordering_type``.
    '''

    _prefix = "pc_star_"

    def get_parameters(self, V: WithGeometry, opts: PETSc.Options, extra_opts: dict | None = None) -> dict:
        """Return the options for star patches."""
        mesh = get_unique_mesh(V)
        validate_overlap(mesh, opts.getInt("construct_dim", default=0), "star")
        patch_opts = {
            "pc_asm_construct_type": "star",
            "pc_asm_construct_columns": self._get_columns_option(opts, mesh),
            **(extra_opts or {}),
        }
        return super().get_parameters(V, opts, extra_opts=patch_opts)


class ASMVankaPC(ASMPatchPC):
    '''Patch-based PC using closure of star of mesh entities implemented as an
    :class:`ASMPatchPC`.

    ASMVankaPC is an additive Schwarz preconditioner where each patch
    consists of all DoFs on the closure of the star of the mesh entity
    specified by ``pc_vanka_construct_dim`` (or ``pc_vanka_construct_codim``).

    Non-overlapping patches may be optionally grouped together via a
    coloring of the mesh entities. This is specified via the option
    ``pc_vanka_use_coloring``.

    The mesh entities in the patches may be reordered by applying a
    matrix reordering to the connectivity graph with the option
    ``pc_vanka_mat_ordering_type``.
    '''

    _prefix = "pc_vanka_"

    _asm_options = ASMPatchPC._asm_options | {
        "construct_codim": "pc_asm_construct_codim",
        "exclude_subspaces": "pc_asm_exclude_subspaces",
        "include_type": "pc_asm_vanka_include_type",
    }

    def get_parameters(self, V: WithGeometry, opts: PETSc.Options, extra_opts: dict | None = None) -> dict:
        """Return the options for Vanka patches."""
        mesh = get_unique_mesh(V)
        if opts.hasName("construct_dim") == opts.hasName("construct_codim"):
            raise ValueError(f"Must set exactly one of {self.prefix}construct_dim or {self.prefix}construct_codim")
        columns = self._get_columns_option(opts, mesh)
        patch_mesh = mesh._base_mesh if columns else mesh
        codim = opts.getInt("construct_codim", default=0)
        depth = opts.getInt("construct_dim", default=patch_mesh.topology_dm.getDimension() - codim)
        validate_overlap(mesh, depth, "vanka")
        patch_opts = {
            "pc_asm_construct_type": "vanka",
            "pc_asm_construct_columns": columns,
            **(extra_opts or {}),
        }
        return super().get_parameters(V, opts, extra_opts=patch_opts)


class ASMLinesmoothPC(ASMPatchPC):
    '''Linesmoother PC for extruded meshes implemented as an
    :class:`ASMPatchPC`.

    ASMLinesmoothPC is an additive Schwarz preconditioner where each
    patch consists of all dofs associated with a vertical column (and
    hence extruded meshes are necessary). In 3D, three types of columns are
    possible: columns of horizontal faces (each column built over a
    face of the base mesh), columns of vertical faces (each column
    built over an edge of the base mesh), and columns of vertical
    edges (each column built over a vertex of the base mesh).

    To select the column type or types for the patches, use
    'pc_linesmooth_codims' to set integers giving the codimension of
    the base mesh entities for the columns. For example,
    'pc_linesmooth_codims 0,1' creates patches for each cell and each
    facet of the base mesh.
    '''

    _prefix = "pc_linesmooth_"
    _pc_prefix = ""

    def get_parameters(self, V: WithGeometry, opts: PETSc.Options, extra_opts: dict | None = None) -> dict:
        """Return the options for the additive line smoother."""
        if not get_unique_mesh(V).extruded:
            raise ValueError(f"{type(self).__name__} requires an extruded mesh")
        codims = opts.getIntArray("codims", default=(0, 1))
        # Exclude all fields from the closure to keep only the column over the entity.
        patch_opts = {
            "pc_asm_construct_type": "vanka",
            "pc_asm_construct_columns": True,
            "pc_asm_vanka_include_type": "entity",
            "pc_asm_exclude_subspaces": ",".join(map(str, range(len(V)))),
            **(extra_opts or {}),
        }
        parameters = super().get_parameters(V, opts, extra_opts=patch_opts)
        pc_type = parameters.pop("pc_type")
        # PETSc uses sub_ options for all children unless a numbered option overrides them.
        return {
            "pc_type": "composite",
            "pc_composite_type": "additive",
            "pc_composite_pcs": ",".join([pc_type] * len(codims)),
            "sub": parameters,
            **{f"sub_{i}_pc_asm_construct_codim": int(codim) for i, codim in enumerate(codims)},
        }


class ASMExtrudedStarPC(ASMStarPC):
    '''Patch-based PC using Star of mesh entities implemented as an
    :class:`ASMPatchPC`.

    .. important ::

       This class is deprecated. You should use :class:`ASMStarPC` passing the
       option ``pc_star_column=0`` instead.

    ``ASMExtrudedStarPC`` is an additive Schwarz preconditioner where each patch
    consists of all DoFs on the topological star of the mesh entity
    specified by ``pc_star_construct_dim``.

    Non-overlapping patches may be optionally grouped together via a
    coloring of the mesh entities. This is specified via the option
    ``pc_star_use_coloring``.

    The mesh entities in the patches may be reordered by applying a
    matrix reordering to the connectivity graph with the option
    ``pc_star_mat_ordering_type``.
    '''

    def __init__(self, *args, **kwargs):
        warnings.warn(
            "ASMExtrudedStarPC is deprecated. Please use ASMStarPC instead. "
            "You will have to specify column=0.",
            FutureWarning,
        )
        super().__init__(*args, **kwargs)

    def _get_columns_option(self, opts, mesh):
        if opts.hasName("column"):
            raise ValueError("Cannot pass 'column' to ASMExtrudedStarPC.")
        return False


def get_unique_mesh(V):
    """Return the mesh shared by every subspace of V."""
    try:
        return V.mesh().unique()
    except NonUniqueMeshSequenceError:
        raise NotImplementedError("Not implemented for general mixed meshes")


def validate_overlap(mesh, patch_dim, patch_type):
    if patch_type == "python":
        return
    patch_depth = {"pardecomp": 0, "star": 1, "vanka": 2}[patch_type]

    tdim = mesh.topology_dm.getDimension()
    overlap_entity, overlap_depth = mesh._distribution_parameters["overlap_type"]
    overlap_dim = {
        DistributedMeshOverlapType.VERTEX: 0,
        DistributedMeshOverlapType.FACET: tdim-1,
        DistributedMeshOverlapType.NONE: tdim,
    }[overlap_entity]

    if mesh.comm.size > 1:
        if overlap_dim > patch_dim:
            patch_entity = {0: "vertex", 1: "edge", 2: "face", tdim: "cell"}[patch_dim]
            warning(f"{overlap_entity} does not support {patch_entity}-patches. "
                    "Did you forget to set overlap_type in your mesh's distribution_parameters?")
        if overlap_depth < patch_depth:
            warning(f"Mesh overlap depth of {overlap_depth} does not support {patch_type}-patches. "
                    "Did you forget to set overlap_type in your mesh's distribution_parameters?")
