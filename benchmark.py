"""GPU kernel throughput (Mdof/s) of GEM/MLIR one-form assembly, with thread transposition (TT), or
single cell per thread (SCPT), as set by --variant.

Kernel time is the GPU duration of pyop3's `imp_kernel*` kernels, recorded by CUPTI. Each case
is assembled once untimed (compile + first launch), then `--reps` timed runs, all of which are
recorded. One JSON line is printed per case. Defaults are the EIDF A100 sweep:

    python3 benchmark.py --out results.jsonl
    python3 benchmark.py --sizes 1e4 --degrees 1 3   # quick local check
"""
import argparse
import gc
import json
import os
import resource
import sys
from math import comb

import cupy
import numpy as np
from cupti import cupti

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--elements", nargs="+", default=["tri", "quad", "tet", "hex"],
                    choices=["tri", "quad", "tet", "hex"])
parser.add_argument("--operators", nargs="+", default=["mass", "laplacian", "helmholtz"],
                    choices=["mass", "laplacian", "helmholtz", "vhelmholtz"],
                    help="vhelmholtz: grad u:grad v + (Mu).v on a vector space of --components components, "
                         "M = ones + identity coupling them; the mesh is sized as for one component")
parser.add_argument("--components", nargs="+", type=int, default=[2], help="components of vhelmholtz")
parser.add_argument("--family", default="CG", choices=["CG", "DG"],
                    help="DG: the same cell integrals (dx) on a DG space, without facet terms")
parser.add_argument("--degrees", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
parser.add_argument("--sizes", nargs="+", type=float, default=[1e6, 1e7, 5e7], help="target DoFs")
parser.add_argument("--reps", type=int, default=5)
parser.add_argument("--variant", default="tt", choices=["tt", "scpt"])
parser.add_argument("--pair", nargs=2, type=int, metavar=("N_C", "T"), help="TT batch and block size (default: the model's)")
parser.add_argument("--atomics", default="monotonic", choices=["monotonic", "acq_rel"],
                    help="'monotonic': RelaxAtomicRMWPass (the library's); 'acq_rel': memref.atomic_rmw's standard lowering")
parser.add_argument("--out", help="also append each JSON line to this file")
parser.add_argument("--values", metavar="DIR",
                    help="save each case's DoF coordinates and assembled values to DIR/<case>.npz, "
                         "for compare_values.py (L2 relative error against upstream Firedrake, CG only)")
args = parser.parse_args()
sys.argv = sys.argv[:1]  # Firedrake passes sys.argv to PETSc as options

if args.pair or args.atomics != "monotonic":
    # The pair and the pass list are not part of the kernel cache key, so each setting gets its own cache
    os.environ["PYOP3_CACHE_DIR"] = f"/tmp/pyop3-cache-{'-'.join(map(str, args.pair or ()))}-{args.atomics}"

from firedrake import *
import pyop3 as op3

if args.atomics == "acq_rel":
    from pyop3.compile.passes.mlir import XDSL_PASSES
    from pyop3.compile.passes.mlir.atomics import RelaxAtomicRMWPass
    for device_type, passes in XDSL_PASSES.items():  # read at call time by apply_xdsl_passes
        XDSL_PASSES[device_type] = tuple(p for p in passes if not isinstance(p, RelaxAtomicRMWPass))

if args.pair:
    import functools
    from pyop3.compile.passes.impero import thread_transposition as _tt
    _tt.thread_transpose = functools.partial(_tt.thread_transpose, batch_size=args.pair[0], block_size=args.pair[1])

PARAMETERS = {"pyop3_compiler_parameters": {"backend": "gem", "thread_transposition": args.variant == "tt"},
              "form_compiler_parameters": {"backend": "gem"}}


def emit(**row):
    line = json.dumps(row)
    print(line, flush=True)
    if args.out:  # reopened per line, so finished cases survive the job being killed
        with open(args.out, "a") as f:
            print(line, file=f)


# {{{ CUPTI kernel timing

# The launches of the last kernel_time call; the records are copied out, as CUPTI reuses its buffers
launches = []
cupti.activity_register_callbacks(
    lambda: (8 << 20, 0),
    lambda activities: launches.extend(dict(
        name=a.name, ns=a.end - a.start, registers=a.registers_per_thread, local_bytes=a.local_memory_per_thread,
        static_shared_bytes=a.static_shared_memory, dynamic_shared_bytes=a.dynamic_shared_memory,
        block_size=a.block_x * a.block_y * a.block_z, grid_size=a.grid_x * a.grid_y * a.grid_z,
    ) for a in activities),
)
cupti.activity_enable(cupti.ActivityKind.CONCURRENT_KERNEL)


def kernel_time(f):
    """Seconds the GPU spends in pyop3 kernels while running f()."""
    cupti.activity_flush_all(1)  # drop records of earlier launches still in CUPTI's buffers
    launches.clear()
    f()
    cupti.activity_flush_all(1)
    ns = [k["ns"] for k in launches if "imp_kernel" in k["name"]]
    assert ns, f"no pyop3 kernel launch recorded, saw {[k['name'] for k in launches]}"
    return sum(ns) * 1e-9

# }}}


def mesh_of(element, n, **kwargs):
    if element in ("tri", "quad"):
        return UnitSquareMesh(n, n, quadrilateral=element == "quad", **kwargs)
    return UnitCubeMesh(n, n, n, hexahedral=element == "hex", **kwargs)


def mesh_size(element, degree, target, family="CG"):
    """The n of mesh_of(element, n) whose scalar space has about target DoFs."""
    dim = 3 if element in ("tet", "hex") else 2
    if family == "CG":
        # A CG Pk/Qk space on an n x n (x n) unit square (cube) has (k*n + 1)^dim DoFs
        return max(1, round((target ** (1 / dim) - 1) / degree))
    # A DG space has n^dim boxes of 2 triangles, 6 tets, or 1 quad or hex, each with its own DoFs
    cells, dofs = {"tri": (2, comb(degree + 2, 2)), "tet": (6, comb(degree + 3, 3)),
                   "quad": (1, (degree + 1)**2), "hex": (1, (degree + 1)**3)}[element]
    return max(1, round((target / (cells * dofs)) ** (1 / dim)))


def form(operator, mesh, degree, components=None, family="CG"):
    dim = len(SpatialCoordinate(mesh))
    V = FunctionSpace(mesh, family, degree)
    # The coefficients are set from the node coordinates, which gives the same values as interpolating the
    # expressions: on tets the fork's loopy interpolate fails for anything but a bare coordinate
    x, y, z = [Function(V).interpolate(xi).dat.data_ro for xi in SpatialCoordinate(mesh)] + [0] * (3 - dim)
    if operator == "vhelmholtz":
        u = Function(VectorFunctionSpace(mesh, family, degree, dim=components))
        data = u.dat.data_wo  # (nodes,) for one component upstream
        data[:] = np.stack([1 + x*x + (k + 1)*y + k*z for k in range(components)], axis=-1).reshape(data.shape)
        v = TestFunction(u.function_space())
        M = as_matrix(np.ones((components, components)) + np.eye(components))
        return inner(dot(M, u), v)*dx + inner(grad(u), grad(v))*dx
    u, v = Function(V), TestFunction(V)
    u.dat.data_wo[:] = 1 + x*x + 2*y
    return {
        "mass": u*v*dx,
        "laplacian": inner(grad(u), grad(v))*dx,
        "helmholtz": (inner(grad(u), grad(v)) + u*v)*dx,
    }[operator]


def main():
    device = cupy.cuda.runtime.getDeviceProperties(0)
    emit(gpu=device["name"].decode(), driver=cupy.cuda.runtime.driverGetVersion(),
         runtime=cupy.cuda.runtime.runtimeGetVersion(), reps=args.reps, variant=args.variant,
         pair=args.pair, atomics=args.atomics)

    for target in args.sizes:
        for element in args.elements:
            for degree in args.degrees:
                n = mesh_size(element, degree, target, args.family)
                mesh = None
                gc.collect()  # only this degree's mesh is kept, so the largest cases use less memory
                for operator, components in [(op, c) for op in args.operators
                                             for c in (args.components if op == "vhelmholtz" else [None])]:
                    case = dict(element=element, family=args.family, operator=operator, degree=degree,
                                target_dofs=int(target), n=n)
                    if components:
                        case["components"] = components
                    try:
                        # reorder=False: the fork's cell renumbering is O(N^2) (dmcommon.pyx)
                        mesh = mesh or mesh_of(element, n, reorder=False)
                        F = form(operator, mesh, degree, components, args.family)  # on the host: interpolate uses loopy, which can't offload
                        with op3.offloading(op3.CUDAGPU()):
                            b = assemble(F, **PARAMETERS)
                            times = [kernel_time(lambda: assemble(F, tensor=b, **PARAMETERS)) for _ in range(args.reps)]
                    except Exception as e:
                        emit(**case, error=f"{type(e).__name__}: {e}")
                        continue
                    dofs = b.dat.data_ro.size
                    kernel = next(k for k in launches if "imp_kernel" in k["name"])  # of the last rep
                    emit(**case, cells=mesh.num_cells(), dofs=dofs, times_s=times,
                         kernel_registers=kernel["registers"], kernel_local_bytes=kernel["local_bytes"],
                         kernel_block_size=kernel["block_size"],
                         kernel_shared_bytes=kernel["static_shared_bytes"] + kernel["dynamic_shared_bytes"],
                         mdofs=[dofs / t / 1e6 for t in times], mean_s=np.mean(times),
                         mean_mdofs=dofs / np.mean(times) / 1e6,
                         peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
                    if args.values:  # the DoF coordinates pair these values with upstream's, which are numbered differently
                        V = FunctionSpace(mesh, args.family, degree)
                        coords = np.stack([Function(V).interpolate(xi).dat.data_ro for xi in SpatialCoordinate(mesh)], axis=-1)
                        os.makedirs(args.values, exist_ok=True)
                        np.savez(os.path.join(args.values, "-".join(map(str, case.values())) + ".npz"),
                                 coords=coords, values=b.dat.data_ro, **case)


if __name__ == "__main__":
    sys.exit(main())
