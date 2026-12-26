# Firedrake

Firedrake solves partial differential equations with the finite element method. Reviewers read
every line of a pull request, so each change should be easy to follow and easy to justify.

## Project Architecture

* PETSc: `DMPlex` holds the mesh and its parallel distribution. `KSP`, `SNES` and `PC` are the
  solvers.
* UFL: the language in which users write variational forms.
* TSFC: compiles UFL to GEM, using elements tabulated by FIAT and FInAT, and then to loopy.
* pyop3: runs the loopy kernels over the cells and facets of the mesh.

## Core Working Rules

* Read nearby code and preserve Firedrake style. Reuse or extend existing logic and helpers,
  including UFL, FInAT, and PETSc functionality.
* Fix bugs at their root cause, in the component where the cause is (PETSc, UFL, FIAT, or Firedrake).
  Report upstream bugs with a minimal reproducer without downstream dependencies.
* Do not branch on the cell type, polynomial degree, element family or number of processes. Use the
  abstraction that already handles all cases, including edge cases. This also applies to tests,
  and existing code that branches is not an example to follow.
* Check each condition in one place, by its name: `mesh.extruded`, not `m.offset is None`.
* Keep each pull request focused. Put unrelated refactors in a separate pull request.
* Fix the bugs that you find when the fix is obvious. Do not leave comments or workarounds that
  read as bug reports. Flag unfixed bugs, including those outside the scope of the change, for the
  human contributor to report in the pull request discussion or file as separate issues.
* Read the signature of an API in the installed source before you call it.
* Describe the current code in comments and docstrings, not earlier or rejected versions of it.

## Coding Style And Conventions

* Prefer simple constructs, for example `if` instead of `match`.
* Keep `try` blocks small and catch a specific exception. Do not use exceptions for control flow.
* Use f-strings.
* Put imports at the top of the module, unless the import breaks a circular dependency.
* Raise an exception for invalid input. Write exception messages that tell the user what went wrong.
  Use an exception from `firedrake/exceptions.py` when it describes the error. Do not skip or
  overwrite things silently.
* In library code, use `assert` only for internal invariants.
* Initialize stored instance attributes in `__init__`.
* Use `functools.cached_property` for lazy values and `@property` for derived values.
* Do not use `hasattr` or `getattr(obj, "x", None)` to find attributes.
* Only add private attributes or helpers when several places use them.
* Call each collective operation on every rank in its communicator.
* Send MPI messages on `pyop3.mpi.temp_internal_comm(comm)`, not on the communicator that the user
  gave.
* Do not loop over mesh or DoF data in Python. Prefer UFL, then `par_loop`, then Cython.
* Use comments to explain non-obvious behaviour, correctness constraints, or implementation choices.
* Write comments and docstrings for a reader who knows the finite element method but not this
  code. Use plain words, define each symbol and abbreviation, and give a short example when the
  behaviour is not obvious.
* Keep every statement in a comment or docstring correct.
* Comments should not state a property without explaining why it matters to the code.
* Use the same terms in the names of functions, arguments and variables as in their docstrings and
  in the surrounding code. Use the existing PETSc, UFL, or FInAT term for a concept, not a new synonym.
* Write numpydoc docstrings for new and changed functions outside tests. Use Sphinx-resolvable types
  (**WRONG** `iterable, optional`, **RIGHT** `collections.abc.Iterable | None`).
* Add type hint annotations to new signatures outside tests.
* Write comments and documentation in ASD-STE100: complete sentences, explicit `that` and `which`,
  no stacked nouns, and no dangling modifiers.
* Use the imperative for comments and function docstring summaries ("Return the mesh", not
  "Returns the mesh").
* Describe parameters and return values with noun phrases ("The mesh to refine").
* Use `can` or `will` for what has not happened yet: "Whether `expr` can be assembled in one
  kernel", not "Whether one kernel assembles `expr`".

## Testing Requirements

* Compare the result against an exact value or an independently computed value, so that the test
  fails without the fix. A test that only checks that the code runs is not sufficient.
* Test behaviour, not implementation details. Do not check kernel flop counts, call counts, internal
  types or warning messages.
* Do not hardcode numbers copied from a previous run.
* Use the public API (`assemble`, `interpolate`, `solve`) with the smallest input that shows the bug.
  Do not monkeypatch internals.
* Construct meshes, function spaces, and functions in separate assignments in test setup. This
  includes trial and test functions.
* Check one property in each test. If two cases need different assertions, write two tests.
* Use one `parametrize` decorator for each parameter.
* Put shared constants in the test body and case-specific inputs in `parametrize`.
* When cases differ only in which function they call, parametrize over the function.
* Name tests after the property that they check, using PETSc, UFL and FInAT terminology.
* Add tests to the existing test file for the module.
* Use the skip markers from `tests/firedrake/conftest.py`.
* To test several process counts, list them in one `@pytest.mark.parallel` decorator.
* Use `parallel_assert` for checks in MPI tests when a failure on one rank could leave other
  ranks running.

## Pull Request Expectations

1. Read the full diff and check it against this file.
2. Run `make srclint`, `make typecheck` and `make doclint`.
3. Run the test file for the changed module, at each process count that it uses.
4. Before you report a test failure, record the branch and commit of every editable component. A
   failure that also happens without your change can come from a component on the wrong branch.
5. In the pull request description, summarize the problem and what changes for users. Use
   pseudocode, diagrams, or equations when they make the change easier to understand. List
   implementation details and limitations separately.
6. Target `release` for bug fixes and documentation, and `main` for new features.
7. Declare the AI tool that you used, and add the `LLM used` label.

## Development Toolchain

### Environment Setup

* Install UFL, FIAT and loopy in editable mode. TSFC and pyop3 are part of this repository. For UFL
  and FIAT, add `--config-settings editable_mode=compat` to `pip install`, or `make typecheck`
  cannot find their types.
* Build PETSc in place.
* After you change PETSc, run `make` in `$PETSC_DIR` and then reinstall petsc4py, not in editable
  mode: `pip install --no-build-isolation --no-deps --no-cache-dir $PETSC_DIR/src/binding/petsc4py`.
  An old petsc4py makes `import firedrake` fail with `undefined symbol`.
* Firedrake keeps generated kernels in a disk cache. If a change to FIAT, TSFC, or pyop3 seems to have no
  effect, the old kernels can still be in use: run `firedrake-clean` to delete the cache.
* To compare two versions, set `FIREDRAKE_CACHE_DIR` to a temporary directory, and delete it
  afterwards.

### Testing

Run parallel tests once for each process count, with the `parallel[match]` filter. Run pytest
directly for one process and under `mpiexec` for more. Running plain `pytest` on parallel tests
does not test them correctly.

```bash
python -m pytest -m "parallel[match]" test_foo.py
mpiexec -n 3 python -m pytest -m "parallel[match]" test_foo.py
```

### Debugging

* `PYOP3_DEBUG=1` compiles kernels with debug symbols.
* `PYOP3_SPMD_STRICT=1` helps to find where ranks disagree.
* "Generated code differs across ranks" means that a Python value used in code generation differs
  between ranks.

### Reproducible Environments

Use a `firedrakeproject/firedrake` Docker image to rule out problems with the local environment.

## Anti-Patterns

### Branching On Discretization Or Execution State

```python
# WRONG
family = "DP" if mesh.ufl_cell() == interval else "DQ"
# RIGHT
family = "DG"
```

### Dynamic Attribute Assignment Outside Constructors

```python
# WRONG
if not hasattr(self, "_work"):
    self._work = Function(V)
redist = getattr(mesh, "redist", None)

# RIGHT
@cached_property
def _work(self) -> Function:
    """Return the work function."""
    return Function(self.V)
```

### Using `hasattr` As A Setup Guard

Set `self.initialized = False` in `__init__` and check that flag, as `PCSNESBase` does in
`firedrake/preconditioners/base.py`.

### Python-Level Looping Over Mesh-Bound Array Data

```python
# WRONG
for i, x in enumerate(mesh.coordinates.dat.data_ro):
    f.dat.data[i] = g(x)
# RIGHT
f.interpolate(g(SpatialCoordinate(mesh)))
```

### Nested Constructors In Tests

```python
# WRONG
f = Function(FunctionSpace(UnitIntervalMesh(2), "CG", 1))
u, v = TrialFunction(V), TestFunction(V)
# RIGHT
mesh = UnitIntervalMesh(2)
V = FunctionSpace(mesh, "CG", 1)
f = Function(V)
u = TrialFunction(V)
v = TestFunction(V)
```

### Overloaded Parametrized Tests

```python
# WRONG
@pytest.mark.parametrize("cell, family, wrapper, flop_limit", [
    (cell, family, wrapper, None)
    for cell, family in (("triangle", "DP"), ("quadrilateral", "DQ"))
    for wrapper in (VectorFunctionSpace, TensorFunctionSpace)
] + [("triangle", "Bernardi-Raugel", VectorFunctionSpace, 8392)])
def test_wrapped_interpolation(cell, family, wrapper, flop_limit):
    ...
    if flop_limit is None:
        assert errornorm(expr, u) < 1e-12
    else:
        assert kernel.flop_count <= flop_limit


# RIGHT
@pytest.mark.parallel([1, 2])
@pytest.mark.parametrize("make_expr", [
    pytest.param(lambda x, y: as_vector([x, y**2]), id="vector"),
    pytest.param(lambda x, y: as_tensor([[x, y**2], [x * y, y]]), id="tensor"),
])
def test_interpolation_reproduces_polynomials(mesh, make_expr):
    expr = make_expr(*SpatialCoordinate(mesh))
    V = TensorFunctionSpace(mesh, "DG", 2, shape=expr.ufl_shape)
    u = Function(V).interpolate(expr)
    assert errornorm(expr, u) < 1e-12
```
