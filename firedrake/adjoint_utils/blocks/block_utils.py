import firedrake


def isconstant(expr):
    """Check whether the expression is of constant type.

    In Firedrake, this is a function in the real space,
    i.e. `firedrake.Function(FunctionSpace(mesh, "R"))`.
    """
    if isinstance(expr, firedrake.Constant):
        raise ValueError("Firedrake Constant requires a domain to work with pyadjoint")
    return isinstance(expr, firedrake.Function) and expr.ufl_element().family() == "Real"
