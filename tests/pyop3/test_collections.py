import pytest

import pyop3 as op3


class MyClass:
    pass


@pytest.mark.parametrize("drop", ["x", "y", "both"])
def test_weak_multi_key_dict(drop):
    x = MyClass()
    y = MyClass()
    item = object()

    data = op3.collections.WeakMultiKeyDict()
    data[x, y] = item

    assert data[x, y] is item

    if drop == "x":
        del x
    elif drop == "y":
        del y
    else:
        del x, y
    assert len(data) == 0
