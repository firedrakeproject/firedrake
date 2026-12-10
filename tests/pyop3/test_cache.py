# This file is part of PyOP2
#
# PyOP2 is Copyright (c) 2012, Imperial College London and
# others. Please see the AUTHORS file in the main source directory for
# a full list of copyright holders.  All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
#     * Redistributions of source code must retain the above copyright
#       notice, this list of conditions and the following disclaimer.
#     * Redistributions in binary form must reproduce the above copyright
#       notice, this list of conditions and the following disclaimer in the
#       documentation and/or other materials provided with the distribution.
#     * The name of Imperial College London or that of other
#       contributors may not be used to endorse or promote products
#       derived from this software without specific prior written
#       permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTERS
# ''AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDERS OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
# INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
# (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
# HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
# STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
# OF THE POSSIBILITY OF SUCH DAMAGE.

import glob
import os
import tempfile
import time
from itertools import chain
from textwrap import dedent

import pytest
from pytest_mpi import parallel_assert

import pyop3.config
from pyop3.cache import (
    DEFAULT_CACHE,
    clear_memory_cache,
    disk_only_cache,
    get_comm_caches,
    memory_and_disk_cache,
    memory_cache,
)
from pyop3.cc import load
from pyop3.mpi import COMM_SELF, COMM_WORLD, MPI, temp_internal_comm


def _seed():
    return 0.02041724


nelems = 8
default_cache_name = DEFAULT_CACHE().__class__.__name__


def get_caches(comm, func_name):
    return [
        c for c in get_comm_caches(comm).values()
        if c.func.__qualname__ == func_name
    ]


class TestDiskCachedDecorator:

    @pytest.fixture
    def comm(self):
        """This fixture provides a temporary comm so that each test gets it's own
        communicator and that caches are cleaned on free."""
        temporary_comm = COMM_WORLD.Dup()
        temporary_comm.name = "pytest temp COMM_WORLD"
        with temp_internal_comm(temporary_comm) as comm:
            yield comm
        temporary_comm.Free()

    @pytest.fixture
    def cachedir(cls):
        return tempfile.TemporaryDirectory()

    def test_decorator_in_memory_cache_reuses_results(self, cachedir, comm):
        def myfunc(arg, comm):
            """Example function to cache the outputs of."""
            return {arg}

        decorated_func = memory_and_disk_cache(
            cachedir=cachedir.name
        )(myfunc)

        obj1 = decorated_func("input1", comm=comm)
        mem_cache, disk_cache = get_caches(comm, myfunc.__qualname__)
        assert len(mem_cache) == 1
        assert len(os.listdir(cachedir.name)) == 1

        obj2 = decorated_func("input1", comm=comm)
        assert obj1 is obj2
        assert len(mem_cache) == 1
        assert len(os.listdir(cachedir.name)) == 1

    def test_decorator_uses_different_in_memory_caches_on_different_comms(self, cachedir, comm):
        def myfunc(arg, comm):
            """Example function to cache the outputs of."""
            return {arg}

        comm_world_func = memory_and_disk_cache(
            cachedir=cachedir.name
        )(myfunc)

        temporary_comm = COMM_SELF.Dup()
        temporary_comm.name = "pytest temp COMM_SELF"
        with temp_internal_comm(temporary_comm) as comm_self:
            comm_self_func = memory_and_disk_cache(
                cachedir=cachedir.name
            )(myfunc)

            # obj1 should be cached on the COMM_WORLD cache
            obj1 = comm_world_func("input1", comm=comm)
            comm_world_mem_cache, comm_world_disk_cache = get_caches(comm, myfunc.__qualname__)
            assert len(comm_world_mem_cache) == 1
            assert len(os.listdir(cachedir.name)) == 1

            # obj2 should be cached on the COMM_SELF cache
            obj2 = comm_self_func("input1", comm=comm_self)
            comm_self_mem_cache, comm_self_disk_cache = get_caches(comm_self, myfunc.__qualname__)
            assert obj1 == obj2 and obj1 is not obj2
            assert len(comm_world_mem_cache) == 1
            assert len(comm_self_mem_cache) == 1
            assert len(os.listdir(cachedir.name)) == 1

        temporary_comm.Free()

    def test_decorator_cache_misses(self, cachedir, comm):
        def myfunc(arg, comm):
            return {arg}

        decorated_func = memory_and_disk_cache(cachedir=cachedir.name)(myfunc)

        obj1 = decorated_func("input1", comm=comm)
        obj2 = decorated_func("input2", comm=comm)
        mem_cache, disk_cache = get_caches(comm, myfunc.__qualname__)
        assert obj1 != obj2
        assert len(mem_cache) == 2
        assert len(os.listdir(cachedir.name)) == 2


# Test updated caching functionality
class StateIncrement:
    """Simple class for keeping track of the number of times executed
    """
    def __init__(self):
        self._count = 0

    def __call__(self):
        self._count += 1
        return self._count

    @property
    def value(self):
        return self._count


def twople(x):
    return (x, )*2


def threeple(x):
    return (x, )*3


def n_comms(n):
    return [MPI.COMM_WORLD]*n


def n_ops(n):
    return [MPI.SUM]*n


# decorator = parallel_memory_only_cache, parallel_memory_only_cache_no_broadcast, disk_only_cached
def function_factory(state, decorator, f, **kwargs):
    def custom_function(x, comm=COMM_WORLD):
        state()
        return f(x)

    return decorator(**kwargs)(custom_function)


@pytest.fixture
def state():
    return StateIncrement()


@pytest.mark.parametrize("decorator, uncached_function", [
    (memory_cache, twople),
    (memory_cache, n_comms),
    (memory_and_disk_cache, twople),
    (disk_only_cache, twople)
])
def test_function_args_twice_caches(request, state, decorator, uncached_function, tmpdir):
    if request.node.callspec.params["decorator"] in {disk_only_cache, memory_and_disk_cache}:
        kwargs = {"cachedir": tmpdir}
    else:
        kwargs = {}

    cached_function = function_factory(state, decorator, uncached_function, **kwargs)
    assert state.value == 0
    first = cached_function(2, comm=COMM_WORLD)
    assert first == uncached_function(2)
    assert state.value == 1
    second = cached_function(2, comm=COMM_WORLD)
    assert second == uncached_function(2)
    if request.node.callspec.params["decorator"] is not disk_only_cache:
        assert second is first
    assert state.value == 1

    clear_memory_cache(COMM_WORLD)


@pytest.mark.parametrize("decorator, uncached_function", [
    (memory_cache, twople),
    (memory_cache, n_comms),
    (memory_and_disk_cache, twople),
    (disk_only_cache, twople)
])
def test_function_args_different(request, state, decorator, uncached_function, tmpdir):
    if request.node.callspec.params["decorator"] in {disk_only_cache, memory_and_disk_cache}:
        kwargs = {"cachedir": tmpdir}
    else:
        kwargs = {}

    cached_function = function_factory(state, decorator, uncached_function, **kwargs)
    assert state.value == 0
    first = cached_function(2, comm=COMM_WORLD)
    assert first == uncached_function(2)
    assert state.value == 1
    second = cached_function(3, comm=COMM_WORLD)
    assert second == uncached_function(3)
    assert state.value == 2

    clear_memory_cache(COMM_WORLD)


@pytest.mark.parallel(nprocs=3)
@pytest.mark.parametrize("decorator, uncached_function", [
    (memory_cache, twople),
    (memory_cache, n_comms),
    (memory_and_disk_cache, twople),
    (disk_only_cache, twople)
])
def test_function_over_different_comms(request, state, decorator, uncached_function, tmpdir):
    if request.node.callspec.params["decorator"] in {disk_only_cache, memory_and_disk_cache}:
        # In parallel different ranks can get different tempdirs, we just want one
        tmpdir = COMM_WORLD.bcast(tmpdir, root=0)
        kwargs = {"cachedir": tmpdir}
    else:
        kwargs = {}

    cached_function = function_factory(state, decorator, uncached_function, **kwargs)
    assert state.value == 0

    for ii in range(10):
        color = 0 if COMM_WORLD.rank < 2 else MPI.UNDEFINED
        comm12 = COMM_WORLD.Split(color=color)
        if COMM_WORLD.rank < 2:
            _ = cached_function(2, comm=comm12)
            comm12.Free()

        color = 0 if COMM_WORLD.rank > 0 else MPI.UNDEFINED
        comm23 = COMM_WORLD.Split(color=color)
        if COMM_WORLD.rank > 0:
            _ = cached_function(2, comm=comm23)
            comm23.Free()

    clear_memory_cache(COMM_WORLD)


# pyop2/compilation.py uses a custom cache which we test here
@pytest.mark.parallel(nprocs=2)
def test_writing_large_so():
    # This test exercises the compilation caching when handling larger files
    if COMM_WORLD.rank == 0:
        preamble = dedent("""\
            #include <stdio.h>\n
            void big(double *result){
            """)
        variables = (f"v{next(tempfile._get_candidate_names())}" for _ in range(1024))
        lines = (f"  double {v} = {hash(v)/1000000000};\n  *result += {v};\n" for v in variables)
        program = "\n".join(chain.from_iterable(((preamble, ), lines, ("}\n", ))))
        with open("big.c", "w") as fh:
            fh.write(program)

    COMM_WORLD.Barrier()
    with open("big.c", "r") as fh:
        program = fh.read()
    COMM_WORLD.Barrier()

    if COMM_WORLD.rank == 1:
        os.remove("big.c")

    dll = load(program, "c", comm=COMM_WORLD)
    fn = dll.big
    assert fn is not None


@pytest.mark.parallel(nprocs=2)
def test_two_comms_compile_the_same_code():
    new_comm = COMM_WORLD.Split(color=COMM_WORLD.rank)
    new_comm.name = "test_two_comms"
    code = dedent("""\
        #include <stdio.h>\n
        void noop(){
          printf("Do nothing!\\n");
        }
        """)

    dll = load(code, "c", comm=COMM_WORLD)
    fn = dll.noop
    assert fn is not None


class spmd_strict:
    def __init__(self, enabled):
        self._enabled = enabled

    def __enter__(self):
        self._orig_spmd_strict = pyop3.config.spmd_strict
        pyop3.config.spmd_strict = self._enabled

    def __exit__(self, *args, **kwargs):
        pyop3.config.spmd_strict = self._orig_spmd_strict


@pytest.mark.parallel(2)
@pytest.mark.parametrize("bcast", [False, True])
@pytest.mark.parametrize("slow_rank", [0, 1])
def test_no_spmd_strict_disk_cache_obeys_spmd(bcast, slow_rank, tmpdir):
    with spmd_strict(False):
        comm = COMM_WORLD
        # make sure the same tmpdir is used by all ranks
        tmpdir = comm.bcast(tmpdir, root=0)

        # Create an internal comm eagerly as this is a blocking operation which
        # prevents the deadlock
        with temp_internal_comm(comm):
            pass

        expected = "OBJECT TO CACHE ON DISK"

        def func():
            return expected

        cached_func = disk_only_cache(
            hashkey=lambda: "cachekey",
            cachedir=tmpdir,
            bcast=bcast,
            get_comm=lambda: comm,
        )(func)

        # Ensure ranks are synchronised at the start (so we can force them to not be)
        comm.barrier()

        # Delay one rank such that, before it searches the cache, the other rank has
        # the chance to populate it (but it should wait!).
        if comm.rank == slow_rank:
            time.sleep(1)

        result = cached_func()
        parallel_assert(lambda: result == expected)

        # make sure that the slow rank has not missed a bcast from the other rank
        sent = "my message"
        with temp_internal_comm(comm) as tcomm:
            received = tcomm.bcast(sent, root=0)
        parallel_assert(lambda: received == sent)


@pytest.mark.parallel(4)
@pytest.mark.parametrize("bcast", [False, True])
@pytest.mark.parametrize("slow_rank", [0, 1])
def test_no_spmd_strict_disk_cache_race_condition(bcast, slow_rank, tmpdir):
    with spmd_strict(False):
        comm = COMM_WORLD
        # make sure the same tmpdir is used by all ranks
        tmpdir = comm.bcast(tmpdir, root=0)

        # split global comm into 2 comms of size 2
        color = comm.rank // 2
        subcomm = comm.Split(color=color, key=comm.rank)

        # Create an internal comm eagerly as this is a blocking operation which
        # otherwise prevents the deadlock
        with temp_internal_comm(subcomm):
            pass

        expected = "OBJECT TO CACHE ON DISK"

        def func():
            return expected

        cached_func = disk_only_cache(
            hashkey=lambda: "cachekey",
            cachedir=tmpdir,
            bcast=bcast,
            get_comm=lambda: subcomm,
        )(func)

        # Ensure ranks are synchronised at the start (so we can force them to not be)
        comm.barrier()

        # Force a hit on one rank of subcomm 0 and a miss on the other
        if color == 0 and subcomm.rank != slow_rank:
            # first to run, will miss the cache and should wait for the other rank
            pass
        elif color == 1:
            # will populate the disk cache
            time.sleep(0.5)
        else:
            # last to run, will have a cache hit
            time.sleep(1)

        result = cached_func()
        parallel_assert(lambda: result == expected)

        # make sure that the slow rank has not missed a bcast from the other rank
        sent = "my message"
        with temp_internal_comm(subcomm) as tcomm:
            received = tcomm.bcast(sent, root=0)
        parallel_assert(lambda: received == sent)


class cache_dir:
    """Context manager that sets ``pyop3.config.cache_dir`` on this rank."""
    def __init__(self, path):
        self._path = str(path)

    def __enter__(self):
        self._orig_cache_dir = pyop3.config.cache_dir
        pyop3.config.cache_dir = self._path

    def __exit__(self, *args, **kwargs):
        pyop3.config.cache_dir = self._orig_cache_dir


@pytest.mark.parallel([2, 3])
@pytest.mark.parametrize("warm_rank", [0, 1])
def test_compile_with_different_disk_caches_on_each_rank(warm_rank, tmpdir):
    """Compile on ranks whose disk caches hold different files.

    This happens with node-local cache directories (one node has already
    compiled the code, another has not) and when other processes write to the
    cache between the lookups of two ranks. Compilation is collective, so the
    ranks must agree on hit or miss, or the ranks with a miss wait forever for
    the ranks with a hit.
    """
    # Code that no other test compiles, the same on all ranks
    token = COMM_WORLD.bcast(next(tempfile._get_candidate_names()), root=0)
    code = dedent(f"""\
        int different_disk_caches_{token}(int x)
        {{
          return x + 1;
        }}
        """)

    # One cache directory per rank
    rank_cache_dir = os.path.join(str(tmpdir), f"rank{COMM_WORLD.rank}")

    # Only 'warm_rank' has the code in its disk cache
    # (a new communicator, so that its caches use this directory)
    if COMM_WORLD.rank == warm_rank:
        self_comm = COMM_SELF.Dup()
        with cache_dir(rank_cache_dir):
            load(code, "c", comm=self_comm)
        self_comm.Free()

    # A new communicator has new in-memory caches (which read
    # pyop3.config.cache_dir when they are made) and no compilation
    # communicator yet
    comm = COMM_WORLD.Dup()
    with cache_dir(rank_cache_dir):
        dll = load(code, "c", comm=comm)
    result = getattr(dll, f"different_disk_caches_{token}")(1)

    # The ranks must still be in step
    with temp_internal_comm(comm) as icomm:
        received = icomm.bcast("in step", root=0)
    parallel_assert(result == 2 and received == "in step")
    comm.Free()


@pytest.mark.parallel(2)
def test_compile_with_different_disk_caches_existing_compilation_comm(tmpdir):
    """As above, but the communicator has already compiled other code.

    The ranks then disagree inside the compilation itself (a broadcast over
    the ranks of a node), not in the creation of the compilation communicator.
    """
    token = COMM_WORLD.bcast(next(tempfile._get_candidate_names()), root=0)
    code = dedent(f"""\
        int existing_compilation_comm_{token}(int x)
        {{
          return x + 2;
        }}
        """)
    other_code = code.replace("x + 2", "x + 3").replace("existing_", "other_")
    rank_cache_dir = os.path.join(str(tmpdir), f"rank{COMM_WORLD.rank}")

    comm = COMM_WORLD.Dup()
    with cache_dir(rank_cache_dir):
        # Make the compilation communicator with code that no rank has
        load(other_code, "c", comm=comm)
        # Rank 0 gets the code into its disk cache, rank 1 does not. Rank 0
        # is the root of the broadcast in the compilation, so rank 1 would
        # wait for it.
        if COMM_WORLD.rank == 0:
            self_comm = COMM_SELF.Dup()
            load(code, "c", comm=self_comm)
            self_comm.Free()
        dll = load(code, "c", comm=comm)
    result = getattr(dll, f"existing_compilation_comm_{token}")(1)

    with temp_internal_comm(comm) as icomm:
        received = icomm.bcast("in step", root=0)
    parallel_assert(result == 3 and received == "in step")
    comm.Free()


@pytest.mark.parallel(2)
def test_compile_with_different_disk_caches_root_misses(tmpdir):
    """The root of the broadcast in the compilation misses, another rank hits.

    The root then broadcasts the library path to a rank that does not wait for
    it. That rank must not receive this old message in a later compilation,
    because it would load the wrong library. All generated kernels export the
    same symbol, so the wrong library would run without an error.
    """
    token = COMM_WORLD.bcast(next(tempfile._get_candidate_names()), root=0)

    def code(value):
        return f"/* {token} */\nint root_misses(int x) {{ return x + {value}; }}\n"

    rank_cache_dir = os.path.join(str(tmpdir), f"rank{COMM_WORLD.rank}")
    comm = COMM_WORLD.Dup()
    with cache_dir(rank_cache_dir):
        # Make the compilation communicator
        load(code(0), "c", comm=comm)
        # Only rank 1 has the next code in its disk cache
        if COMM_WORLD.rank == 1:
            self_comm = COMM_SELF.Dup()
            load(code(100), "c", comm=self_comm)
            self_comm.Free()
        first = load(code(100), "c", comm=comm).root_misses(0)
        # No rank has this code
        second = load(code(200), "c", comm=comm).root_misses(0)
    parallel_assert(first == 100 and second == 200)
    comm.Free()


@pytest.mark.parallel(2)
def test_memory_and_disk_cache_collective_function_with_different_disk_caches(tmpdir):
    """Call a collective function on ranks whose disk caches hold different files."""
    rank_cache_dir = os.path.join(str(tmpdir), f"rank{COMM_WORLD.rank}")

    def bcast_from_root(x, comm):
        with temp_internal_comm(comm) as icomm:
            return icomm.bcast(x, root=0)

    # Only rank 0 has the value in its disk cache
    if COMM_WORLD.rank == 0:
        memory_and_disk_cache(cachedir=rank_cache_dir)(bcast_from_root)(1, COMM_SELF)

    result = memory_and_disk_cache(cachedir=rank_cache_dir)(bcast_from_root)(1, COMM_WORLD)
    with temp_internal_comm(COMM_WORLD) as icomm:
        received = icomm.bcast("in step", root=0)
    parallel_assert(result == 1 and received == "in step")


@pytest.mark.parallel(2)
def test_memory_and_disk_cache_same_value_on_all_ranks_with_different_disk_caches(tmpdir):
    """Return the new value on all ranks when only one rank has a value on disk.

    The value on disk can come from an earlier run that stored another value
    under the same cache key.
    """
    rank_cache_dir = os.path.join(str(tmpdir), f"rank{COMM_WORLD.rank}")

    def old(x, comm):
        return "old"

    def new(x, comm):
        return "new"

    if COMM_WORLD.rank == 0:
        memory_and_disk_cache(cachedir=rank_cache_dir)(old)(1, COMM_SELF)

    result = memory_and_disk_cache(cachedir=rank_cache_dir)(new)(1, COMM_WORLD)
    parallel_assert(result == "new")


@pytest.mark.parallel(2)
@pytest.mark.parametrize("bcast", [False, True])
def test_disk_cache_damaged_file_is_a_miss(bcast, tmpdir):
    """Treat a file in the disk cache that cannot be read as a cache miss."""
    rank_cache_dir = os.path.join(str(tmpdir), f"rank{COMM_WORLD.rank}")

    def twice(x, comm):
        return 2 * x

    # Only rank 0 has a file for the value, and the file is cut in half
    if COMM_WORLD.rank == 0:
        disk_only_cache(cachedir=rank_cache_dir)(twice)(1, COMM_SELF)
        (filename,) = glob.glob(os.path.join(rank_cache_dir, "*", "*.pickle"))
        with open(filename, "r+b") as fh:
            fh.truncate(os.path.getsize(filename) // 2)

    result = disk_only_cache(cachedir=rank_cache_dir, bcast=bcast)(twice)(1, COMM_WORLD)
    parallel_assert(result == 2)


if __name__ == '__main__':
    pytest.main(os.path.abspath(__file__))
