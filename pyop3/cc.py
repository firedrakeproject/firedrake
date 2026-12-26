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


import ctypes
import dataclasses
import os
import platform
import shlex
import shutil
import subprocess
import sys
from abc import ABC
from collections.abc import Hashable
from contextlib import contextmanager
from functools import partial
from hashlib import md5
from pathlib import Path
from random import randint
from tempfile import gettempdir, mkstemp
from textwrap import dedent
from typing import Self, Any
import re

import petsctools
from mpi4py import MPI
from packaging.version import InvalidVersion, Version
from petsc4py import PETSc

import pyop3.config
from pyop3 import mpi
from pyop3.cache import (
    DictLikeDiskAccess,
    as_hexdigest,
    default_parallel_hashkey,
    memory_cache,
    parallel_cache,
)
from pyop3.exceptions import CompilationException
from pyop3.log import INFO, debug, progress, warning

import time

from pyop3.device import GPU, get_current_device, MetalGPU
from pyop3.compile.passes.mlir import METAL_HOST_PASSES

def _check_hashes(x, y, datatype):
    """MPI reduction op to check if code hashes differ across ranks."""
    if x == y:
        return x
    return False


_check_op = mpi.MPI.Op.Create(_check_hashes, commute=True)
_compiler = None
# Directory must be unique per VENV for multiple installs
# _and_ per user for shared machines
_EXE_HASH = md5(sys.executable.encode()).hexdigest()[-6:]

MEM_TMP_DIR = Path(gettempdir()).joinpath(f"pyop3-tempcache-uid{os.getuid()}").joinpath(_EXE_HASH)

# TODO: This might not be best living here, could have stuff like #include <petscmat.h>
@dataclasses.dataclass(frozen=True, kw_only=True)
class CompilerOptions:
    include_dirs: tuple[str, ...] = ()
    lib_dirs: tuple[str, ...] = ()
    libs: tuple[str, ...] = ()

    def __add__(self, other, /) -> Self:
        if not isinstance(other, CompilerOptions):
            return NotImplemented

        return type(self)(
            include_dirs=self.include_dirs+other.include_dirs,
            lib_dirs=self.lib_dirs+other.lib_dirs,
            libs=self.libs+other.libs,
        )

    # {{{ enable unpacking with ** 
    
    def keys(self, /):
      return (f.name for f in dataclasses.fields(self))

    def __getitem__(self, key, /) -> Any:
      return getattr(self, key)
    # }}}


def set_default_compiler(compiler):
    """Set the PyOP2 default compiler, globally over COMM_WORLD.

    :arg compiler: String with name or path to compiler executable
        OR a subclass of the Compiler class
    """
    global _compiler
    if _compiler:
        warning(
            "`set_default_compiler` should only ever be called once, calling"
            " multiple times is untested and may produce unexpected results"
        )
    if isinstance(compiler, str):
        _compiler = sniff_compiler(compiler)
    elif isinstance(compiler, type) and issubclass(compiler, Compiler):
        _compiler = compiler
    else:
        raise TypeError(
            "compiler must be a path to a compiler (a string) or a subclass"
            " of the pyop2.compilation.Compiler class"
        )


def sniff_compiler_version(compiler, cpp=False):
    """Attempt to determine the compiler version number.

    :arg compiler: Instance of compiler to sniff the version of
    :arg cpp: If set to True will use the C++ compiler rather than
        the C compiler to determine the version number.
    """
    # Note:
    # Sniffing the compiler version for very large numbers of
    # MPI ranks is expensive, ensure this is only run on rank 0
    exe = compiler.cxx if cpp else compiler.cc
    version = None
    # `-dumpversion` is not sufficient to get the whole version string (for some compilers),
    # but other compilers do not implement `-dumpfullversion`!
    for dumpstring in ["-dumpfullversion", "-dumpversion"]:
        try:
            output = subprocess.run(
                [exe, dumpstring],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                encoding="utf-8"
            ).stdout
            version = Version(output)
            break
        except (subprocess.CalledProcessError, UnicodeDecodeError, InvalidVersion):
            continue
    return version


@parallel_cache()
def sniff_compiler(exe, comm=mpi.COMM_WORLD):
    """Obtain the correct compiler class by calling the compiler executable.

    :arg exe: String with name or path to compiler executable
    :arg comm: Comm over which we want to determine the compiler type
    :returns: A compiler class
    """
    compiler = None
    if comm.rank == 0:
        # Note:
        # Sniffing compiler for very large numbers of MPI ranks is
        # expensive so we do this on one rank and broadcast
        try:
            output = subprocess.run(
                [exe, "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                encoding="utf-8"
            ).stdout
        except (subprocess.CalledProcessError, UnicodeDecodeError):
            output = ""

        # Find the name of the compiler family
        if output.startswith("gcc") or output.startswith("g++"):
            name = "GNU"
        elif output.startswith("clang") or output.startswith("Homebrew clang") or output.startswith("Apple LLVM") or output.startswith("Apple clang"):
            name = "clang"
        elif output.startswith("icc"):
            name = "Intel"
        elif "Cray" in output.split("\n")[0]:
            # Cray is more awkward eg:
            # Cray clang version 11.0.4  (<some_hash>)
            # gcc (GCC) 9.3.0 20200312 (Cray Inc.)
            name = "Cray"
        else:
            name = "unknown"

        # Set the compiler instance based on the platform (and architecture)
        if sys.platform.find("linux") == 0:
            if name == "Intel":
                compiler = LinuxIntelCompiler
            elif name == "GNU":
                compiler = LinuxGnuCompiler
            elif name == "clang":
                compiler = LinuxClangCompiler
            elif name == "Cray":
                compiler = LinuxCrayCompiler
            else:
                compiler = AnonymousCompiler
        elif sys.platform.find("darwin") == 0:
            if name == "clang":
                machine = platform.uname().machine
                if machine == "arm64":
                    compiler = MacClangARMCompiler
                elif machine == "x86_64":
                    compiler = MacClangCompiler
            elif name == "GNU":
                compiler = MacGNUCompiler
            else:
                compiler = AnonymousCompiler
        else:
            compiler = AnonymousCompiler

        # Now try and get a version number
        temp = Compiler()
        version = sniff_compiler_version(temp)
        compiler = partial(compiler, version=version)

    return comm.bcast(compiler, root=0)


class Compiler(ABC):
    """A compiler for shared libraries.

    :arg extra_compiler_flags: A list of arguments to the C compiler (CFLAGS)
        or the C++ compiler (CXXFLAGS)
        (optional, prepended to any flags specified as the cflags configuration option).
        The environment variables ``PYOP2_CFLAGS`` and ``PYOP2_CXXFLAGS``
        can also be used to extend these options.
    :arg extra_linker_flags: A list of arguments to the linker (LDFLAGS)
    (optional, prepended to any flags specified as the ldflags configuration option).
        The environment variable ``PYOP2_LDFLAGS`` can also be used to
        extend these options.
    :arg version: (Optional) usually sniffed by loader.
    :arg debug: Whether to use debugging compiler flags.
    """
    _name = "unknown"

    _cc = None
    _cxx = None
    _ld = None

    _cflags = ()
    _cxxflags = ()
    _ldflags = ()

    _optflags = ()
    _debugflags = ()

    def __init__(self, extra_compiler_flags=(), extra_linker_flags=(), version=None, debug=False):
        self._extra_compiler_flags = tuple(extra_compiler_flags)
        self._extra_linker_flags = tuple(extra_linker_flags)
        self._version = version
        self._debug = debug

    def __repr__(self):
        string = f"{self.__class__.__name__}("
        string += f"extra_compiler_flags={self._extra_compiler_flags}, "
        string += f"extra_linker_flags={self._extra_linker_flags}, "
        string += f"version={self._version!r}, "
        string += f"debug={self._debug})"
        return string

    def __str__(self):
        return f"<{self._name} compiler, version {self._version or 'unknown'}>"

    def __hash__(self) -> int:
        return hash((
            type(self),
            self._extra_compiler_flags,
            self._extra_linker_flags,
            self._version,
            self._debug,
        ))

    def __eq__(self, other) -> bool:
        return (
            type(other) is type(self)
            and other._extra_compiler_flags == self._extra_compiler_flags
            and other._extra_linker_flags == self._extra_linker_flags
            and other._version == self._version
            and other._debug == self._debug
        )

    @property
    def cc(self):
        return self._cc or petsctools.get_petscvariables()["CC"]

    @property
    def cxx(self):
        return self._cxx or petsctools.get_petscvariables()["CXX"]

    @property
    def ld(self):
        return self._ld

    @property
    def cflags(self) -> tuple[str, ...]:
        return (
            *self._cflags,
            *(self._debugflags if self._debug else self._optflags),
            *self.bugfix_cflags,
            *self._extra_compiler_flags,
            *pyop3.config.extra_cflags,
        )

    @property
    def cxxflags(self) -> tuple[str, ...]:
        return (
            *self._cxxflags,
            *(self._debugflags if self._debug else self._optflags),
            *self.bugfix_cflags,
            *self._extra_compiler_flags,
            *pyop3.config.extra_cxxflags,
        )

    @property
    def ldflags(self) -> tuple[str, ...]:
        return (
            *self._ldflags,
            *self._extra_linker_flags,
            *pyop3.config.extra_ldflags,
        )

    @property
    def bugfix_cflags(self) -> tuple[str, ...]:
        return ()


class MacClangCompiler(Compiler):
    """A compiler for building a shared library on Mac systems."""
    _name = "Mac Clang"

    _cflags = ("-fPIC", "-Wall", "-framework", "Accelerate", "-std=gnu11")
    _cxxflags = ("-fPIC", "-Wall", "-framework", "Accelerate")
    _ldflags = ("-dynamiclib",)

    _optflags = ("-O3", "-ffast-math", "-march=native")
    _debugflags = ("-O0", "-g")


class MacClangARMCompiler(MacClangCompiler):
    """A compiler for building a shared library on ARM based Mac systems."""
    # See https://stackoverflow.com/q/65966969
    _optflags = ("-O3", "-ffast-math", "-mcpu=apple-a14")
    # Need to pass -L/opt/homebrew/opt/gcc/lib/gcc/11 to prevent linker error:
    # ld: file not found: @rpath/libgcc_s.1.1.dylib for architecture arm64 This
    # seems to be a homebrew configuration issue somewhere. Hopefully this
    # requirement will go away at some point.
    _ldflags = ("-dynamiclib", "-L/opt/homebrew/opt/gcc/lib/gcc/11")


class MacGNUCompiler(MacClangCompiler):
    """A compiler for building a shared library on Mac systems with a GNU compiler."""
    _name = "Mac GNU"


class LinuxGnuCompiler(Compiler):
    """The GNU compiler for building a shared library on Linux systems."""
    _name = "GNU"

    _cflags = ("-fPIC", "-Wall", "-std=gnu11")
    _cxxflags = ("-fPIC", "-Wall")
    _ldflags = ("-shared",)

    _optflags = ("-march=native", "-O3", "-ffast-math")
    _debugflags = ("-O0", "-g")

    @property
    def bugfix_cflags(self) -> tuple[str, ...]:
        """Flags to work around bugs in compilers."""
        cflags = []
        if not self._debug and self._version >= Version("15"):
            # Disable '-O3' for GCC versions >=15 because it causes issues with
            # complex interpolation kernels
            # TODO: revisit this in later GCC releases to see if we can set a
            # maximum version constraint
            # (see https://github.com/firedrakeproject/firedrake/issues/5107)
            cflags.append("-O2")
        return tuple(cflags)


class LinuxClangCompiler(Compiler):
    """The clang for building a shared library on Linux systems."""
    _name = "Clang"

    _ld = "ld.lld"

    _cflags = ("-fPIC", "-Wall", "-std=gnu11")
    _cxxflags = ("-fPIC", "-Wall")
    _ldflags = ("-shared", "-L/usr/lib")

    _optflags = ("-march=native", "-O3", "-ffast-math")
    _debugflags = ("-O0", "-g")


class LinuxIntelCompiler(Compiler):
    """The Intel compiler for building a shared library on Linux systems."""
    _name = "Intel"

    _cflags = ("-fPIC", "-no-multibyte-chars", "-std=gnu11")
    _cxxflags = ("-fPIC", "-no-multibyte-chars")
    _ldflags = ("-shared",)

    _optflags = ("-Ofast", "-xHost")
    _debugflags = ("-O0", "-g")


class LinuxCrayCompiler(Compiler):
    """The Cray compiler for building a shared library on Linux systems."""
    _name = "Cray"

    _cflags = ("-fPIC", "-Wall", "-std=gnu11")
    _cxxflags = ("-fPIC", "-Wall")
    _ldflags = ("-shared",)

    _optflags = ("-march=native", "-O3", "-ffast-math")
    _debugflags = ("-O0", "-g")

    @property
    def ldflags(self):
        ldflags = super(LinuxCrayCompiler).ldflags
        if '-llapack' in ldflags:
            ldflags = tuple(flag for flag in ldflags if flag != '-llapack')
        return ldflags


class AnonymousCompiler(Compiler):
    """Compiler for building a shared library on systems with unknown compiler.
    The properties of this compiler are entirely controlled through environment
    variables"""
    _name = "Unknown"


class MLIRCompiler(Compiler):
    """A "compiler" that turns MLIR source into a shared library.

    The pipeline is:

    mlir-opt lowers down to the mlir-llvm
       dialect.
    mlir-translate converts mlir-llvm dialect to LLVM IR
       (.ll).
    clang compiles the LLVM IR into a shared library.

    :arg extra_compiler_flags: Extra arguments passed to ``mlir-opt``
        (optional, prepended to any flags specified as the mlir-opt-flags
        configuration option). The environment variable
        ``PYOP2_MLIR_OPT_FLAGS`` can also be used to extend these options.
    :arg extra_linker_flags: Extra arguments passed to ``clang`` when
        compiling the LLVM IR into a shared library (optional, prepended to
        any flags specified as the ldflags configuration option). The
        environment variable ``PYOP2_LDFLAGS`` can also be used to extend
        these options.
    :arg version: (Optional) usually sniffed by loader.
    :arg debug: Whether to use debugging compiler flags.
    """
    _name = "MLIR"

    _mlir_opt = None
    _mlir_translate = None
    _cc = "/Users/ac422/llvm-project/build/bin/clang++"

    _cflags = ("-fPIC",)
    # TODO: Add the MLIR/LLVM binary wheel. Requires linking for CUDA/AMD runtime binary
    _ldflags = ("-shared", "-L/Users/ac422/llvm-project/build/lib")

    _optflags = ("-O3", "-ffast-math",)
    _debugflags = ("-O0", "-g")

    @property
    def mlir_opt(self):
        return self._mlir_opt or shutil.which("mlir-opt") or "mlir-opt"

    @property
    def mlir_translate(self):
        return self._mlir_translate or shutil.which("mlir-translate") or "mlir-translate"

    @property
    def cc(self):
        return self._cc or shutil.which("clang++") or "clang++"

    @property
    def mlir_opt_arguments(self) -> tuple[str, ...]:
        """The `mlir-opt` arguments that lower the generated MLIR to the LLVM dialect for the current device."""
        from pyop3.compile.passes import mlir_opt_arguments

        return mlir_opt_arguments(get_current_device())

    @property
    def cflags(self) -> tuple[str, ...]:
        return (
            *self._cflags,
            *(self._debugflags if self._debug else self._optflags),
        )

    @property
    def ldflags(self) -> tuple[str, ...]:
        device = get_current_device()
        if isinstance(device, MetalGPU):
            runtime_source = Path(__file__).parent / "compile" / "metal_runtime.m"
            runtime = (str(runtime_source), "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal")
        elif isinstance(device, GPU):
            runtime = (f"-l{device.runtime_library}",)
        else:
            runtime = ()
        return (*super().ldflags, *runtime)


def load_hashkey(code, extension, cppargs=(), ldargs=(), comm=None):
    cppargs = tuple(cppargs)
    ldargs = tuple(ldargs)
    return default_parallel_hashkey(code, extension, cppargs, ldargs)


@mpi.collective
@memory_cache(hashkey=load_hashkey)
@PETSc.Log.EventDecorator()
def load(code, extension, cppargs=(), ldargs=(), comm=MPI.COMM_WORLD):
    """Build a shared library and return a function pointer from it.

    :arg code: The code to compile.
    :arg extension: extension of the source file (c, cpp)
    :arg cppargs: A tuple of arguments to the C compiler (optional)
    :arg ldargs: A tuple of arguments to the linker (optional)
    :kwarg comm: Optional communicator to compile the code on (only
        rank 0 compiles code) (defaults to mpi4py.MPI.COMM_WORLD).
    """
    if extension == "mlir":
        # MLIR source has to go through separate mlir-opt -> mlir-translate -> clang pipeline
        compiler = MLIRCompiler
    elif _compiler:
        # Use the global compiler if it has been set
        compiler = _compiler
    else:
        # Sniff compiler from file extension,
        if extension == "cpp":
            exe = petsctools.get_petscvariables()["CXX"]
        else:
            exe = petsctools.get_petscvariables()["CC"]
        compiler = sniff_compiler(exe, comm)

    compiler_instance = compiler(cppargs, ldargs, debug=pyop3.config.compiler_use_debug_flags)
    if pyop3.config.check_src_hashes:
        check_source_hashes(compiler_instance, code, extension, comm)
    # This call is cached on disk
    so_name = make_so(compiler_instance, code, extension, comm)
    # This call might be cached in memory by the OS (system dependent)
    return ctypes.CDLL(so_name)


def expandWl(ldflags):
    """Generator to expand the `-Wl` compiler flags for use as linker flags
    :arg ldflags: linker flags for a compiler command
    """
    for flag in ldflags:
        if flag.startswith('-Wl'):
            for f in flag.lstrip('-Wl')[1:].split(','):
                yield f
        else:
            yield flag


class CompilerDiskAccess(DictLikeDiskAccess):
    @contextmanager
    def open(self, filename, *args, **kwargs):
        yield filename

    def write(self, filename, value):
        shutil.copy(value, filename)

    def read(self, filename):
        if not filename.exists():
            raise FileNotFoundError("File not on disk, cache miss")
        return filename

    def setdefault(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            self[key] = default
        return self[key]


def _make_so_hashkey(compiler, code, extension, comm) -> tuple[Hashable, ...]:
    if extension == "mlir":
        # The xDSL passes have already changed `code`, so only the mlir-opt passes are added to the key.
        return (
            compiler, code, compiler.mlir_opt, compiler.mlir_opt_arguments,
            compiler.mlir_translate, compiler.cc, compiler.cflags,
            compiler.ld, compiler.ldflags,
        )
    elif extension == "cpp":
        exe = compiler.cxx
        compiler_flags = compiler.cxxflags
    else:
        exe = compiler.cc
        compiler_flags = compiler.cflags
    return (compiler, code, exe, compiler_flags, compiler.ld, compiler.ldflags)


def check_source_hashes(compiler, code, extension, comm):
    """A check to see whether code generated on all ranks is identical.

    :arg compiler: The compiler to use to create the shared library.
    :arg code: The code to compile.
    :arg filename: The filename of the library to create.
    :arg extension: extension of the source file (c, cpp).
    :arg comm: Communicator over which to perform compilation.
    """
    # Reconstruct hash from filename
    hashval = as_hexdigest(_make_so_hashkey(compiler, code, extension, comm))
    with mpi.temp_internal_comm(comm) as icomm:
        matching = icomm.allreduce(hashval, op=_check_op)
        if matching != hashval:
            # Dump all src code to disk for debugging
            output = Path(pyop3.config.cache_dir).joinpath("mismatching-kernels")
            srcfile = output.joinpath(f"src-rank{icomm.rank}.{extension}")
            if icomm.rank == 0:
                output.mkdir(parents=True, exist_ok=True)
            icomm.barrier()
            with open(srcfile, "w") as fh:
                fh.write(code)
            icomm.barrier()
            raise CompilationException(f"Generated code differs across ranks (see output in {output})")


@mpi.collective
@parallel_cache(
    hashkey=_make_so_hashkey,
    make_cache=lambda: CompilerDiskAccess(pyop3.config.cache_dir, extension=".so")
)
@PETSc.Log.EventDecorator()
def make_so(compiler, code, extension, comm):
    """Build a shared library and load it

    :arg compiler: The compiler to use to create the shared library.
    :arg code: The code to compile.
    :arg filename: The filename of the library to create.
    :arg extension: extension of the source file (c, cpp).
    :arg comm: Communicator over which to perform compilation.
    Returns a :class:`ctypes.CDLL` object of the resulting shared
    library."""
    # Compilation communicators are reference counted on the PyOP2 comm
    icomm = mpi.internal_comm(comm, compiler)
    ccomm = mpi.compilation_comm(icomm, compiler)

    if extension == "mlir":
        exe = None
        compiler_flags = None
    elif extension == "cpp":
        exe = compiler.cxx
        compiler_flags = compiler.cxxflags
    else:
        exe = compiler.cc
        compiler_flags = compiler.cflags

    def compile_single_rank():
        # Adding random 2-digit hexnum avoids using excessive filesystem inodes
        tempdir = MEM_TMP_DIR.joinpath(f"{randint(0, 255):02x}")
        tempdir.mkdir(parents=True, exist_ok=True)
        # This path + filename should be unique
        descriptor, filename = mkstemp(suffix=f".{extension}", dir=tempdir, text=True)
        filename = Path(filename)

        cname = filename
        oname = filename.with_suffix(".o")
        soname = filename.with_suffix(".so")
        logfile = filename.with_suffix(".log")
        errfile = filename.with_suffix(".err")

        try:
            with progress(INFO, 'Compiling wrapper'):
                # Write source code to disk
                with open(cname, "w") as fh:
                    fh.write(code)
                os.close(descriptor)

                if extension == "mlir":
                    from pyop3.compile.passes import ptxas_logs

                    # mlir -> llvm dialect
                    lowered_name = filename.with_suffix(".llvm.mlir")
                    lower_cmd = (compiler.mlir_opt, *compiler.mlir_opt_arguments, str(cname), "-o", str(lowered_name))
                    _run(lower_cmd, logfile, errfile, step="Lowering")
                    if logs := ptxas_logs(lowered_name.read_text()):
                        with open(logfile, "a") as log:
                            log.writelines(f"{ptx_log}\n" for ptx_log in logs)

                    # METAL ONLY intermediate step
                    # From the "lowered" MLIR:
                    # 1. extract the spir-v module and remove the gpu.module from the mlir script
                    # 2. serialize the extracted spirv module
                    # 3. convert spirv to metal
                    # 4. insert the metal text into a gpu.binary block
                    # 5. lower the new mlir script
                    if isinstance(get_current_device(), MetalGPU):
                        text = lowered_name.read_text()
                        if "spirv.module" in text:
                            # 1.
                            _, spirv_block, text = _split_module_block(text, "spirv.module")
                            spirv_filename = filename.with_suffix(".spirv.mlir")
                            spirv_filename.write_text(spirv_block)
                            gpu_module_name, _, text = _split_module_block(text, "gpu.module")
                            # 2.
                            spv_filename = filename.with_suffix(".spv")
                            serialize_spirv_cmd = (
                                compiler.mlir_translate,
                                "--no-implicit-module",
                                "--serialize-spirv",
                                str(spirv_filename),
                                "-o",
                                str(spv_filename),
                            )
                            _run(serialize_spirv_cmd, logfile, errfile, step="Serialize SPIR-V")
                            # 3.
                            metal_filename = filename.with_suffix(".metal")
                            convert_to_metal_cmd = (
                                "spirv-cross",
                                str(spv_filename),
                                "--msl",
                                "--msl-version",
                                "30000",
                                "--output",
                                str(metal_filename)
                            )
                            _run(convert_to_metal_cmd, logfile, errfile, step="Convert SPIR-V to Metal")
                            # 4.
                            # MLIR can't contain quotes, backslashes or new lines so we replace each with the corresponding hex code
                            msl = "".join(c if c.isprintable() and c not in '"\\' else f"\\{ord(c):02X}" for c in metal_filename.read_text())
                            # The MLIR syntax requires every gpu.binary object to have a (valid GPU) target but MLIR doesn't have one for Metal.
                            # The target attributes are left empty since the runtime ignores it.
                            target = "#spirv.target_env<#spirv.vce<v1.3, [Shader], []>, #spirv.resource_limits<>>"
                            binary = f'  gpu.binary @{gpu_module_name} [#gpu.object<{target}, "{msl}">]\n'
                            end = text.rindex("}")
                            text = text[:end] + binary + text[end:]
                        # 5.
                        host_mlir_filename = filename.with_suffix(".host.mlir")
                        host_mlir_filename.write_text(text)
                        lower_new_mlir_cmd = (
                            compiler.mlir_opt,
                            *METAL_HOST_PASSES,
                            str(host_mlir_filename),
                            "-o",
                            str(lowered_name),
                        )
                        _run(lower_new_mlir_cmd, logfile, errfile, step="Lower new host MLIR")


                    # mlir -> llvm
                    llname = filename.with_suffix(".ll")
                    translate_cmd = (
                        compiler.mlir_translate,
                        "--mlir-timing", 
                        "--mlir-to-llvmir",
                        str(lowered_name),
                        '-o', str(llname),
                    )

                    _run(translate_cmd, logfile, errfile, step="Translating", filemode="a")

                    if isinstance(get_current_device(), MetalGPU):
                        # MLIR places the kernel's load/unload functions in a section of the `.so` file
                        # that only exists on Linux
                        llname.write_text(llname.read_text().replace(' section ".text.startup"', ""))

                    # llvm -> shared library
                    # NOTE: How can I guarantee this is clang??
                    cc = (
                        (compiler.cc,) + compiler.cflags + ("-march=native",)
                        + (str(llname),) + compiler.ldflags 
                        # + ("-lmlir_cuda_runtime",)
                        + ('-o', str(soname))
                    )

                    _run(cc, logfile, errfile, step="Compilation", filemode="a")
                elif not compiler.ld:
                    # Compile and link
                    cc = (exe,) + compiler_flags + ('-o', str(soname), str(cname)) + compiler.ldflags
                    _run(cc, logfile, errfile)
                else:
                    # Compile
                    cc = (exe,) + compiler_flags + ('-c', '-o', str(oname), str(cname))
                    _run(cc, logfile, errfile)
                    # Extract linker specific "cflags" from ldflags and link
                    ld = tuple(shlex.split(compiler.ld)) + ('-o', str(soname), str(oname)) + tuple(expandWl(compiler.ldflags))
                    _run(ld, logfile, errfile, step="Linker", filemode="a")

        except subprocess.CalledProcessError as e:
            msg = dedent(f"""
                Command "{e.cmd}" return error status {e.returncode}.
                Unable to compile code
            """)
            if os.environ.get("FIREDRAKE_CI", False):
                msg += dedent(f"""
                    Code is:
                    {code}
                """)
                with open(errfile) as err:
                    msg += dedent(f"""
                        Compiler output is:
                        {''.join(err.readlines())}
                    """)
            else:
                msg += dedent(f"""
                    Compile log in {logfile!s}
                    Compile errors in {errfile!s}
                """)
            raise CompilationException(msg) from e
        else:
            return soname

    return mpi.safe_noncollective(ccomm, compile_single_rank, root=0)


def _run(cc, logfile, errfile, step="Compilation", filemode="w"):
    """ Run a compilation command and handle logging + errors.
    """
    debug(f"{step} command: {' '.join(cc)}")
    with open(logfile, filemode) as log, open(errfile, filemode) as err:
        log.write(f"{step} command:\n")
        log.write(" ".join(cc))
        log.write("\n\n")
        subprocess.check_call(cc, stderr=err, stdout=log)


def add_profiling_events(dll, events):
    """
    If PyOP2 is in profiling mode, events are attached to dll to profile the local linear algebra calls.
    The event is generated here in python and then set in the shared library,
    so that memory is not allocated over and over again in the C kernel. The naming
    convention is that the event ids are named by the event name prefixed by "ID_".
    """
    if PETSc.Log.isActive():
        # also link the events from the linear algebra callables
        if hasattr(dll, "solve"):
            events += ('solve_memcpy', 'solve_getrf', 'solve_getrs')
        if hasattr(dll, "inverse"):
            events += ('inv_memcpy', 'inv_getrf', 'inv_getri')
        # link all ids in DLL to the events generated here in python
        for e in list(filter(lambda e: e is not None, events)):
            ctypes.c_int.in_dll(dll, 'ID_'+e).value = PETSc.Log.Event(e).id


def clear_compiler_disk_cache(prompt=False):
    """Clear the PyOP2 compiler disk cache.

    :arg prompt: if ``True`` prompt before removing any files
    """
    cachedirs = [pyop3.config.cache_dir, MEM_TMP_DIR]

    for directory in cachedirs:
        if not os.path.exists(directory):
            print("Cache directory could not be found")
            continue
        if len(os.listdir(directory)) == 0:
            print("No cached libraries to remove")
            continue

        remove = True
        if prompt:
            user = input(f"Remove cached libraries from {directory}? [Y/n]: ")

            while user.lower() not in ['', 'y', 'n']:
                print("Please answer y or n.")
                user = input(f"Remove cached libraries from {directory}? [Y/n]: ")

            if user.lower() == 'n':
                remove = False

        if remove:
            print(f"Removing cached libraries from {directory}")
            shutil.rmtree(directory, ignore_errors=True)
        else:
            print("Not removing cached libraries")


def _split_module_block(text, op):
    # return the block name, the block and the remaining text when stripping the block
    match = re.search(rf"^  {re.escape(op)} @(\w+).*?^  \}}\n", text, re.M | re.S)
    return match[1], match[0], text[:match.start()] + text[match.end():]



