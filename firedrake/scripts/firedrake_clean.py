#!/usr/bin/env python3
import os
import shutil

# must be above the other imports
from firedrake.configuration import setup_cache_dirs

from pyop3.cache import clear_disk_caches as clear_pyop3_disk_caches


def main():
    setup_cache_dirs()

    print("Removing cached results")
    clear_pyop3_disk_caches()

    pytools_cache = os.path.join(os.environ["XDG_CACHE_HOME"], "pytools")
    print(f"Removing cached pytools files from {pytools_cache}")
    if os.path.exists(pytools_cache):
        shutil.rmtree(pytools_cache, ignore_errors=True)


if __name__ == '__main__':
    main()
