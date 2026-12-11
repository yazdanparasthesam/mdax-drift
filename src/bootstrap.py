"""Kernel bootstrap helper used at the top of every notebook.

`ensure(pkg_map)` installs any packages whose import fails. `pkg_map` maps
import-name → pip-name (often the same; differs for things like `yaml` → `pyyaml`).
"""
import importlib, subprocess, sys


def ensure(pkg_map: dict):
    """Install missing packages with pip, mapping import name → pip name."""
    to_install = []
    for import_name, pip_name in pkg_map.items():
        try:
            importlib.import_module(import_name)
        except ImportError:
            to_install.append(pip_name)
    if to_install:
        print(f"Installing missing packages: {to_install}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *to_install])
        print("Done.")
