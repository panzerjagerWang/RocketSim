# SPDX-License-Identifier: BSD-3-Clause
# Make the in-tree package importable for pytest without installation.
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
