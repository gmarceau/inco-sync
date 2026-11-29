# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Guillaume Marceau
"""Keep ECA's inco provider models in sync with Inco's live catalog."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("inco-sync")
except PackageNotFoundError:  # a source checkout with no installed distribution
    __version__ = "0.1.0"
