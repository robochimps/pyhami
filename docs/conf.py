"""Sphinx configuration."""
import sys
from pathlib import Path

# Make pyhami and utils importable without installation
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

project = "pyhami"
author = "CMI Theory team"
copyright = "2024, CMI Theory team"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "myst_parser",
]
autodoc_typehints = "description"
autodoc_member_order = "bysource"
html_theme = "furo"
