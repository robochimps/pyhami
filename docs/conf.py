"""Sphinx configuration."""
project = "Pyhami"
author = "CMI Theory team"
copyright = "2024, CMI Theory team"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_click",
    "myst_parser",
]
autodoc_typehints = "description"
html_theme = "furo"
