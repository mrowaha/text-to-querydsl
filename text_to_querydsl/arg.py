"""
contains utility functions for command line arguments
"""
from argparse import ArgumentTypeError
from pathlib import Path


def file(path_str: str) -> Path:
    """Validate that path exists and is a file, then return Path object."""
    path = Path(path_str)
    if not path.exists():
        raise ArgumentTypeError(f"File does not exist: {path}")
    if not path.is_file():
        raise ArgumentTypeError(f"Not a file: {path}")
    return path


def dir(path_str: str) -> Path:
    """Validate that path exists and is a directory, then return Path object."""
    path = Path(path_str)
    if not path.exists():
        raise ArgumentTypeError(f"Directory does not exist: {path}")
    if not path.is_dir():
        raise ArgumentTypeError(f"Not a directory: {path}")
    return path
