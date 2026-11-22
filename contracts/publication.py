"""Publish complete output directories with rollback, rather than replacing cells/files."""
import os
from pathlib import Path
import shutil
import uuid


def publish_directory(staged, destination):
    if Path(destination).is_symlink() or Path(staged).is_symlink():
        raise ValueError("Publication directories cannot be symlinks")
    staged, destination = Path(staged).resolve(), Path(destination).resolve()
    repository = Path(__file__).resolve().parents[1]
    if destination == repository or destination in repository.parents:
        raise ValueError("Output publication cannot replace the repository or an ancestor")
    if staged.parent != destination.parent or staged == destination:
        raise ValueError("Publication requires sibling staging/destination directories")
    backup = destination.with_name(".backup-" + uuid.uuid4().hex)
    if backup.parent != destination.parent or not backup.name.startswith(".backup-"):
        raise ValueError("Unsafe publication backup target")
    had_previous = destination.exists()
    if had_previous:
        os.replace(destination, backup)
    try:
        os.replace(staged, destination)
    except BaseException:
        if had_previous:
            os.replace(backup, destination)
        raise
    if had_previous:
        # Both paths are checked siblings inside the explicitly requested output parent.
        if backup.parent != destination.parent or not backup.name.startswith(".backup-"):
            raise ValueError("Unsafe publication cleanup target")
        shutil.rmtree(backup)
