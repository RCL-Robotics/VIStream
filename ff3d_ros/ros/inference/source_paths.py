"""Locate optional model repositories without coupling the ROS wrapper to one workspace."""

import importlib.util
import os
from pathlib import Path
import sys
from typing import Iterable, Optional


def _module_source_root(import_name: str) -> Optional[Path]:
    try:
        spec = importlib.util.find_spec(import_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None
    if spec is None:
        return None
    if spec.submodule_search_locations:
        package_path = Path(next(iter(spec.submodule_search_locations))).resolve()
        return package_path.parent
    if spec.origin:
        return Path(spec.origin).resolve().parent
    return None


def ensure_source_importable(
    import_name: str,
    environment_name: str,
    repository_names: Iterable[str],
    python_subdirectory: str = "",
) -> Path:
    """Return and prepend a source root containing ``import_name``.

    Resolution order is an explicit environment variable, an already
    importable installation, then a model repository found beside an
    ancestor of this package. The last rule covers the standard catkin
    layout where this repository and model repositories are siblings.
    """

    package_marker = Path(*import_name.split("."))
    candidates = []
    explicit = os.environ.get(environment_name, "").strip()
    if explicit:
        explicit_path = Path(explicit).expanduser().resolve()
        candidates.extend([explicit_path / python_subdirectory, explicit_path])

    installed_root = _module_source_root(import_name)
    if installed_root is not None:
        candidates.append(installed_root)

    for ancestor in Path(__file__).resolve().parents:
        for repository_name in repository_names:
            repository_root = ancestor / repository_name
            candidates.append(repository_root / python_subdirectory)

    checked = []
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in checked:
            continue
        checked.append(candidate)
        if (candidate / package_marker).is_dir():
            candidate_string = str(candidate)
            if candidate_string not in sys.path:
                sys.path.insert(0, candidate_string)
            return candidate

    repositories = ", ".join(repository_names)
    raise ImportError(
        f"cannot import '{import_name}'; set {environment_name} to its source root "
        f"or place one of [{repositories}] beside this repository"
    )
