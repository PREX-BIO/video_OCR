"""Qt's macOS plugin scan ignores files carrying Finder's hidden flag."""

import stat
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def prepare_plugins():
    if sys.platform != "darwin":
        return None
    from PySide6.QtCore import QCoreApplication, QLibraryInfo

    source = Path(QLibraryInfo.path(QLibraryInfo.PluginsPath))
    if not any(p.stat().st_flags & stat.UF_HIDDEN for p in (source / "platforms").glob("*.dylib")):
        return None
    # Keep installed binaries untouched. Expose only the bundled Qt plugins.
    temp = TemporaryDirectory(prefix="grip-qt-")
    for plugin in source.glob("*/*.dylib"):
        folder = Path(temp.name) / plugin.parent.name
        folder.mkdir(exist_ok=True)
        (folder / plugin.name).symlink_to(plugin)
    QCoreApplication.addLibraryPath(temp.name)
    return temp
