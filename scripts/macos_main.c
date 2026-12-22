// A Finder entry point for the project's own Python environment. The process
// must stay inside the bundle so macOS can identify its Qt windows by app ID.
#include <Python.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv) {
    char path[PATH_MAX], root[PATH_MAX], python[PATH_MAX];
    uint32_t size = sizeof path;
    if (_NSGetExecutablePath(path, &size) != 0 || !realpath(path, root)) return 1;
    // GripRamp.app/Contents/MacOS/GripRamp
    for (int i = 0; i < 4; ++i) {
        char *slash = strrchr(root, '/');
        if (!slash) return 1;
        *slash = '\0';
    }
    if (chdir(root) != 0 ||
        snprintf(python, sizeof python, "%s/.venv/bin/python", root) >= sizeof python ||
        access(python, X_OK) != 0) return 1;
    char **args = calloc(argc + 6, sizeof *args);
    if (!args) return 1;
    args[0] = python;
    args[1] = "-I";
    args[2] = "-B";
    args[3] = "-c";
    args[4] = "import os,sys; sys.path.insert(0,os.path.abspath('src')); "
              "from grip_analysis.app import main; sys.exit(main())";
    int n = 5;
    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "-psn_", 5) != 0) args[n++] = argv[i];
    }
    if (n == 5) args[n++] = "--latest";
    int status = Py_BytesMain(n, args);
    free(args);
    return status;
}
