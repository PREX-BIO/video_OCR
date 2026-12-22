"""Build a local macOS launcher next to src/ using the existing virtualenv."""

import plistlib
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
if sys.platform != "darwin" or Path(sys.prefix) != root / ".venv":
    sys.exit("macOS에서 프로젝트의 .venv/bin/python 으로 실행하세요.")
# Sign outside synced folders, which can add Finder metadata mid-build.
temp = tempfile.TemporaryDirectory(prefix="gripramp-build-")
bundle = Path(temp.name) / "GripRamp.app"
contents = bundle / "Contents"
exe = contents / "MacOS" / "GripRamp"
exe.parent.mkdir(parents=True, exist_ok=True)
info = {
    "CFBundleIdentifier": "local.prex.gripramp",
    "CFBundleExecutable": exe.name,
    "CFBundleName": exe.name,
    "CFBundleDisplayName": exe.name,
    "CFBundleVersion": "1",
    "CFBundleShortVersionString": "0.1.0",
    "CFBundlePackageType": "APPL",
    "NSHighResolutionCapable": True,
    "NSDocumentsFolderUsageDescription": "GripRamp 프로젝트의 측정 기록과 분석 버전을 엽니다.",
    "NSDownloadsFolderUsageDescription": "저장된 회차에 연결된 원본 영상을 읽습니다.",
}
with (contents / "Info.plist").open("wb") as out:
    plistlib.dump(info, out)
subprocess.run(
    [
        "/usr/bin/clang",
        "-O2",
        "-I",
        sysconfig.get_path("include"),
        str(root / "scripts" / "macos_main.c"),
        str(Path(sysconfig.get_config_var("LIBDIR")) / sysconfig.get_config_var("LDLIBRARY")),
        "-o",
        str(exe),
    ],
    check=True,
)
subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", str(bundle)], check=True)
target = root / bundle.name
shutil.copytree(bundle / "Contents", target / "Contents", dirs_exist_ok=True)
temp.cleanup()
print(target)
