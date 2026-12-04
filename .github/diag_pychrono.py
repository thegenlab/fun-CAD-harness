"""Temporary CI diagnostic: which library makes `import pychrono` hang on Windows (test branch only)."""
import glob, os, subprocess, sys

prefix = sys.prefix
lib = os.path.join(prefix, "Library", "bin")
pkg = os.path.join(prefix, "Lib", "site-packages", "pychrono")
print("pychrono files:", sorted(os.listdir(pkg))[:40], flush=True)
init = os.path.join(pkg, "__init__.py")
if os.path.isfile(init):
    print("--- __init__.py ---\n" + open(init, encoding="utf-8", errors="replace").read()[:1500], flush=True)
GUARD = "import ctypes, os; ctypes.windll.kernel32.SetErrorMode(0x8003); os.add_dll_directory(r'%s'); " % lib
names = []
for pattern in ("ChronoEngine*.dll", "cudart*.dll", "nvrtc*.dll", "cublas*.dll", "mkl_rt*.dll", "*mpi*.dll",
                "Irrlicht*.dll", "tbb*.dll", "libiomp*.dll", "vsg*.dll", "_core*.pyd"):
    for d in (lib, pkg):
        names += glob.glob(os.path.join(d, pattern))
for name in sorted(set(names)):
    code = GUARD + "ctypes.WinDLL(r'%s'); print('ok')" % name
    try:
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
        print("%-40s exit=%s %s" % (os.path.basename(name), r.returncode, (r.stdout + r.stderr).strip()[-160:]), flush=True)
    except subprocess.TimeoutExpired:
        print("%-40s HANG (60 s)" % os.path.basename(name), flush=True)
code = GUARD + "import faulthandler, sys; faulthandler.dump_traceback_later(60, exit=False); import pychrono; print('imported')"
try:
    r = subprocess.run([sys.executable, "-I", "-v", "-c", code], capture_output=True, text=True, timeout=120)
    print("import pychrono exit", r.returncode, "\n" + "\n".join((r.stdout + r.stderr).splitlines()[-40:]), flush=True)
except subprocess.TimeoutExpired as hung:
    text = (hung.stdout or b"") + (hung.stderr or b"")
    text = text.decode("utf-8", "replace") if isinstance(text, bytes) else text
    print("import pychrono HANG (120 s); last lines:\n" + "\n".join(text.splitlines()[-40:]), flush=True)
