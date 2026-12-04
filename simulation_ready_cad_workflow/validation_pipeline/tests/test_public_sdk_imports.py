"""The public SDK a sandboxed program imports holds every module its own code imports."""
from pathlib import Path
import re
import tempfile
import unittest

from ..benchmark_sandbox.formal_worker import CODE_ROOT, stage_public_sdk

# `from ..name import` and `from .. import name, other` inside a package of validation_pipeline.
PARENT_IMPORT = re.compile(r"^\s*from \.\.(\w+)? import \(?([\w, ]+)", re.M)


class PublicSdkImports(unittest.TestCase):
    def test_a_staged_package_finds_every_top_level_module_it_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            stage_public_sdk(CODE_ROOT, Path(directory))
            pipeline = Path(directory) / "simulation_ready_cad_workflow/validation_pipeline"
            missing = set()
            for source in pipeline.glob("*/**/*.py"):
                if source.parent != pipeline / source.relative_to(pipeline).parts[0]:
                    continue   # one level below validation_pipeline: `..` is validation_pipeline itself
                for module, names in PARENT_IMPORT.findall(source.read_text(encoding="utf-8", errors="replace")):
                    for name in [module] if module else [part.strip() for part in names.split(",")]:
                        if (CODE_ROOT / "simulation_ready_cad_workflow/validation_pipeline" / (name + ".py")).is_file() \
                                and not (pipeline / (name + ".py")).is_file():
                            missing.add(f"{name}.py (imported by {source.relative_to(pipeline)})")
        # A module left out fails only when the program reaches the import inside the sandbox, as
        # snapshot_paths.py did for author tools reading a trace stored beside its run.
        self.assertEqual(sorted(missing), [])


if __name__ == "__main__":
    unittest.main()
