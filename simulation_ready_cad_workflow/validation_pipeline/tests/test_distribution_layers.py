"""The three parts of a release keep to their import rules (open_source/funcadbench/common/manifest.toml).

    core         imports no other part at module level; inside a function, only where the spec lists the file
    benchmark    imports the core only
    harness      reaches the benchmark only inside a function, where the spec lists the file
    experiments, legacy   in no release, so nothing of a release imports them
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "open_source/funcadbench/common"
TESTS = "simulation_ready_cad_workflow/validation_pipeline/tests/"


@unittest.skipUnless((SPEC / "manifest.toml").is_file() and (ROOT / ".git").exists(),
                     "The layer spec belongs to the development tree")
class DistributionLayers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        loaded = importlib.util.spec_from_file_location("export_open_source", ROOT / "tools/export_open_source.py")
        cls.exporter = importlib.util.module_from_spec(loaded)
        loaded.loader.exec_module(cls.exporter)
        exporter = cls.exporter
        cls.manifest, _, _ = exporter.load_spec(SPEC)
        include = [exporter._glob(pattern) for pattern in cls.manifest["export"]["include"]]
        exclude = [exporter._glob(pattern) for pattern in cls.manifest["export"]["exclude"] + cls.manifest["tests"]["exclude"]]
        layer = exporter.layer_of(cls.manifest)
        cls.layer = {path: layer(path) or "core" for path in exporter.tracked_files()
                     if exporter._matches(path, include) and not exporter._matches(path, exclude)}
        cls.edges = []      # (file, its layer, imported file, that layer, at module level)
        for path, own in cls.layer.items():
            if not path.endswith(".py") or path.startswith(TESTS) or "/tests/" in path:
                continue
            for name, top in exporter._imports(path, (ROOT / path).read_text(encoding="utf-8-sig")):
                target = cls.file_of(name)
                if target is not None and cls.layer[target] != own:
                    cls.edges.append((path, own, target, cls.layer[target], top))

    @classmethod
    def file_of(cls, name):
        """The exported file a `package.module` or `package:name` import means, or None."""
        base, _, attribute = name.partition(":")
        for module in ([base + "." + attribute] if attribute else []) + [base]:
            stem = module.replace(".", "/")
            for candidate in (stem + ".py", stem + "/__init__.py"):
                if candidate in cls.layer:
                    return candidate
        return None

    def test_every_layer_has_files_and_the_spec_names_real_ones(self):
        counts = {name: sum(1 for value in self.layer.values() if value == name)
                  for name in ("core", "benchmark", "harness", "experiments", "legacy")}
        self.assertTrue(all(counts.values()), counts)
        for name in ("core_reaches_harness_in", "benchmark_reached_in"):
            for path in self.manifest["review"][name]:
                self.assertIn(path, self.layer, f"{name} names a file that is not exported")

    def test_the_core_imports_no_other_part_at_module_level(self):
        found = sorted({f"{path} imports {target}" for path, own, target, other, top in self.edges
                        if own == "core" and top})
        self.assertEqual(found, [], "A core module that needs the Harness or the benchmark to load is not core")

    def test_the_core_reaches_the_harness_only_in_the_functions_that_were_read(self):
        reviewed = set(self.manifest["review"]["core_reaches_harness_in"])
        found = sorted({path for path, own, target, other, top in self.edges if own == "core" and other == "harness"})
        self.assertEqual(sorted(set(found) - reviewed), [],
                         "Read the function: if evaluating a design could call it, the imported module is core")
        self.assertEqual(sorted(reviewed - set(found)), [], "Listed files that no longer import the Harness")

    def test_no_release_imports_what_is_in_no_release(self):
        unreleased = ("experiments", "legacy")
        found = sorted({f"{path} imports {target}" for path, own, target, other, top in self.edges
                        if own not in unreleased and other in unreleased})
        self.assertEqual(found, [], "Released code must not import, even inside a function, what no release holds")

    def test_the_benchmark_needs_the_core_only(self):
        found = sorted({f"{path} imports {target}" for path, own, target, other, top in self.edges
                        if own == "benchmark" and other == "harness"})
        self.assertEqual(found, [], "The evaluation of a submission must not need the Harness")

    def test_the_benchmark_is_reached_only_inside_functions_of_the_listed_files(self):
        reached = [(path, top) for path, own, target, other, top in self.edges if own != "benchmark" and other == "benchmark"]
        self.assertEqual(sorted({path for path, top in reached if top}), [],
                         "The Harness and the core must load without the benchmark")
        self.assertEqual(sorted({path for path, top in reached}), sorted(self.manifest["review"]["benchmark_reached_in"]))


class ExporterSpecs(unittest.TestCase):
    """What the exporter does with a spec that extends another and leaves layers out."""

    def setUp(self):
        import tempfile
        if not (ROOT / "tools/export_open_source.py").is_file():
            self.skipTest("The exporter belongs to the development tree")
        loaded = importlib.util.spec_from_file_location("export_open_source", ROOT / "tools/export_open_source.py")
        self.exporter = importlib.util.module_from_spec(loaded)
        loaded.loader.exec_module(self.exporter)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def spec(self, name, text, overlay=()):
        directory = self.root / name
        (directory / "overlay").mkdir(parents=True)
        (directory / "manifest.toml").write_text(text, encoding="utf-8")
        for path in overlay:
            (directory / "overlay" / path).parent.mkdir(parents=True, exist_ok=True)
            (directory / "overlay" / path).write_text(name, encoding="utf-8")
        return directory

    def test_a_spec_adds_to_the_one_it_extends(self):
        self.spec("base", '[export]\ninclude = ["a/**"]\nexclude = ["a/x"]\n[translate]\ntable = "t.json"\n'
                          '[leak_scan]\nmax_file_bytes = 5\n[leak_scan.patterns]\none = "1"\n', ["README.md"])
        child = self.spec("child", 'extends = "../base"\n[export]\ninclude = ["b/**"]\nwithout = ["second"]\n'
                                   '[layers]\nfirst = ["b/keep.py"]\nsecond = ["b/**"]\n'
                                   '[leak_scan]\nmax_file_bytes = 9\n[leak_scan.patterns]\ntwo = "2"\n', ["README.md"])
        manifest, overlays, table_home = self.exporter.load_spec(child)
        self.assertEqual(manifest["export"], {"include": ["a/**", "b/**"], "exclude": ["a/x"], "without": ["second"]})
        self.assertEqual(manifest["leak_scan"], {"max_file_bytes": 9, "patterns": {"one": "1", "two": "2"}})
        self.assertEqual([path.parent.name for path in overlays], ["base", "child"])   # the child's files win
        self.assertEqual(table_home.name, "base")
        self.assertNotIn("extends", manifest)
        layer = self.exporter.layer_of(manifest)
        self.assertEqual([layer(path) for path in ("b/keep.py", "b/other.py", "a/file.py")], ["first", "second", None])

    def test_export_provenance_languages_and_replacements(self):
        source = self.root / "source"
        source.mkdir()
        out = self.root / "out"
        self.root = source
        han = chr(0x5B57)
        public = "public.md"
        note = "note.md"
        base = self.spec("base", """
[export]
include = []
exclude = []
root_files = ["shared/environment-cad-windows.yml"]
[scrub]
rules = [["PUBLIC_URL", "https://publisher.example/project"]]
[layers]
legacy = ["wrapper", "Dockerfile"]
[imports]
allowed_absent = []
[tests]
exclude = []
[translate]
table = "table.json"
[leak_scan]
max_file_bytes = 2048
public_identity_tokens = ["PUBLIC_URL"]
[leak_scan.patterns]
identity = "publisher|private-author"
chinese = '""" + han + """'
internal = "private-marker"
""", ["wrapper", "Dockerfile", note])
        (base / "overlay" / note).write_text(han, encoding="utf-8")
        (base / "table.json").write_text(json.dumps({han: "character"}), encoding="utf-8")
        shared = source / "shared"
        shared.mkdir()
        (shared / "environment-cad-windows.yml").write_text("name: cad", encoding="utf-8")
        child = self.spec("child", """
extends = "../base"
[export]
without = ["legacy"]
overlay_replacements = ["wrapper"]
[translate]
keep = ["public*.md"]
""", ["wrapper", public])
        kept = child / "overlay" / public
        kept.write_text(han + " PUBLIC_URL", encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=source, check=True)
        subprocess.run(["git", "add", "."], cwd=source, check=True)
        subprocess.run(["git", "-c", "user.name=base", "-c", "user.email=base@local", "commit", "-qm", "base"],
                       cwd=source, check=True)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()

        with patch.object(self.exporter, "ROOT", source):
            files, _, imports, hits = self.exporter.export(out, spec=child)
            self.assertEqual((imports, hits), ({}, []))
            self.assertIn(".export.json", files)
            self.assertEqual(json.loads((out / ".export.json").read_text()),
                             {"source_commit": head, "spec": "child", "dirty": False})
            self.assertEqual((out / public).read_text(encoding="utf-8"), han + " https://publisher.example/project")
            self.assertEqual((out / note).read_text(encoding="utf-8"), "character")
            self.assertEqual((out / "wrapper").read_text(), "child")
            self.assertFalse((out / "Dockerfile").exists())
            self.assertEqual((out / "environment-cad-windows.yml").read_text(), "name: cad")

            kept.write_text(han + " PUBLIC_URL private-author private-marker", encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "Commit or stash"):
                self.exporter.export(out, spec=child)
            _, _, _, hits = self.exporter.export(out, allow_dirty=True, spec=child)
            self.assertCountEqual(hits, [(public, 1, "internal", "private-marker"), (public, 1, "identity", "private-author")])
            self.assertIs(json.loads((out / ".export.json").read_text())["dirty"], True)

    def test_the_release_specs_leave_out_what_their_names_say(self):
        if not (SPEC / "manifest.toml").is_file():
            self.skipTest("The layer spec belongs to the development tree")
        left_out = {name: self.exporter.load_spec(SPEC.parent / name)[0]["export"]["without"]
                    for name in ("core", "benchmark", "harness")}
        unreleased = ["experiments", "legacy"]
        self.assertEqual(left_out, {"core": ["benchmark", "harness"] + unreleased, "benchmark": ["harness"] + unreleased,
                                    "harness": ["benchmark"] + unreleased})


if __name__ == "__main__":
    unittest.main()
