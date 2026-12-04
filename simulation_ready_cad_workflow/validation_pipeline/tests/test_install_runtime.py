"""The sandbox-runtime build recipe refers to files that exist; the build itself needs the network."""
import unittest

from ..benchmark_sandbox import install_runtime


class RecipeTests(unittest.TestCase):
    def test_every_patch_and_module_of_the_recipe_is_in_the_repository(self):
        present = {path.name for path in install_runtime.UPSTREAM.iterdir()}
        self.assertEqual({name + ".patch" for name in install_runtime.PATCHES},
                         {name for name in present if name.endswith(".patch")})
        for name in (*install_runtime.MODULES, "package.json", "package-lock.json"):
            self.assertIn(name, present)

    def test_a_tunnel_to_a_model_host_that_is_not_tls_is_refused_and_the_launcher_requires_that(self):
        patched = (install_runtime.UPSTREAM / "model-connect-tls.patch").read_text(encoding="utf-8")
        self.assertIn("+                if (isModelHost(hostname)) {", patched)
        self.assertIn("+                    socket.destroy();", patched)
        self.assertIn(("dist/sandbox/http-proxy.js", "strict-model-connect-tls-v1"), install_runtime.MARKERS)
        # It edits the lines tls-parent-proxy leaves behind in the same file.
        self.assertLess(install_runtime.PATCHES.index("tls-parent-proxy"), install_runtime.PATCHES.index("model-connect-tls"))
        import inspect
        from ..benchmark_sandbox import srt
        self.assertIn("strict-model-connect-tls-v1", inspect.getsource(srt._upstream_paths))

    def test_the_pin_matches_the_launcher(self):
        from ..benchmark_sandbox import srt
        self.assertEqual(install_runtime.SRT_VERSION, srt.SRT_VERSION)


class DatagramWrapperTests(unittest.TestCase):
    def test_the_stored_filters_are_the_pinned_ones(self):
        filters = install_runtime.dgram_filters()
        self.assertEqual({arch: len(data) for arch, data in filters.items()}, {"x86_64": 296, "aarch64": 280})
        header = install_runtime.filter_header(filters)
        import hashlib
        import json
        pins = json.loads((install_runtime.DGRAM / "source-pins.json").read_text())["recorded_build"]["wrappers"]
        self.assertEqual(hashlib.sha256(header.encode()).hexdigest(),
                         next(row["header_sha256"] for row in pins if row["variant"] == "candidate"))

    def test_a_source_that_is_not_the_pinned_one_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "differs from the pinned source"):
            install_runtime.wrapper_source(fetch=lambda url: b"int main(void) { return 0; }")

    def test_the_wrapper_is_compiled_into_the_package_once_and_the_stock_one_kept(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "srt"
            wrapper = package / install_runtime.WRAPPER
            wrapper.parent.mkdir(parents=True)
            wrapper.write_bytes(b"stock wrapper")
            compiler = Path(directory) / "cc"       # stands in for a C compiler: embeds the header's bytes
            compiler.write_text("#!/usr/bin/env python3\nimport re, sys\nfrom pathlib import Path\n"
                                "args = sys.argv[1:]\nout = Path(args[args.index('-o') + 1])\n"
                                "header = (Path(args[args.index('-I') + 1]) / 'unix-block-bpf.h').read_text().split('#elif')[0]\n"
                                "out.write_bytes(b'\\x7fELF\\x02\\x01' + bytes(int(x, 16) for x in re.findall(r'0x([0-9a-f]{2})', header)))\n")
            compiler.chmod(0o755)
            self.assertFalse(install_runtime.has_dgram_filter(package))
            with patch.object(install_runtime, "wrapper_source", return_value=b"/* pinned source */"):
                digest = install_runtime.build_dgram_wrapper(package, cc=str(compiler))
            self.assertTrue(install_runtime.has_dgram_filter(package))
            self.assertEqual((package / "vendor/seccomp/x64/apply-seccomp.stock").read_bytes(), b"stock wrapper")
            with patch.object(install_runtime, "wrapper_source", side_effect=AssertionError("built twice")):
                self.assertEqual(install_runtime.build_dgram_wrapper(package, cc=str(compiler)), digest)


if __name__ == "__main__":
    unittest.main()
