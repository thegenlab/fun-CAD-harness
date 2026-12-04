"""No-model checks of the author tool policy and read-only SDK marker."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ..benchmark_sandbox import visual_policy as policy


class NoVisualToolGuardTests(unittest.TestCase):
    def test_python_option_operands_and_command_prefix_flags_keep_execution_checks(self):
        import shlex
        for prefix in (
            'python -W ignore', 'python -X utf8', 'python -Wignore -Xutf8',
            'python -uW ignore -qX utf8', 'python -uWignore -qXutf8',
            'python --check-hash-based-pycs always',
            'python --check-hash-based-pycs=always -W ignore -X dev',
            'command python -v', 'command -p python -V', 'command -- python -W ignore',
        ):
            with self.subTest(prefix=prefix):
                self.assertEqual('visual_library', policy.check_tool('Bash', {'command': prefix + " -c 'from PIL import Image'"}))
                self.assertIsNone(policy.check_tool('Bash', {'command': prefix + " -c 'import math; print(math.pi)'"}))
        for source, expected in (('from PIL import Image', 'visual_library'), ('import math; print(math.pi)', None)):
            with self.subTest(source=source):
                for flag in ('-c', '-uc'):
                    self.assertEqual(expected, policy.check_tool('Bash', {'command': 'python ' + shlex.quote(flag + source)}))
        for command in ('command -v python', 'command -V python', 'command -pV python', 'command -p -v python'):
            with self.subTest(command=command):
                self.assertIsNone(policy.check_tool('Bash', {'command': command}))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'visual.py').write_text('from PIL import Image\n')
            (root / 'numeric.py').write_text('import math\nprint(math.pi)\n')
            for flags in ('-W ignore -X utf8', '--check-hash-based-pycs never --', '-Xdev -Wignore'):
                with self.subTest(flags=flags):
                    self.assertEqual('visual_library', policy.check_tool('Bash', {'command': 'python ' + flags + ' visual.py'}, root))
                    self.assertIsNone(policy.check_tool('Bash', {'command': 'python ' + flags + ' numeric.py'}, root))
            self.assertEqual('visual_library', policy.check_tool('Bash', {'command': 'python -Wignore -mvisual'}, root))
            self.assertIsNone(policy.check_tool('Bash', {'command': 'python -Xutf8 -mnumeric'}, root))

    def test_time_and_sourced_scripts_keep_actual_visual_checks(self):
        for prefix in ('time', 'time -p', '/usr/bin/time -f elapsed -o timing.log'):
            with self.subTest(prefix=prefix):
                self.assertEqual('visual_library', policy.check_tool('Bash', {'command': prefix + " python -c 'from PIL import Image'"}))
                self.assertIsNone(policy.check_tool('Bash', {'command': prefix + " python -c 'import math; print(math.pi)'"}))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'visual.sh').write_text("python -c 'import matplotlib.pyplot as plt; plt.show()'\n")
            (root / 'numeric.sh').write_text("python -c 'import math; print(math.pi)'\n")
            for prefix in ('source', '.', 'time source', 'bash -c'):
                import shlex
                bad = prefix + ' ' + (shlex.quote('source ./visual.sh') if prefix == 'bash -c' else './visual.sh')
                good = prefix + ' ' + (shlex.quote('source ./numeric.sh') if prefix == 'bash -c' else './numeric.sh')
                with self.subTest(prefix=prefix):
                    self.assertEqual('visual_library', policy.check_tool('Bash', {'command': bad}, root))
                    self.assertIsNone(policy.check_tool('Bash', {'command': good}, root))

    def test_find_content_execution_keeps_its_visual_filename_selector(self):
        for command in ("find . -name '*.png' -exec cat {} \\;",
                        "find . -name '*.png' -exec cat {} +",
                        "find . -iname '*.JPG' -execdir cat {} \\;"):
            with self.subTest(command=command):
                self.assertEqual('visual_artifact_access', policy.check_tool('Bash', {'command': command}))
        for command in ("find . -name '*.png'", "find . -name '*.json' -exec cat {} \\;",
                        "find . -name '*.step' -execdir cat {} +"):
            with self.subTest(command=command):
                self.assertIsNone(policy.check_tool('Bash', {'command': command}))

    def test_python_visual_paths_with_spaces_are_not_prose(self):
        for source in (
            'from pathlib import Path; Path("preview 1.png").read_bytes()',
            'from pathlib import Path; Path("rendered views/front.png").read_bytes()',
            'open("preview 1.png", "rb").read()',
            'from pathlib import Path; print(Path("preview 1.png").read_bytes())',
            'filename = "preview 1.png"; open(filename, "rb").read()',
        ):
            with self.subTest(source=source):
                import shlex
                self.assertEqual('visual_artifact_access', policy.check_tool('Bash', {'command': 'python -c ' + shlex.quote(source)}))
        for source in (
            'from pathlib import Path; Path("DELIVERY.md").write_text("No preview.png")',
            'print("There is no preview.png")',
        ):
            with self.subTest(source=source):
                import shlex
                self.assertIsNone(policy.check_tool('Bash', {'command': 'python -c ' + shlex.quote(source)}))

    def test_shell_wrappers_control_flow_and_shell_stdin_keep_visual_checks(self):
        for command in (
            "timeout 30 python -c 'import matplotlib.pyplot as plt; plt.show()'",
            "timeout --kill-after 2s --signal TERM 30s python -c 'from PIL import Image'",
            "if true; then python -c 'from PIL import Image'; fi",
            "while false; do python -c 'from PIL import Image'; done",
            "bash <<'SH'\npython -c 'import matplotlib.pyplot as plt; plt.show()'\nSH",
            "timeout 30 bash <<'SH'\npython -c 'from PIL import Image'\nSH",
        ):
            with self.subTest(command=command):
                self.assertEqual('visual_library', policy.check_tool('Bash', {'command': command}))
        for command in (
            "timeout 30 python -c 'import json; print(3.25)'",
            "timeout --kill-after 2s --signal TERM 30s python -c 'import math; print(math.pi)'",
            "if true; then python -c 'import math; print(math.pi)'; fi",
            "while false; do python -c 'import json; print(3.25)'; done",
            "bash <<'SH'\npython -c 'import json; print(3.25)'\nSH",
            "timeout 30 bash <<'SH'\npython -c 'import math; print(math.pi)'\nSH",
            "cat > DELIVERY.md <<'MD'\nVisual preview and display are unavailable.\nMD",
        ):
            with self.subTest(command=command):
                self.assertIsNone(policy.check_tool('Bash', {'command': command}))

    def test_recorded_ablation_source_and_document_words_are_not_commands(self):
        for source in (
            "cat > /work/design/model.py <<'PY'\n\"\"\"Captured-shaft manual display turntable.\"\"\"\nfrom math import pi\n# This is flexible display geometry.\nprint(pi)\nPY",
            "cat > /work/design/parameters.md <<'MD'\nThe single-revolution display has a batch limit.\nVisual preview is disabled.\nMD",
            "cat > /work/design/DELIVERY.md <<'MD'\nNo render or preview is available.\nInspect STEP geometry numerically.\nMD",
            "*** Begin Patch\n*** Add File: /work/model.py\n+\"\"\"A display turntable.\"\"\"\n+import math\n+print(math.pi)\n*** Add File: /work/README.md\n+Visual preview is disabled.\n*** End Patch",
        ):
            tool = 'apply_patch' if source.startswith('***') else 'Bash'
            with self.subTest(source=source):
                self.assertIsNone(policy.check_tool(tool, {'command': source}))

    def test_recorded_interpreter_path_queries_and_metadata_listing_are_allowed(self):
        for source in ('ls -l /usr/bin/cad-python', 'cat /usr/bin/cad-python',
                       'command -v python3', 'date -u && command -v python3 && ls -l /usr/bin/cad-python',
                       'ls -la /work/design /work/images', 'ls /work/preview.png',
                       'echo display preview render', "python -c 'print(\"display preview\")'",
                       "python -c 'from pathlib import Path; Path(\"DELIVERY.md\").write_text(\"No preview.png was produced.\")'"):
            with self.subTest(source=source):
                self.assertIsNone(policy.check_tool('Bash', {'command': source}))
        self.assertIsNone(policy.check_tool('write_stdin', {'session_id': 5, 'chars': ''}))
        self.assertEqual('uninspected_interactive_input', policy.check_tool('write_stdin', {'session_id': 5, 'chars': 'render scene.json\n'}))

    def test_real_visual_operations_stay_blocked_at_execution_positions(self):
        for source in ('display model.png', 'echo ready; blender -b model.blend',
                       'env MODE=test blender -b model.blend', "sh -c 'display model.png'",
                       'echo data > preview.png', "find . -exec cat preview.png \\;",
                       "echo 'from PIL import Image' | python -",
                       "python -c 'from simulation_ready_cad_workflow.validation_pipeline.slim_harness.evidence import render_views; render_views({}, \"out.png\")'",
                       "python - <<'PY'\nimport subprocess\nsubprocess.run(['blender', '-b', 'model.blend'])\nPY",
                       "PYTHONPATH=/reference/sdk cad-python /reference/harness-cli.py --context /reference/context.json preview scene.json"):
            with self.subTest(source=source):
                self.assertIsNotNone(policy.check_tool('Bash', {'command': source}))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'model.py').write_text('"""A display turntable; visual preview is unavailable."""\nimport math\nprint(math.pi)\n')
            self.assertIsNone(policy.check_tool('Bash', {'command': 'python model.py'}, root))
            (root/'model.py').write_text('from PIL import Image\n')
            self.assertEqual('visual_library', policy.check_tool('Bash', {'command': 'python model.py'}, root))

    def test_view_and_render_commands_rejected_before_execution(self):
        for tool, value in (
            ("view_image", {"path": "model.png"}),
            ("Bash", {"command": "python -c 'import matplotlib.pyplot as plt; plt.plot([1]); plt.show()'"}),
            ("exec_command", {"cmd": "cad-python -m harness preview scene.json"}),
            ("Bash", {"command": "blender -b assembly.blend -f 1"}),
            ("Read", {"file_path": "preview.html"}),
            ("Bash", {"command": "cat replay.gltf"}),
            ("Bash", {"command": "python -c 'from PIL import Image'"}),
            ("write_stdin", {"chars": "print(1)"}),
            ("Bash", {"command": "python -i"}),
        ):
            with self.subTest(tool=tool, value=value):
                self.assertIsNotNone(policy.check_tool(tool, value))

    def test_regular_text_geometry_and_numeric_physics_are_not_denied(self):
        for command in (
            "cat scene.json", "cad-python -m harness check scene.json",
            "cad-python -m harness simulate scene.json --test travel",
            "python -c 'import build123d; import numpy; print(2 * 3)'",
            "cat assembly.step", "cat body.stl", "cat physical.trace.json",
        ):
            with self.subTest(command=command):
                self.assertIsNone(policy.check_tool("Bash", {"command": command}))

    def test_script_and_local_import_visuals_are_inspected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'model.py').write_text('import geometry\n',encoding='utf-8')
            (root/'geometry.py').write_text('from PIL import Image\n',encoding='utf-8')
            self.assertEqual('visual_library',policy.check_tool('Bash',{'command':'python model.py'},root))
            (root/'geometry.py').write_text('import math\nprint(math.pi)\n',encoding='utf-8')
            self.assertIsNone(policy.check_tool('Bash',{'command':'python model.py'},root))

    def test_filename_listing_excluding_images_is_not_an_image_read(self):
        import shlex
        for command in (
            "pwd && rg --files -g '!*.step' -g '!*.png' -g '!*.jpg' . | head -80",
            "rg --files --glob='!*.png' --iglob '!*.JPG' .",
            "rg --files -g'!*.png' .",
        ):
            with self.subTest(command=command):
                self.assertIsNone(policy.check_tool('Bash', {'command': command}))
        for command in (
            "rg --files -g '!*.png' . && cat preview.png",
            "rg --files -g '!*.png' preview.jpg",
            "rg --files -g '*.png' .",
            "cat '!picture.png'",
            "rg --files -g '!*.png' . | python -c 'from PIL import Image'",
        ):
            with self.subTest(command=command):
                self.assertIsNotNone(policy.check_tool('Bash', {'command': command}))
        for source in ("rg --files -g '!*.png' .", "pwd && rg --files -g '!*.png' -g '!*.jpg' . | head -80"):
            wrapped = 'bash -lc ' + shlex.quote(source)
            for command in (wrapped, 'sh -c ' + shlex.quote(wrapped), ['bash', '-lc', source]):
                with self.subTest(command=command):
                    self.assertIsNone(policy.check_tool('Bash', {'command': command}))
        for source in ("rg --files -g '!*.png' . && cat preview.png", "rg --files -g '!*.png' . | python -c 'from PIL import Image'"):
            self.assertIsNotNone(policy.check_tool('Bash', {'command': 'bash -lc ' + shlex.quote(source)}))

    def test_immutable_marker_overrules_cooperative_full_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker=Path(tmp)/'author-visual-policy.json'
            with patch.object(policy,'MARKER',marker):
                self.assertEqual('full',policy.effective_policy('full'))
                marker.write_text(json.dumps({'schema_version':1,'author_visual_policy':policy.WORKER_NO_VISUALS}))
                self.assertEqual(policy.WORKER_NO_VISUALS,policy.effective_policy('full'))
                from ..slim_harness.evidence import render_views, _render_views, export_replay
                for invoke in (lambda:render_views({},Path(tmp)/'out.png'),
                               lambda:_render_views({},Path(tmp)/'out.png'),
                               lambda:export_replay({}, {}, Path(tmp)/'replay')):
                    with self.assertRaises(policy.VisualAccessDisabled):invoke()
                self.assertFalse((Path(tmp)/'out.png').exists())
                self.assertFalse((Path(tmp)/'replay').exists())
                marker.write_text('{broken')
                with self.assertRaises(ValueError):policy.runtime_policy()

    def test_redaction_retains_numbers_but_removes_visual_payloads(self):
        before={'model':'mesh.glb','tests':[{'distance':.25,'trace_file':'physical.trace.json'}],
                'summary':'Read [picture](work/view.png) then data:image/png;base64,ABC',
                'evidence_paths':['report.json','view.png'],'html':'<svg><path/></svg>'}
        after=policy.redact_history(before)
        self.assertNotIn('model',after)
        self.assertEqual(before['tests'],after['tests'])
        self.assertEqual(['report.json'],after['evidence_paths'])
        self.assertNotIn('view.png',after['summary'])
        self.assertNotIn('ABC',after['summary'])
        self.assertNotIn('<svg',after['html'])

    def test_output_text_reference_is_not_fabricated_as_render_attempt(self):
        from ..benchmark_sandbox.formal_worker import _visual_output_audit
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'notes.md'
            p.write_text('No preview.png was generated. Peak torque is 3.25 Nm.',encoding='utf-8')
            self.assertFalse(_visual_output_audit(tmp)['publication_blocked'])
            p.write_text('data:image/png;base64,ACTUAL_PIXELS',encoding='utf-8')
            self.assertTrue(_visual_output_audit(tmp)['publication_blocked'])

    def test_native_guard_public_receipt_retains_only_counts_and_scope(self):
        from ..benchmark_sandbox.formal_worker import _public_receipt
        public=_public_receipt({'native_visual_guard':{'scope':'native_pretool_maintained_interfaces',
            'native_hook_calls_observed':3,'blocked_calls':1,'native_capability_verified':True,
            'events':[{'command':'private command'}],'private_home':'/private/account'}})
        self.assertEqual(public['native_visual_guard']['blocked_calls'],1)
        self.assertNotIn('private',str(public['native_visual_guard']))

    def test_shell_heredoc_render_imports_are_checked_without_blocking_numeric_stdin(self):
        for delimiter in ("PY", "'PY'", '\"PY\"'):
            command="python - <<"+delimiter+"\nimport matplotlib.pyplot as plt\nplt.plot([1,2])\nplt.show()\nPY"
            self.assertEqual('visual_library',policy.check_tool('exec_command',{'cmd':command}))
        command="python - <<'PY'\nimport math\nprint(math.sqrt(4))\nPY"
        self.assertIsNone(policy.check_tool('exec_command',{'cmd':command}))

    def test_declared_cad_and_chrono_interpreters_cannot_open_interactive_sessions(self):
        for interpreter in ('/usr/bin/cad-python','/usr/bin/chrono-python','python3.12'):
            for suffix in ('', ' -i', ' -q -i', ' -qi', ' -q', ' -', ' --', ' -- -'):
                self.assertEqual('uninspected_interactive_input', policy.check_tool('Bash',{'command':interpreter+suffix}))
            self.assertIsNone(policy.check_tool('Bash',{'command':interpreter+' -I model.py'}))

    def test_nested_shell_wrappers_retain_visual_and_interactive_restrictions(self):
        import shlex
        for source in ('cad-python -i', 'chrono-python -i',
                       "python - <<'PY'\nimport matplotlib.pyplot as plt\nplt.plot([1,2])\nplt.show()\nPY"):
            wrapped='bash -lc '+shlex.quote(source)
            self.assertIsNotNone(policy.check_tool('Bash',{'command':wrapped}))
            self.assertIsNotNone(policy.check_tool('Bash',{'command':['bash','-lc',source]}))
            self.assertIsNotNone(policy.check_tool('Bash',{'command':'sh -c '+shlex.quote(wrapped)}))
        self.assertIsNone(policy.check_tool('Bash',{'command':'bash -lc '+shlex.quote("python -c 'print(3.25)'")}))

    def test_shell_cwd_and_heredoc_script_files_preserve_effective_workdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);sub=root/'sub';sub.mkdir()
            (sub/'model.py').write_text('import matplotlib.pyplot as plt\nplt.show()\n',encoding='utf-8')
            for command in ("cd sub && bash -lc 'python model.py'", "bash -lc \"cd sub && sh -c 'python model.py'\"", "cd sub && python model.py"):
                self.assertIsNotNone(policy.check_tool('Bash',{'command':command},root))
            self.assertEqual('visual_library', policy.check_tool('Bash', {'command': "cd sub && bash <<'SH'\npython model.py\nSH"}, root))
            self.assertEqual('visual_library', policy.check_tool('Bash', {'command': "bash <<'SH'\npython model.py\nSH", 'workdir': str(sub)}, root))
            (sub/'numeric.py').write_text('import math\nprint(math.pi)\n',encoding='utf-8')
            self.assertIsNone(policy.check_tool('Bash',{'command':"cd sub && bash -lc 'python numeric.py'"},root))
            (sub/'build.sh').write_text("python - <<'PY'\nimport matplotlib.pyplot as plt\nplt.show()\nPY\n",encoding='utf-8')
            self.assertIsNotNone(policy.check_tool('Bash',{'command':'sh sub/build.sh'},root))

    def test_shell_script_uses_callers_workdir_not_script_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);sub=root/'sub';sub.mkdir()
            (sub/'build.sh').write_text('python model.py\n',encoding='utf-8')
            (root/'model.py').write_text('import matplotlib.pyplot as plt\nplt.show()\n',encoding='utf-8')
            (sub/'model.py').write_text('print(3.25)\n',encoding='utf-8')
            self.assertEqual('visual_library',policy.check_tool('Bash',{'command':'sh sub/build.sh'},root))
            (root/'model.py').write_text('print(3.25)\n',encoding='utf-8')
            (sub/'model.py').write_text('import matplotlib.pyplot as plt\nplt.show()\n',encoding='utf-8')
            self.assertIsNone(policy.check_tool('Bash',{'command':'sh sub/build.sh'},root))
            self.assertEqual('visual_library',policy.check_tool('Bash',{'command':'cd sub && sh build.sh'},root))


if __name__=='__main__':unittest.main()
