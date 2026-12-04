import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ..benchmark_sandbox.visual_policy import (
    FULL, WORKER_NO_VISUALS, VisualAccessDisabled, check_tool, deny, effective_policy,
    is_visual_artifact, redact_history, validate,
)


class VisualPolicyTests(unittest.TestCase):
    def test_policy_names_and_history_redaction(self):
        self.assertEqual(validate(WORKER_NO_VISUALS), WORKER_NO_VISUALS)
        self.assertEqual(validate(None), FULL)
        value = redact_history({'status': 'x', 'images': ['a.png'], 'preview_path': 'a.png',
                                'evidence_paths': ['keep.json', 'a.glb'], 'tests': [{'passed': True}]})
        self.assertEqual(value, {'status': 'x', 'evidence_paths': ['keep.json'], 'tests': [{'passed': True}]})

    def test_supported_visual_operation_is_denied_and_only_metadata_is_logged(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'visual-policy.jsonl'
            with self.assertRaises(VisualAccessDisabled):
                deny('preview', log)
            row = json.loads(log.read_text(encoding='utf-8').strip())
            self.assertEqual(row, {'command': 'preview', 'reason': 'worker visual feedback is disabled for this author turn'})

    def test_author_tool_preview_is_denied_before_render(self):
        from ..slim_harness.author_tools import run_tool
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'model.py'
            source.write_text('def build():\n    return None\n', encoding='utf-8')
            with self.assertRaises(VisualAccessDisabled):
                run_tool('preview', source, workspace=root,
                         visual_policy=WORKER_NO_VISUALS,
                         visual_policy_log=root / 'events.jsonl')

    def test_numeric_feedback_and_physics_artifacts_survive_redaction(self):
        original = {'motion_trace': {'time_s': [0, 0.1], 'positions': [[0, 1, 2]],
                                     'forces': [3.25]},
                    'evidence_paths': ['motion.jsonl', 'model.step', 'mesh.stl', 'chart.pdf', 'viewer.html'],
                    'feedback': 'Peak force is 3.25 N and displacement is 2 mm.'}
        filtered = redact_history(original)
        self.assertEqual(filtered['motion_trace'], original['motion_trace'])
        self.assertEqual(filtered['feedback'], original['feedback'])
        self.assertEqual(filtered['evidence_paths'], ['motion.jsonl', 'model.step', 'mesh.stl'])
        for name in ('model.step', 'mesh.stl', 'mesh.obj', 'mesh.ply', 'motion.csv', 'motion.jsonl'):
            self.assertFalse(is_visual_artifact(name))
        for name in ('image.PNG', 'chart.pdf', 'viewer.html', 'motion.glb', 'replay.mp4'):
            self.assertTrue(is_visual_artifact(name))

    def test_redaction_removes_inline_visuals_without_truncating_later_feedback(self):
        source = ('Displacement is 2 mm. <img src="data:image/png;base64,PIXELS" /> '
                  'Torque is 3.25 Nm. <svg><path d="M0 0"/></svg> Final error is 0.1 mm.')
        filtered = redact_history(source)
        self.assertNotIn('PIXELS', filtered)
        self.assertNotIn('<svg', filtered)
        self.assertIn('Displacement is 2 mm.', filtered)
        self.assertIn('Torque is 3.25 Nm.', filtered)
        self.assertIn('Final error is 0.1 mm.', filtered)

    def test_readonly_marker_prevents_a_caller_requesting_full_visual_access(self):
        from ..benchmark_sandbox import visual_policy
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / 'author-visual-policy.json'
            marker.write_text(json.dumps({'schema_version': 1, 'author_visual_policy': WORKER_NO_VISUALS}))
            with patch.object(visual_policy, 'MARKER', marker):
                self.assertEqual(effective_policy(FULL), WORKER_NO_VISUALS)
                marker.write_text('{"author_visual_policy":"full"}')
                with self.assertRaises(ValueError):
                    effective_policy(FULL)

    def test_tool_guard_blocks_visual_tools_scripts_and_keeps_numeric_analysis(self):
        self.assertEqual(check_tool('view_image', {'path': 'plot.png'}), 'visual_tool')
        self.assertIsNotNone(check_tool('exec_command', {'cmd': 'python -c "import matplotlib.pyplot as plt; plt.show()"'}))
        self.assertIsNotNone(check_tool('exec_command', {'cmd': 'python -m harness preview model.py'}))
        self.assertIsNone(check_tool('exec_command', {'cmd': 'python -c "import json; print(sum([1,2,3]))"'}))
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / 'model.py').write_text('import renderer\n')
            (work / 'renderer.py').write_text('from PIL import Image\nImage.new("RGB", (3, 3)).save("out.png")\n')
            self.assertIsNotNone(check_tool('exec_command', {'cmd': 'python model.py'}, work))


if __name__ == '__main__':
    unittest.main()
