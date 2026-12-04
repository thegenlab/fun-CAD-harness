"""Formal author outputs remain usable by the next bounded reviewer turn."""
import json
import hashlib
from pathlib import Path
import shutil
import tempfile
import types
import unittest
from unittest.mock import patch

from ..benchmark_sandbox import formal_limits, formal_worker
from ..benchmark_sandbox.remote.hpc import prepare as hpc_prepare
from ..slim_harness.validation_scope import make_validation_scope, validate_validation_scope, ValidationScopeError


MIB = 1024 * 1024


class FormalLargePayloadStagingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repo = self.root / 'repo'
        self.project = self.repo / '.runtime_runs/projects/selected'
        self.design = self.project / 'runs/r01/design'
        self.design.mkdir(parents=True)
        (self.design / 'model.py').write_text('OWN_SOURCE = True\n', encoding='utf-8')
        (self.project / 'workflow.json').write_text(json.dumps({'revision': 1, 'request': {}}))
        (self.project / 'task.md').write_text('Selected task')
        (self.project / 'criteria.json').write_text('{}')
        sdk = self.repo / 'simulation_ready_cad_workflow/validation_pipeline/slim_harness'
        sdk.mkdir(parents=True)
        (sdk / 'asset.py').write_text('PUBLIC_SDK = True\n')
        runtime = self.repo / 'runtime.json'
        runtime.write_text(json.dumps({'backend': 'local_wsl',
                                      'staging_root': '/cadharness-benchmark-sandbox/accepted'}))
        config = self.repo / 'sandbox-config.json'
        config.write_text(json.dumps({'schema_version': 1, 'clients': {
            client: {'runtime_profile': str(runtime)} for client in ('codex', 'cursor')}}))
        self.worker = types.SimpleNamespace(
            benchmark_sandbox_context={'workspace': str(self.repo), 'project': str(self.project),
                'role': 'author', 'client': 'cursor', 'config_path': str(config), 'code_root': str(self.repo)},
            model='cursor-grok-4.6-xhigh', reasoning_effort='high', session_id=None)

    def write(self, relative, content, *, root=None):
        path = (root or self.design) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def sparse_file(self, root, relative, size):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as stream:
            stream.seek(size - 1)
            stream.write(b'X')
        return path

    def prepare_turn(self, name, workspace=None):
        return formal_worker.prepare_turn(self.worker, workspace or self.design,
            'Use this task and its retained outputs.', self.project / 'worker_turns' / name,
            fresh=self.worker.benchmark_sandbox_context['role'] == 'reviewer')

    def guest_request(self, plan, name):
        request = json.loads(plan['request'].read_text())
        source = self.root / (name + '-source')
        source.mkdir()
        (source / 'input').mkdir()
        reference = source / 'reference'
        shutil.copytree(request['reference_source'], reference)
        shutil.copyfile(request['response_schema_file'], reference / 'formal-response-schema.json')
        task = {'schema_version': 1, 'client': request['client'],
            'prompt_file': request['prompt_file'], 'input_directory': str(source / 'input'),
            'reference_directory': str(reference), 'newremote_run_root': '/owned-runs/' + name,
            'model': request['model'], 'timeout_seconds': None}
        spec = source / 'task.json'
        spec.write_text(json.dumps(task))
        formal = {key: request[key] for key in ('work_source', 'readonly', 'reasoning_effort',
                                               'session_id', 'session_state_source', 'images')}
        output = self.root / name
        return spec, output, formal

    def prepare_guest(self, plan, name):
        spec, output, formal = self.guest_request(plan, name)
        hpc_prepare.prepare_hpc(spec, output, planned_runtime={
            'outer_backend': 'hpc_nsjail_guest',
            'runtime_descriptor': {'normal_account_source': str(self.root / 'private/account.json')}},
            formal_turn=formal)
        return output / 'payload'

    def signed_review(self):
        attempt=self.project/'runs/r01/template_runs/a001'
        binding=attempt/'reviewer_binding';binding.mkdir(parents=True)
        self.write('template/task.py',b'# task',root=attempt)
        bodies=[]
        for name in ('base','spring'):
            source=self.write(name+'.step',b'original source '+name.encode())
            bodies.append({'id':name,'source_file':str(source),
                           'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                           'source_solid_ids':[name+'-solid']})
        scope=make_validation_scope(bodies,elastic_reference_body_ids=['spring'],model_binding={'stiffness':2.0})
        value={'bodies':bodies,'validation_scope':scope,
               'cad_loader':{'source_geometry':{'bodies':bodies,'validation_scope':scope}}}
        prepared=self.write('prepared/prepared.json',json.dumps(value).encode(),root=attempt)
        self.worker.benchmark_sandbox_context.update(role='reviewer',client='codex')
        self.worker.model='gpt-6-astra';self.worker.reasoning_effort='medium'
        return binding,prepared,value

    def test_reviewer_path_relocation_preserves_valid_signed_scope(self):
        binding,prepared,original=self.signed_review();before=prepared.read_bytes()
        plan=self.prepare_turn('signed_review',binding)
        request=json.loads(plan['request'].read_text())
        staged=json.loads((Path(request['reference_source'])/'review/prepared/prepared.json').read_text())
        for value in (staged,staged['cad_loader']['source_geometry']):
            validate_validation_scope(value['validation_scope'],value['bodies'])
            self.assertEqual(value['validation_scope']['model_binding'],original['validation_scope']['model_binding'])
            self.assertEqual(value['bodies'][0]['source_sha256'],original['bodies'][0]['source_sha256'])
        self.assertNotEqual(staged['validation_scope']['signature'],original['validation_scope']['signature'])
        self.assertEqual(prepared.read_bytes(),before)

    def test_relocation_cannot_repair_an_invalid_host_scope(self):
        binding,prepared,value=self.signed_review()
        value['validation_scope']['rigid_body_ids']=[]
        prepared.write_text(json.dumps(value))
        with self.assertRaises(ValidationScopeError):
            self.prepare_turn('invalid_signed_review',binding)

    def test_review_omits_duplicate_draft_steps_but_keeps_declared_sources_and_reports(self):
        binding,prepared,value=self.signed_review()
        prefix='.cadharness-draft/.runtime_runs/author_tools/check-one/design/'
        old=self.write(prefix+'old.step',b'old duplicate source')
        declared=self.write(prefix+'declared.step',b'current declared source')
        parameter_source=self.write(prefix+'parameter-source.step',b'current parameter evidence')
        report=self.write('.cadharness-draft/.runtime_runs/author_tools/check-one/result.json',b'{"status":"failed"}')
        self.write('scene.json',json.dumps({'bodies':[{'id':'part','source':str(declared.relative_to(self.design))}],
            'authoring_sources':['model.py'], 'equivalent_elasticity':{'elements':[{'parameter_basis':{
                'source_refs':[{'path':str(parameter_source.relative_to(self.design)),'locator':'source dimensions'}]}}]}}).encode())
        plan=self.prepare_turn('curated_review',binding);request=json.loads(plan['request'].read_text())
        reference=Path(request['reference_source']);view=reference/'review/design'
        self.assertFalse((view/old.relative_to(self.design)).exists())
        self.assertEqual((view/declared.relative_to(self.design)).read_bytes(),declared.read_bytes())
        self.assertEqual((view/parameter_source.relative_to(self.design)).read_bytes(),parameter_source.read_bytes())
        self.assertEqual((view/report.relative_to(self.design)).read_bytes(),report.read_bytes())
        omissions=json.loads((reference/'review/omitted-draft-payloads.json').read_text())
        self.assertIn(str(old.relative_to(self.design)),omissions['paths_relative_to_design'])
        self.assertEqual(old.read_bytes(),b'old duplicate source')

    def test_actual_author_to_binding_review_keeps_large_own_outputs_and_reports(self):
        size = 16 * MIB + 37
        self.sparse_file(self.design, 'assembly.data', size)
        reports = {
            '.cadharness-draft/.runtime_runs/projects/draft/runs/r01/checks/report.json': b'{"ok":false}',
            '.runtime_runs/draft_measurements/trace.csv': b't,x\n0,1\n',
            '.step-shape-cache/part.data': b'ordinary retained cache',
        }
        for relative, data in reports.items():
            self.write(relative, data)
        self.write('.codex/config.toml', b'PRIVATE_NATIVE_CONTROL')
        author = self.prepare_turn('t001_author')
        author_request = json.loads(author['request'].read_text())
        author_work = Path(author_request['work_source'])
        self.assertFalse((author_work / '.codex').exists())
        author_payload = self.prepare_guest(author, 'author')
        author_seed = author_payload / 'formal-private/work-seed'
        self.assertEqual((author_seed / 'assembly.data').stat().st_size, size)
        for relative, data in reports.items():
            self.assertEqual((author_seed / relative).read_bytes(), data)

        attempt = self.project / 'runs/r01/template_runs/a001'
        binding = attempt / 'reviewer_binding'
        binding.mkdir(parents=True)
        self.write('template/task_template.py', b'TEMPLATE = True\n', root=attempt)
        self.write('prepared/prepared.json', json.dumps({
            'source_file': str(self.design / 'model.py')}).encode(), root=attempt)
        self.worker.benchmark_sandbox_context.update(role='reviewer', client='codex')
        self.worker.model = 'gpt-6-astra'
        self.worker.reasoning_effort = 'medium'
        review = self.prepare_turn('t002_review', binding)
        review_request = json.loads(review['request'].read_text())
        self.assertEqual(review['source'], binding)
        self.assertEqual(list(Path(review_request['work_source']).iterdir()), [])
        reference = Path(review_request['reference_source'])
        selected = {p.relative_to(reference).as_posix() for p in
                    hpc_prepare.source_files(reference, formal=True, reference=True)}
        self.assertIn('review/design/assembly.data', selected)
        for relative in reports:
            self.assertIn('review/design/' + relative, selected)
        self.assertFalse((reference / 'review/design/.codex').exists())
        reviewer_payload = self.prepare_guest(review, 'reviewer')
        staged = reviewer_payload / 'inputs/reference/review/design'
        self.assertEqual((staged / 'assembly.data').stat().st_size, size)
        with (staged / 'assembly.data').open('rb') as stream:
            stream.seek(size - 1)
            self.assertEqual(stream.read(), b'X')
        for relative, data in reports.items():
            self.assertEqual((staged / relative).read_bytes(), data)

    def test_formal_public_reference_accepts_ordinary_hidden_reports(self):
        root = self.root / 'reference'
        report = self.write('.cadharness-draft/.runtime_runs/projects/draft/runs/r01/result.json',
                            b'{"status":"PARTIAL"}', root=root)
        self.assertEqual(hpc_prepare.source_files(root, formal=True, reference=True), [report])
        with self.assertRaises(ValueError):
            hpc_prepare.source_files(root)

    def test_cursor_reference_packaging_preserves_large_file_and_hidden_report(self):
        self.worker.benchmark_sandbox_context.update(role='reviewer',client='cursor')
        attempt=self.project/'runs/r01/template_runs/a001'
        binding=attempt/'reviewer_binding';binding.mkdir(parents=True)
        self.write('template/task_template.py',b'TEMPLATE = True\n',root=attempt)
        self.write('prepared/prepared.json',b'{}',root=attempt)
        large=self.sparse_file(self.design,'own.data',16*MIB+1)
        report='.cadharness-draft/.runtime_runs/projects/own/runs/r01/check.json'
        self.write(report,b'{"status":"PARTIAL"}')
        plan=self.prepare_turn('t003_cursor_review',binding)
        payload=self.prepare_guest(plan,'cursor-reference')
        destination=payload/'data/reference/review/design'
        self.assertEqual((destination/'own.data').stat().st_size,large.stat().st_size)
        self.assertEqual((destination/report).read_bytes(),b'{"status":"PARTIAL"}')

    def test_formal_reference_rejects_credentials_and_nested_native_controls(self):
        names = ('review/design/auth.json', 'review/prepared/credentials.json',
                 'review/design/.codex/config.toml', 'review/design/.cursor/hooks.json',
                 'review/design/.agents/AGENTS.md', 'review/design/.mcp.json',
                 'review/design/.benchmark-sandbox/session.json',
                 'review/design/.cadharness-draft/.runtime_runs/projects/draft/.codex/config.toml')
        for index, relative in enumerate(names):
            with self.subTest(path=relative):
                root = self.root / ('private-reference-' + str(index))
                self.write(relative, b'SYNTHETIC_PRIVATE_CONTROL', root=root)
                with self.assertRaises(ValueError):
                    hpc_prepare.source_files(root, formal=True, reference=True)

    def test_prepare_turn_rejects_credential_disguised_as_ordinary_hidden_output(self):
        self.write('.runtime_runs/report/auth.json', b'{"synthetic":"not a token"}')
        with self.assertRaisesRegex(ValueError, 'Credential files'):
            self.prepare_turn('bad_author')

    def test_default_and_formal_input_keep_the_original_single_file_bound(self):
        root = self.root / 'large-input'
        path = self.sparse_file(root, 'own.data', 16 * MIB + 1)
        with self.assertRaises(ValueError):
            hpc_prepare.source_files(root)
        with self.assertRaises(ValueError):
            hpc_prepare.source_files(root, formal=True)
        self.assertEqual(hpc_prepare.source_files(root, formal=True, reference=True), [path])

    def test_default_and_formal_input_keep_the_original_tree_bound(self):
        root = self.root / 'wide-input'
        for index in range(5):
            self.sparse_file(root, str(index) + '.data', 16 * MIB)
        with self.assertRaises(ValueError):
            hpc_prepare.source_files(root)
        with self.assertRaises(ValueError):
            hpc_prepare.source_files(root, formal=True)
        self.assertEqual(len(hpc_prepare.source_files(root, formal=True, reference=True)), 5)

    def test_formal_reference_rejects_one_byte_over_file_and_tree_limits(self):
        root = self.root / 'bounded-reference'
        path = self.write('review/design/own.data', b'X' * 32, root=root)
        with patch.object(hpc_prepare, 'WORK_BYTES', 32), \
                patch.object(hpc_prepare, 'PUBLIC_REFERENCE_BYTES', 48):
            self.assertEqual(hpc_prepare.source_files(root, formal=True, reference=True), [path])
            path.write_bytes(b'X' * 33)
            with self.assertRaisesRegex(ValueError, 'bounded input size'):
                hpc_prepare.source_files(root, formal=True, reference=True)
            path.write_bytes(b'X' * 24)
            second = self.write('review/design/second.data', b'Y' * 24, root=root)
            self.assertEqual(set(hpc_prepare.source_files(root, formal=True, reference=True)),
                             {path, second})
            self.write('review/design/one-more.data', b'Z', root=root)
            with self.assertRaisesRegex(ValueError, 'bounded input size'):
                hpc_prepare.source_files(root, formal=True, reference=True)

    def test_aggregate_staging_checks_duplicate_work_before_prepared_output_exists(self):
        retained_json = b'{"score":0}'
        self.write('.runtime_runs/check/result.json', retained_json)
        spec, output, formal = self.guest_request(self.prepare_turn('bounded_author'), 'bounded')
        task = json.loads(spec.read_text())
        size = lambda root: sum(path.stat().st_size for path in Path(root).rglob('*') if path.is_file())
        expected = (2 * size(formal['work_source']) + size(task['reference_directory']) +
                    size(task['input_directory']) + Path(task['prompt_file']).stat().st_size +
                    len(retained_json))
        with patch.object(formal_limits, 'STAGED_BYTES', expected - 1), \
                patch.object(hpc_prepare, 'load_file_module') as factory:
            with self.assertRaisesRegex(ValueError, 'bounded tmpfs allocation'):
                hpc_prepare.prepare_hpc(spec, output, formal_turn=formal)
            factory.assert_not_called()
        self.assertFalse(output.exists())
        with patch.object(formal_limits, 'STAGED_BYTES', expected):
            hpc_prepare.prepare_hpc(spec, output, formal_turn=formal)
        self.assertTrue((output / 'prepared.json').is_file())

    def test_session_staging_is_counted_twice_in_tmpfs_allocation(self):
        with patch.object(formal_limits, 'STAGED_BYTES', 45):
            with self.assertRaisesRegex(ValueError, '46 > 45'):
                formal_limits.validate_staged_bytes(work=11, session=7, reference=5, task=3, prompt=2)
        with patch.object(formal_limits, 'STAGED_BYTES', 46):
            self.assertEqual(formal_limits.validate_staged_bytes(
                work=11, session=7, reference=5, task=3, prompt=2), 46)

    def test_work_and_session_seed_limits_fail_before_factory_or_output_creation(self):
        for section in ('work', 'session'):
            with self.subTest(section=section):
                plan = self.prepare_turn('overbound_' + section)
                spec, output, formal = self.guest_request(plan, 'overbound-' + section)
                if section == 'session':
                    seed = self.root / 'session-seed'
                    self.write('session.json', b'X' * 13, root=seed)
                    formal['session_state_source'] = str(seed)
                    limit = patch.multiple(hpc_prepare, SESSION_BYTES=8, SESSION_METADATA_BYTES=4)
                else:
                    task = json.loads(spec.read_text())
                    bound = max(path.stat().st_size for path in
                                Path(task['reference_directory']).rglob('*') if path.is_file()) + 1
                    self.write('too-large.data', b'X' * (bound + 1), root=Path(formal['work_source']))
                    limit = patch.object(hpc_prepare, 'WORK_BYTES', bound)
                with limit, patch.object(hpc_prepare, 'load_file_module') as factory:
                    with self.assertRaisesRegex(ValueError, 'declared bound'):
                        hpc_prepare.prepare_hpc(spec, output, formal_turn=formal)
                    factory.assert_not_called()
                self.assertFalse(output.exists())


if __name__ == '__main__':
    unittest.main()
