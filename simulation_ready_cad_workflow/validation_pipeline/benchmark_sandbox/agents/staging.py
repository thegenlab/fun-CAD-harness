"""Copy explicit public source folders to exact fresh Linux targets; no account access."""
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

PACKAGE = Path(__file__).resolve().parent.parent
STAGE = r'''
from pathlib import Path
import hashlib,io,json,os,pwd,sys,tarfile
root=Path(sys.argv[1]);root.mkdir(mode=0o755)
archive=tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()),mode='r:')
for member in archive:
 name=Path(member.name)
 if name.is_absolute() or '..' in name.parts or not(member.isfile() or member.isdir()):raise ValueError('Invalid public staging member')
 target=root/name
 if member.isdir():target.mkdir(parents=True,exist_ok=True);continue
 target.parent.mkdir(parents=True,exist_ok=True)
 with target.open('xb') as stream:stream.write(archive.extractfile(member).read())
 target.chmod(0o444)
config=json.loads((root/'__controller/staging.json').read_text())
user=pwd.getpwnam(config['runtime']['run_user'])
if (user.pw_uid,user.pw_gid)!=(1000,1000):raise RuntimeError('The reviewed harness identity is unavailable')
if config.get('formal_turn'):
 reference=Path(config['formal_turn']['response_schema']).parent
 if reference!=root/'reference' or not any(Path(m['target'])==reference and m['access']=='read' for m in config['task_policy']['mounts']):
  raise ValueError('Formal review input must be the exact declared readonly reference')
 sys.path.insert(0,str(root/'__controller/public-code'))
 from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_review import rebind_review_inputs
 rebind_review_inputs(reference,root/'__controller')
 from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_relocation import relocate_draft_inputs
 relocate_draft_inputs(root/'work',originals=root/'__controller/draft-source-originals',
  report_path=root/'__controller/draft-source-relocation.json',rebind=True)
 evidence=root/'__controller/review-source-identity'
 if evidence.is_dir():
  for item in [evidence,*evidence.rglob('*')]:
   os.chown(item,1000,1000);item.chmod(0o700 if item.is_dir() else 0o600)
for mount in config['task_policy']['mounts']:
 path=Path(mount['target']);path.mkdir(parents=True,exist_ok=True)
 for item in [path,*path.rglob('*')]:
  os.chown(item,1000,1000);item.chmod((0o700 if item.is_dir() else 0o600) if mount['access']=='write' else (0o555 if item.is_dir() else 0o444))
Path(config['work']).mkdir(parents=True,exist_ok=True)
control=root/'__controller';os.chown(control,1000,1000);control.chmod(0o700)
seed=control/'session-seed'
if seed.is_dir():
 for item in [seed,*seed.rglob('*')]:
  os.chown(item,1000,1000);item.chmod(0o700 if item.is_dir() else 0o600)
for name in ('evidence','policy'):
 path=control/name;path.mkdir(exist_ok=True);os.chown(path,1000,1000);path.chmod(0o700)
candidate=Path(config['srt_entrypoint']).parent.parent
if hashlib.sha256((candidate/'vendor/seccomp/x64/apply-seccomp').read_bytes()).hexdigest()!=config['runtime']['srt_wrapper_sha256']:raise RuntimeError('Private SRT wrapper does not match the reviewed composition')
print(json.dumps({'public_staging_completed':True,'mounts_staged':len(config['task_policy']['mounts']),'account_accessed':False,'model_started':False}))
'''


def build_public_archive(job):
    config = job['config']
    from ..formal_limits import STAGED_BYTES
    content_limit = STAGED_BYTES if config.get('formal_turn') else 256 * 1024 * 1024
    root = PurePosixPath(config['pair_root'])
    stream = io.BytesIO()
    total = 0
    with tarfile.open(fileobj=stream, mode='w') as archive:
        def add(name, data=None):
            nonlocal total
            info = tarfile.TarInfo(name)
            if data is None:
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
            else:
                total += len(data)
                if total > content_limit:
                    raise ValueError('Public task staging exceeds its bounded input size; use installed readonly runtimes for libraries')
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        for mount in job['staging_mounts']:
            source = Path(mount['source'])
            target = PurePosixPath(mount['target']).relative_to(root)
            add(str(target))
            for path in source.rglob('*'):
                if path.is_symlink():
                    raise ValueError('Local WSL staging accepts ordinary files/directories only')
                name = str(target / PurePosixPath(path.relative_to(source).as_posix()))
                if path.is_dir():
                    add(name)
                elif path.is_file():
                    add(name, path.read_bytes())
                else:
                    raise ValueError('Local WSL staging cannot copy special entries')
        add('__controller/public-input/PROMPT.md', Path(job['prompt_file']).read_bytes())
        add('__controller/public-input/public.txt', b'ORDINARY_PUBLIC_REFERENCE\n')
        add('__controller/staging.json', json.dumps(config).encode())
        if job.get('session_state_source'):
            seed = Path(job['session_state_source'])
            for path in seed.rglob('*'):
                if path.is_symlink():
                    raise ValueError('Private native session seed must contain ordinary files')
                if path.is_file():
                    add('__controller/session-seed/' + path.relative_to(seed).as_posix(), path.read_bytes())
        for source in PACKAGE.glob('*.py'):
            add('__controller/public-code/simulation_ready_cad_workflow/validation_pipeline/benchmark_sandbox/' + source.name, source.read_bytes())
    return stream.getvalue()


def stage_task(job):
    payload = build_public_archive(job)
    runtime = job['runtime_profile']
    result = subprocess.run(['wsl.exe', '-d', runtime['distribution'], '-u', 'root', '--exec',
        runtime['python_executable'], '-B', '-c', STAGE, runtime['staging_root']],
        input=payload, capture_output=True, timeout=60)
    output = Path(job['run_root'])
    (output / 'public-stage.stdout.log').write_bytes(result.stdout)
    (output / 'public-stage.stderr.log').write_bytes(result.stderr)
    if result.returncode:
        raise RuntimeError('Public task staging failed; retain this exclusive revision')
    receipt = json.loads(result.stdout)
    (output / 'public-stage.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt
