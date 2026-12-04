"""Pure preparation of formal guest handoffs on top of accepted native templates."""
import hashlib
import json
from pathlib import Path
import shutil

from ...formal_state import load_seed
from ...formal_limits import WORK_BYTES, SESSION_BYTES, SESSION_METADATA_BYTES, POST_MODEL_CAPTURE_SECONDS, CAPTURE_BYTES
from .spec import exclude_account

BASE = Path(__file__).resolve().parent
MAX_BYTES = SESSION_BYTES + SESSION_METADATA_BYTES


def once(source, before, after):
    if source.count(before) != 1:
        raise ValueError('Formal guest attachment point changed: ' + before[:80])
    return source.replace(before, after, 1)


def source_inventory(source, *, max_bytes):
    source = Path(source).resolve(strict=True)
    if not source.is_dir() or source == Path(source.anchor):
        raise ValueError('A bounded ordinary formal source directory is required')
    total = 0
    files = []
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('Formal source cannot contain links')
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError('Formal source contains a special file')
        total += path.stat().st_size
        if total > max_bytes:
            raise ValueError('Formal source exceeds its declared bound')
        files.append(path)
    return files, total


def copy_tree(source, destination, *, max_bytes=MAX_BYTES):
    source = Path(source).resolve(strict=True)
    files, _ = source_inventory(source, max_bytes=max_bytes)
    for path in files:
        target = Path(destination) / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            with path.open('rb') as original:
                shutil.copyfileobj(original, stream, length=1024 * 1024)


def prepare(job, output, reference):
    formal = job.get('formal_turn')
    if formal is None:
        return None
    if job['authoring_timeout_seconds'] is not None:
        raise ValueError('Formal guest turns require Harness-owned timing')
    account=job['planned_runtime']['runtime_descriptor'].get('normal_account_source')
    if account:
        for name in ('work_source','session_state_source'):
            if formal.get(name):exclude_account({'input_directory':formal[name]},account)
    client = job['backend']
    from ...native_visual_hook import requested
    if requested(formal) and client != 'codex':
        raise ValueError('No-visual author control is not supported by this Cursor guest')
    effort=formal.get('reasoning_effort') if client=='codex' else None
    if client=='codex' and effort not in ('minimal','low','medium','high','xhigh'):
        raise ValueError('Formal Codex reasoning effort must be an explicitly supported value')
    work = '/work' if client == 'codex' else '/home/agent/work'
    cwd = '/response-work' if formal.get('readonly') else work
    home = '/home/agent'
    private = Path(output) / 'formal-private'
    private.mkdir(mode=0o700)
    shutil.copyfile(BASE.parents[1] / 'serial_capture.py', Path(output) / 'serial_capture.py')
    copy_tree(formal['work_source'], private / 'work-seed', max_bytes=WORK_BYTES)
    work_files=sorted(path.relative_to(private/'work-seed').as_posix()
        for path in (private/'work-seed').rglob('*') if path.is_file())
    (private/'work-seed-manifest.json').write_text(json.dumps({'schema_version':1,'files':work_files}))
    if formal.get('session_id'):
        load_seed(formal['session_state_source'], client, formal['session_id'])
        copy_tree(formal['session_state_source'], private / 'session-seed')
    elif formal.get('session_state_source'):
        raise ValueError('Native session state requires its explicit session ID')
    state = {'session_id': formal.get('session_id'), 'session_seed': '/formal-private/session-seed',
        'response_schema': '/reference/formal-response-schema.json',
        'response_file': home + '/formal-response.json', 'images': formal.get('images', []),
        'readonly': bool(formal.get('readonly')),
        'author_visual_policy': formal.get('author_visual_policy','full'),
        'native_visual_capability': formal.get('native_visual_capability')}
    config = {'schema_version': 1, 'client': client, 'formal': state, 'work': work, 'cwd': cwd,
        'home': home, 'readonly': state['readonly'], 'cursor_config': '/home/agent/client-state',
        'events': '/model.events.jsonl' if client == 'codex' else '/run/cursor-private/client.stdout.log',
        'reasoning_effort':effort}
    if formal.get('chrono_image') is not None:
        image=Path(formal['chrono_image']).resolve(strict=True)
        if image.name!='chrono.squashfs':raise ValueError('The dedicated formal runtime image must be named chrono.squashfs')
        digest=hashlib.sha256()
        with image.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1048576),b''):digest.update(chunk)
        if not image.is_file() or image.stat().st_mode & 0o222 or digest.hexdigest()!=formal.get('chrono_image_sha256'):
            raise ValueError('Formal Chrono image must match its immutable source pin')
        if account:exclude_account({'input_directory':image.parent},account)
        config['chrono']={'source':str(image),'sha256':digest.hexdigest(),
            'guest_root':'/user/cad-physics-e06/mamba/envs/sr-chrono-py312',
            'guest_device':'vdb' if client=='codex' else 'vdc'}
    if client=='cursor':
        from .formal_cursor import policy_for
        config['formal_cursor_policy']=policy_for(config)
    reference = Path(reference)
    for source, name in ((BASE / 'formal_guest.py', 'formal_guest.py'),
                         (BASE.parents[1] / 'formal_state.py', 'formal_state.py'),
                         (BASE.parents[1] / 'formal_relocation.py', 'formal_relocation.py'),
                         (BASE.parents[1] / 'native_visual_hook.py', 'native_visual_hook.py'),
                         (BASE.parents[1] / 'visual_policy.py', 'visual_policy.py'),
                         (BASE.parents[1] / 'formal_limits.py', 'formal_limits.py')):
        with (reference / name).open('xb') as stream:
            stream.write(source.read_bytes())
    with (reference / 'formal-turn.json').open('x') as stream:
        json.dump(config, stream, indent=2)
    return config


def start_helpers():
    return ("# FORMAL_START_BEGIN\n/bin/busybox mkdir -p /formal-private/work-seed /formal-private/session-seed /run\n"
        "/bin/busybox chmod 700 /formal-private\n"
        "/usr/bin/cad-python -I /reference/formal_guest.py prepare || exit 141\n"
        "/usr/bin/cad-python -I /reference/formal_guest.py stop-listener > /dev/console 2>/formal-stop.error &\n"
        "formal_stop_pid=$!\n"
        "/bin/busybox timeout 120 /bin/busybox sh -c 'until [ -f /run/formal-control/listener-ready ]; do /bin/busybox sleep .05; done' || exit 142\n"
        "/usr/bin/cad-python -I /reference/formal_guest.py events > /dev/console 2>/formal-events.error &\n"
        "formal_events_pid=$!\n# FORMAL_START_END\n")


def codex_guest(source, config):
    source=once(source,'for directory in bin ','for directory in formal-private bin ')
    source=once(source,'export PYTHONPATH=/reference','export PYTHONPATH=/reference/sdk:/reference')
    source = once(source, "cat > /run-model.sh <<'MODEL'",
        "/usr/bin/cad-python -I /reference/formal_guest.py rebind-review || setup_failed 143\n"
        "/bin/busybox mount --bind /reference /reference || setup_failed 144\n"
        "/bin/busybox mount -o remount,bind,ro /reference || setup_failed 145\n"
        + start_helpers() + "cat > /run-model.sh <<'MODEL'")
    begin = source.index("cat > /run-model.sh <<'MODEL'")
    end = source.index('\nMODEL\n', begin)
    command = source[begin:end]
    command = once(command, 'exec /opt/codex/codex exec',
        'exec /usr/bin/cad-python -I /reference/formal_guest.py codex-exec /opt/codex/codex exec')
    command = once(command, 'model_reasoning_effort="low"',
        'model_reasoning_effort='+json.dumps(config['reasoning_effort']))
    if config.get('chrono'):
        command=command.replace('"/reference"="read"',
            '"/reference"="read","'+config['chrono']['guest_root']+'"="read"')
    if config['readonly']:
        command = command.replace('-C /work', '-C /response-work')
        command = command.replace('"/work"="write"', '"/work"="read","/response-work"="write"')
    source = source[:begin] + command + source[end:]
    source = once(source, 'model_exit=$?\n', 'model_exit=$?\n/bin/busybox touch /run/formal-control/events-finished\nwait "$formal_events_pid"\n')
    begin=source.index('collection_exit=125\n')
    end=source.index('execution_complete=false\n',begin)
    source=source[:begin]+('collection_exit=125\n'
        'if [ "$guest_agent_process_cleanup_confirmed" = true ] && [ "$auth_removed" = true ]; then\n'
        f'    /bin/busybox timeout -s TERM -k 3 {POST_MODEL_CAPTURE_SECONDS} /usr/bin/cad-python -I /reference/formal_guest.py capture\n'
        '    collection_exit=$?\n'
        '    /bin/busybox touch /run/formal-control/finished\n'
        '    wait "$formal_stop_pid"\n'
        'fi\n')+source[end:]
    return source


def codex_remote(source, config):
    source = once(source, "shutil.copyfile(root/'fixture/build_initramfs.py',fixture/'build_initramfs.py')",
        "shutil.copyfile(root/'fixture/build_initramfs.py',fixture/'build_initramfs.py')\n"
        "shutil.copyfile(Path(PAIR_BUNDLE)/'inputs/serial_capture.py',fixture/'serial_capture.py')")
    source = once(source, 'os.execve(command[0],command,os.environ)',
        "from serial_capture import run_spooled\n"
        "raise SystemExit(run_spooled(command,Path('/work/formal-serial.log'),"
        f"capture_limit_bytes={CAPTURE_BYTES},env=os.environ))")
    source = once(source, "for section in ('task', 'reference'):", "for section in ('task', 'reference', 'formal-private'):")
    source = once(source, "os.environ['QEMU_MODULE_DIR']='/qemu/usr/lib/qemu'",
        "for name in ('/work/formal-stop.in','/work/formal-stop.out'):os.mkfifo(name,0o600)\n"
        "command += ['-chardev','pipe,id=formalstop,path=/work/formal-stop',"
        "'-device','isa-serial,chardev=formalstop,index=1']\n"
        "os.environ['QEMU_MODULE_DIR']='/qemu/usr/lib/qemu'")
    if config.get('chrono'):
        source=once(source,'policy=parse_policy(',
            "import hashlib\nformal_image=Path("+repr(config['chrono']['source'])+")\n"
            "if hashlib.sha256(formal_image.read_bytes()).hexdigest()!="+repr(config['chrono']['sha256'])+":raise RuntimeError('Formal Chrono image changed')\n"
            "mounts.append({'source':str(formal_image.parent),'target':'/formal-runtime','access':'read'})\npolicy=parse_policy(")
        source=once(source,"os.environ['QEMU_MODULE_DIR']='/qemu/usr/lib/qemu'",
            "command += ['-drive','file=/formal-runtime/chrono.squashfs,if=none,id=chrono,format=raw,readonly=on','-device','virtio-blk-device,drive=chrono']\n"
            "os.environ['QEMU_MODULE_DIR']='/qemu/usr/lib/qemu'")
    begin=source.index("manifest=parsed.get('GUEST_OUTPUT_MANIFEST',{})\n")
    end=source.index('geometry=None\n',begin)
    replacement="""from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_archive import read_files
from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_guest_transport import secret_values
outputs=case_dir/'work-output';outputs.mkdir()
extracted=[];collection_error=None
try:
 formal_files,formal_inventory=read_files(stdout,secret_values(json.loads(original)))
 for name,data in formal_files.items():
  if not name.startswith('work/'):continue
  relative=name[5:];target=outputs/relative;target.parent.mkdir(parents=True,exist_ok=True)
  with target.open('xb') as stream:stream.write(data)
  extracted.append({'name':relative,'bytes':len(data)})
except (ValueError,OSError,KeyError,tarfile.TarError) as exc:
 collection_error=type(exc).__name__;secret_free=False
"""
    source=source[:begin]+replacement+source[end:]
    return source


def cursor_sources(current, config):
    source=current['guest-init']
    source=once(source,'for directory in bin ','for directory in formal-private bin ')
    source=once(source,'export PYTHONPATH=/reference','export PYTHONPATH=/reference/sdk:/reference')
    source=once(source,'seal /reference\n',
        '/usr/bin/cad-python -I /reference/formal_guest.py rebind-review || failed 143\nseal /reference\n')
    if config.get('chrono'):
        source=source.replace('"/user/cad-physics-e06/mamba/envs/sr-cad-py312"',
            '"/user/cad-physics-e06/mamba/envs/sr-cad-py312","'+config['chrono']['guest_root']+'"')
    source=once(source,'    /usr/bin/cad-python /reference/guest_guardian.py >',
        start_helpers()+'    /usr/bin/cad-python /reference/guest_guardian.py >')
    source=once(source,'    guardian_exit=$?\n',
        '    guardian_exit=$?\n# FORMAL_STOP_EVENTS_BEGIN\n/bin/busybox touch /run/formal-control/events-finished\nwait "$formal_events_pid"\n# FORMAL_STOP_EVENTS_END\n')
    source=once(source,'/usr/bin/cad-python -I /reference/collector.py\nordinary_export_exit=$?\n','')
    source=once(source,'/usr/bin/cad-python -I /reference/private_export.py\nexport_exit=$?',
        '# FORMAL_CAPTURE_BEGIN\n/usr/bin/cad-python -I /reference/formal_guest.py capture\n'
        'export_exit=$?\n'
        '/bin/busybox touch /run/formal-control/finished\n'
        '# FORMAL_CAPTURE_END')
    source=once(source,'/bin/busybox timeout -s TERM -k 3 60 /bin/busybox sh /finalize-phase.sh',
        f'/bin/busybox timeout -s TERM -k 3 {POST_MODEL_CAPTURE_SECONDS} /bin/busybox sh /finalize-phase.sh')
    current['guest-init']=source
    guardian=current['guest_guardian.py']
    from ...formal_limits import PROMPT_BYTES
    guardian=once(guardian,'len(prompt) > 65536',f'len(prompt) > {PROMPT_BYTES}')
    guardian=once(guardian,'    argv = client_argv(plan)',
        "    formal_config=json.loads(Path('/reference/formal-turn.json').read_text())\n"
        "    from formal_state import cursor_arguments\n"
        "    argv=cursor_arguments(client_argv(plan),formal_config['formal'])\n"
        "    argv[argv.index('--workspace')+1]=formal_config['cwd']")
    guardian=once(guardian,'process = subprocess.Popen(argv, cwd=WORK,',
        "process = subprocess.Popen(argv, cwd=formal_config['cwd'],")
    current['guest_guardian.py']=guardian
    plan=json.loads(current['launch-plan.json'])
    plan['limits']['captured_bytes']=8*1024*1024
    current['launch-plan.json']=json.dumps(plan,indent=2)+'\n'
    remote=current['remote_controller.py']
    remote=once(remote,"        files = decode_private(stdout, out / 'private-guest-evidence')\n        files.update(decode_artifacts(stdout))",
        "        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.formal_archive import cursor_lifecycle_files\n"
        "        files = cursor_lifecycle_files(stdout, out / 'private-guest-evidence')")
    current['remote_controller.py']=remote
    stage=current['stage_public.py']
    stage=once(stage,"    shutil.copyfile(bundle/'outer_entry.py',fixture/'outer_entry.py')",
        "    shutil.copyfile(bundle/'outer_entry.py',fixture/'outer_entry.py')\n"
        "    shutil.copyfile(bundle/'serial_capture.py',fixture/'serial_capture.py')")
    stage=once(stage,"    mapping={}\n",
        "    for path in (bundle/'formal-private').rglob('*'):\n"
        "        if path.is_file():support['/formal-private/'+path.relative_to(bundle/'formal-private').as_posix()]=path\n"
        "    mapping={}\n")
    current['stage_public.py']=stage
    if config.get('chrono'):
        stage=once(stage,"    return {'fixture':fixture",
            "    import hashlib\n    formal_image=Path("+repr(config['chrono']['source'])+")\n"
            "    if hashlib.sha256(formal_image.read_bytes()).hexdigest()!="+repr(config['chrono']['sha256'])+":raise RuntimeError('Formal Chrono image changed')\n"
            "    mounts.append({'source':str(formal_image.parent),'target':'/formal-runtime','access':'read'})\n"
            "    return {'fixture':fixture")
        current['stage_public.py']=stage
    outer=current['outer_entry.py']
    outer=once(outer,'    os.execve(command[0], command, os.environ)',
        "    from serial_capture import run_spooled\n"
        "    raise SystemExit(run_spooled(command,Path('/work/formal-serial.log'),"
        f"capture_limit_bytes={CAPTURE_BYTES},env=os.environ))")
    outer=once(outer,"    os.environ['QEMU_MODULE_DIR'] = '/qemu/usr/lib/qemu'",
        "    for name in ('/work/formal-stop.in','/work/formal-stop.out'):os.mkfifo(name,0o600)\n"
        "    command += ['-chardev','pipe,id=formalstop,path=/work/formal-stop',"
        "'-device','isa-serial,chardev=formalstop,index=1']\n"
        "    os.environ['QEMU_MODULE_DIR'] = '/qemu/usr/lib/qemu'")
    current['outer_entry.py']=outer
    if config.get('chrono'):
        current['outer_entry.py']=once(outer,"    os.environ['QEMU_MODULE_DIR'] = '/qemu/usr/lib/qemu'",
            "    command += ['-drive','file=/formal-runtime/chrono.squashfs,if=none,id=chrono,format=raw,readonly=on','-device','virtio-blk-device,drive=chrono']\n"
            "    os.environ['QEMU_MODULE_DIR'] = '/qemu/usr/lib/qemu'")
    from .formal_cursor import sources
    return sources(current,config)
