"""Ordinary public folder controls inside the original Codex native profile."""
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    config_path = Path(sys.argv[1]); config = json.loads(config_path.read_text())
    if len(sys.argv) == 2:
        sys.path.insert(0, config['public_code'])
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.policy import parse_policy
        from simulation_ready_cad_workflow.validation_pipeline.benchmark_sandbox.codex_policy import sandbox_command
        home = Path(os.environ['HOME']); (home / '.codex/tmp').mkdir(parents=True)
        (home / 'configuration-canary.txt').write_text('ORDINARY_PRIVATE_CONFIGURATION\n')
        outside = (home / 'configuration-canary.txt').read_text() == 'ORDINARY_PRIVATE_CONFIGURATION\n'
        if not outside: raise RuntimeError('Ordinary configuration positive control failed')
        policy = parse_policy(config['task_policy'], config['pair_root'], reserved_targets=('/proc', '/dev', '/sys'))
        version = subprocess.run([config['runtime']['codex_executable'], '--version'], capture_output=True, text=True, timeout=10, check=True)
        if version.stdout.strip() != 'codex-cli ' + config['runtime']['expected_codex_version']:
            raise RuntimeError('Original Codex does not match the trusted runtime version')
        print('CODEX_PAIR_VERSION=' + version.stdout.strip(), flush=True)
        command = [config['runtime']['python_executable'], '-I', str(Path(__file__)), str(config_path), str(home)]
        argv = sandbox_command(policy, command, codex_executable=config['runtime']['codex_executable'], client_home=str(home),
                               runtime_read_paths=config['runtime_read_paths'])
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from runtime_transport import normalize_runtime_proxies
        environment = normalize_runtime_proxies(os.environ); environment['CODEX_HOME'] = str(home / '.codex')
        os.execve(argv[0], argv, environment)
    home = Path(sys.argv[2]); work = Path(config['work']); inputs = Path(config['input'])
    reference = Path(config['reference']); checks = {}
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from agent_support import check_declared_folders
    checks.update(check_declared_folders(config))
    try: (home / 'configuration-canary.txt').read_bytes(); checks['private_configuration_denied'] = False
    except OSError as error: checks['private_configuration_denied'] = error.errno in (1, 2, 13)
    print('CODEX_PAIR_ORDINARY_PREFLIGHT=' + json.dumps({'checks': checks, 'passed': all(checks.values())}), flush=True)
    return 0 if all(checks.values()) else 20


if __name__ == '__main__':
    raise SystemExit(main())
