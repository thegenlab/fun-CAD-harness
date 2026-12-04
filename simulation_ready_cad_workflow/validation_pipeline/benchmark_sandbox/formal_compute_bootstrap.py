"""Trusted in-boundary preparation before executing the declared compute command."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from formal_relocation import file_sha256, map_paths, rebind_source_stats


def main(config_path):
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    command = config['command']
    if config['rebind_snapshot_stats']:
        destination = Path(config['derived_root'])
        destination.mkdir(parents=True, exist_ok=False)
        records, documents, mapped, visiting = [], [], {}, set()

        def derive(path):
            path = Path(path).resolve(strict=True)
            if str(path) in mapped:
                return mapped[str(path)]
            if path in visiting:
                raise ValueError('A compute input contains a cyclic prepared-document reference')
            if not any(path.is_relative_to(Path(root)) for root in config['allowed_roots']):
                raise ValueError('Prepared-document reference leaves the declared compute view')
            visiting.add(path)
            original = json.loads(path.read_text(encoding='utf-8'))
            def references(value):
                if isinstance(value, list):
                    return [references(item) for item in value]
                if not isinstance(value, dict):
                    return value
                result = {}
                for key, item in value.items():
                    if key in {'prepared', 'geometry', 'scene', 'scene_file'} and isinstance(item, str) and item.endswith('.json'):
                        result[key] = derive(item)
                    else:
                        result[key] = references(item)
                return result
            value = references(original)
            value = rebind_source_stats(value, allowed_roots=config['allowed_roots'], records=records, location=str(path))
            if value == original:
                mapped[str(path)] = str(path)
            else:
                target = destination / (str(len(documents)) + '-' + path.name)
                target.write_text(json.dumps(value), encoding='utf-8')
                mapped[str(path)] = str(target)
                documents.append({'source': str(path), 'executed': str(target),
                    'source_sha256': file_sha256(path), 'executed_sha256': file_sha256(target)})
            visiting.remove(path)
            return mapped[str(path)]

        for path in config['json_inputs']:
            derive(path)
        command = map_paths(command, list(mapped.items()))
        (destination / 'relocation-manifest.json').write_text(json.dumps({
            'documents': documents, 'source_stat_rebindings': records,
            'source_bytes_hashes_preserved': True, 'physics_or_verdict_fields_modified': False}, indent=2), encoding='utf-8')
    print(config['ready_marker'], flush=True)
    os.execvpe(command[0], command, os.environ)


if __name__ == '__main__':
    main(sys.argv[1])
