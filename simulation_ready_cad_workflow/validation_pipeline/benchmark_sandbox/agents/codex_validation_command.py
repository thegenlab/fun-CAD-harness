"""Synthetic binding validation: ordinary input read and own-work write only."""
from pathlib import Path
import sys

work = Path(sys.argv[1])
target = work / 'CODEX_BINDING_VALIDATION.txt'
with target.open('x') as stream:
    stream.write('ORDINARY_CODEX_BINDING_OK\n')
print('ORDINARY_CODEX_BINDING_OK', flush=True)
