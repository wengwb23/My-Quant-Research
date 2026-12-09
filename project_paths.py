"""Project locations and the shared import search path; no market-data side effects."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parent
SOURCE_DIRS = ('src', 'research/scripts', 'tools', 'tests', 'research/legacy')
for relative in reversed(SOURCE_DIRS):
    location = str(ROOT / relative)
    if location not in sys.path:
        sys.path.insert(0, location)


def source_path(name):
    """Resolve a named source file without depending on the current working directory."""
    registry = ROOT / 'project_structure.json'
    mapping = json.loads(registry.read_text(encoding='utf-8'))['sources'] if registry.exists() else {}
    name = str(name)
    if name in mapping:
        return ROOT / mapping[name]
    direct = ROOT / name
    if direct.is_file():
        return direct
    candidates = [ROOT / folder / name for folder in SOURCE_DIRS if (ROOT / folder / name).is_file()]
    if len(candidates) > 1:
        raise ValueError(f'Ambiguous script name: {name}; use its relative path')
    return candidates[0] if candidates else direct


def run_source(name, namespace):
    path = source_path(name)
    namespace['__file__'] = str(path)
    exec(compile(path.read_bytes(), str(path), 'exec'), namespace, namespace)
