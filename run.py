"""Run a project script by name: python run.py research_etf_expectations.py analyze."""
from pathlib import Path
import os
import runpy
import sys
from project_paths import ROOT, SOURCE_DIRS, source_path


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ('--list', '-l'):
        import json
        registry = json.loads((ROOT / 'project_structure.json').read_text(encoding='utf-8'))
        sources = dict(registry['sources'])
        for folder in SOURCE_DIRS:
            for path in (ROOT / folder).glob('*.py'):
                sources.setdefault(path.name, path.relative_to(ROOT).as_posix())
        for name, path in sorted(sources.items(), key=lambda r: (r[1], r[0])):
            print(f'{name:48} {path}')
        return
    name = sys.argv.pop(1)
    if not name.endswith('.py'):
        name += '.py'
    path = source_path(name).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file() or path == Path(__file__).resolve():
        raise SystemExit(f'Unknown project script: {name}')
    os.chdir(ROOT)
    sys.argv[0] = str(path)
    runpy.run_path(str(path), run_name='__main__')


if __name__ == '__main__':
    main()
