#!/usr/bin/env python3
"""Run project-defined test suites in separate, allowlisted source trees."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def stage(root, work, entry):
    path = Path(entry)
    if path.anchor or not path.parts or '..' in path.parts:
        raise ValueError(f'invalid input path: {entry!r}')
    source = root / path
    if source.resolve() != source:
        raise ValueError(f'symlink in input: {entry}')
    target = work / path
    if source.is_dir():
        # Never follow a link to a module outside the declared tree.
        def check_links(directory, names):
            for name in names:
                item = Path(directory) / name
                if item.is_symlink():
                    raise ValueError(f'symlink in input: {item}')
            return []
        shutil.copytree(source, target, ignore=check_links, dirs_exist_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def strings(value):
    return isinstance(value, list) and value and all(isinstance(x, str) and x for x in value)


def run_module(root, name, spec, defaults):
    if not isinstance(spec, dict) or not strings(spec.get('files')):
        raise ValueError('files must be a non-empty array of paths')
    setup = spec.get('setup', defaults.get('setup', []))
    tests = spec.get('tests', defaults.get('tests'))
    if not isinstance(setup, list) or not isinstance(tests, list) or not tests:
        raise ValueError('expected setup and at least one test command')
    if not all(strings(cmd) for cmd in setup + tests):
        raise ValueError('commands must be non-empty arrays of strings')
    with tempfile.TemporaryDirectory(prefix='module-test-') as tmp:
        work = Path(tmp)
        for entry in spec['files']:
            stage(root, work, entry)
        ok = True
        for phase, commands in [('setup', setup), ('test', tests)]:
            for cmd in commands:
                argv = [arg.replace('{python}', sys.executable).replace('{module}', name)
                        for arg in cmd]
                print(f'[{name}] {phase}: {argv}', flush=True)
                result = subprocess.run(argv, cwd=work)
                if result.returncode:
                    print(f'[{name}] {phase} exited {result.returncode}', file=sys.stderr)
                    if phase == 'setup':
                        return False
                    ok = False
        return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', type=Path, default=Path('module-tests.json'))
    parser.add_argument('--list', action='store_true', help='list configured modules')
    parser.add_argument('modules', nargs='*', help='module names (default: all)')
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not isinstance(config, dict) or not isinstance(config.get('modules'), dict) or not config['modules']:
        parser.error('expected a non-empty modules object')
    modules = config['modules']
    if args.list:
        print(*modules, sep='\n')
        return 0
    unknown = set(args.modules) - modules.keys()
    if unknown:
        parser.error('unknown modules: ' + ', '.join(sorted(unknown)))
    failed = []
    for name in dict.fromkeys(args.modules or modules):
        try:
            passed = run_module(args.config.resolve().parent, name, modules[name], config)
        except (OSError, ValueError) as exc:
            print(f'[{name}] {exc}', file=sys.stderr)
            passed = False
        print(f'[{name}] {"PASS" if passed else "FAIL"}', flush=True)
        if not passed:
            failed.append(name)
    if failed:
        print('Failed modules: ' + ', '.join(failed), file=sys.stderr)
    return int(bool(failed))


if __name__ == '__main__':
    sys.exit(main())
