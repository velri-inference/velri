#!/usr/bin/env python3
"""Count first-parent changes introducing forbidden project includes, without checkout."""

import argparse
import json
from pathlib import Path
import posixpath
import re
import subprocess


# Preserve quoted paths and ignore commented-out directives.
TOKENS = re.compile(rb'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/', re.S)
INCLUDE = re.compile(rb'^[ \t]*#[ \t]*include[ \t]*(?:"([^"\n]+)"|<([^>\n]+)>)', re.M)


def includes(data):
    def strip(match):
        token = match[0]
        return b' ' + b'\n' * token.count(b'\n') if token.startswith(b'/') else token

    code = TOKENS.sub(strip, data.replace(b'\\\r\n', b'').replace(b'\\\n', b''))
    return [(bool(m[1]), (m[1] or m[2]).decode(errors='surrogateescape').replace('\\', '/'))
            for m in INCLUDE.finditer(code)]


def git(root, *args, data=None):
    return subprocess.run(['git', *args], cwd=root, input=data, stdout=subprocess.PIPE,
                          check=True).stdout


def snapshot(root, commit):
    files = {}
    for row in git(root, 'ls-tree', '-rz', commit).split(b'\0'):
        if row:
            meta, name = row.split(b'\t', 1)
            mode, _, oid = meta.split()
            if mode.startswith(b'100'):
                files[name.decode(errors='surrogateescape')] = oid
    return files


def load_includes(root, cache, ids):
    missing = set(ids) - cache.keys()
    if not missing:
        return
    data = git(root, 'cat-file', '--batch', data=b''.join(oid + b'\n' for oid in missing))
    pos = 0
    for _ in missing:
        end = data.index(b'\n', pos)
        oid, _, size = data[pos:end].split()
        pos = end + 1
        cache[oid] = includes(data[pos:pos + int(size)])
        pos += int(size) + 1


def within(path, roots):
    return any(path == prefix or path.startswith(prefix + '/') for prefix in roots)


def violations(sources, files, cache, spec, dirs):
    edges = set()
    allowed = spec['paths'] + spec['allow']
    for source, oid in sources.items():
        for local, header in cache[oid]:
            search = [posixpath.dirname(source), *dirs] if local else dirs
            for base in search:
                target = posixpath.normpath(posixpath.join(base, header))
                if target in files:
                    if not within(target, allowed):
                        edges.add((source, target))
                    break
    return edges


def analyze(root, policy, modules, last):
    commits = git(root, 'rev-list', '--first-parent', 'HEAD').decode().splitlines()
    baseline = last is not None and len(commits) > last
    if baseline:
        commits = commits[:last + 1]
    cache = {}
    previous = {name: ({}, set()) for name in modules}
    stats = {name: dict(changes=0, regressions=0, events=[]) for name in modules}
    for index, commit in enumerate(reversed(commits)):
        files = snapshot(root, commit)
        for name, spec in modules.items():
            sources = {p: oid for p, oid in files.items()
                       if p.endswith(tuple(policy['extensions'])) and within(p, spec['paths'])
                       and not posixpath.basename(p).startswith(tuple(policy.get('exclude_prefixes', [])))}
            old_sources, old = previous[name]
            load_includes(root, cache, sources.values())
            edges = violations(sources, files, cache, spec, policy['include_dirs'])
            previous[name] = sources, edges
            if (baseline and index == 0) or sources == old_sources:
                continue
            # Do not attribute changes in include resolution to an untouched source.
            added = sorted((s, t) for s, t in edges - old if sources[s] != old_sources.get(s))
            removed = sorted((s, t) for s, t in old - edges if sources.get(s) != old_sources[s])
            row = stats[name]
            row['changes'] += 1
            row['regressions'] += bool(added)
            if added or removed:
                row['events'].append(dict(commit=commit, added=added, removed=removed))
    for name, row in stats.items():
        row['current'] = sorted(previous[name][1])
    return dict(head=commits[0], commits=len(commits) - int(baseline), modules=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', type=Path, default=Path('module-boundaries.json'))
    parser.add_argument('--last', type=int, help='last N first-parent commits')
    parser.add_argument('--details', action='store_true')
    parser.add_argument('--json', action='store_true')
    parser.add_argument('modules', nargs='*')
    args = parser.parse_args()
    if args.last is not None and args.last < 1:
        parser.error('--last must be positive')
    try:
        policy = json.loads(args.config.read_text(encoding='utf-8'))
        names = policy['modules']
        unknown = set(args.modules) - names.keys()
        if unknown:
            parser.error('unknown modules: ' + ', '.join(sorted(unknown)))
        modules = {name: names[name] for name in args.modules or names}
        root = args.config.resolve().parent
        if git(root, 'rev-parse', '--show-prefix').strip():
            parser.error('place the policy in the Git repository root')
        report = analyze(root, policy, modules, args.last)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"HEAD {report['head'][:10]} | {report['commits']} first-parent commits | current policy")
    print(f"{'module':<18} {'new/changes':>12} {'rate':>8} {'open edges':>12}")
    for name, row in report['modules'].items():
        count, total = row['regressions'], row['changes']
        rate = f'{count / total:.1%}' if total else '-'
        print(f"{name:<18} {str(count) + '/' + str(total):>12} {rate:>8} {len(row['current']):>12}")
        if args.details:
            for event in row['events']:
                for sign, kind in [('+', 'added'), ('-', 'removed')]:
                    for source, target in event[kind]:
                        print(f"  {event['commit'][:10]} {sign} {source} -> {target}")
            for source, target in row['current']:
                print(f'  HEAD       ! {source} -> {target}')


if __name__ == '__main__':
    main()
