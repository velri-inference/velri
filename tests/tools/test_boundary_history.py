"""Check boundary statistics against a small, disposable Git history."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = Path(__file__).resolve().parents[2] / 'tools' / 'boundary_history.py'


class BoundaryHistory(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.git('init', '-q')
        policy = {'extensions': ['.c', '.h'], 'include_dirs': ['src'],
                  'exclude_prefixes': ['test_'],
                  'modules': {'a': {'paths': ['src/a'], 'allow': ['src/public.h']}}}
        (self.root / 'module-boundaries.json').write_text(json.dumps(policy), encoding='utf-8')
        (self.root / 'src/a').mkdir(parents=True)
        for header in ('public.h', 'b.h', 'c.h'):
            (self.root / 'src' / header).touch()
        self.clean = '#include <public.h>\n/*\n#include "b.h"\n*/\n'
        self.bad = self.clean + '#include "../b.h"\n#include "b.h"\n#include <c.h>\n'
        self.commit(self.clean)

    def git(self, *args):
        subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.org',
                        '-c', 'commit.gpgsign=false', *args], cwd=self.root, check=True)

    def commit(self, text, path='src/a/a.c'):
        (self.root / path).write_text(text, encoding='utf-8')
        self.git('add', '.')
        self.git('commit', '-qm', 'test')

    def report(self, *args):
        data = subprocess.check_output([sys.executable, str(TOOL), '--json', *args], cwd=self.root)
        return json.loads(data)['modules']['a']

    def test_introduce_persist_fix_reintroduce(self):
        self.commit(self.bad)
        self.commit(self.bad + '// still present\n')
        self.commit(self.bad, 'src/a/test_other.c')
        self.commit('unrelated', 'notes')
        self.commit(self.clean)
        self.commit(self.bad)
        (self.root / 'src/a/a.c').write_text(self.clean, encoding='utf-8')
        row = self.report()
        self.assertEqual((row['regressions'], row['changes']), (2, 5))
        self.assertEqual(len(row['events']), 3)
        self.assertEqual(row['events'][1]['removed'], row['current'])
        self.assertEqual(row['current'], [['src/a/a.c', 'src/b.h'], ['src/a/a.c', 'src/c.h']])
        self.assertEqual((self.root / 'src/a/a.c').read_text(encoding='utf-8'), self.clean)

    def test_window_uses_parent_as_baseline(self):
        self.commit(self.bad)
        self.commit(self.bad + '// edit\n')
        row = self.report('--last', '1')
        self.assertEqual((row['regressions'], row['changes']), (0, 1))
        self.assertEqual(len(row['current']), 2)
        self.commit('unrelated', 'notes')
        self.assertEqual(self.report('--last', '1')['changes'], 0)


if __name__ == '__main__':
    unittest.main()
