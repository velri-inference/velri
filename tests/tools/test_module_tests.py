"""Exercise the runner with a non-CMake project, outside its repository."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

RUNNER = Path(__file__).resolve().parents[2] / 'tools' / 'module_tests.py'


class ModuleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / 'other project'
        self.root.mkdir()
        (self.root / 'lib').mkdir()
        (self.root / 'lib' / 'x.py').write_text('value = 42\n', encoding='utf-8')
        (self.root / 'neighbor.py').touch()

    def invoke(self, modules, *args):
        config = self.root / 'suites.json'
        config.write_text(json.dumps({'modules': modules}), encoding='utf-8')
        return subprocess.run([sys.executable, str(RUNNER), '-c', str(config), *args],
                              cwd=self.root.parent, capture_output=True, text=True)

    def test_only_selected_module_and_all_its_tests(self):
        (self.root / 'check.py').write_text(
            'from pathlib import Path\nfrom lib import x\n'
            'assert x.value == 42 and not Path("neighbor.py").exists()\n'
            'Path("result").write_text("42")\n', encoding='utf-8')
        suites = {'one': {'files': ['lib', 'check.py'], 'tests': [
            ['{python}', 'check.py'],
            ['{python}', '-c', 'print(open("result").read(), "{module}")']]},
            'two': {'files': ['missing']}}
        result = self.invoke(suites, 'one')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('42 one', result.stdout)
        self.assertFalse((self.root / 'result').exists())
        self.assertNotEqual(self.invoke(suites, 'unknown').returncode, 0)

    def test_failure_does_not_hide_later_tests_or_leak_files(self):
        result = self.invoke({
            'bad': {'files': ['lib'], 'tests': [
                ['{python}', '-c', 'open("marker", "w").close(); raise SystemExit(4)'],
                ['{python}', '-c', 'print(6 * 7)']]},
            'good': {'files': ['neighbor.py'], 'tests': [
                ['{python}', '-c', 'import os; assert not os.path.exists("marker")']]}})
        self.assertEqual(result.returncode, 1)
        self.assertIn('42', result.stdout.splitlines())
        self.assertIn('[good] PASS', result.stdout)

    def test_rejects_missing_inputs_escapes_and_empty_tests(self):
        for entry in ('missing', '../outside', str(self.root), '.'):
            with self.subTest(entry=entry):
                result = self.invoke({'x': {'files': [entry], 'tests': [['{python}', '-V']]}})
                self.assertNotEqual(result.returncode, 0)
        self.assertNotEqual(self.invoke({'x': {'files': ['lib'], 'tests': []}}).returncode, 0)

    def test_nested_symlink_is_not_followed(self):
        try:
            (self.root / 'lib' / 'alias').symlink_to(self.root / 'neighbor.py')
        except OSError as exc:
            self.skipTest(str(exc))
        result = self.invoke({'x': {'files': ['lib'], 'tests': [['{python}', '-V']]}})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('symlink', result.stderr)


if __name__ == '__main__':
    unittest.main()
