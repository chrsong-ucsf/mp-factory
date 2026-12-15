import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / 'code/evaluation/search_jhu_inputs.py'
spec = importlib.util.spec_from_file_location('jhu_search', MODULE)
search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(search)


class CoverageTests(unittest.TestCase):
    def test_symlinks_are_reported_and_not_followed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'source'
            root.mkdir()
            outside = Path(tmp) / 'outside'
            outside.mkdir()
            (outside / 'ct.nii.gz').write_bytes(b'private')
            (root / 'linked').symlink_to(outside, target_is_directory=True)
            (root / 'linked_file').symlink_to(outside / 'ct.nii.gz')
            (root / 'ordinary').write_bytes(b'ok')
            paths, gaps = search.walk_source(root)
            self.assertEqual([p.name for p in paths], ['ordinary'])
            self.assertEqual({g['kind'] for g in gaps},
                             {'skipped_directory_symlink', 'skipped_file_symlink'})

    def test_traversal_error_is_reported(self):
        def broken_walk(root, *, followlinks, onerror):
            onerror(PermissionError(13, 'denied', os.fspath(root / 'blocked')))
            return iter(())
        with patch.object(search.os, 'walk', broken_walk):
            paths, gaps = search.walk_source(Path('/approved'))
            self.assertEqual(list(paths), [])
            self.assertEqual(gaps[0]['kind'], 'traversal_error')
            self.assertEqual(gaps[0]['errno'], 13)


if __name__ == '__main__':
    unittest.main()
