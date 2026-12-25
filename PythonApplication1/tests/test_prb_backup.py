"""Unit tests for Photo Robot Backup (.prb) archive creation, auto-reuse, restore, and direct preview."""
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from config import SUPPORTED_EXTENSIONS
from core.file_manager import ensure_prb_backup, scan_image_sequence
from core.prb_backup import (
    PRB_IMAGES_PREFIX,
    PrbImageRef,
    is_prb_file,
    read_prb_image_bytes,
    read_prb_manifest,
    restore_from_prb,
)
from core.restore import Replacement, digest, list_backup_folders, restore_from_backup_folder, restore_images


class PrbBackupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve() / "SKU-101" / "spin"
        self.root.mkdir(parents=True)
        self.paths = []
        for i in range(3):
            p = self.root / f"frame_{i:02d}.png"
            Image.new("RGB", (64, 48), (30 + i * 40, 80, 120)).save(p)
            self.paths.append(p)

    def test_create_reuse_and_scan_ignores_prb(self):
        prb1, orig1, reused1 = ensure_prb_backup(str(self.root), self.paths, "{parent}_backup")
        self.assertFalse(reused1)
        self.assertTrue(is_prb_file(prb1))
        self.assertEqual(prb1.name, "SKU-101_backup.prb")
        self.assertEqual(scan_image_sequence(str(self.root)), self.paths)

        manifest = read_prb_manifest(prb1)
        self.assertEqual(manifest["format"], "PRB")
        self.assertEqual(len(manifest["files_by_name"]), 3)

        # Second call on unchanged originals must reuse existing .prb without duplicating
        prb2, orig2, reused2 = ensure_prb_backup(str(self.root), self.paths, "{parent}_backup")
        self.assertTrue(reused2)
        self.assertEqual(prb2, prb1)
        self.assertEqual(orig2, orig1)
        self.assertEqual(len(list(self.root.glob("*.prb"))), 1)

    def test_restore_keeps_prb_and_rerun_reuses_without_duplication(self):
        prb, orig_digests, reused = ensure_prb_backup(str(self.root), self.paths, "{folder}_orig")
        self.assertFalse(reused)
        raw_originals = {p.name: p.read_bytes() for p in self.paths}

        # Simulate processing overwrite
        replacements = []
        for p in self.paths:
            Image.new("RGB", (64, 48), (255, 255, 255)).save(p)
            replacements.append(Replacement(p.name, orig_digests[p.name], digest(p)))

        # Task-level restore via restore_images (keeps .prb by default)
        restore_images(self.root, prb, replacements, remove_backup=False)
        self.assertTrue(prb.is_file())
        for p in self.paths:
            self.assertEqual(p.read_bytes(), raw_originals[p.name])

        # Re-importing / re-processing after restore auto-reuses the exact same .prb!
        prb_again, _, reused_again = ensure_prb_backup(str(self.root), self.paths, "{folder}_orig")
        self.assertTrue(reused_again)
        self.assertEqual(prb_again, prb)
        self.assertEqual(len(list(self.root.glob("*.prb"))), 1)

        # Manual restore via RestoreDialog API (restore_from_backup_folder) also keeps .prb
        for p in self.paths:
            Image.new("RGB", (64, 48), (240, 240, 240)).save(p)
        restored_names = restore_from_backup_folder(prb, SUPPORTED_EXTENSIONS, self.root)
        self.assertEqual(set(restored_names), {p.name for p in self.paths})
        self.assertTrue(prb.is_file())
        for p in self.paths:
            self.assertEqual(p.read_bytes(), raw_originals[p.name])

        # Still reuses the same .prb!
        prb_third, _, reused_third = ensure_prb_backup(str(self.root), self.paths, "{folder}_orig")
        self.assertTrue(reused_third)
        self.assertEqual(prb_third, prb)
        self.assertEqual(len(list(self.root.glob("*.prb"))), 1)

    def test_changed_originals_create_new_prb_without_overwriting_old(self):
        prb1, _, _ = ensure_prb_backup(str(self.root), self.paths, "{folder}_orig")
        # Modify one image on disk -> must NOT reuse old .prb and must NOT overwrite it
        Image.new("RGB", (64, 48), (200, 10, 10)).save(self.paths[0])
        prb2, _, reused = ensure_prb_backup(str(self.root), self.paths, "{folder}_orig")
        self.assertFalse(reused)
        self.assertNotEqual(prb2, prb1)
        self.assertEqual(prb2.name, "spin_orig_2.prb")
        self.assertTrue(prb1.is_file() and prb2.is_file())

    def test_corrupted_prb_not_reused_and_restore_fails_safely(self):
        prb1, _, _ = ensure_prb_backup(str(self.root), self.paths, "{folder}_orig")
        # Corrupt one image inside the .prb archive while keeping manifest intact
        bad_prb = self.root / "corrupt.prb"
        with zipfile.ZipFile(prb1, "r") as zin, zipfile.ZipFile(bad_prb, "w", compression=zipfile.ZIP_STORED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == f"{PRB_IMAGES_PREFIX}{self.paths[0].name}":
                    data = b"X" * len(data)
                zout.writestr(item, data)
        prb1.unlink()

        with self.assertRaises(ValueError):
            restore_from_prb(bad_prb, self.root)

        # Auto-detect must reject the corrupted .prb and create a fresh valid one
        fresh, _, reused = ensure_prb_backup(str(self.root), self.paths, "{folder}_orig")
        self.assertFalse(reused)
        self.assertNotEqual(fresh, bad_prb)

    def test_list_backups_includes_prb_and_legacy_folders(self):
        prb, _, _ = ensure_prb_backup(str(self.root), self.paths, "{folder}_orig")
        legacy = self.root / "legacy_backup"
        legacy.mkdir()
        (legacy / "frame_00.png").write_bytes(self.paths[0].read_bytes())

        listed = [path for path, _count, _mtime in list_backup_folders(self.root, SUPPORTED_EXTENSIONS)]
        self.assertIn(prb, listed)
        self.assertIn(legacy, listed)

    def test_direct_prb_preview_decode(self):
        prb, _, _ = ensure_prb_backup(str(self.root), self.paths, "{folder}_orig")
        raw = read_prb_image_bytes(prb, self.paths[0].name)
        self.assertEqual(raw, self.paths[0].read_bytes())
        try:
            from ui.preview_loader import decode_preview
        except ImportError:
            self.skipTest("PySide6 not installed")
        qimg = decode_preview(PrbImageRef(prb, self.paths[0].name), 128)
        self.assertFalse(qimg.isNull())
        self.assertEqual(qimg.width(), 64)
        self.assertEqual(qimg.height(), 48)


if __name__ == "__main__":
    unittest.main()
