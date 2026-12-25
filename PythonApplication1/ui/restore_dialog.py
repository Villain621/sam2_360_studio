"""Manual .prb and legacy backup folder restore dialog (no SQLite database required)."""
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QVBoxLayout,
)

from config import SUPPORTED_EXTENSIONS
from core.prb_backup import is_prb_file, read_prb_manifest
from core.restore import list_backup_folders, restore_from_backup_folder
from ui.effects import MotionButton


class RestoreDialog(QDialog):
    """Pick a .prb backup archive (or legacy backup folder) and restore original images."""

    restored = Signal(str)  # emits restored target directory

    def __init__(self, initial_dir: str = "", parent=None, english: bool = False, active_dirs=()):
        super().__init__(parent)
        self.en = english
        self._active_dirs = {Path(p).resolve() for p in active_dirs}
        self.setWindowTitle(self.t("还原原图备份", "Restore Original Backup"))
        self.resize(640, 430)
        self._target_dir = ""
        self._selected_backup = None

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        target_row = QHBoxLayout()
        target_label = QLabel(self.t("目标目录:", "Target:"))
        self.target_edit = QLineEdit()
        self.target_edit.setReadOnly(True)
        self.target_edit.setPlaceholderText(self.t("选择需要还原的产品图片目录...", "Select the product image folder to restore..."))
        self.browse_target_btn = MotionButton(self.t("选择目录", "Browse"))
        self.browse_target_btn.clicked.connect(self._browse_target)
        target_row.addWidget(target_label)
        target_row.addWidget(self.target_edit, 1)
        target_row.addWidget(self.browse_target_btn)
        layout.addLayout(target_row)

        hint = QLabel(self.t(
            "从下方选择 .prb 专有备份文件或历史备份子目录，也可点击“选择 .prb 备份…”手动指定（.prb 还原后自动保留并在重跑时复用，不重复生成新备份）。",
            "Choose a .prb backup archive or legacy backup subfolder below, or browse a .prb file (.prb backups are kept and automatically reused on rerun).",
        ))
        hint.setObjectName("mutedText")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.list_widget = QListWidget()
        self.list_widget.currentItemChanged.connect(self._on_selection_changed)
        self.list_widget.itemDoubleClicked.connect(lambda *_: self._restore_selected())
        layout.addWidget(self.list_widget, 1)

        self.status_label = QLabel()
        self.status_label.setObjectName("mutedText")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        actions = QHBoxLayout()
        self.browse_backup_btn = MotionButton(self.t("选择 .prb 备份…", "Browse .prb…"))
        self.browse_backup_btn.clicked.connect(self._browse_backup)
        self.restore_btn = MotionButton(self.t("还原原图", "Restore Originals"))
        self.restore_btn.setObjectName("primaryBtn")
        self.restore_btn.setEnabled(False)
        self.restore_btn.clicked.connect(self._restore_selected)
        self.close_btn = MotionButton(self.t("关闭", "Close"))
        self.close_btn.clicked.connect(self.reject)
        actions.addWidget(self.browse_backup_btn)
        actions.addStretch(1)
        actions.addWidget(self.restore_btn)
        actions.addWidget(self.close_btn)
        layout.addLayout(actions)

        if initial_dir and Path(initial_dir).is_dir():
            self.set_target_dir(initial_dir)
        else:
            self._update_status()

    def t(self, zh: str, en: str) -> str:
        return en if self.en else zh

    def set_target_dir(self, folder: str) -> None:
        self._target_dir = str(Path(folder).resolve())
        self.target_edit.setText(self._target_dir)
        self.list_widget.clear()
        self._selected_backup = None
        backups = list_backup_folders(self._target_dir, SUPPORTED_EXTENSIONS)
        for path, count, mtime in backups:
            stamp = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
            badge = "[PRB]" if is_prb_file(path) else self.t("[旧目录]", "[Folder]")
            text = (
                f"{badge} {path.name}   ·   {count} images   ·   {stamp}"
                if self.en
                else f"{badge} {path.name}   ·   {count} 张图片   ·   {stamp}"
            )
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, (path, count))
            item.setToolTip(str(path))
            self.list_widget.addItem(item)
        if backups:
            self.list_widget.setCurrentRow(0)
        self._update_status()

    def _browse_target(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, self.t("选择需要还原的产品图片目录", "Select Product Folder"), self._target_dir
        )
        if folder:
            self.set_target_dir(folder)

    def _browse_backup(self) -> None:
        start = self._target_dir or ""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            self.t("选择 Photo Robot Backup (.prb) 文件", "Select Photo Robot Backup (.prb)"),
            start,
            "Photo Robot Backup (*.prb)",
        )
        if not file_path:
            return
        backup = Path(file_path).resolve()
        try:
            manifest = read_prb_manifest(backup)
            count = len(manifest["files_by_name"])
        except Exception as exc:
            QMessageBox.warning(
                self,
                self.t("无效的 .prb 文件", "Invalid .prb File"),
                str(exc),
            )
            return
        target = Path(self._target_dir) if self._target_dir else backup.parent
        self._target_dir = str(target.resolve())
        self.target_edit.setText(self._target_dir)
        self._selected_backup = (backup, count)
        self.list_widget.clearSelection()
        self.restore_btn.setEnabled(True)
        self.status_label.setText(
            f"Backup: {backup.name} ({count} images) → {self._target_dir}"
            if self.en
            else f"已选备份：{backup.name}（{count} 张图片）→ 还原至 {self._target_dir}"
        )

    def _on_selection_changed(self, current, _previous) -> None:
        if current is None:
            self._selected_backup = None
        else:
            self._selected_backup = current.data(Qt.ItemDataRole.UserRole)
        self._update_status()

    def _update_status(self) -> None:
        if not self._target_dir:
            self.status_label.setText(self.t("请先选择产品目录或 .prb 备份文件。", "Choose a product folder or .prb backup file first."))
            self.restore_btn.setEnabled(False)
            return
        if not self._selected_backup:
            self.status_label.setText(self.t(
                "未在当前目录检测到 .prb 备份或备份子目录，可点击“选择 .prb 备份…”手动选择。",
                "No .prb backups or backup subfolders found here. Use 'Browse .prb…' to pick one.",
            ))
            self.restore_btn.setEnabled(False)
            return
        path, count = self._selected_backup
        self.restore_btn.setEnabled(True)
        self.status_label.setText(
            f"Ready: {path.name} ({count} images) → {self._target_dir}"
            if self.en
            else f"将用备份 {path.name} 中的 {count} 张原图覆盖还原到 {self._target_dir}"
        )

    def _restore_selected(self) -> None:
        if not self._selected_backup or not self._target_dir:
            return
        if Path(self._target_dir).resolve() in self._active_dirs:
            QMessageBox.warning(
                self,
                self.t("目录正在处理中", "Folder In Use"),
                self.t("该目录仍有排队或运行中的任务，请先取消或等待完成后再还原。", "A task is currently using this folder. Cancel or wait for it first."),
            )
            return
        backup, count = self._selected_backup
        prb_mode = is_prb_file(backup)
        note_zh = (
            "还原完成后将保留该 .prb 备份文件，下次重新处理该目录时自动复用，不会重复备份。"
            if prb_mode
            else "还原校验成功后将自动删除该旧版备份目录。"
        )
        note_en = (
            "The .prb backup file will be kept and automatically reused when reprocessing this folder."
            if prb_mode
            else "The legacy backup folder will be removed after verified restore."
        )
        answer = QMessageBox.question(
            self,
            self.t("确认还原原图", "Confirm Restore"),
            self.t(
                f"确定用备份“{backup.name}”中的 {count} 张原图覆盖还原到：\n{self._target_dir}\n\n{note_zh}",
                f"Restore {count} images from '{backup.name}' into:\n{self._target_dir}\n\n{note_en}",
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            restored = restore_from_backup_folder(backup, SUPPORTED_EXTENSIONS, self._target_dir)
        except Exception as exc:
            QMessageBox.warning(
                self,
                self.t("还原失败", "Restore Failed"),
                str(exc),
            )
            return
        if prb_mode:
            done_zh = f"已成功还原 {len(restored)} 张原图，并保留 {backup.name}（下次重跑自动复用）。"
            done_en = f"Restored {len(restored)} original images and kept {backup.name} for automatic reuse."
        elif not backup.exists():
            done_zh = f"已成功还原 {len(restored)} 张原图，并已删除对应备份目录。"
            done_en = f"Restored {len(restored)} original images and removed the backup folder."
        else:
            done_zh = f"已成功还原 {len(restored)} 张原图（备份目录含其他文件，已保留）。"
            done_en = f"Restored {len(restored)} original images (backup folder kept because it contains other files)."
        QMessageBox.information(
            self,
            self.t("还原完成", "Restore Complete"),
            self.t(done_zh, done_en),
        )
        self.restored.emit(self._target_dir)
        self.accept()
