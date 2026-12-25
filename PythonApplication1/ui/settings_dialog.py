from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QTabWidget, QVBoxLayout, QWidget,
)
from config import DEFAULT_BACKUP_TEMPLATE, DEFAULT_PRODUCT_NAME_TEMPLATE
from core.file_manager import backup_name
from core.task_scheduler import format_product_name
from ui.effects import MotionButton


class SettingsDialog(QDialog):
    language_changed = Signal(str)
    theme_changed = Signal(str)
    motion_changed = Signal(bool)
    apply_requested = Signal()
    save_requested = Signal()
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("设置")
        self.resize(720, 640)

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        self.general_page = QWidget()
        self.general_layout = QFormLayout(self.general_page)
        self.language_combo = QComboBox()
        self.language_combo.addItem("中文", "zh-CN")
        self.language_combo.addItem("English", "en")
        self.language_combo.currentIndexChanged.connect(
            lambda: self.language_changed.emit(self.language_combo.currentData())
        )
        self.general_layout.addRow("界面语言:", self.language_combo)

        self.theme_combo = QComboBox()
        self.theme_combo.addItem("夜间模式", "dark")
        self.theme_combo.addItem("白天模式", "light")
        self.theme_combo.currentIndexChanged.connect(
            lambda: self.theme_changed.emit(self.theme_combo.currentData())
        )
        self.general_layout.addRow("界面主题:", self.theme_combo)
        self.motion_checkbox = QCheckBox("启用界面动效")
        self.motion_checkbox.setChecked(True)
        self.motion_checkbox.toggled.connect(self.motion_changed.emit)
        self.general_layout.addRow(self.motion_checkbox)

        self.backup_dir = ""
        self.english = False
        self.backup_edit = QLineEdit(DEFAULT_BACKUP_TEMPLATE)
        self.backup_edit.setClearButtonEnabled(True)
        self.backup_hint = QLabel()
        self.backup_preview = QLabel()
        for label in (self.backup_hint, self.backup_preview):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
        self.general_layout.addRow("备份命名模板:", self.backup_edit)
        self.general_layout.addRow(self.backup_hint)
        self.general_layout.addRow(self.backup_preview)

        self.product_name_edit = QLineEdit(DEFAULT_PRODUCT_NAME_TEMPLATE)
        self.product_name_edit.setClearButtonEnabled(True)
        self.product_name_hint = QLabel()
        self.product_name_preview = QLabel()
        for label in (self.product_name_hint, self.product_name_preview):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
        self.general_layout.addRow("Product 显示模板:", self.product_name_edit)
        self.general_layout.addRow(self.product_name_hint)
        self.general_layout.addRow(self.product_name_preview)

        self.tabs.addTab(self.general_page, "常规")

        self.model_page = QWidget()
        self.model_layout = QVBoxLayout(self.model_page)
        self.tabs.addTab(self.model_page, "SAM2 序列追踪模型")

        self.crop_page = QWidget()
        self.crop_layout = QVBoxLayout(self.crop_page)
        self.tabs.addTab(self.crop_page, "边缘与全局 360° 裁剪")

        self.action_row = QHBoxLayout()
        self.action_row.addStretch(1)
        self.apply_button = MotionButton("应用")
        self.apply_button.clicked.connect(self.apply_requested.emit)
        self.save_button = MotionButton("保存")
        self.save_button.setObjectName("primaryBtn")
        self.save_button.clicked.connect(self.save_requested.emit)
        self.cancel_button = MotionButton("取消")
        self.cancel_button.clicked.connect(self.cancel_requested.emit)
        self.action_row.addWidget(self.apply_button)
        self.action_row.addWidget(self.save_button)
        self.action_row.addWidget(self.cancel_button)
        layout.addLayout(self.action_row)

        self.backup_edit.textChanged.connect(self.refresh_backup_preview)
        self.product_name_edit.textChanged.connect(self.refresh_backup_preview)
        self.set_language("zh-CN")

    def set_backup_dir(self, folder):
        self.backup_dir = folder
        self.refresh_backup_preview()

    def refresh_backup_preview(self):
        if self.backup_dir:
            prefix = "Preview: " if self.english else "预览："
        else:
            prefix = "Example: " if self.english else "示例："

        try:
            from core.prb_backup import prb_filename
            name = prb_filename(backup_name(self.backup_dir or "ITEM-10001/spin", self.backup_edit.text()))
            self.backup_preview.setText(prefix + name)
            backup_valid = True
        except ValueError as exc:
            self.backup_preview.setText("Invalid name or placeholder" if self.english else str(exc))
            backup_valid = False

        try:
            sample_dir = self.backup_dir or "2026/ITEM-10001/spin"
            prod = format_product_name(
                self.product_name_edit.text(),
                task_id=1,
                directory=sample_dir,
                auto_name="ITEM-10001 / spin" if not self.backup_dir else "",
            )
            self.product_name_preview.setText(prefix + prod)
            product_valid = True
        except ValueError as exc:
            self.product_name_preview.setText("Invalid display template" if self.english else str(exc))
            product_valid = False

        valid = backup_valid and product_valid
        self.apply_button.setEnabled(valid)
        self.save_button.setEnabled(valid)

    def set_language(self, language: str) -> None:
        english = language == "en"
        self.english = english
        self.general_layout.labelForField(self.backup_edit).setText(
            "Backup name template (.prb):" if english else "备份命名模板 (.prb):"
        )
        self.backup_hint.setText(
            "Saved as a single .prb archive and reused automatically when originals match. "
            "{folder} folder · {parent} parent · {date} YYYYMMDD · {time} HHMMSS." if english else
            "保存为单个 .prb 备份文件；若目录中已有相同原图的 .prb 会自动复用，不重复备份。"
            "{folder} 当前目录 · {parent} 上级目录 · {date} 日期 · {time} 时间。"
        )
        self.general_layout.labelForField(self.product_name_edit).setText(
            "Product display template:" if english else "Product 显示模板:"
        )
        self.product_name_hint.setText(
            "{id} task # · {auto} unique folder · {folder} folder · {parent} parent · "
            "{grandparent} grandparent · {path} full path" if english else
            "{id} 任务编号 · {auto} 自动去重目录 · {folder} 当前目录 · {parent} 上级目录 · "
            "{grandparent} 上上级目录 · {path} 完整路径"
        )
        self.refresh_backup_preview()
        self.motion_checkbox.setText("Enable UI animation" if english else "启用界面动效")
        self.apply_button.setText("Apply" if english else "应用")
        self.save_button.setText("Save" if english else "保存")
        self.cancel_button.setText("Cancel" if english else "取消")
