from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QFormLayout, QHBoxLayout, QTabWidget, QVBoxLayout, QWidget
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
        self.resize(720, 620)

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

    def set_language(self, language: str) -> None:
        english = language == "en"
        self.motion_checkbox.setText("Enable UI animation" if english else "启用界面动效")
        self.apply_button.setText("Apply" if english else "应用")
        self.save_button.setText("Save" if english else "保存")
        self.cancel_button.setText("Cancel" if english else "取消")
