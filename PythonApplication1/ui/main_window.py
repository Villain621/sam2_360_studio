from datetime import datetime
from collections import deque
from pathlib import Path
import sys
from typing import Dict, List, Optional

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QHeaderView,
    QVBoxLayout,
    QWidget,
)

from config import DEFAULT_BACKUP_TEMPLATE, KeyframePrompt, LOCAL_CFG_MAP, ProcessConfig, SAM2_HF_MODELS
from core.task_manager import BatchTaskManager
from core.task_scheduler import ACTIVE, TERMINAL, capture_sequence, task_display_names
from ui.compare_widget import CompareSliderWidget
from ui.effects import FlowBackdrop, MotionButton
from ui.preview_360_widget import Preview360Widget
from ui.prompt_canvas import PromptCanvasWidget
from ui.settings_dialog import SettingsDialog
from ui.styles import DARK_STYLESHEET, LIGHT_STYLESHEET


class BusyIndicator(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._rotate)
        self.setFixedSize(28, 28)
        self.hide()

    def set_running(self, running: bool) -> None:
        self.setVisible(running)
        if running:
            self._timer.start()
        else:
            self._timer.stop()

    def _rotate(self) -> None:
        self._angle = (self._angle + 30) % 360
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.translate(self.rect().center())
        painter.rotate(self._angle)
        pen = QPen(self.palette().highlight().color(), 3)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawArc(-9, -9, 18, 18, 0, 250 * 16)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SAM 2 360° 产品序列智能去背与居中工作室")
        self.resize(1340, 880)

        self._image_paths: List[Path] = []
        self._keyframe_prompts: Dict[int, KeyframePrompt] = {}
        self._loaded_files = ()
        self._manager = BatchTaskManager(self)
        self._task_rows = {}
        self._general_logs = deque(maxlen=1000)
        self._shown_logs = None
        self._viewed_task_id = None
        self._closing_tasks = False
        self._settings = QSettings("SAM2 360 Studio", "SAM2 360 Studio")
        self._applied_language = "zh-CN"
        self._applied_theme = "dark"
        self._applied_motion = True
        self._committed_language = "zh-CN"
        self._committed_theme = "dark"
        self._committed_settings = {}
        self.settings_dialog = SettingsDialog(self)
        self._build_ui()
        self._manager.restore_finished.connect(self._restore_finished)
        self._manager.task_added.connect(self._add_task_row)
        self._manager.task_changed.connect(self._update_task_row)
        self._manager.task_removed.connect(self._remove_task_row)
        self._manager.queue_changed.connect(self._refresh_queue_summary)
        self._text_translations = {}
        self._placeholder_translations = {}
        self._title_translations = {}
        self._combo_translations = {}
        self.settings_dialog.general_layout.labelForField(
            self.settings_dialog.language_combo
        ).setText("界面语言:")
        self.settings_dialog.general_layout.labelForField(
            self.settings_dialog.theme_combo
        ).setText("界面主题:")
        self._restore_preferences()
        self.settings_dialog.language_changed.connect(self._set_language)
        self.settings_dialog.theme_changed.connect(self._set_theme)
        self.settings_dialog.motion_changed.connect(self._apply_motion)
        self.settings_dialog.apply_requested.connect(self._apply_preferences)
        self.settings_dialog.save_requested.connect(self._save_preferences)
        self.settings_dialog.cancel_requested.connect(self._cancel_preferences)
        self.settings_dialog.finished.connect(self._restore_committed_preferences)

        self.settings_dialog.language_combo.setCurrentIndex(
            max(0, self.settings_dialog.language_combo.findData(self._committed_language))
        )
        self.settings_dialog.theme_combo.setCurrentIndex(
            max(0, self.settings_dialog.theme_combo.findData(self._committed_theme))
        )
        self._committed_settings = self._collect_settings_snapshot()

    def show_settings(self) -> None:
        self.settings_dialog.refresh_backup_preview()
        self.settings_dialog.show()
        self.settings_dialog.raise_()
        self.settings_dialog.activateWindow()

    def _collect_settings_snapshot(self) -> dict:
        return {
            "language": self._applied_language,
            "theme": self._applied_theme,
            "motion_enabled": self._applied_motion,
            "backup_template": self.settings_dialog.backup_edit.text(),
            "model_id": self.model_combo.currentData(),
            "local_checkpoint": self.local_ckpt_edit.text().strip(),
            "infer_max_size": self.infer_size_spin.value(),
            "enable_bidirectional": self.bidir_cb.isChecked(),
            "offload_video_to_cpu": self.offload_cb.isChecked(),
            "enable_subtle_aa": self.aa_cb.isChecked(),
            "aa_sigma": self.aa_sigma_spin.value(),
            "keep_original_size": self.keep_orig_cb.isChecked(),
            "target_width": self.target_w_spin.value(),
            "target_height": self.target_h_spin.value(),
            "margin_pct": self.margin_spin.value(),
        }

    def _apply_settings_snapshot(self, snapshot: dict) -> None:
        self.settings_dialog.backup_edit.setText(snapshot.get("backup_template", DEFAULT_BACKUP_TEMPLATE))
        motion = bool(snapshot.get("motion_enabled", True))
        self.settings_dialog.motion_checkbox.blockSignals(True)
        self.settings_dialog.motion_checkbox.setChecked(motion)
        self.settings_dialog.motion_checkbox.blockSignals(False)
        self._apply_motion(motion)
        model_idx = self.model_combo.findData(snapshot.get("model_id"))
        if model_idx >= 0:
            self.model_combo.blockSignals(True)
            self.model_combo.setCurrentIndex(model_idx)
            self.model_combo.blockSignals(False)
        self.local_ckpt_edit.setText(str(snapshot.get("local_checkpoint", "")))
        self.infer_size_spin.setValue(int(snapshot.get("infer_max_size", 1536)))
        self.bidir_cb.setChecked(bool(snapshot.get("enable_bidirectional", True)))
        self.offload_cb.setChecked(bool(snapshot.get("offload_video_to_cpu", True)))
        self.aa_cb.setChecked(bool(snapshot.get("enable_subtle_aa", True)))
        self.aa_sigma_spin.setValue(float(snapshot.get("aa_sigma", 0.55)))
        self.keep_orig_cb.setChecked(bool(snapshot.get("keep_original_size", False)))
        self.target_w_spin.setValue(int(snapshot.get("target_width", 1600)))
        self.target_h_spin.setValue(int(snapshot.get("target_height", 1600)))
        self.margin_spin.setValue(int(snapshot.get("margin_pct", 8)))

    def _restore_preferences(self) -> None:
        language = self._settings.value("language", "zh-CN")
        theme = self._settings.value("theme", "dark")
        self._applied_language = self._committed_language = language
        self._applied_theme = self._committed_theme = theme
        snapshot = {
            "language": language,
            "theme": theme,
            "backup_template": self._settings.value("backup_template", DEFAULT_BACKUP_TEMPLATE),
            "motion_enabled": self._settings.value("motion_enabled", True, type=bool),
            "model_id": self._settings.value("model_id", self.model_combo.currentData()),
            "local_checkpoint": self._settings.value("local_checkpoint", ""),
            "infer_max_size": int(self._settings.value("infer_max_size", 1536)),
            "enable_bidirectional": self._settings.value("enable_bidirectional", True, type=bool),
            "offload_video_to_cpu": self._settings.value("offload_video_to_cpu", True, type=bool),
            "enable_subtle_aa": self._settings.value("enable_subtle_aa", True, type=bool),
            "aa_sigma": float(self._settings.value("aa_sigma", 0.55)),
            "keep_original_size": self._settings.value("keep_original_size", False, type=bool),
            "target_width": int(self._settings.value("target_width", 1600)),
            "target_height": int(self._settings.value("target_height", 1600)),
            "margin_pct": int(self._settings.value("margin_pct", 8)),
        }
        self._apply_settings_snapshot(snapshot)
        self._committed_settings = snapshot
        self._retranslate_ui(language)
        self._set_theme(theme)

    def _set_language(self, language: str) -> None:
        self._apply_language(language)

    def _set_theme(self, theme: str) -> None:
        self._apply_theme(theme)

    def _apply_language(self, language: str) -> None:
        self._applied_language = language
        self._retranslate_ui(language)
        self.settings_dialog.set_language(language)
        self.settings_dialog.apply_button.setText("Apply" if language == "en" else "应用")
        self.settings_dialog.save_button.setText("Save" if language == "en" else "保存")
        self.settings_dialog.cancel_button.setText("Cancel" if language == "en" else "取消")
        self.compare_widget.set_language(language)
        self.preview_360_widget.set_language(language)
        self._translate_task_controls()

    def _apply_theme(self, theme: str) -> None:
        self._applied_theme = theme
        QApplication.instance().setStyleSheet(
            LIGHT_STYLESHEET if theme == "light" else DARK_STYLESHEET
        )
        self.compare_widget.set_theme(theme)
        self.preview_360_widget.set_theme(theme)
        self.prompt_canvas.set_theme(theme)
        self.centralWidget().set_theme(theme)
        for button in self.findChildren(MotionButton):
            button.set_theme(theme)

    def _apply_motion(self, enabled: bool) -> None:
        self._applied_motion = bool(enabled)
        self.centralWidget().set_motion_enabled(enabled)
        for button in self.findChildren(MotionButton):
            button.set_motion_enabled(enabled)

    def _apply_preferences(self) -> None:
        self._committed_language = self._applied_language
        self._committed_theme = self._applied_theme
        self._committed_settings = self._collect_settings_snapshot()
        for key, value in self._committed_settings.items():
            self._settings.setValue(key, value)

    def _save_preferences(self) -> None:
        self._apply_preferences()
        self.settings_dialog.accept()

    def _cancel_preferences(self) -> None:
        self.settings_dialog.reject()

    def _restore_committed_preferences(self, result: int) -> None:
        if result == self.settings_dialog.DialogCode.Rejected:
            self.settings_dialog.language_combo.blockSignals(True)
            self.settings_dialog.language_combo.setCurrentIndex(
                max(0, self.settings_dialog.language_combo.findData(self._committed_language))
            )
            self.settings_dialog.language_combo.blockSignals(False)
            self.settings_dialog.theme_combo.blockSignals(True)
            self.settings_dialog.theme_combo.setCurrentIndex(
                max(0, self.settings_dialog.theme_combo.findData(self._committed_theme))
            )
            self.settings_dialog.theme_combo.blockSignals(False)
            self._apply_settings_snapshot(self._committed_settings)
            self._apply_language(self._committed_language)
            self._apply_theme(self._committed_theme)

    def _retranslate_ui(self, language: str) -> None:
        translations = {
            "设置": "Settings",
            "常规": "General",
            "SAM2 序列追踪模型": "SAM2 Sequence Tracking",
            "边缘与全局 360° 裁剪": "Edges & Global 360° Crop",
            "SAM 2 360° 产品序列智能去背与居中工作室": "SAM 2 360° Product Sequence Background Removal Studio",
            "1. 序列目录（覆盖前自动无损备份）": "1. Sequence Folder (Automatic Backup Before Overwrite)",
            "选择 360° 产品序列图片目录...": "Select the 360° product image sequence folder...",
            "选择目录": "Browse",
            "未加载序列（处理前自动备份原图）": "No sequence loaded (originals are backed up before processing)",
            "2. SAM 2 序列追踪模型": "2. SAM 2 Sequence Tracking Model",
            "预设模型:": "Preset model:",
            "留空时使用随程序打包的模型权重": "Leave blank to use the bundled model weights",
            "浏览": "Browse",
            "本地权重:": "Local weights:",
            "推理长边上限:": "Maximum inference dimension:",
            "启用正反向双向传播与融合（推荐标注 ≥2 个关键帧）": "Enable forward/backward propagation and fusion (2+ keyframes recommended)",
            "将视频帧卸载到 CPU（低显存推荐）": "Offload video to CPU (recommended for low VRAM)",
            "3. 边缘与 360° 全局居中裁剪": "3. Edges & Global 360° Centered Crop",
            "启用 1px 极轻微抗锯齿（保留锐利硬边缘）": "Enable subtle 1 px anti-aliasing (preserve sharp edges)",
            "抗锯齿 Sigma:": "Anti-aliasing sigma:",
            "ViTMatte 边缘精修：始终启用；优先使用程序目录下的 Vitmatte 权重": "ViTMatte edge refinement is always enabled; bundled weights are preferred",
            "仅替换白底，保持原图尺寸不裁剪": "Replace the background only; keep original dimensions",
            "目标尺寸:": "Target size:",
            "全局四周留白:": "Global margin:",
            "开始批量处理": "Start Batch Processing",
            "提交处理任务": "Submit Task",
            "任务队列": "Task Queue",
            "取消任务": "Cancel Task",
            "查看结果": "View Results",
            "清除记录": "Clear Record",
            "取消全部": "Cancel All",
            "中止": "Cancel",
            "就绪": "Ready",
            "运行日志": "Run Log",
            "当前帧:": "Current frame:",
            "框选模式": "Box Mode",
            "标点微调": "Point Refinement",
            "启用界面动效": "Enable UI animation",
            "清除当前框": "Clear Current Box",
            "撤销标点": "Undo Point",
            "清空当前帧": "Clear Current Frame",
            "清空全部帧": "Clear All Frames",
            "已标注关键帧：无（未标注时默认以第 1 帧中心点追踪）": "Keyframes: none (defaults to the center of frame 1)",
            "1. 多关键帧 Box / 点标注": "1. Multi-keyframe Box / Point Annotation",
            "2. 原图 vs 结果对照": "2. Before vs. After",
            "3. 360° 旋转预览": "3. 360° Turntable Preview",
            "界面语言:": "Language:",
            "界面主题:": "Theme:",
            "夜间模式": "Dark",
            "白天模式": "Light",
            "1. 序列目录（覆盖前自动无损备份）": "1. Sequence Folder (Automatic Backup Before Overwrite)",
            "2. SAM 2 序列追踪模型": "2. SAM 2 Sequence Tracking Model",
            "3. 边缘与 360° 全局居中裁剪": "3. Edges & Global 360° Centered Crop",
            "推荐用法：先用【框选模式】框住整个产品，再切到【标点微调】在黑色进气口等暗部补点（绿点）；随后从当前帧列表选择另一角度并标注，即可触发双向传播融合。": "Suggested: box the product, add foreground points on dark areas, then annotate another angle to enable bidirectional fusion.",
            "已标注关键帧：无（未标注时默认以第 1 帧中心点追踪）": "Keyframes: none (defaults to the center of frame 1)",
        }
        self.setWindowTitle(
            translations["SAM 2 360° 产品序列智能去背与居中工作室"]
            if language == "en"
            else "SAM 2 360° 产品序列智能去背与居中工作室"
        )
        self.settings_dialog.setWindowTitle("Settings" if language == "en" else "设置")
        self.settings_dialog.set_language(language)
        tab_names = (
            ["General", "SAM2 Sequence Tracking", "Edges & Global 360° Crop"]
            if language == "en"
            else ["常规", "SAM2 序列追踪模型", "边缘与全局 360° 裁剪"]
        )
        for index, name in enumerate(tab_names):
            self.settings_dialog.tabs.setTabText(index, name)
        main_tab_names = (
            ["1. Multi-keyframe Box / Point Annotation", "2. Before vs. After", "3. 360° Turntable Preview"]
            if language == "en"
            else ["1. 多关键帧 Box / 点标注", "2. 原图 vs 结果对照", "3. 360° 旋转预览"]
        )
        for index, name in enumerate(main_tab_names):
            self.tabs.setTabText(index, name)

        for widget in self.findChildren(QWidget):
            if not isinstance(widget, QLineEdit) and hasattr(widget, "text") and hasattr(widget, "setText"):
                original = self._text_translations.get(widget)
                if original is None:
                    original = widget.text()
                    self._text_translations[widget] = original
                widget.setText(translations.get(original, original) if language == "en" else original)
            if hasattr(widget, "placeholderText") and hasattr(widget, "setPlaceholderText"):
                original = self._placeholder_translations.get(widget)
                if original is None:
                    original = widget.placeholderText()
                    self._placeholder_translations[widget] = original
                widget.setPlaceholderText(
                    translations.get(original, original) if language == "en" else original
                )
            if isinstance(widget, QGroupBox):
                original = self._title_translations.get(widget)
                if original is None:
                    original = widget.title()
                    self._title_translations[widget] = original
                widget.setTitle(translations.get(original, original) if language == "en" else original)
            if isinstance(widget, QComboBox) and widget is self.model_combo:
                originals = self._combo_translations.setdefault(
                    widget, [widget.itemText(index) for index in range(widget.count())]
                )
                for index, original in enumerate(originals):
                    if language == "en":
                        translated = original.replace("最高精度, 推荐", "Highest accuracy, recommended").replace("均衡", "Balanced").replace("较快", "Faster").replace("极速/低显存", "Fastest/low VRAM")
                    else:
                        translated = original
                    widget.setItemText(index, translated)
        self.settings_dialog.language_combo.setItemText(0, "Chinese" if language == "en" else "中文")
        self.settings_dialog.language_combo.setItemText(1, "English")
        self.settings_dialog.theme_combo.setItemText(0, "Dark" if language == "en" else "夜间模式")
        self.settings_dialog.theme_combo.setItemText(1, "Light" if language == "en" else "白天模式")
        self.settings_dialog.general_layout.labelForField(self.settings_dialog.language_combo).setText(
            "Language:" if language == "en" else "界面语言:"
        )
        self.settings_dialog.general_layout.labelForField(self.settings_dialog.theme_combo).setText(
            "Theme:" if language == "en" else "界面主题:"
        )
        self.compare_widget.set_language(language)
        self.preview_360_widget.set_language(language)
        self.settings_dialog.set_language(language)
        self.prompt_canvas.set_language(language)
        self._translate_annotation_controls(language)
        self._refresh_summary_label()
        self._translate_task_controls()

    def _translate_annotation_controls(self, language):
        english = language == "en"
        labels = (
            (self.clear_box_btn, "清除当前框", "Clear current box"),
            (self.undo_pt_btn, "撤销标点", "Undo last point"),
            (self.clear_cur_btn, "清空当前帧", "Clear current frame"),
            (self.clear_all_btn, "清空全部帧", "Clear all frames"),
            (self.mode_box_btn, "框选模式：拖动鼠标绘制目标框", "Box mode: drag to draw a bounding box"),
            (self.mode_point_btn, "标点微调：左键前景点／右键背景点", "Point refinement: left foreground / right background"),
            (self.settings_btn, "设置", "Settings"),
        )
        for button, zh, en in labels:
            label = en if english else zh
            button.setToolTip(label)
            button.setAccessibleName(label)

    def _dock_settings_button(self, index):
        if not 0 <= index < len(self._preview_footers):
            return
        for layout in self._preview_footers:
            layout.removeWidget(self.settings_btn)
        self._preview_footers[index].addWidget(
            self.settings_btn, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.settings_btn.show()

    def _build_ui(self) -> None:
        central = FlowBackdrop()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(10)

        # The settings button is docked in each active tab's existing footer.
        self.settings_btn = MotionButton("设置", icon_name="settings")
        self.settings_btn.setObjectName("settingsBtn")
        self.settings_btn.clicked.connect(self.show_settings)
        splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(splitter, 1)

        # ================= 左侧控制面板 =================
        left_panel = QWidget()
        left_panel.setMinimumWidth(375)
        left_panel.setMaximumWidth(455)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 8, 0)

        # 1. 目录与文件管理区
        dir_group = QGroupBox("1. 序列目录（覆盖前自动无损备份）")
        dir_layout = QVBoxLayout(dir_group)

        path_row = QHBoxLayout()
        self.input_dir_edit = QLineEdit()
        self.input_dir_edit.setReadOnly(True)
        self.input_dir_edit.textChanged.connect(self.settings_dialog.set_backup_dir)
        self.input_dir_edit.setPlaceholderText("选择 360° 产品序列图片目录...")
        self.browse_btn = MotionButton("选择目录")
        self.browse_btn.clicked.connect(self._choose_input_dir)
        path_row.addWidget(self.input_dir_edit, 1)
        path_row.addWidget(self.browse_btn)
        dir_layout.addLayout(path_row)

        self.seq_info_label = QLabel("未加载序列（处理前自动备份原图）")
        self.seq_info_label.setObjectName("mutedText")
        self.seq_info_label.setWordWrap(True)
        dir_layout.addWidget(self.seq_info_label)
        left_layout.addWidget(dir_group)

        # 2. SAM 2 模型设置区
        model_group = QGroupBox("2. SAM 2 序列追踪模型")
        model_form = QFormLayout(model_group)

        self.model_combo = QComboBox()
        for label, hf_id in SAM2_HF_MODELS.items():
            self.model_combo.addItem(label, hf_id)
        model_form.addRow("预设模型:", self.model_combo)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)

        ckpt_row = QHBoxLayout()
        self.local_ckpt_edit = QLineEdit()
        self.local_ckpt_edit.setPlaceholderText("留空时使用随程序打包的模型权重")
        ckpt_btn = MotionButton("浏览")
        ckpt_btn.clicked.connect(self._choose_local_ckpt)
        ckpt_row.addWidget(self.local_ckpt_edit, 1)
        ckpt_row.addWidget(ckpt_btn)
        model_form.addRow("本地权重:", ckpt_row)

        self.infer_size_spin = QSpinBox()
        self.infer_size_spin.setRange(512, 4096)
        self.infer_size_spin.setSingleStep(128)
        self.infer_size_spin.setValue(1536)
        self.infer_size_spin.setSuffix(" px")
        model_form.addRow("推理长边上限:", self.infer_size_spin)

        self.bidir_cb = QCheckBox("启用正反向双向传播与融合（推荐标注 ≥2 个关键帧）")
        self.bidir_cb.setChecked(True)
        model_form.addRow(self.bidir_cb)

        self.offload_cb = QCheckBox("将视频帧卸载到 CPU（低显存推荐）")
        self.offload_cb.setChecked(True)
        model_form.addRow(self.offload_cb)
        self.settings_dialog.model_layout.addWidget(model_group)

        # 3. 边缘与全局裁剪参数区
        proc_group = QGroupBox("3. 边缘与 360° 全局居中裁剪")
        proc_form = QFormLayout(proc_group)

        self.aa_cb = QCheckBox("启用 1px 极轻微抗锯齿（保留锐利硬边缘）")
        self.aa_cb.setChecked(True)
        proc_form.addRow(self.aa_cb)

        self.aa_sigma_spin = QDoubleSpinBox()
        self.aa_sigma_spin.setRange(0.30, 0.85)
        self.aa_sigma_spin.setSingleStep(0.05)
        self.aa_sigma_spin.setValue(0.55)
        proc_form.addRow("抗锯齿 Sigma:", self.aa_sigma_spin)

        self.vitmatte_info_label = QLabel(
            "ViTMatte 边缘精修：始终启用；优先使用程序目录下的 Vitmatte 权重"
        )
        self.vitmatte_info_label.setWordWrap(True)
        self.vitmatte_info_label.setObjectName("mutedText")
        proc_form.addRow(self.vitmatte_info_label)

        self.keep_orig_cb = QCheckBox("仅替换白底，保持原图尺寸不裁剪")
        self.keep_orig_cb.setChecked(False)
        self.keep_orig_cb.toggled.connect(self._toggle_crop_inputs)
        proc_form.addRow(self.keep_orig_cb)

        size_row = QHBoxLayout()
        self.target_w_spin = QSpinBox()
        self.target_w_spin.setRange(256, 8192)
        self.target_w_spin.setSingleStep(100)
        self.target_w_spin.setValue(1600)
        self.target_h_spin = QSpinBox()
        self.target_h_spin.setRange(256, 8192)
        self.target_h_spin.setSingleStep(100)
        self.target_h_spin.setValue(1600)
        size_row.addWidget(self.target_w_spin)
        size_row.addWidget(QLabel("×"))
        size_row.addWidget(self.target_h_spin)
        proc_form.addRow("目标尺寸:", size_row)

        self.margin_spin = QSpinBox()
        self.margin_spin.setRange(0, 40)
        self.margin_spin.setValue(8)
        self.margin_spin.setSuffix(" %")
        proc_form.addRow("全局四周留白:", self.margin_spin)

        self.settings_dialog.crop_layout.addWidget(proc_group)

        # 4. 执行按钮与忙碌指示器
        btn_row = QHBoxLayout()
        self.start_btn = MotionButton("提交处理任务")
        self.start_btn.setObjectName("primaryBtn")
        self.start_btn.clicked.connect(self._submit_task)
        self.busy_indicator = BusyIndicator()
        btn_row.addWidget(self.start_btn, 1)
        btn_row.addWidget(self.busy_indicator, 0, Qt.AlignVCenter)
        left_layout.addLayout(btn_row)

        self.status_label = QLabel("就绪")
        self.status_label.setObjectName("mutedText")
        left_layout.addWidget(self.status_label)

        # Tasks remain visible while annotating another product.
        self.task_group = QGroupBox("任务队列")
        task_layout = QVBoxLayout(self.task_group)
        self.task_tree = QTreeWidget()
        self.task_tree.setColumnCount(3)
        self.task_tree.setHeaderLabels(["产品目录", "状态", "进度"])
        self.task_tree.setRootIsDecorated(False)
        self.task_tree.setUniformRowHeights(True)
        self.task_tree.setAlternatingRowColors(True)
        self.task_tree.setMinimumHeight(140)
        self.task_tree.setMaximumHeight(230)
        self.task_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.task_tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.task_tree.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.task_tree.currentItemChanged.connect(self._on_task_selected)
        self.task_tree.itemDoubleClicked.connect(lambda *_: self._view_task_results())
        task_layout.addWidget(self.task_tree)
        self.task_stage_label = QLabel("未选择任务")
        self.task_stage_label.setWordWrap(True)
        self.task_stage_label.setMaximumHeight(48)
        task_layout.addWidget(self.task_stage_label)
        task_actions = QHBoxLayout()
        self.task_view_btn = MotionButton("查看结果")
        self.task_view_btn.clicked.connect(self._view_task_results)
        self.task_cancel_btn = MotionButton("取消任务")
        self.task_cancel_btn.clicked.connect(self._cancel_selected_task)
        self.task_remove_btn = MotionButton("清除记录")
        self.task_remove_btn.clicked.connect(self._remove_selected_task)
        for button in (self.task_view_btn, self.task_cancel_btn, self.task_remove_btn):
            button.setEnabled(False)
            task_actions.addWidget(button)
        task_layout.addLayout(task_actions)
        self.task_cancel_all_btn = MotionButton("取消全部")
        self.task_cancel_all_btn.setEnabled(False)
        self.task_cancel_all_btn.clicked.connect(self._cancel_all_tasks)
        restore_row = QHBoxLayout()
        self.restore_btn = MotionButton("还原原图")
        self.restore_btn.setEnabled(False)
        self.restore_btn.clicked.connect(self._restore_selected_task)
        restore_row.addWidget(self.restore_btn)
        restore_row.addWidget(self.task_cancel_all_btn)
        task_layout.addLayout(restore_row)
        left_layout.addWidget(self.task_group)

        # 5. Selected task's log (or general log if no task is selected).
        log_group = QGroupBox("运行日志")
        log_layout = QVBoxLayout(log_group)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(1000)
        log_layout.addWidget(self.log_box)
        left_layout.addWidget(log_group, 1)

        splitter.addWidget(left_panel)

        # ================= 右侧可视化工作区 =================
        self.tabs = QTabWidget()
        self.tabs.setObjectName("previewTabs")
        self.tabs.setDocumentMode(True)

        # Tab 1: 多关键帧 SAM 2 提示标注区（Box + Points）
        prompt_tab = QWidget()
        pt_layout = QVBoxLayout(prompt_tab)

        # Current-frame selector and four compact, keyboard-accessible actions.
        frame_bar = QHBoxLayout()
        frame_bar.setSpacing(6)
        frame_bar.addWidget(QLabel("当前帧:"))
        self.keyframe_combo = QComboBox()
        self.keyframe_combo.setMinimumHeight(34)
        self.keyframe_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.keyframe_combo.setMinimumContentsLength(12)
        self.keyframe_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.keyframe_combo.currentIndexChanged.connect(self._on_keyframe_changed)
        frame_bar.addWidget(self.keyframe_combo, 1)

        self.clear_box_btn = MotionButton(icon_name="clear_box")
        self.undo_pt_btn = MotionButton(icon_name="undo_point")
        self.clear_cur_btn = MotionButton(icon_name="clear_frame")
        self.clear_all_btn = MotionButton(icon_name="clear_all")
        for button, slot, object_name in (
            (self.clear_box_btn, self._on_clear_box, "iconAction"),
            (self.undo_pt_btn, self._on_undo_point, "iconAction"),
            (self.clear_cur_btn, self._on_clear_current_frame, "iconAction"),
            (self.clear_all_btn, self._on_clear_all_frames, "clearAllAction"),
        ):
            button.setObjectName(object_name)
            button.setFixedSize(36, 34)
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            button.clicked.connect(slot)
            frame_bar.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        pt_layout.addLayout(frame_bar)

        # Annotation modes keep their original exclusive semantics.
        tool_bar = QHBoxLayout()
        self.mode_box_btn = MotionButton("框选模式", icon_name="box")
        self.mode_box_btn.setObjectName("boxModeBtn")
        self.mode_box_btn.setCheckable(True)
        self.mode_box_btn.setChecked(True)
        self.mode_point_btn = MotionButton("标点微调", icon_name="point")
        self.mode_point_btn.setObjectName("pointModeBtn")
        self.mode_point_btn.setCheckable(True)

        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        self.mode_group.addButton(self.mode_box_btn)
        self.mode_group.addButton(self.mode_point_btn)
        self.mode_box_btn.clicked.connect(lambda: self._switch_prompt_mode(PromptCanvasWidget.MODE_BOX))
        self.mode_point_btn.clicked.connect(lambda: self._switch_prompt_mode(PromptCanvasWidget.MODE_POINT))
        tool_bar.addWidget(self.mode_box_btn)
        tool_bar.addWidget(self.mode_point_btn)
        tool_bar.addStretch(1)
        pt_layout.addLayout(tool_bar)

        self.prompt_canvas = PromptCanvasWidget()
        self.prompt_canvas.prompts_changed.connect(self._on_prompts_changed)
        pt_layout.addWidget(self.prompt_canvas, 1)

        self.prompt_hint_label = QLabel(
            "推荐用法：先用【框选模式】框住整个产品，再切到【标点微调】在黑色进气口等暗部补点（绿点）；"
            "随后从当前帧列表选择另一角度并标注，即可触发双向传播融合。"
        )
        self.prompt_hint_label.setWordWrap(True)
        self.prompt_hint_label.setObjectName("mutedText")
        pt_layout.addWidget(self.prompt_hint_label)

        self.annotated_summary_label = QLabel("已标注关键帧：无（未标注时默认以第 1 帧中心点追踪）")
        self.annotated_summary_label.setObjectName("accentText")
        self.annotated_summary_label.setWordWrap(True)
        self.annotated_summary_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.annotated_summary_label.setMaximumHeight(44)
        prompt_footer = QHBoxLayout()
        prompt_footer.addWidget(self.annotated_summary_label, 1)
        pt_layout.addLayout(prompt_footer)

        self.tabs.addTab(prompt_tab, "1. 多关键帧 Box / 点标注")

        # Tab 2: 原图 vs 结果滑动对比
        self.compare_widget = CompareSliderWidget()
        self.tabs.addTab(self.compare_widget, "2. 原图 vs 结果对照")

        # Tab 3: 360° 序列快速预览
        self.preview_360_widget = Preview360Widget()
        self.tabs.addTab(self.preview_360_widget, "3. 360° 旋转预览")

        self._preview_footers = (prompt_footer, self.compare_widget.footer_layout, self.preview_360_widget.footer_layout)
        self.tabs.currentChanged.connect(self._dock_settings_button)
        self._dock_settings_button(self.tabs.currentIndex())

        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

    def _append_log(self, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self._general_logs.append(f"[{ts}] {msg}")
        if self._selected_task_id() is None:
            self._refresh_selected_log()

    def _toggle_crop_inputs(self, keep_orig: bool) -> None:
        enabled = not keep_orig
        self.target_w_spin.setEnabled(enabled)
        self.target_h_spin.setEnabled(enabled)
        self.margin_spin.setEnabled(enabled)

    def _switch_prompt_mode(self, mode: str) -> None:
        self.prompt_canvas.set_mode(mode)

    def _choose_input_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择 360° 产品图片序列目录")
        if not folder:
            return
        try:
            canonical = str(Path(folder).resolve())
            self._load_sequence_preview(canonical)
            self.input_dir_edit.setText(canonical)
            self.tabs.setCurrentIndex(0)
        except Exception as exc:
            QMessageBox.warning(self, "提示", f"加载图片目录失败：{exc}")

    def _choose_local_ckpt(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择本地 SAM 2.1 权重文件", "", "PyTorch Checkpoint (*.pt *.pth)"
        )
        if file_path:
            self.local_ckpt_edit.setText(file_path)

    def _on_model_changed(self, index: int) -> None:
        selected_model = self.model_combo.itemData(index)
        self._append_log(f"已选择 SAM 2 模型: {selected_model}")

    def _format_frame_label(self, idx: int) -> str:
        name = self._image_paths[idx].name
        kp = self._keyframe_prompts.get(idx)
        if kp is None or kp.is_empty():
            return f"第 {idx + 1} 帧 - {name}"
        tags = []
        if kp.box is not None:
            tags.append("框")
        if kp.points:
            tags.append(f"{len(kp.points)}点")
        return f"★ 第 {idx + 1} 帧 - {name} [{'+'.join(tags)}]"

    def _refresh_summary_label(self) -> None:
        if not self._keyframe_prompts:
            summary = ("Keyframes: none (defaults to the center of frame 1)" if self._applied_language == "en"
                       else "已标注关键帧：无（未标注时默认以第 1 帧中心点追踪）")
            self.annotated_summary_label.setText(summary)
            self.annotated_summary_label.setToolTip(summary)
            return

        parts = []
        for f_idx in sorted(self._keyframe_prompts.keys()):
            kp = self._keyframe_prompts[f_idx]
            sub = []
            if kp.box is not None:
                sub.append("框")
            if kp.points:
                pos = sum(1 for l in kp.labels if l == 1)
                neg = len(kp.labels) - pos
                sub.append(f"绿{pos}/红{neg}")
            parts.append(f"第 {f_idx + 1} 帧({'+'.join(sub)})")

        tip = " [将触发双向融合]" if len(parts) >= 2 and self.bidir_cb.isChecked() else ""
        summary = f"已标注 {len(parts)} 个关键帧：{' 、 '.join(parts)}{tip}"
        self.annotated_summary_label.setText(summary)
        self.annotated_summary_label.setToolTip(summary)

    def _load_sequence_preview(self, folder: str) -> None:
        self._loaded_files = capture_sequence(folder)
        self._image_paths = [entry.path for entry in self._loaded_files]
        self._keyframe_prompts.clear()
        count = len(self._image_paths)

        self.keyframe_combo.blockSignals(True)
        self.keyframe_combo.clear()
        for idx in range(count):
            self.keyframe_combo.addItem(self._format_frame_label(idx))
        self.keyframe_combo.blockSignals(False)

        if count > 0:
            self.seq_info_label.setText(f"已加载 {count} 张图片（按自然顺序排列）")
            self.prompt_canvas.load_frame(self._image_paths[0], KeyframePrompt())
            self._append_log(f"已加载目录: {folder} ({count} 张图片)")
        else:
            self.seq_info_label.setText("目录中未找到支持的图片文件")
            self.prompt_canvas.clear_prompts()
            self._append_log("警告: 选定目录下没有可处理的图片文件。")

        self._refresh_summary_label()

    def _on_keyframe_changed(self, idx: int) -> None:
        if 0 <= idx < len(self._image_paths):
            existing = self._keyframe_prompts.get(idx, KeyframePrompt())
            self.prompt_canvas.load_frame(self._image_paths[idx], existing)

    def _on_clear_box(self) -> None:
        self.prompt_canvas.clear_box()

    def _on_undo_point(self) -> None:
        self.prompt_canvas.undo_point()

    def _on_clear_current_frame(self) -> None:
        self.prompt_canvas.clear_prompts()

    def _on_clear_all_frames(self) -> None:
        if not self._image_paths:
            return
        self._keyframe_prompts.clear()
        for idx in range(len(self._image_paths)):
            self.keyframe_combo.setItemText(idx, self._format_frame_label(idx))
        self.prompt_canvas.set_prompt(KeyframePrompt(), emit_signal=False)
        self._refresh_summary_label()

    def _on_prompts_changed(self) -> None:
        idx = self.keyframe_combo.currentIndex()
        if idx < 0 or idx >= len(self._image_paths):
            return

        kp = self.prompt_canvas.get_prompt()
        if kp.is_empty():
            self._keyframe_prompts.pop(idx, None)
        else:
            self._keyframe_prompts[idx] = kp

        self.keyframe_combo.setItemText(idx, self._format_frame_label(idx))
        self._refresh_summary_label()

    @staticmethod
    def _infer_local_cfg(ckpt_path: str) -> str:
        name = Path(ckpt_path).name.lower()
        for key, cfg in LOCAL_CFG_MAP.items():
            if key in name:
                return cfg
        return LOCAL_CFG_MAP["large"]

    def _bundled_checkpoint(self) -> str:
        model_id = str(self.model_combo.currentData())
        model_name = next(
            (name for name in ("base_plus", "large", "small", "tiny") if model_id.endswith(name.replace("_", "-"))),
            "large",
        )
        filename = f"sam2.1_hiera_{model_name}.pt"
        root_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
        exe_dir = Path(sys.executable).resolve().parent
        candidates = [
            root_dir / "models" / filename,
            root_dir / "config" / filename,
            exe_dir / "models" / filename,
            exe_dir / "config" / filename,
        ]
        return str(next((path for path in candidates if path.is_file()), ""))

    def _submit_task(self) -> None:
        input_dir = self.input_dir_edit.text().strip()
        if not input_dir or not Path(input_dir).is_dir() or not self._loaded_files:
            QMessageBox.warning(self, "提示", "请先选择有效的图片序列目录。")
            return

        local_ckpt = self.local_ckpt_edit.text().strip().strip('"') or self._bundled_checkpoint()
        if local_ckpt and not Path(local_ckpt).is_file():
            QMessageBox.warning(self, "提示", f"指定的本地权重文件不存在：\n{local_ckpt}")
            return
        cfg = ProcessConfig(
            input_dir=input_dir,
            backup_template=self.settings_dialog.backup_edit.text(),
            model_id=self.model_combo.currentData(),
            local_checkpoint=local_ckpt,
            local_model_cfg=self._infer_local_cfg(local_ckpt) if local_ckpt else "",
            keyframe_prompts={idx: kp.clone() for idx, kp in self._keyframe_prompts.items()},
            enable_bidirectional=self.bidir_cb.isChecked(),
            infer_max_size=self.infer_size_spin.value(),
            offload_video_to_cpu=self.offload_cb.isChecked(),
            enable_subtle_aa=self.aa_cb.isChecked(),
            aa_sigma=self.aa_sigma_spin.value(),
            keep_original_size=self.keep_orig_cb.isChecked(),
            target_width=self.target_w_spin.value(),
            target_height=self.target_h_spin.value(),
            margin_ratio=self.margin_spin.value() / 100.0,
        )
        try:
            self._manager.submit(cfg, expected=self._loaded_files)
        except Exception as exc:
            QMessageBox.warning(self, "提示", str(exc))

    def _selected_task_id(self):
        if not hasattr(self, "task_tree"):
            return None
        item = self.task_tree.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def _selected_task(self):
        return self._manager.tasks.get(self._selected_task_id())

    def _add_task_row(self, task_id):
        task = self._manager.tasks[task_id]
        item = QTreeWidgetItem()
        item.setData(0, Qt.ItemDataRole.UserRole, task_id)
        self._task_rows[task_id] = item
        self.task_tree.addTopLevelItem(item)
        self._refresh_task_names()
        self._update_task_row(task_id)
        self.task_tree.setCurrentItem(item)
        self._refresh_queue_summary()

    def _refresh_task_names(self):
        names = task_display_names(self._manager.tasks.values())
        for task_id, item in self._task_rows.items():
            if task_id in names:
                item.setText(0, f"#{task_id} {names[task_id]}")

    def _task_status_text(self, status):
        zh = {"restoring": "还原中", "restored": "已还原", "queued": "排队", "running": "处理中", "cancelling": "停止中",
              "completed": "完成", "cancelled": "已取消", "failed": "失败"}
        en = {"restoring": "Restoring", "restored": "Restored", "queued": "Queued", "running": "Running", "cancelling": "Cancelling",
              "completed": "Done", "cancelled": "Cancelled", "failed": "Failed"}
        return (en if self._applied_language == "en" else zh).get(status, status)

    def _update_task_row(self, task_id):
        task = self._manager.tasks.get(task_id)
        item = self._task_rows.get(task_id)
        if task is None or item is None:
            return
        item.setText(1, self._task_status_text(task.status))
        item.setText(2, f"{task.progress}%")
        item.setToolTip(0, task.directory)
        item.setToolTip(1, task.stage)
        if self._viewed_task_id == task_id and not task.results_valid:
            self.compare_widget.load_results("", [])
            self.preview_360_widget.load_sequence([])
            self._viewed_task_id = None
        if self._selected_task_id() == task_id:
            self._refresh_selected_task()

    def _remove_task_row(self, task_id):
        if self._viewed_task_id == task_id:
            self.compare_widget.load_results("", [])
            self.preview_360_widget.load_sequence([])
            self._viewed_task_id = None
        item = self._task_rows.pop(task_id, None)
        if item is not None:
            self.task_tree.takeTopLevelItem(self.task_tree.indexOfTopLevelItem(item))
            self._refresh_task_names()
        self._refresh_selected_task()

    def _on_task_selected(self, *_):
        self._shown_logs = None
        self._refresh_selected_task()

    def _refresh_selected_log(self):
        task = self._selected_task()
        lines = list(task.logs if task else self._general_logs)
        key = (task.id if task else None, tuple(lines))
        if self._shown_logs == key:
            return
        self._shown_logs = key
        self.log_box.setPlainText("\n".join(lines))
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _refresh_selected_task(self):
        task = self._selected_task()
        english = self._applied_language == "en"
        if not task:
            stage = "No task selected" if english else "未选择任务"
        else:
            stage = task.stage
            if task.status == "completed" and not task.results_valid:
                stage = "Results superseded by a newer task" if english else "该目录已提交新任务，旧结果不再有效"
            elif task.error:
                stage = task.error
        self.task_stage_label.setText(stage)
        self.task_stage_label.setToolTip(stage)
        self.restore_btn.setEnabled(self._manager.can_restore(self._selected_task_id()))
        self.task_view_btn.setEnabled(bool(task and task.status == "completed" and task.results_valid))
        self.task_cancel_btn.setEnabled(bool(task and task.status in {"queued", "running"}))
        self.task_remove_btn.setEnabled(bool(task and task.status in TERMINAL))
        self._refresh_selected_log()

    def _refresh_queue_summary(self):
        running = self._manager.running_count
        restoring = sum(t.status == "restoring" for t in self._manager.tasks.values())
        pending = sum(t.status == "queued" for t in self._manager.tasks.values())
        english = self._applied_language == "en"
        summary = f"{running} running · {pending} queued" if english else f"运行 {running} 个 · 排队 {pending} 个"
        if restoring:
            summary += f" · {restoring} restoring" if english else f" · 还原中 {restoring} 个"
        self.status_label.setText(summary + "\n" + self._manager.device_summary())
        self.busy_indicator.set_running(self._manager.has_active_tasks)
        self.restore_btn.setEnabled(self._manager.can_restore(self._selected_task_id()))
        self.task_cancel_all_btn.setEnabled(not self._closing_tasks and any(
            t.status in {"queued", "running"} for t in self._manager.tasks.values()
        ))
        if self._closing_tasks and not self._manager.has_active_tasks:
            QTimer.singleShot(0, self.close)

    def _translate_task_controls(self):
        english = self._applied_language == "en"
        self.task_group.setTitle("Task Queue" if english else "任务队列")
        self.task_tree.setHeaderLabels(["Product Folder", "Status", "Progress"] if english else ["产品目录", "状态", "进度"])
        self.start_btn.setText("Submit Task" if english else "提交处理任务")
        self.task_view_btn.setText("View Results" if english else "查看结果")
        self.task_cancel_btn.setText("Cancel Task" if english else "取消任务")
        self.task_remove_btn.setText("Clear Record" if english else "清除记录")
        self.restore_btn.setText("Restore Originals" if english else "还原原图")
        self.restore_btn.setToolTip("Undo this task using its original backup" if english
                                    else "使用本次任务的备份还原已覆盖的图片")
        self.task_cancel_all_btn.setText("Cancel All" if english else "取消全部")
        for task_id in list(self._task_rows):
            self._update_task_row(task_id)
        self._refresh_selected_task()
        self._refresh_queue_summary()

    def _cancel_selected_task(self):
        task_id = self._selected_task_id()
        if task_id is not None:
            self._manager.cancel(task_id)

    def _cancel_all_tasks(self):
        if not self._manager.has_active_tasks:
            return
        if QMessageBox.question(self, "取消全部任务", "停止全部运行和排队中的任务？运行中的任务可能已写入部分图片，原图已备份。") == QMessageBox.StandardButton.Yes:
            self._manager.cancel_all()

    def _restore_selected_task(self):
        task = self._selected_task()
        if not task or not self._manager.can_restore(task.id):
            return
        english = self._applied_language == "en"
        title = "Restore Originals" if english else "还原原图"
        count = len(task.replacements)
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText((f"Undo task #{task.id} and replace {count} images with their originals?"
                     if english else f"撤销任务 #{task.id}，将已覆盖的 {count} 张图片还原到处理前？")
                    + "\n" + task.directory)
        box.setInformativeText(("Backup will be kept. Current results will be overwritten."
                                if english else "将覆盖本次处理结果，原图备份会保留。")
                               + "\n" + task.backup_dir)
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return
        try:
            self._manager.restore(task.id)
        except Exception as exc:
            QMessageBox.warning(self, title, str(exc))
            return
        if self._viewed_task_id == task.id:
            self.compare_widget.load_results("", [])
            self.preview_360_widget.load_sequence([])
            self._viewed_task_id = None

    def _restore_finished(self, task_id, error):
        task = self._manager.tasks.get(task_id)
        if not task or self._closing_tasks:
            return
        if error:
            QMessageBox.warning(self, "Restore failed" if self._applied_language == "en"
                               else "还原失败", error)
            return
        if Path(self.input_dir_edit.text()) == Path(task.directory):
            try:
                # Preserve new annotations only when made on the original sequence.
                if self._loaded_files == task.files and capture_sequence(task.directory) == task.files:
                    self._on_keyframe_changed(self.keyframe_combo.currentIndex())
                else:
                    self._load_sequence_preview(task.directory)
                if self._viewed_task_id is None:
                    self.tabs.setCurrentIndex(0)
            except Exception as exc:
                self._loaded_files = ()
                QMessageBox.warning(self, "原图已还原，请重新加载目录", str(exc))

    def _remove_selected_task(self):
        task_id = self._selected_task_id()
        if task_id is not None:
            self._manager.remove(task_id)

    def _view_task_results(self):
        task = self._selected_task()
        if not task or task.status != "completed" or not task.results_valid:
            return
        try:
            if self._viewed_task_id != task.id:
                self._viewed_task_id = None
                self.compare_widget.load_results(task.backup_dir, task.processed_paths)
                self.preview_360_widget.load_sequence(task.processed_paths)
                self._viewed_task_id = task.id
            if self.tabs.currentIndex() == 0:
                self.tabs.setCurrentIndex(2)
        except Exception as exc:
            QMessageBox.warning(self, "提示", f"无法打开任务结果：{exc}")

    def closeEvent(self, event):
        if not self._manager.has_active_tasks:
            event.accept()
            return
        event.ignore()
        if self._closing_tasks:
            return
        if any(t.status == "restoring" for t in self._manager.tasks.values()):
            QMessageBox.information(self, "Restore" if self._applied_language == "en" else "还原原图",
                                    "Please wait for restoration to finish." if self._applied_language == "en"
                                    else "正在还原原图，请完成后再关闭窗口。")
            return
        answer = QMessageBox.question(self, "仍有任务运行", "取消所有任务并在安全停止后关闭？原图备份将保留。")
        if answer == QMessageBox.StandardButton.Yes:
            self._closing_tasks = True
            self.start_btn.setEnabled(False)
            self.browse_btn.setEnabled(False)
            self._manager.cancel_all(closing=True)
            self._refresh_queue_summary()
