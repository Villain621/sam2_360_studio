from datetime import datetime
from collections import Counter, deque
import re
from pathlib import Path
import sys
import sqlite3
from typing import Dict, List, Optional

# VS "Run Current File" starts in ui/, one level below config.py.
# Delegate to the same entry point as F5 so Qt is initialized only once.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from main import main
    sys.exit(main())

from PySide6.QtCore import QStandardPaths, QSettings, Qt, QTimer, QVariantAnimation, QEasingCurve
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
    QTabBar,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QHeaderView,
    QVBoxLayout,
    QWidget,
)

from config import DEFAULT_BACKUP_TEMPLATE, KeyframePrompt, LOCAL_CFG_MAP, ProcessConfig, SAM2_HF_MODELS
from core.task_manager import BatchTaskManager
from core.task_scheduler import ACTIVE, TERMINAL, capture_sequence
from ui.compare_widget import CompareSliderWidget
from ui.history_dialog import HistoryDialog
from ui.effects import FlowBackdrop, MotionButton
from ui.preview_360_widget import Preview360Widget
from ui.prompt_canvas import PromptCanvasWidget
from ui.settings_dialog import SettingsDialog
from ui.styles import DARK_STYLESHEET, LIGHT_STYLESHEET
from ui.workspace import FrameDial, QueueDelegate, aperture
from ui.preview_loader import PreviewLoader


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SAM 2 360° 产品序列智能去背与居中工作室")
        self.resize(1340, 880)

        self._image_paths: List[Path] = []
        self._keyframe_prompts: Dict[int, KeyframePrompt] = {}
        self._loaded_files = ()
        data = QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation)
        history_path = Path(data) / "SAM2 360 Studio" / "history.sqlite3"
        try:
            if not data:
                raise OSError("无法定位本地应用数据目录")
            self._manager = BatchTaskManager(self, history_path=history_path)
        except (OSError, sqlite3.Error) as exc:
            self._manager = BatchTaskManager(self)
            reason = str(exc)
            QTimer.singleShot(0, lambda: self._history_error(
                ("Only this session will be available. " if self._applied_language == "en"
                 else "本次仅能使用临时记录，退出后不保留。") + reason
            ))
        self._manager.history_error.connect(self._history_error)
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
        self.settings_dialog.name_edit.textChanged.connect(self._refresh_task_names)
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
            "name_template": self.settings_dialog.name_edit.text(),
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
        self.settings_dialog.name_edit.setText(snapshot.get("name_template", "auto"))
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
            "name_template": self._settings.value("name_template", "auto"),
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
        self.dial.light = self.delegate.light = theme == "light"
        self.dial.update()
        self.task_tree.viewport().update()
        for button in self.findChildren(MotionButton):
            button.set_theme(theme)

    def _apply_motion(self, enabled: bool) -> None:
        self._applied_motion = bool(enabled)
        self.centralWidget().set_motion_enabled(enabled)
        self.dial.motion = self.delegate.motion = enabled
        self.delegate.tick()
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
            "1. 序列目录（覆盖前自动无损备份）": "1. Sequence Folder (Auto Backup)",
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
            "1. 序列目录（覆盖前自动无损备份）": "1. Sequence Folder (Auto Backup)",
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
            self.nav.setTabText(index, name)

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

    def _build_ui(self) -> None:
        central = FlowBackdrop()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 4, 12, 6)
        root_layout.setSpacing(6)
        top = QHBoxLayout()
        logo = QLabel()
        logo.setPixmap(aperture())
        top.addWidget(logo)
        title = QLabel("SAM2 Studio")
        title.setObjectName("brand")
        top.addWidget(title)
        top.addStretch()
        self.nav = QTabBar()
        self.nav.setObjectName("nav")
        self.nav.setDrawBase(False)
        self.nav.setExpanding(False)
        for _ in range(3):
            self.nav.addTab("")
        top.addWidget(self.nav)
        self.history_btn = MotionButton("历史记录", icon_name="history")
        self.history_btn.setObjectName("flatAction")
        self.history_btn.clicked.connect(self._show_history)
        top.addWidget(self.history_btn)
        root_layout.addLayout(top)
        self.vertical = QSplitter(Qt.Vertical)
        self.vertical.setChildrenCollapsible(False)
        self.vertical.setHandleWidth(5)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.vertical.addWidget(splitter)
        root_layout.addWidget(self.vertical, 1)

        # ================= 左侧控制面板 =================
        left_panel = QWidget()
        left_panel.setMinimumWidth(364)
        left_panel.setMaximumWidth(500)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(12)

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
        self.start_btn.setMinimumHeight(44)
        btn_row.addWidget(self.start_btn)
        left_layout.addLayout(btn_row)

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
        self.task_tree.setObjectName("tasks")
        self.task_tree.setMouseTracking(True)
        self.task_tree.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.delegate = QueueDelegate(self.task_tree)
        self.task_tree.setItemDelegate(self.delegate)
        self.task_tree.header().setStretchLastSection(False)
        self.task_tree.header().setDefaultAlignment(Qt.AlignCenter)
        self.task_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col, width in ((1, 66), (2, 112)):
            self.task_tree.header().setSectionResizeMode(col, QHeaderView.Fixed)
            self.task_tree.setColumnWidth(col, width)
        self.task_tree.currentItemChanged.connect(self._on_task_selected)
        self.task_tree.itemDoubleClicked.connect(lambda *_: self._view_task_results())
        task_layout.addWidget(self.task_tree, 1)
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
        task_actions.addWidget(self.task_cancel_all_btn)
        task_actions.setSpacing(5)
        for button in (self.task_view_btn, self.task_cancel_btn, self.task_remove_btn, self.task_cancel_all_btn):
            button.setObjectName("queueButton")
        left_layout.addWidget(self.task_group, 1)

        splitter.addWidget(left_panel)

        # ================= 右侧可视化工作区 =================
        self.tabs = QTabWidget()
        self.tabs.setObjectName("previewTabs")
        self.tabs.setDocumentMode(True)

        # Tab 1: 多关键帧 SAM 2 提示标注区（Box + Points）
        prompt_tab = QWidget()
        pt_layout = QVBoxLayout(prompt_tab)

        pt_layout.setContentsMargins(4, 4, 0, 0)
        frame_bar = QHBoxLayout()
        frame_bar.setSpacing(6)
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


        # Annotation modes keep their original exclusive semantics.
        tool_bar = QHBoxLayout()
        tool_bar.setSpacing(4)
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
        tool_bar.addSpacing(10)
        tool_bar.addLayout(frame_bar)
        tool_bar.addStretch(1)
        self.prompt_canvas = PromptCanvasWidget()
        self.zoom_label = QLabel("100%")
        self.zoom_label.setFixedWidth(50)
        self.zoom_label.setAlignment(Qt.AlignCenter)
        self.prompt_canvas.zoom_changed.connect(lambda z: self.zoom_label.setText(f"{z}%"))
        for text, factor in (("−", .8), ("+", 1.25), ("", 0)):
            button = MotionButton(text, icon_name=None if factor else "fit")
            button.setFixedSize(34, 32)
            button.setObjectName("iconAction")
            button.clicked.connect(lambda checked=False, f=factor: self.prompt_canvas.zoom_by(f))
            tool_bar.addWidget(button)
            if factor == .8:
                tool_bar.addWidget(self.zoom_label)
            if factor == 1.25:
                self.zoom_in_btn = button
            if not factor:
                self.fit_btn = button
        pt_layout.addLayout(tool_bar)

        self.prompt_canvas.prompts_changed.connect(self._on_prompts_changed)
        pt_layout.addWidget(self.prompt_canvas, 1)

        self.dial = FrameDial()
        self.dial.changed.connect(self._on_keyframe_changed)
        pt_layout.addWidget(self.dial)
        self.frames = PreviewLoader(self, 1, (0,))
        self.frames.ready.connect(self._frame_ready)
        self.frames.set_active(True)
        self.tabs.addTab(prompt_tab, "1. 多关键帧 Box / 点标注")

        # Tab 2: 原图 vs 结果滑动对比
        self.compare_widget = CompareSliderWidget()
        self.tabs.addTab(self.compare_widget, "2. 原图 vs 结果对照")

        # Tab 3: 360° 序列快速预览
        self.preview_360_widget = Preview360Widget()
        self.tabs.addTab(self.preview_360_widget, "3. 360° 旋转预览")

        self.tabs.tabBar().hide()
        self.nav.currentChanged.connect(self.tabs.setCurrentIndex)
        self.tabs.currentChanged.connect(self.nav.setCurrentIndex)
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([385, 1000])

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(1000)
        self.log_box.setMinimumHeight(0)
        self.vertical.addWidget(self.log_box)
        self.vertical.setStretchFactor(0, 1)
        self.vertical.setStretchFactor(1, 0)
        self.vertical.setCollapsible(1, True)
        self.log_box.hide()
        self.drawer_height = 180
        self.drawer_anim = QVariantAnimation(self)
        self.drawer_anim.setEasingCurve(QEasingCurve.OutCubic)
        self.drawer_anim.setDuration(180)
        self.drawer_anim.valueChanged.connect(self._resize_log)
        self.drawer_anim.finished.connect(self._finish_log)
        self.vertical.splitterMoved.connect(self._log_dragged)
        bottom = QHBoxLayout()
        self.device_label = QLabel()
        self.status_label = QLabel()
        self.log_btn = MotionButton("运行日志", icon_name="terminal")
        self.log_btn.setCheckable(True)
        self.log_btn.clicked.connect(self._toggle_log)
        self.settings_btn = MotionButton("设置", icon_name="settings")
        self.settings_btn.clicked.connect(self.show_settings)
        bottom.addWidget(self.device_label)
        bottom.addSpacing(18)
        bottom.addWidget(self.status_label)
        bottom.addStretch()
        for button in (self.log_btn, self.settings_btn):
            button.setObjectName("flatAction")
            bottom.addWidget(button)
        root_layout.addLayout(bottom)
        self.device_timer = QTimer(self)
        self.device_timer.timeout.connect(self._device_summary)
        self.device_timer.start(3000)
        self._device_summary()

    def _device_summary(self):
        summary = self._manager.device_summary()
        if summary.startswith("GPU:"):
            label = "可用" if self._applied_language != "en" else "free"
            summary = "CUDA    |    " + summary.replace(" free", " " + label)
        color = "#098654" if self._applied_theme == "light" else "#40dc9b"
        self.device_label.setText(f'<span style="color:{color}">●</span>&nbsp; {summary}')

    def _resize_log(self, height):
        self.vertical.setSizes([max(1, self.vertical.height()-height-5), height])

    def _finish_log(self):
        if not self.log_btn.isChecked():
            self.log_box.hide()

    def _log_dragged(self, *_):
        if self.vertical.sizes()[1] == 0:
            self.log_btn.setChecked(False)
            self._finish_log()

    def _toggle_log(self, opened):
        self.drawer_anim.stop()
        height = self.vertical.sizes()[1] if self.log_box.isVisible() else 0
        if opened:
            self.log_box.show()
            self._refresh_selected_log()
        elif height:
            self.drawer_height = height
        target = min(self.drawer_height, self.vertical.height()//2) if opened else 0
        if self._applied_motion and height != target:
            self.drawer_anim.setStartValue(height)
            self.drawer_anim.setEndValue(target)
            self.drawer_anim.start()
        else:
            self._resize_log(target)
            self._finish_log()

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

    def _refresh_summary_label(self):
        if self._image_paths:
            count = len(self._image_paths)
            self.seq_info_label.setText(f"{count} images loaded in natural order" if self._applied_language == "en"
                                        else f"已加载 {count} 张图片（按自然顺序排列）")
        self.dial.marks = set(self._keyframe_prompts)
        self.dial.update()

    def _load_sequence_preview(self, folder: str) -> None:
        self._loaded_files = capture_sequence(folder)
        self._image_paths = [entry.path for entry in self._loaded_files]
        self._keyframe_prompts.clear()
        count = len(self._image_paths)

        self.prompt_canvas.show_frame(None, KeyframePrompt())
        self.dial.reset(self._image_paths)
        self.prompt_canvas.zoom_by(0)
        self.frames.reset([(path,) for path in self._image_paths], None)
        if count > 0:
            self._append_log(f"已加载目录: {folder} ({count} 张图片)")
        else:
            self.seq_info_label.setText("目录中未找到支持的图片文件")
            self._frame_ready(-1, (), "")
            self._append_log("警告: 选定目录下没有可处理的图片文件。")

        self._refresh_summary_label()

    def _on_keyframe_changed(self, idx):
        self.frames.request(idx)

    def _frame_ready(self, idx, pixels, error):
        if idx != self.dial.index:
            return
        canvas = self.prompt_canvas
        canvas.setEnabled(bool(pixels))
        if not pixels and not error and idx >= 0:
            canvas.begin_loading()
        else:
            canvas.show_frame(pixels[0] if pixels else None, self._keyframe_prompts.get(idx, KeyframePrompt()), error)
        self.prompt_canvas.setToolTip(error)
        if error:
            self._append_log(error)
        for b in (self.clear_box_btn, self.undo_pt_btn, self.clear_cur_btn):
            b.setEnabled(bool(pixels))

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
        self.prompt_canvas.set_prompt(KeyframePrompt(), emit_signal=False)
        self._refresh_summary_label()

    def _on_prompts_changed(self) -> None:
        idx = self.dial.index
        if not self.prompt_canvas.isEnabled() or idx < 0 or idx >= len(self._image_paths):
            return

        kp = self.prompt_canvas.get_prompt()
        if kp.is_empty():
            self._keyframe_prompts.pop(idx, None)
        else:
            self._keyframe_prompts[idx] = kp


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
        template = self.settings_dialog.name_edit.text().strip()
        paths = {i: Path(self._manager.tasks[i].directory) for i in self._task_rows if i in self._manager.tasks}
        counts = Counter(path.name.casefold() for path in paths.values())
        labels = {}
        for i, path in paths.items():
            if template in ("auto", ""):
                parent = path.name.casefold() == "spin" or counts[path.name.casefold()] > 1
                labels[i] = (path.parent.name if parent else path.name) or path.name
            else:
                values = {"parent": path.parent.name, "folder": path.name}
                labels[i] = re.sub(r"\{(parent|folder)\}", lambda m: values[m[1]], template) or path.name
        duplicates = Counter(text.casefold() for text in labels.values())
        for i, name in labels.items():
            suffix = f"  #{i}" if duplicates[name.casefold()] > 1 else ""
            self._task_rows[i].setText(0, name+suffix)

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
        item.setData(1, Qt.UserRole, task.status)
        item.setData(1, Qt.AccessibleTextRole, self._task_status_text(task.status))
        self.delegate.progress(task_id, task.progress)
        item.setText(2, f"{task.progress}%")
        item.setToolTip(0, task.directory)
        item.setToolTip(1, self._task_status_text(task.status) + " · " + task.stage)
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
        self.delegate.values.pop(task_id, None)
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
        if not self.log_btn.isChecked():
            return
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
        self.log_btn.setToolTip(stage)
        self.log_btn.setStyleSheet("color:#ef606c;" if task and task.error else "")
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
        self.status_label.setText(summary)
        self.delegate.tick()
        self.task_cancel_all_btn.setEnabled(not self._closing_tasks and any(
            t.status in {"queued", "running"} for t in self._manager.tasks.values()
        ))
        if self._closing_tasks and not self._manager.has_active_tasks:
            QTimer.singleShot(0, self.close)

    def _translate_task_controls(self):
        english = self._applied_language == "en"
        self.dial.en = english
        self.dial.setAccessibleName("Frame" if english else "当前帧")
        self.dial.setToolTip("Drag, scroll or use arrow keys" if english else "左右拖动、滚轮或方向键切帧 · 绿点为已标注帧")
        self.dial.update()
        self.log_btn.setText("Run Log" if english else "运行日志")
        self.settings_btn.setText("Settings" if english else "设置")
        self.fit_btn.setToolTip("Fit image" if english else "适应画布")
        self.zoom_label.setText(f"{round(self.prompt_canvas.zoom*100)}%")
        self._device_summary()
        self.task_group.setTitle("Task Queue" if english else "任务队列")
        self.task_tree.setHeaderLabels(["Item", "Status", "Progress"] if english else ["Item 名称", "状态", "进度"])
        self.start_btn.setText("Submit Task" if english else "提交处理任务")
        self.task_view_btn.setText("View Results" if english else "查看结果")
        self.task_cancel_btn.setText("Cancel Task" if english else "取消任务")
        self.task_remove_btn.setText("Remove" if english else "移出队列")
        self.history_btn.setText("History" if english else "历史记录")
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

    def _history_error(self, message):
        QMessageBox.warning(self, "History" if self._applied_language == "en" else "历史记录",
                            ("Could not save task history: " if self._applied_language == "en"
                             else "任务历史保存失败，请保留原图备份：") + message)

    def _show_history(self):
        try:
            dialog = HistoryDialog(self._manager, self, self._applied_language == "en")
        except sqlite3.Error as exc:
            QMessageBox.warning(self, self.history_btn.text(), str(exc))
            return
        for button in dialog.findChildren(MotionButton):
            button.set_theme(self._applied_theme)
            button.set_motion_enabled(self._applied_motion)
        dialog.restoring.connect(self._clear_restoring_preview)
        dialog.exec()
        dialog.deleteLater()

    def _clear_restoring_preview(self, task_id):
        if self._viewed_task_id == task_id:
            self.compare_widget.load_results("", [])
            self.preview_360_widget.load_sequence([])
            self._viewed_task_id = None

    def _restore_finished(self, task_id, error):
        task = self._manager.tasks.get(task_id)
        if not task or self._closing_tasks:
            return
        if error:
            return
        if Path(self.input_dir_edit.text()) == Path(task.directory):
            try:
                # Preserve new annotations only when made on the original sequence.
                if self._loaded_files == task.files and capture_sequence(task.directory) == task.files:
                    self.frames.reset(self.frames.groups, None, self.dial.index)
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
