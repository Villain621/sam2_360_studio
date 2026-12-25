from datetime import datetime
from collections import deque
from pathlib import Path
import sys
from typing import Dict, List, Optional

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QSize, QSettings, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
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

from config import (
    DEFAULT_BACKUP_TEMPLATE,
    DEFAULT_PRODUCT_NAME_TEMPLATE,
    KeyframePrompt,
    LOCAL_CFG_MAP,
    ProcessConfig,
    SAM2_HF_MODELS,
    SUPPORTED_EXTENSIONS,
)
from core.task_manager import BatchTaskManager
from core.task_scheduler import (
    ACTIVE,
    TERMINAL,
    capture_sequence,
    format_product_name,
    task_display_names,
)
from ui.compare_widget import CompareSliderWidget
from ui.effects import FlowBackdrop, MotionButton, TaskStatusDelegate
from ui.frame_dial import FrameDial
from ui.preview_360_widget import Preview360Widget
from ui.preview_loader import PreviewLoader
from ui.prompt_canvas import PromptCanvasWidget
from ui.restore_dialog import RestoreDialog
from ui.settings_dialog import SettingsDialog
from ui.styles import DARK_STYLESHEET, LIGHT_STYLESHEET


class _LeftSlidePanel(QWidget):
    """Clips its content while sliding off the left edge instead of squishing widgets."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.content = QWidget(self)
        self._slide_width = None

    def set_slide_width(self, width: Optional[int]) -> None:
        self._slide_width = width
        self._sync_content()

    def _sync_content(self) -> None:
        h = self.height()
        if self._slide_width is not None:
            self.content.setGeometry(self.width() - self._slide_width, 0, self._slide_width, h)
        else:
            self.content.setGeometry(0, 0, self.width(), h)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_content()


class BusyIndicator(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._rotate)
        self.setFixedSize(20, 20)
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
        pen = QPen(self.palette().highlight().color(), 2.2)
        pen.setCapStyle(Qt.RoundCap)
        painter.setPen(pen)
        painter.drawArc(-6, -6, 12, 12, 0, 250 * 16)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SAM 2 360° 产品序列智能去背与居中工作室")
        self.resize(1340, 880)

        self._image_paths: List[Path] = []
        self._object_prompts: Dict[int, Dict[int, KeyframePrompt]] = {1: {}}
        self._object_roles: Dict[int, str] = {1: "foreground"}
        self._active_obj_id: int = 1
        self._next_obj_id: int = 2
        self._keyframe_prompts: Dict[int, KeyframePrompt] = self._object_prompts[1]
        self._loaded_files = ()
        self._manager = BatchTaskManager(self)
        self._task_rows = {}
        self._auto_remove_cancelled = set()
        self._auto_remove_on_finish = set()
        self._auto_previewed_tasks = set()
        self._reannotate_pending = {}
        self._last_browse_dir = ""
        self._inspecting_task_id = None
        self._adding_task = False
        self._saved_left_width = 400
        self._sidebar_collapsed = False
        self._general_logs = deque(maxlen=1000)
        self._shown_log_task_id = None
        self._shown_log_lines = ()
        self._viewed_task_id = None
        self._closing_tasks = False
        self._settings = QSettings("SAM2 360 Studio", "SAM2 360 Studio")
        self._applied_language = "zh-CN"
        self._applied_theme = "dark"
        self._applied_motion = True
        self._log_drawer_height = 200
        self._committed_language = "zh-CN"
        self._committed_theme = "dark"
        self._committed_settings = {}
        self.setAcceptDrops(True)
        self.settings_dialog = SettingsDialog(self)
        self._build_ui()
        self._setup_shortcuts()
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
        self._refresh_target_controls()
        self._refresh_summary_label()
        self._refresh_queue_summary()
        self._refresh_selected_log()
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
            "product_name_template": self.settings_dialog.product_name_edit.text(),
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
        self.settings_dialog.product_name_edit.setText(
            snapshot.get("product_name_template", DEFAULT_PRODUCT_NAME_TEMPLATE)
        )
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
        self._refresh_task_names()

    def _restore_preferences(self) -> None:
        language = self._settings.value("language", "zh-CN")
        theme = self._settings.value("theme", "dark")
        self._applied_language = self._committed_language = language
        self._applied_theme = self._committed_theme = theme
        snapshot = {
            "language": language,
            "theme": theme,
            "backup_template": self._settings.value("backup_template", DEFAULT_BACKUP_TEMPLATE),
            "product_name_template": self._settings.value("product_name_template", DEFAULT_PRODUCT_NAME_TEMPLATE),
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
        self._applied_settings_loaded = True
        self._last_browse_dir = str(self._settings.value("last_browse_dir", "") or "")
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
        self.frame_dial.set_theme(theme)
        if hasattr(self, "_status_delegate"):
            self._status_delegate.set_theme(theme)
        self.centralWidget().set_theme(theme)
        for button in self.findChildren(MotionButton):
            button.set_theme(theme)

    def _apply_motion(self, enabled: bool) -> None:
        self._applied_motion = bool(enabled)
        self.centralWidget().set_motion_enabled(enabled)
        self.frame_dial.set_motion_enabled(enabled)
        self.compare_widget.set_motion_enabled(enabled)
        if hasattr(self, "_status_delegate"):
            self._status_delegate.set_motion_enabled(enabled)
        for button in self.findChildren(MotionButton):
            button.set_motion_enabled(enabled)
        if not self._applied_motion and hasattr(self, "_drawer_anim"):
            self._drawer_anim.stop()
            opened = self.log_btn.isChecked()
            self.log_drawer.setMaximumHeight(self._log_drawer_height if opened else 0)
            self.log_drawer.setVisible(opened)
        if not self._applied_motion and hasattr(self, "_sidebar_anim"):
            self._sidebar_anim.stop()
            self._finish_sidebar_anim()

    def _apply_preferences(self) -> None:
        self._committed_language = self._applied_language
        self._committed_theme = self._applied_theme
        self._committed_settings = self._collect_settings_snapshot()
        for key, value in self._committed_settings.items():
            self._settings.setValue(key, value)
        self._refresh_task_names()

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
            "添加到队列": "Add to Queue",
            "提交处理任务": "Add to Queue",
            "任务队列": "Task Queue",
            "取消任务": "Cancel Task",
            "查看结果": "View Results",
            "清除记录": "Clear Record",
            "取消全部": "Cancel All",
            "中止": "Cancel",
            "就绪": "Ready",
            "运行日志": "Run Log",
            "收起": "Hide",
            "当前帧:": "Current frame:",
            "框选模式": "Box Mode",
            "标点微调": "Point Refinement",
            "启用界面动效": "Enable UI animation",
            "清除当前框": "Clear Current Box",
            "撤销标点": "Undo Point",
            "清空当前帧": "Clear Current Frame",
            "清空全部帧": "Clear All Frames",
            "已标注关键帧：无（请至少画框或标注一个前景绿点后再提交）": "Keyframes: none (draw a box or add a foreground point before submitting)",
            "1. 多关键帧 Box / 点标注": "1. Multi-keyframe Box / Point Annotation",
            "2. 原图 vs 结果对照": "2. Before vs. After",
            "3. 360° 旋转预览": "3. 360° Turntable Preview",
            "界面语言:": "Language:",
            "界面主题:": "Theme:",
            "夜间模式": "Dark",
            "白天模式": "Light",
            "推荐用法：先用【框选模式】框住整个产品，再切到【标点微调】在黑色进气口等暗部补点（绿点）；随后从当前帧列表选择另一角度并标注，即可触发双向传播融合。": "Suggested: box the product, add foreground points on dark areas, then annotate another angle to enable bidirectional fusion.",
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

        dynamic_widgets = {
            self.annotated_summary_label,
            self.target_label,
            self.target_combo,
            self.add_fg_btn,
            self.add_cutout_btn,
            self.remove_target_btn,
            self.target_role_hint,
            self.queue_status_label,
            self.device_status_label,
            self.log_btn,
            self.log_drawer_title,
            self.log_drawer_hint,
            self.log_drawer_close_btn,
            self.settings_btn,
            self.zoom_label,
            self.task_action_btn,
            self.task_reannotate_btn,
            self.history_btn,
            self.sidebar_toggle_btn,
        }
        for widget in self.findChildren(QWidget):
            if widget in dynamic_widgets:
                continue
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
        self.frame_dial.set_language(language)
        self._translate_annotation_controls(language)
        self._refresh_summary_label()
        self._translate_task_controls()

    def _translate_annotation_controls(self, language):
        english = language == "en"
        labels = (
            (self.clear_box_btn, "清除当前框", "Clear current box"),
            (self.undo_pt_btn, "撤销标点 (Ctrl+Z)", "Undo last point (Ctrl+Z)"),
            (self.clear_cur_btn, "清空当前帧", "Clear current frame"),
            (self.clear_all_btn, "清空全部帧", "Clear all frames"),
            (self.mode_box_btn, "框选模式 (B)：拖动鼠标绘制目标框", "Box mode (B): drag to draw a bounding box"),
            (self.mode_point_btn, "标点微调 (P)：左键前景点／右键背景点", "Point refinement (P): left foreground / right background"),
            (self.browse_btn, "选择序列目录 (Ctrl+O)，也支持直接拖入文件夹", "Browse sequence folder (Ctrl+O), or drag & drop a folder"),
            (self.preview_360_widget.play_btn, "自动旋转 / 暂停 (Space)", "Auto-rotate / Pause (Space)"),
            (self.zoom_out_btn, "缩小图片（滚轮向下）", "Zoom out (scroll down)"),
            (self.zoom_in_btn, "放大图片（滚轮向上）", "Zoom in (scroll up)"),
            (self.zoom_fit_btn, "适应画布 (100%)", "Fit canvas (100%)"),
            (self.settings_btn, "设置", "Settings"),
            (self.history_btn, "还原备份", "Restore Backup"),
            (self.log_btn, "展开或收起运行日志", "Toggle run log drawer"),
            (self.log_drawer_close_btn, "收起运行日志", "Hide run log drawer"),
        )
        for button, zh, en in labels:
            label = en if english else zh
            button.setToolTip(label)
            button.setAccessibleName(label)
        self._update_sidebar_toggle_state()

    def _update_sidebar_toggle_state(self) -> None:
        collapsed = self._sidebar_collapsed
        english = self._applied_language == "en"
        icon_name = "panel_open" if collapsed else "panel_close"
        self.sidebar_toggle_btn._icon_name = icon_name
        self.sidebar_toggle_btn.set_theme(self._applied_theme)
        tip = ("Show left panel" if collapsed else "Hide left panel") if english else ("展开左侧面板" if collapsed else "收起左侧面板")
        self.sidebar_toggle_btn.setToolTip(tip)
        self.sidebar_toggle_btn.setAccessibleName(tip)

    def _on_sidebar_anim_step(self, value) -> None:
        w = max(0, int(round(value)))
        self.left_panel.setMaximumWidth(w)
        total = max(w + 420, self.splitter.width())
        self.splitter.setSizes([w, total - w])

    def _finish_sidebar_anim(self) -> None:
        self.left_panel.set_slide_width(None)
        if self._sidebar_collapsed:
            self.left_panel.hide()
            self.left_panel.setMinimumWidth(375)
            self.left_panel.setMaximumWidth(455)
        else:
            self.left_panel.show()
            self.left_panel.setMinimumWidth(375)
            self.left_panel.setMaximumWidth(455)
            total = max(self._saved_left_width + 420, self.splitter.width())
            self.splitter.setSizes([self._saved_left_width, total - self._saved_left_width])

    def _toggle_left_panel(self) -> None:
        was_running = self._sidebar_anim.state() == QVariantAnimation.State.Running
        if not self._sidebar_collapsed and not was_running and self.left_panel.width() >= 300:
            self._saved_left_width = self.left_panel.width()
        self._sidebar_anim.stop()
        self._sidebar_collapsed = not self._sidebar_collapsed
        self._update_sidebar_toggle_state()

        if not self._applied_motion:
            self._finish_sidebar_anim()
            return

        start_w = self.left_panel.width() if self.left_panel.isVisible() else 0
        end_w = 0 if self._sidebar_collapsed else self._saved_left_width
        self.left_panel.setMinimumWidth(0)
        self.left_panel.set_slide_width(self._saved_left_width)
        if not self._sidebar_collapsed:
            self.left_panel.setMaximumWidth(start_w)
            self.left_panel.show()
        self._sidebar_anim.setStartValue(float(start_w))
        self._sidebar_anim.setEndValue(float(end_w))
        self._sidebar_anim.start()

    def _toggle_log_drawer(self, checked: bool) -> None:
        self._drawer_anim.stop()
        if checked:
            self.log_drawer.show()
            self._refresh_selected_log()
        if not self._applied_motion:
            self.log_drawer.setMaximumHeight(self._log_drawer_height if checked else 0)
            self.log_drawer.setVisible(checked)
            return
        start = self.log_drawer.maximumHeight()
        end = self._log_drawer_height if checked else 0
        self._drawer_anim.setStartValue(start)
        self._drawer_anim.setEndValue(end)
        self._drawer_anim.start()

    def _on_drawer_anim_finished(self) -> None:
        if not self.log_btn.isChecked():
            self.log_drawer.hide()
        else:
            sb = self.log_box.verticalScrollBar()
            sb.setValue(sb.maximum())

    def _build_ui(self) -> None:
        central = FlowBackdrop()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        workspace = QWidget()
        workspace_layout = QVBoxLayout(workspace)
        workspace_layout.setContentsMargins(14, 14, 14, 10)
        workspace_layout.setSpacing(10)
        self.splitter = QSplitter(Qt.Horizontal)
        workspace_layout.addWidget(self.splitter, 1)
        root_layout.addWidget(workspace, 1)

        # ================= 左侧控制面板 =================
        self.left_panel = _LeftSlidePanel()
        left_panel = self.left_panel
        left_panel.setMinimumWidth(375)
        left_panel.setMaximumWidth(455)
        left_layout = QVBoxLayout(left_panel.content)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.setSpacing(10)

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

        # 4. 添加到队列按钮
        btn_row = QHBoxLayout()
        self.start_btn = MotionButton("添加到队列")
        self.start_btn.setObjectName("primaryBtn")
        self.start_btn.setMinimumHeight(36)
        self.start_btn.clicked.connect(self._submit_task)
        btn_row.addWidget(self.start_btn, 1)
        left_layout.addLayout(btn_row)

        # Tasks remain visible while annotating another product.
        self.task_group = QGroupBox("任务队列")
        task_layout = QVBoxLayout(self.task_group)
        self.task_tree = QTreeWidget()
        self.task_tree.setObjectName("taskTree")
        self.task_tree.setColumnCount(2)
        self.task_tree.setHeaderLabels(["Product", "状态"])
        self.task_tree.headerItem().setTextAlignment(1, Qt.AlignmentFlag.AlignCenter)
        self.task_tree.setRootIsDecorated(False)
        self.task_tree.setUniformRowHeights(True)
        self.task_tree.setAlternatingRowColors(True)
        self.task_tree.setMinimumHeight(180)
        self.task_tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.task_tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.task_tree.setColumnWidth(1, 56)
        self._status_delegate = TaskStatusDelegate(self.task_tree, self)
        self.task_tree.setItemDelegateForColumn(1, self._status_delegate)
        self.task_tree.currentItemChanged.connect(self._on_task_selected)
        self.task_tree.itemClicked.connect(self._on_task_clicked)
        self.task_tree.itemDoubleClicked.connect(lambda *_: self._view_task_results())
        task_layout.addWidget(self.task_tree, 1)
        self.task_stage_label = QLabel("未选择任务")
        self.task_stage_label.setWordWrap(True)
        self.task_stage_label.setMaximumHeight(48)
        task_layout.addWidget(self.task_stage_label)
        task_actions = QHBoxLayout()
        task_actions.setSpacing(6)
        self.task_action_btn = MotionButton("确认")
        self.task_action_btn.setObjectName("confirmBtn")
        self.task_action_btn.setMinimumHeight(34)
        self.task_action_btn.setEnabled(False)
        self.task_action_btn.clicked.connect(self._run_selected_task_action)
        self.task_reannotate_btn = MotionButton("还原重标")
        self.task_reannotate_btn.setMinimumHeight(34)
        self.task_reannotate_btn.setEnabled(False)
        self.task_reannotate_btn.clicked.connect(self._reannotate_selected_task)
        self.task_cancel_all_btn = MotionButton("取消全部")
        self.task_cancel_all_btn.setMinimumHeight(34)
        self.task_cancel_all_btn.setEnabled(False)
        self.task_cancel_all_btn.clicked.connect(self._cancel_all_tasks)
        self.history_btn = MotionButton(icon_name="history")
        self.history_btn.setObjectName("iconAction")
        self.history_btn.setFixedSize(34, 34)
        self.history_btn.setIconSize(QSize(19, 19))
        self.history_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.history_btn.clicked.connect(self._show_restore_dialog)
        task_actions.addWidget(self.task_action_btn, 1)
        task_actions.addWidget(self.task_reannotate_btn)
        task_actions.addWidget(self.task_cancel_all_btn)
        task_actions.addWidget(self.history_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        task_layout.addLayout(task_actions)
        left_layout.addWidget(self.task_group, 1)

        self.splitter.addWidget(left_panel)

        # ================= 右侧可视化工作区 =================
        self.tabs = QTabWidget()
        self.tabs.setObjectName("previewTabs")
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)

        corner = QWidget()
        corner_layout = QHBoxLayout(corner)
        corner_layout.setContentsMargins(0, 0, 8, 0)
        corner_layout.setSpacing(0)
        self.sidebar_toggle_btn = MotionButton(icon_name="panel_close")
        self.sidebar_toggle_btn.setObjectName("sidebarToggleBtn")
        self.sidebar_toggle_btn.setFixedSize(32, 32)
        self.sidebar_toggle_btn.setIconSize(QSize(19, 19))
        self.sidebar_toggle_btn.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.sidebar_toggle_btn.clicked.connect(self._toggle_left_panel)
        corner_layout.addWidget(self.sidebar_toggle_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        self.tabs.setCornerWidget(corner, Qt.Corner.TopLeftCorner)

        # Tab 1: 多关键帧 SAM 2 提示标注区（Box + Points）
        prompt_tab = QWidget()
        pt_layout = QVBoxLayout(prompt_tab)

        # Current-frame simulated scroll wheel and four compact, borderless keyboard-accessible actions.
        frame_bar = QHBoxLayout()
        frame_bar.setSpacing(4)
        self.frame_dial = FrameDial()
        self.frame_dial.currentIndexChanged.connect(self._on_keyframe_changed)
        frame_bar.addWidget(self.frame_dial, 1)

        self.clear_box_btn = MotionButton(icon_name="clear_box")
        self.undo_pt_btn = MotionButton(icon_name="undo_point")
        self.clear_cur_btn = MotionButton(icon_name="clear_frame")
        self.clear_all_btn = MotionButton(icon_name="clear_all")
        for button, slot, object_name in (
            (self.clear_box_btn, self._on_clear_box, "frameIconAction"),
            (self.undo_pt_btn, self._on_undo_point, "frameIconAction"),
            (self.clear_cur_btn, self._on_clear_current_frame, "frameIconAction"),
            (self.clear_all_btn, self._on_clear_all_frames, "frameClearAllAction"),
        ):
            button.setObjectName(object_name)
            button.setFixedSize(40, 40)
            button.setIconSize(QSize(24, 24))
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            button.clicked.connect(slot)
            frame_bar.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        pt_layout.addLayout(frame_bar)

        # Annotation modes keep their original exclusive semantics.
        tool_bar = QHBoxLayout()
        tool_bar.setSpacing(8)
        self.mode_box_btn = MotionButton("框选模式", icon_name="box")
        self.mode_box_btn.setObjectName("boxModeBtn")
        self.mode_box_btn.setIconSize(QSize(19, 19))
        self.mode_box_btn.setMinimumHeight(34)
        self.mode_box_btn.setCheckable(True)
        self.mode_box_btn.setChecked(True)
        self.mode_point_btn = MotionButton("标点微调", icon_name="point")
        self.mode_point_btn.setObjectName("pointModeBtn")
        self.mode_point_btn.setIconSize(QSize(19, 19))
        self.mode_point_btn.setMinimumHeight(34)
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

        zoom_group = QHBoxLayout()
        zoom_group.setSpacing(4)
        self.zoom_out_btn = MotionButton(icon_name="zoom_out")
        self.zoom_label = QLabel("100%")
        self.zoom_label.setObjectName("zoomReadout")
        self.zoom_label.setMinimumWidth(44)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_in_btn = MotionButton(icon_name="zoom_in")
        self.zoom_fit_btn = MotionButton(icon_name="fit")
        for button, slot, obj in (
            (self.zoom_out_btn, lambda: self.prompt_canvas.zoom_out(), "zoomIconBtn"),
            (self.zoom_in_btn, lambda: self.prompt_canvas.zoom_in(), "zoomIconBtn"),
            (self.zoom_fit_btn, lambda: self.prompt_canvas.reset_zoom(), "zoomIconBtn"),
        ):
            button.setObjectName(obj)
            button.setFixedSize(28, 28)
            button.setIconSize(QSize(16, 16))
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            button.clicked.connect(slot)
        zoom_group.addWidget(self.zoom_out_btn)
        zoom_group.addWidget(self.zoom_label)
        zoom_group.addWidget(self.zoom_in_btn)
        zoom_group.addWidget(self.zoom_fit_btn)
        tool_bar.addLayout(zoom_group)
        pt_layout.addLayout(tool_bar)

        # 多目标与内部镂空反向提取控制条
        target_bar = QHBoxLayout()
        target_bar.setSpacing(6)
        self.target_label = QLabel("当前目标:")
        self.target_label.setObjectName("mutedText")
        self.target_combo = QComboBox()
        self.target_combo.setMinimumWidth(124)
        self.target_combo.setMinimumHeight(28)
        self.target_combo.currentIndexChanged.connect(self._on_active_target_changed)
        self.add_fg_btn = MotionButton("+ 前景")
        self.add_fg_btn.setMinimumHeight(28)
        self.add_fg_btn.clicked.connect(lambda: self._add_prompt_object("foreground"))
        self.add_cutout_btn = MotionButton("+ 镂空")
        self.add_cutout_btn.setMinimumHeight(28)
        self.add_cutout_btn.clicked.connect(lambda: self._add_prompt_object("cutout"))
        self.remove_target_btn = MotionButton("移除")
        self.remove_target_btn.setMinimumHeight(28)
        self.remove_target_btn.clicked.connect(self._remove_active_prompt_object)
        self.target_role_hint = QLabel("")
        self.target_role_hint.setObjectName("mutedText")
        target_bar.addWidget(self.target_label)
        target_bar.addWidget(self.target_combo)
        target_bar.addWidget(self.add_fg_btn)
        target_bar.addWidget(self.add_cutout_btn)
        target_bar.addWidget(self.remove_target_btn)
        target_bar.addWidget(self.target_role_hint, 1)
        pt_layout.addLayout(target_bar)

        self.prompt_canvas = PromptCanvasWidget()
        self.prompt_canvas.prompts_changed.connect(self._on_prompts_changed)
        self.prompt_canvas.zoom_changed.connect(self._on_zoom_changed)
        self._PROMPT_PREVIEW_DIM = 0  # 标注页始终使用 1:1 原始分辨率原图（后台异步解码 + 缓存）
        self.prompt_loader = PreviewLoader(
            self, capacity=8, offsets=(0, 1, -1, 2, -2)
        )
        self.prompt_loader.ready.connect(self._on_prompt_frame_ready)
        self.prompt_canvas.visibility_changed.connect(self.prompt_loader.set_active)
        pt_layout.addWidget(self.prompt_canvas, 1)

        self.prompt_hint_label = QLabel(
            "推荐用法：先用【框选模式】框住整个产品，再切到【标点微调】在黑色进气口等暗部补点（绿点）；"
            "随后从当前帧列表选择另一角度并标注，即可触发双向传播融合。"
        )
        self.prompt_hint_label.setWordWrap(True)
        self.prompt_hint_label.setObjectName("mutedText")
        pt_layout.addWidget(self.prompt_hint_label)

        self.annotated_summary_label = QLabel("已标注关键帧：无（请至少画框或标注一个前景绿点后再提交）")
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

        self.splitter.addWidget(self.tabs)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)

        # ================= 底部可折叠运行日志抽屉 =================
        self.log_drawer = QFrame()
        self.log_drawer.setObjectName("logDrawer")
        self.log_drawer.setMinimumHeight(0)
        self.log_drawer.setMaximumHeight(0)
        drawer_layout = QVBoxLayout(self.log_drawer)
        drawer_layout.setContentsMargins(0, 0, 0, 0)
        drawer_layout.setSpacing(0)

        drawer_header = QWidget()
        drawer_header.setObjectName("logDrawerHeader")
        drawer_header.setFixedHeight(32)
        header_layout = QHBoxLayout(drawer_header)
        header_layout.setContentsMargins(14, 0, 10, 0)
        header_layout.setSpacing(8)
        self.log_drawer_title = QLabel("运行日志")
        self.log_drawer_title.setObjectName("drawerTitle")
        self.log_drawer_hint = QLabel("常规日志")
        self.log_drawer_hint.setObjectName("mutedText")
        self.log_drawer_close_btn = MotionButton("收起", icon_name="chevron_down")
        self.log_drawer_close_btn.setObjectName("drawerCloseBtn")
        self.log_drawer_close_btn.setIconSize(QSize(14, 14))
        self.log_drawer_close_btn.clicked.connect(lambda: self.log_btn.setChecked(False))
        header_layout.addWidget(self.log_drawer_title)
        header_layout.addWidget(self.log_drawer_hint)
        header_layout.addStretch(1)
        header_layout.addWidget(self.log_drawer_close_btn)
        drawer_layout.addWidget(drawer_header)

        self.log_box = QPlainTextEdit()
        self.log_box.setObjectName("logBox")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(1000)
        drawer_layout.addWidget(self.log_box, 1)
        self.log_drawer.hide()
        root_layout.addWidget(self.log_drawer)

        self._drawer_anim = QPropertyAnimation(self.log_drawer, b"maximumHeight", self)
        self._drawer_anim.setDuration(200)
        self._drawer_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._drawer_anim.finished.connect(self._on_drawer_anim_finished)

        self._sidebar_anim = QVariantAnimation(self)
        self._sidebar_anim.setDuration(240)
        self._sidebar_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._sidebar_anim.valueChanged.connect(self._on_sidebar_anim_step)
        self._sidebar_anim.finished.connect(self._finish_sidebar_anim)

        # ================= 底部单行状态栏 =================
        self.bottom_bar = QFrame()
        self.bottom_bar.setObjectName("bottomBar")
        self.bottom_bar.setFixedHeight(40)
        bar_layout = QHBoxLayout(self.bottom_bar)
        bar_layout.setContentsMargins(14, 0, 12, 0)
        bar_layout.setSpacing(10)

        self.status_dot = QLabel()
        self.status_dot.setObjectName("statusDot")
        self.status_dot.setFixedSize(8, 8)
        self.status_dot.setProperty("active", False)
        bar_layout.addWidget(self.status_dot, 0, Qt.AlignmentFlag.AlignVCenter)

        self.queue_status_label = QLabel("运行 0 | 排队 0")
        self.queue_status_label.setObjectName("queueStatusText")
        bar_layout.addWidget(self.queue_status_label, 0, Qt.AlignmentFlag.AlignVCenter)

        bar_divider = QFrame()
        bar_divider.setObjectName("barDivider")
        bar_divider.setFrameShape(QFrame.Shape.VLine)
        bar_divider.setFixedHeight(14)
        bar_layout.addWidget(bar_divider, 0, Qt.AlignmentFlag.AlignVCenter)

        self.device_status_label = QLabel("显存状态检测中")
        self.device_status_label.setObjectName("deviceStatusText")
        bar_layout.addWidget(self.device_status_label, 0, Qt.AlignmentFlag.AlignVCenter)

        bar_layout.addStretch(1)

        self.busy_indicator = BusyIndicator()
        bar_layout.addWidget(self.busy_indicator, 0, Qt.AlignmentFlag.AlignVCenter)

        self.log_btn = MotionButton("运行日志", icon_name="log")
        self.log_btn.setObjectName("logDrawerBtn")
        self.log_btn.setIconSize(QSize(16, 16))
        self.log_btn.setCheckable(True)
        self.log_btn.setMinimumHeight(28)
        self.log_btn.toggled.connect(self._toggle_log_drawer)
        bar_layout.addWidget(self.log_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        self.settings_btn = MotionButton("设置", icon_name="settings")
        self.settings_btn.setObjectName("settingsBtn")
        self.settings_btn.setIconSize(QSize(16, 16))
        self.settings_btn.setMinimumHeight(28)
        self.settings_btn.clicked.connect(self.show_settings)
        bar_layout.addWidget(self.settings_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        root_layout.addWidget(self.bottom_bar)

    def _setup_shortcuts(self) -> None:
        def _bind(seq, handler):
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(handler)
            return sc

        self._shortcuts = [
            _bind("B", self._shortcut_box_mode),
            _bind("P", self._shortcut_point_mode),
            _bind("Ctrl+Z", self._shortcut_undo_point),
            _bind("Space", self._shortcut_toggle_play),
            _bind("Ctrl+O", self._shortcut_open_dir),
            _bind("Ctrl+Return", self._shortcut_submit),
            _bind("Ctrl+Enter", self._shortcut_submit),
        ]

    @staticmethod
    def _can_fire_single_key_shortcut() -> bool:
        if QApplication.activeModalWidget() is not None:
            return False
        focus = QApplication.focusWidget()
        if isinstance(focus, (QLineEdit, QPlainTextEdit)) and not focus.isReadOnly():
            return False
        if isinstance(focus, (QSpinBox, QDoubleSpinBox, QComboBox)):
            return False
        return True

    def _shortcut_box_mode(self) -> None:
        if self._can_fire_single_key_shortcut() and self.tabs.currentIndex() == 0 and self.mode_box_btn.isEnabled():
            self.mode_box_btn.click()

    def _shortcut_point_mode(self) -> None:
        if self._can_fire_single_key_shortcut() and self.tabs.currentIndex() == 0 and self.mode_point_btn.isEnabled():
            self.mode_point_btn.click()

    def _shortcut_undo_point(self) -> None:
        if self._can_fire_single_key_shortcut() and self.tabs.currentIndex() == 0 and self.undo_pt_btn.isEnabled():
            self._on_undo_point()

    def _shortcut_toggle_play(self) -> None:
        if (
            self._can_fire_single_key_shortcut()
            and self.tabs.currentIndex() == 2
            and self.preview_360_widget.play_btn.isEnabled()
        ):
            self.preview_360_widget._toggle_play()

    def _shortcut_open_dir(self) -> None:
        if not self._closing_tasks and self.browse_btn.isEnabled():
            self._choose_input_dir()

    def _shortcut_submit(self) -> None:
        if self.start_btn.isEnabled():
            self._submit_task()

    @staticmethod
    def _extract_drop_folder(mime_data) -> Optional[str]:
        if mime_data is None or not mime_data.hasUrls():
            return None
        for url in mime_data.urls():
            if not url.isLocalFile():
                continue
            local = Path(url.toLocalFile())
            if local.is_dir():
                return str(local)
            if local.is_file() and local.suffix.lower() in SUPPORTED_EXTENSIONS:
                return str(local.parent)
        return None

    def dragEnterEvent(self, event) -> None:
        if not self._closing_tasks and self._extract_drop_folder(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        if not self._closing_tasks and self._extract_drop_folder(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:
        if self._closing_tasks:
            event.ignore()
            return
        folder = self._extract_drop_folder(event.mimeData())
        if not folder:
            event.ignore()
            return
        event.acceptProposedAction()
        self._open_input_dir(folder)

    def _open_input_dir(self, folder: str) -> bool:
        try:
            canonical = str(Path(folder).resolve())
            parent_dir = str(Path(canonical).parent)
            if Path(parent_dir).is_dir():
                self._last_browse_dir = parent_dir
                self._settings.setValue("last_browse_dir", parent_dir)
            self._load_sequence_preview(canonical)
            self.input_dir_edit.setText(canonical)
            self.tabs.setCurrentIndex(0)
            return True
        except Exception as exc:
            QMessageBox.warning(self, "提示", f"加载图片目录失败：{exc}")
            return False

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
        start_dir = self._last_browse_dir if self._last_browse_dir and Path(self._last_browse_dir).is_dir() else ""
        folder = QFileDialog.getExistingDirectory(self, "选择 360° 产品图片序列目录", start_dir)
        if not folder:
            return
        self._open_input_dir(folder)

    def _choose_local_ckpt(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择本地 SAM 2.1 权重文件", "", "PyTorch Checkpoint (*.pt *.pth)"
        )
        if file_path:
            self.local_ckpt_edit.setText(file_path)

    def _on_model_changed(self, index: int) -> None:
        selected_model = self.model_combo.itemData(index)
        self._append_log(f"已选择 SAM 2 模型: {selected_model}")

    _FG_COLORS = ("#38bdf8", "#34d399", "#a78bfa", "#fbbf24", "#60a5fa")
    _CUTOUT_COLORS = ("#fb7185", "#f97316", "#e879f9")

    def _sync_primary_alias(self) -> None:
        fg_ids = [oid for oid in sorted(self._object_prompts) if self._object_roles.get(oid) != "cutout"]
        primary_id = fg_ids[0] if fg_ids else next(iter(sorted(self._object_prompts)))
        self._keyframe_prompts = self._object_prompts[primary_id]

    def _target_color(self, obj_id: int) -> str:
        role = self._object_roles.get(obj_id, "foreground")
        same_role = [oid for oid in sorted(self._object_prompts) if self._object_roles.get(oid, "foreground") == role]
        pos = same_role.index(obj_id) if obj_id in same_role else 0
        palette = self._CUTOUT_COLORS if role == "cutout" else self._FG_COLORS
        return palette[pos % len(palette)]

    def _target_label(self, obj_id: int) -> str:
        english = self._applied_language == "en"
        role = self._object_roles.get(obj_id, "foreground")
        same_role = [oid for oid in sorted(self._object_prompts) if self._object_roles.get(oid, "foreground") == role]
        ordinal = (same_role.index(obj_id) + 1) if obj_id in same_role else obj_id
        if role == "cutout":
            return f"Cutout {ordinal}" if english else f"镂空 {ordinal}"
        return f"FG {ordinal}" if english else f"前景 {ordinal}"

    def _all_marked_frames(self):
        return {f_idx for fmap in self._object_prompts.values() for f_idx in fmap.keys()}

    def _reset_prompt_objects(self) -> None:
        self._object_prompts = {1: {}}
        self._object_roles = {1: "foreground"}
        self._active_obj_id = 1
        self._next_obj_id = 2
        self._sync_primary_alias()
        self._refresh_target_controls()

    def _load_prompt_objects(
        self,
        obj_prompts: Dict[int, Dict[int, KeyframePrompt]],
        obj_roles: Dict[int, str],
        max_frames: int,
    ) -> None:
        loaded_prompts: Dict[int, Dict[int, KeyframePrompt]] = {}
        loaded_roles: Dict[int, str] = {}
        for oid in sorted(obj_prompts.keys()):
            fmap = {
                idx: kp.clone()
                for idx, kp in obj_prompts[oid].items()
                if 0 <= idx < max_frames and not kp.is_empty()
            }
            if fmap:
                loaded_prompts[int(oid)] = fmap
                loaded_roles[int(oid)] = "cutout" if obj_roles.get(oid) == "cutout" else "foreground"
        if not any(r != "cutout" for r in loaded_roles.values()):
            fallback_id = 1 if 1 not in loaded_prompts else (max(loaded_prompts) + 1)
            loaded_prompts[fallback_id] = {}
            loaded_roles[fallback_id] = "foreground"
        self._object_prompts = loaded_prompts
        self._object_roles = loaded_roles
        fg_ids = [oid for oid in sorted(self._object_prompts) if self._object_roles.get(oid) != "cutout"]
        self._active_obj_id = fg_ids[0] if fg_ids else sorted(self._object_prompts)[0]
        self._next_obj_id = max(self._object_prompts) + 1
        self._sync_primary_alias()
        self._refresh_target_controls()

    def _refresh_target_controls(self) -> None:
        if not hasattr(self, "target_combo"):
            return
        english = self._applied_language == "en"
        self.target_label.setText("Target:" if english else "当前目标:")
        self.add_fg_btn.setText("+ FG" if english else "+ 前景")
        self.add_fg_btn.setToolTip(
            "Add another foreground target for multi-part products"
            if english
            else "新增一个前景目标（适用于多部件/组合产品）"
        )
        self.add_cutout_btn.setText("+ Cutout" if english else "+ 镂空")
        self.add_cutout_btn.setToolTip(
            "Add an interior cutout target to track and subtract a hole"
            if english
            else "新增一个内部镂空目标（反向提取并扣除内部孔洞）"
        )
        self.remove_target_btn.setText("Remove" if english else "移除")
        self.remove_target_btn.setToolTip(
            "Remove the selected target" if english else "移除当前选中的目标"
        )

        self.target_combo.blockSignals(True)
        self.target_combo.clear()
        for oid in sorted(self._object_prompts.keys()):
            role = self._object_roles.get(oid, "foreground")
            prefix = "◯ " if role == "cutout" else "● "
            label = self._target_label(oid)
            cnt = len(self._object_prompts[oid])
            suffix = (f" ({cnt})" if cnt else "")
            self.target_combo.addItem(f"{prefix}{label}{suffix}", oid)
        sel_idx = max(0, self.target_combo.findData(self._active_obj_id))
        self.target_combo.setCurrentIndex(sel_idx)
        self.target_combo.blockSignals(False)

        editable = not self.prompt_canvas._read_only
        fg_count = sum(1 for r in self._object_roles.values() if r != "cutout")
        active_role = self._object_roles.get(self._active_obj_id, "foreground")
        can_remove = editable and (active_role == "cutout" or fg_count > 1)
        self.add_fg_btn.setEnabled(editable)
        self.add_cutout_btn.setEnabled(editable)
        self.remove_target_btn.setEnabled(can_remove)

        if active_role == "cutout":
            hint = (
                "Cutout mode: box or green-point the interior hole to subtract it"
                if english
                else "镂空反向提取：框选或绿点标出内部孔洞，将从产品主体中反向扣除"
            )
            self.target_role_hint.setStyleSheet("color: #fb7185; font-size: 12px; font-weight: 500;")
        elif len(self._object_prompts) > 1:
            hint = (
                "Multi-object: foreground targets merge; cutouts subtract"
                if english
                else "多目标模式：前景目标自动合并，镂空目标反向扣除"
            )
            self.target_role_hint.setStyleSheet("")
        else:
            hint = (
                "Use '+ FG' for multiple parts or '+ Cutout' for interior holes"
                if english
                else "可点「+ 前景」标多部件，或「+ 镂空」反向提取内部孔洞"
            )
            self.target_role_hint.setStyleSheet("")
        self.target_role_hint.setText(hint)

    def _add_prompt_object(self, role: str) -> None:
        if self.prompt_canvas._read_only:
            return
        oid = self._next_obj_id
        self._next_obj_id += 1
        self._object_prompts[oid] = {}
        self._object_roles[oid] = "cutout" if role == "cutout" else "foreground"
        self._active_obj_id = oid
        self._sync_primary_alias()
        self._refresh_target_controls()
        self._sync_canvas_for_frame(self.frame_dial.currentIndex())
        self._refresh_summary_label()

    def _remove_active_prompt_object(self) -> None:
        if self.prompt_canvas._read_only:
            return
        active_role = self._object_roles.get(self._active_obj_id, "foreground")
        fg_count = sum(1 for r in self._object_roles.values() if r != "cutout")
        if active_role != "cutout" and fg_count <= 1:
            return
        self._object_prompts.pop(self._active_obj_id, None)
        self._object_roles.pop(self._active_obj_id, None)
        fg_ids = [oid for oid in sorted(self._object_prompts) if self._object_roles.get(oid) != "cutout"]
        self._active_obj_id = fg_ids[0] if fg_ids else sorted(self._object_prompts)[0]
        self._sync_primary_alias()
        self.frame_dial.set_marks(self._all_marked_frames())
        self._refresh_target_controls()
        self._sync_canvas_for_frame(self.frame_dial.currentIndex())
        self._refresh_summary_label()

    def _on_active_target_changed(self, index: int) -> None:
        oid = self.target_combo.itemData(index)
        if oid is None or oid not in self._object_prompts:
            return
        self._active_obj_id = int(oid)
        self._refresh_target_controls()
        self._sync_canvas_for_frame(self.frame_dial.currentIndex())

    def _sync_canvas_for_frame(self, idx: int) -> None:
        active_map = self._object_prompts.get(self._active_obj_id, {})
        existing = active_map.get(idx, KeyframePrompt()) if idx >= 0 else KeyframePrompt()
        overlays = []
        if idx >= 0:
            for oid in sorted(self._object_prompts.keys()):
                if oid == self._active_obj_id:
                    continue
                kp = self._object_prompts[oid].get(idx)
                if kp is not None and not kp.is_empty():
                    overlays.append((
                        self._target_label(oid),
                        self._object_roles.get(oid, "foreground"),
                        self._target_color(oid),
                        kp,
                    ))
        self.prompt_canvas.set_prompt(existing, emit_signal=False)
        self.prompt_canvas.set_active_target(
            self._target_label(self._active_obj_id) if (len(self._object_prompts) > 1 or self._object_roles.get(self._active_obj_id) == "cutout") else "",
            self._object_roles.get(self._active_obj_id, "foreground"),
            self._target_color(self._active_obj_id),
            overlays,
        )

    def _has_valid_foreground_prompt(self) -> bool:
        if not self._loaded_files or self._inspecting_task_id is not None:
            return False
        for oid, fmap in self._object_prompts.items():
            if self._object_roles.get(oid, "foreground") == "cutout":
                continue
            if any(kp.box is not None or any(label == 1 for label in kp.labels) for kp in fmap.values()):
                return True
        return False

    def _refresh_submit_state(self) -> None:
        if not hasattr(self, "start_btn"):
            return
        english = self._applied_language == "en"
        can_submit = (not self._closing_tasks) and self._has_valid_foreground_prompt()
        self.start_btn.setEnabled(can_submit)
        if can_submit:
            self.start_btn.setToolTip(
                "Add to queue (Ctrl+Enter)" if english else "添加到队列 (Ctrl+Enter)"
            )
        elif not self._loaded_files or self._inspecting_task_id is not None:
            self.start_btn.setToolTip(
                "Select or drag a sequence folder first (Ctrl+O)"
                if english
                else "请先选择或拖入图片序列目录 (Ctrl+O)"
            )
        else:
            self.start_btn.setToolTip(
                "Draw a box or add at least one foreground point (green) on a foreground target first"
                if english
                else "请至少在一个前景目标的关键帧上画框或标注前景点（绿点）"
            )

    def _refresh_summary_label(self) -> None:
        english = self._applied_language == "en"
        marked_frames = sorted(self._all_marked_frames())
        if not marked_frames:
            summary = (
                "Keyframes: none (draw a box or add a foreground point before submitting)"
                if english
                else "已标注关键帧：无（请至少画框或标注一个前景绿点后再提交）"
            )
            self.annotated_summary_label.setText(summary)
            self.annotated_summary_label.setToolTip(summary)
            self._refresh_submit_state()
            return

        has_fg = False
        fg_obj_count = 0
        cutout_obj_count = 0
        for oid, fmap in self._object_prompts.items():
            if not fmap:
                continue
            role = self._object_roles.get(oid, "foreground")
            if role == "cutout":
                cutout_obj_count += 1
            else:
                fg_obj_count += 1
                if any(kp.box is not None or any(l == 1 for l in kp.labels) for kp in fmap.values()):
                    has_fg = True

        parts = []
        for f_idx in marked_frames:
            sub = []
            for oid in sorted(self._object_prompts.keys()):
                kp = self._object_prompts[oid].get(f_idx)
                if kp is None or kp.is_empty():
                    continue
                item_bits = []
                if kp.box is not None:
                    item_bits.append("Box" if english else "框")
                if kp.points:
                    pos = sum(1 for l in kp.labels if l == 1)
                    neg = len(kp.labels) - pos
                    item_bits.append(f"+{pos}/-{neg}" if english else f"绿{pos}/红{neg}")
                tag = f"{self._target_label(oid)}:" if (len(self._object_prompts) > 1 or self._object_roles.get(oid) == "cutout") else ""
                sub.append(f"{tag}{'+'.join(item_bits)}")
            parts.append(
                f"#{f_idx + 1}({'; '.join(sub)})" if english else f"第 {f_idx + 1} 帧({'; '.join(sub)})"
            )

        obj_tag = ""
        if fg_obj_count > 1 or cutout_obj_count > 0:
            obj_tag = (
                f" [FG×{fg_obj_count}, Cutout×{cutout_obj_count}]"
                if english
                else f" [前景×{fg_obj_count}, 镂空×{cutout_obj_count}]"
            )

        if not has_fg:
            tip = " [Add a foreground box or green point]" if english else " [请先在前景目标上画框或添加绿点]"
        elif len(marked_frames) >= 2 and self.bidir_cb.isChecked():
            tip = " [Bidirectional fusion]" if english else " [将触发双向融合]"
        else:
            tip = ""
        summary = (
            f"Annotated {len(marked_frames)} keyframe(s){obj_tag}: {', '.join(parts)}{tip}"
            if english
            else f"已标注 {len(marked_frames)} 个关键帧{obj_tag}：{' 、 '.join(parts)}{tip}"
        )
        self.annotated_summary_label.setText(summary)
        self.annotated_summary_label.setToolTip(summary)
        self._refresh_submit_state()

    def _set_annotation_editable(self, editable: bool) -> None:
        self.prompt_canvas.set_read_only(not editable)
        for button in (
            self.clear_box_btn,
            self.undo_pt_btn,
            self.clear_cur_btn,
            self.clear_all_btn,
            self.mode_box_btn,
            self.mode_point_btn,
        ):
            button.setEnabled(editable)
        self._refresh_target_controls()

    def _load_sequence_preview(self, folder: str) -> None:
        self._inspecting_task_id = None
        self._set_annotation_editable(True)
        self._loaded_files = capture_sequence(folder)
        self._image_paths = [entry.path for entry in self._loaded_files]
        self._reset_prompt_objects()
        count = len(self._image_paths)

        self.frame_dial.reset(self._image_paths)

        if count > 0:
            self.seq_info_label.setText(f"已加载 {count} 张图片（按自然顺序排列）")
            self.prompt_canvas.reset_zoom()
            self.prompt_canvas.clear_frame()
            self._sync_canvas_for_frame(0)
            self.prompt_loader.reset(
                [(path,) for path in self._image_paths], self._PROMPT_PREVIEW_DIM
            )
            self._append_log(f"已加载目录: {folder} ({count} 张图片)")
        else:
            self.seq_info_label.setText("目录中未找到支持的图片文件")
            self.prompt_canvas.reset_zoom()
            self.prompt_canvas.clear_frame()
            self.prompt_canvas.clear_prompts()
            self._sync_canvas_for_frame(-1)
            self.prompt_loader.reset((), self._PROMPT_PREVIEW_DIM)
            self._append_log("警告: 选定目录下没有可处理的图片文件。")

        self._refresh_summary_label()

    def _on_zoom_changed(self, zoom: float) -> None:
        self.zoom_label.setText(f"{round(zoom * 100)}%")
        self.zoom_out_btn.setEnabled(zoom > self.prompt_canvas.MIN_ZOOM + 1e-4)
        self.zoom_in_btn.setEnabled(zoom < self.prompt_canvas.MAX_ZOOM - 1e-4)

    def _on_keyframe_changed(self, idx: int) -> None:
        if 0 <= idx < len(self._image_paths):
            self._sync_canvas_for_frame(idx)
            self.prompt_loader.request(idx)

    def _on_prompt_frame_ready(self, idx: int, pixels, error: str) -> None:
        if idx != self.frame_dial.currentIndex():
            return
        if pixels:
            orig_size = self.prompt_loader.orig_size(idx, 0)
            self.prompt_canvas.set_frame_pixmap(pixels[0], orig_size=orig_size)
        elif error:
            msg = "Frame unavailable" if self._applied_language == "en" else "此帧读取失败"
            self.prompt_canvas.set_frame_error(msg, detail=error)
        else:
            self.prompt_canvas.set_loading(True)

    def _on_clear_box(self) -> None:
        self.prompt_canvas.clear_box()

    def _on_undo_point(self) -> None:
        self.prompt_canvas.undo_point()

    def _on_clear_current_frame(self) -> None:
        self.prompt_canvas.clear_prompts()

    def _on_clear_all_frames(self) -> None:
        if not self._image_paths:
            return
        for fmap in self._object_prompts.values():
            fmap.clear()
        self.frame_dial.set_marks(())
        self._sync_canvas_for_frame(self.frame_dial.currentIndex())
        self._refresh_target_controls()
        self._refresh_summary_label()

    def _on_prompts_changed(self) -> None:
        idx = self.frame_dial.currentIndex()
        if idx < 0 or idx >= len(self._image_paths):
            return

        active_map = self._object_prompts.setdefault(self._active_obj_id, {})
        kp = self.prompt_canvas.get_prompt()
        if kp.is_empty():
            active_map.pop(idx, None)
        else:
            active_map[idx] = kp

        self.frame_dial.set_marks(self._all_marked_frames())
        self._refresh_target_controls()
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

    def _clear_loaded_sequence(self) -> None:
        self._inspecting_task_id = None
        self._set_annotation_editable(True)
        self._loaded_files = ()
        self._image_paths = []
        self._reset_prompt_objects()
        self.input_dir_edit.clear()
        self.frame_dial.reset([])
        self.prompt_loader.reset((), self._PROMPT_PREVIEW_DIM)
        self.prompt_canvas.reset_zoom()
        self.prompt_canvas.clear_frame()
        self._sync_canvas_for_frame(-1)
        self.seq_info_label.setText(
            "No sequence loaded (originals are backed up before processing)"
            if self._applied_language == "en"
            else "未加载序列（处理前自动备份原图）"
        )
        self._refresh_summary_label()

    def _clear_result_preview(self) -> None:
        self.compare_widget.load_results("", [])
        self.preview_360_widget.load_sequence([])
        self._viewed_task_id = None

    def _show_task_annotation_preview(self, task) -> bool:
        if self._loaded_files and self._inspecting_task_id is None:
            return False
        if self._inspecting_task_id == task.id:
            return True
        paths = [entry.path for entry in task.files]
        if not paths:
            return False
        self._inspecting_task_id = task.id
        self._set_annotation_editable(False)
        self._loaded_files = ()
        self._image_paths = paths
        obj_prompts, obj_roles = task.config.resolved_object_prompts(total_frames=len(paths))
        self._load_prompt_objects(obj_prompts, obj_roles, len(paths))
        marked = sorted(self._all_marked_frames())
        start_idx = marked[0] if marked else 0
        self.frame_dial.blockSignals(True)
        self.frame_dial.reset(self._image_paths)
        self.frame_dial.set_marks(marked)
        if start_idx > 0:
            self.frame_dial.setCurrentIndex(start_idx)
        self.frame_dial.blockSignals(False)
        self.prompt_canvas.reset_zoom()
        self.prompt_canvas.clear_frame()
        self._sync_canvas_for_frame(start_idx)
        self.prompt_loader.reset(
            [(p,) for p in self._image_paths],
            self._PROMPT_PREVIEW_DIM,
            start_index=start_idx,
        )
        count = len(paths)
        self.seq_info_label.setText(
            f"Viewing task #{task.id} keyframes ({count} images, read-only)"
            if self._applied_language == "en"
            else f"正在查看任务 #{task.id} 的关键帧标注（共 {count} 张，只读）"
        )
        self._refresh_summary_label()
        return True

    def _submit_task(self) -> None:
        input_dir = self.input_dir_edit.text().strip()
        if not input_dir or not Path(input_dir).is_dir() or not self._loaded_files:
            QMessageBox.warning(self, "提示", "请先选择有效的图片序列目录。")
            return
        if not self._has_valid_foreground_prompt():
            english = self._applied_language == "en"
            QMessageBox.warning(
                self,
                "Notice" if english else "提示",
                (
                    "Please draw a bounding box or add at least one foreground point (green) on a foreground target before adding to the queue."
                    if english
                    else "请至少在一个前景目标的关键帧上画框或标注前景点（绿点）后再添加到队列。"
                ),
            )
            return

        local_ckpt = self.local_ckpt_edit.text().strip().strip('"') or self._bundled_checkpoint()
        if local_ckpt and not Path(local_ckpt).is_file():
            QMessageBox.warning(self, "提示", f"指定的本地权重文件不存在：\n{local_ckpt}")
            return
        cloned_objects = {
            oid: {idx: kp.clone() for idx, kp in fmap.items() if not kp.is_empty()}
            for oid, fmap in self._object_prompts.items()
            if any(not kp.is_empty() for kp in fmap.values())
        }
        cloned_roles = {oid: self._object_roles.get(oid, "foreground") for oid in cloned_objects}
        cfg = ProcessConfig(
            input_dir=input_dir,
            backup_template=self.settings_dialog.backup_edit.text(),
            model_id=self.model_combo.currentData(),
            local_checkpoint=local_ckpt,
            local_model_cfg=self._infer_local_cfg(local_ckpt) if local_ckpt else "",
            keyframe_prompts={idx: kp.clone() for idx, kp in self._keyframe_prompts.items() if not kp.is_empty()},
            object_prompts=cloned_objects,
            object_roles=cloned_roles,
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
            return
        self._clear_loaded_sequence()

    def _selected_task_id(self):
        if not hasattr(self, "task_tree"):
            return None
        item = self.task_tree.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item else None

    def _selected_task(self):
        return self._manager.tasks.get(self._selected_task_id())

    def _add_task_row(self, task_id):
        item = QTreeWidgetItem()
        item.setData(0, Qt.ItemDataRole.UserRole, task_id)
        item.setSizeHint(0, QSize(0, 38))
        self._task_rows[task_id] = item
        self.task_tree.addTopLevelItem(item)
        self._refresh_task_names()
        self._update_task_row(task_id)
        self._adding_task = True
        try:
            self.task_tree.setCurrentItem(item)
        finally:
            self._adding_task = False
        self._refresh_selected_task()
        self._refresh_queue_summary()

    def _refresh_task_names(self):
        if not hasattr(self, "_task_rows"):
            return
        template = (
            self.settings_dialog.product_name_edit.text()
            if hasattr(self, "settings_dialog")
            else DEFAULT_PRODUCT_NAME_TEMPLATE
        )
        names = task_display_names(self._manager.tasks[i] for i in self._task_rows if i in self._manager.tasks)
        for task_id, item in self._task_rows.items():
            task = self._manager.tasks.get(task_id)
            if task is None or task_id not in names:
                continue
            try:
                label = format_product_name(template, task_id, task.directory, names[task_id])
            except ValueError:
                label = f"#{task_id} {names[task_id]}"
            item.setText(0, label)

    def _sync_status_spinner(self):
        if hasattr(self, "_status_delegate"):
            spinning = any(
                t.status in TaskStatusDelegate.SPINNING_STATUSES
                for t in self._manager.tasks.values()
            )
            self._status_delegate.set_spinning(spinning)

    def _task_status_text(self, status):
        zh = {
            "restoring": "还原中", "restored": "已还原", "queued": "排队",
            "preparing": "预备中", "running": "处理中", "cancelling": "停止中",
            "completed": "完成", "cancelled": "已取消", "failed": "失败",
        }
        en = {
            "restoring": "Restoring", "restored": "Restored", "queued": "Queued",
            "preparing": "Preparing", "running": "Running", "cancelling": "Cancelling",
            "completed": "Done", "cancelled": "Cancelled", "failed": "Failed",
        }
        return (en if self._applied_language == "en" else zh).get(status, status)

    def _update_task_row(self, task_id):
        task = self._manager.tasks.get(task_id)
        if task is not None and task.status == "cancelled" and task_id in self._auto_remove_cancelled:
            if self._manager.remove(task_id):
                self._auto_remove_cancelled.discard(task_id)
                return
        if task is not None and task.status in TERMINAL and task_id in self._auto_remove_on_finish:
            if self._manager.remove(task_id):
                self._auto_remove_on_finish.discard(task_id)
                return
        item = self._task_rows.get(task_id)
        if task is None or item is None:
            return
        status_text = self._task_status_text(task.status)
        if task.status in {"running", "preparing"}:
            status_tip = (
                f"{status_text} ({task.progress}%) · {task.stage}"
                if task.stage
                else f"{status_text} ({task.progress}%)"
            )
        else:
            status_tip = f"{status_text} · {task.stage}" if task.stage else status_text
        item.setText(1, "")
        item.setData(1, Qt.ItemDataRole.UserRole, task.status)
        item.setToolTip(0, task.directory)
        item.setToolTip(1, status_tip)
        self._sync_status_spinner()
        self.task_tree.viewport().update()
        if self._viewed_task_id == task_id and not task.results_valid:
            self._clear_result_preview()
        if task.status == "completed" and task.results_valid and task.processed_paths and task.backup_dir:
            first_complete = task_id not in self._auto_previewed_tasks
            if first_complete:
                self._auto_previewed_tasks.add(task_id)
            if self._inspecting_task_id == task_id:
                self._clear_loaded_sequence()
            if self._viewed_task_id is None or self._selected_task_id() == task_id:
                loaded = self._load_task_preview(task)
                if first_complete and loaded and self.tabs.currentIndex() == 0 and not self._loaded_files:
                    if self._selected_task_id() != task_id:
                        self._adding_task = True
                        try:
                            self.task_tree.setCurrentItem(item)
                        finally:
                            self._adding_task = False
                    self.tabs.setCurrentIndex(2)
                    self._refresh_selected_task()
                    return
        if self._selected_task_id() == task_id:
            self._refresh_selected_task()

    def _remove_task_row(self, task_id):
        self._auto_previewed_tasks.discard(task_id)
        self._auto_remove_cancelled.discard(task_id)
        self._auto_remove_on_finish.discard(task_id)
        was_viewed = self._viewed_task_id == task_id
        if was_viewed:
            self._clear_result_preview()
        if self._inspecting_task_id == task_id:
            self._clear_loaded_sequence()
        item = self._task_rows.pop(task_id, None)
        if item is not None:
            self.task_tree.takeTopLevelItem(self.task_tree.indexOfTopLevelItem(item))
            self._refresh_task_names()
        self._sync_status_spinner()
        if self._viewed_task_id is None and self.tabs.currentIndex() in (1, 2):
            self.tabs.setCurrentIndex(0)
        self._refresh_selected_task()

    def _on_task_selected(self, *_):
        self._shown_log_task_id = None
        self._shown_log_lines = ()
        if self._adding_task:
            self._refresh_selected_task()
            return
        task = self._selected_task()
        if task and task.status == "completed" and task.results_valid and task.processed_paths and task.backup_dir:
            if self._inspecting_task_id is not None:
                self._clear_loaded_sequence()
            self._load_task_preview(task)
        else:
            if self._viewed_task_id is not None:
                self._clear_result_preview()
            if task and task.status in ACTIVE and task.files:
                self._show_task_annotation_preview(task)
            elif self._inspecting_task_id is not None:
                self._clear_loaded_sequence()
            if self.tabs.currentIndex() in (1, 2):
                self.tabs.setCurrentIndex(0)
        self._refresh_selected_task()

    def _on_task_clicked(self, item, _column):
        task_id = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        task = self._manager.tasks.get(task_id)
        if task and task.status == "completed" and task.results_valid and task.processed_paths and task.backup_dir:
            if self._inspecting_task_id is not None:
                self._clear_loaded_sequence()
            if self._load_task_preview(task):
                self.tabs.setCurrentIndex(2)
        elif task and task.status in ACTIVE:
            if self._viewed_task_id is not None:
                self._clear_result_preview()
            if task.files:
                self._show_task_annotation_preview(task)
            self.tabs.setCurrentIndex(0)

    def _refresh_selected_log(self):
        task = self._selected_task()
        english = self._applied_language == "en"
        task_id = task.id if task else None
        if task:
            self.log_drawer_hint.setText(f"Task #{task.id}" if english else f"任务 #{task.id}")
        else:
            self.log_drawer_hint.setText("General" if english else "常规日志")
        lines = tuple(task.logs if task else self._general_logs)
        if self._shown_log_task_id == task_id and self._shown_log_lines == lines:
            return
        prev_lines = self._shown_log_lines
        same_prefix = (
            self._shown_log_task_id == task_id
            and bool(prev_lines)
            and len(lines) > len(prev_lines)
            and lines[:len(prev_lines)] == prev_lines
        )
        self._shown_log_task_id = task_id
        self._shown_log_lines = lines
        if same_prefix:
            for line in lines[len(prev_lines):]:
                self.log_box.appendPlainText(line)
        else:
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
        self._refresh_task_action_button()
        self._refresh_selected_log()

    def _set_task_action_style(self, object_name: str):
        if self.task_action_btn.objectName() != object_name:
            self.task_action_btn.setObjectName(object_name)
            self.task_action_btn.style().unpolish(self.task_action_btn)
            self.task_action_btn.style().polish(self.task_action_btn)
            self.task_action_btn.update()

    def _refresh_task_action_button(self):
        task = self._selected_task()
        english = self._applied_language == "en"
        btn = self.task_action_btn
        if hasattr(self, "task_reannotate_btn"):
            self.task_reannotate_btn.setText("Re-annotate" if english else "还原重标")
            self.task_reannotate_btn.setToolTip(
                "Restore originals and reload previous keyframes (.prb backup is kept and reused automatically)"
                if english
                else "还原原图并带回上次关键帧标注（.prb 备份自动保留并在重跑时复用）"
            )
            can_reannotate = bool(
                task is not None and not self._closing_tasks and self._manager.can_restore(task.id)
            )
            self.task_reannotate_btn.setEnabled(can_reannotate)
        if not task:
            btn.setText("Confirm" if english else "确认")
            btn.setToolTip("")
            btn.setEnabled(False)
            self._set_task_action_style("confirmBtn")
            return
        if task.status in {"running", "preparing"}:
            btn.setText("Cancel Task" if english else "取消任务")
            btn.setToolTip("Stop the active task and remove it from the queue" if english else "停止当前正在进行的任务并移出队列")
            btn.setEnabled(True)
            self._set_task_action_style("cancelActionBtn")
        elif task.status == "queued":
            btn.setText("Remove" if english else "移出队列")
            btn.setToolTip("Remove this queued task before it starts" if english else "将未开始的排队任务移出队列")
            btn.setEnabled(True)
            self._set_task_action_style("")
        elif task.status == "cancelling":
            btn.setText("Cancelling…" if english else "停止中…")
            btn.setToolTip("")
            btn.setEnabled(False)
            self._set_task_action_style("cancelActionBtn")
        elif task.status == "restoring":
            btn.setText("Restoring…" if english else "还原中…")
            btn.setToolTip("")
            btn.setEnabled(False)
            self._set_task_action_style("")
        elif task.status in TERMINAL:
            btn.setText("Confirm" if english else "确认")
            btn.setToolTip("Acknowledge and remove from queue" if english else "确认并自动移出队列")
            btn.setEnabled(True)
            self._set_task_action_style("confirmBtn")
        else:
            btn.setText("Confirm" if english else "确认")
            btn.setToolTip("")
            btn.setEnabled(False)
            self._set_task_action_style("")

    def _reannotate_selected_task(self):
        from core.prb_backup import is_prb_file

        task = self._selected_task()
        if not task or self._closing_tasks or not self._manager.can_restore(task.id):
            return
        english = self._applied_language == "en"
        if self._loaded_files and self._inspecting_task_id is None and any(self._object_prompts.values()):
            answer = QMessageBox.question(
                self,
                "Restore & Re-annotate" if english else "还原重标",
                (
                    "Current workspace has uncommitted annotations. Restoring this task will replace the workspace. Continue?"
                    if english
                    else "当前标注区有未提交的关键帧标注，还原重标将覆盖当前工作区，是否继续？"
                ),
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        target_frame = None
        if self._viewed_task_id == task.id:
            if self.tabs.currentIndex() == 2:
                target_frame = self.preview_360_widget.canvas._current_idx
            elif self.tabs.currentIndex() == 1:
                target_frame = self.compare_widget.frame_dial.currentIndex()

        resolved_prompts, resolved_roles = task.config.resolved_object_prompts()
        saved_obj_prompts = {
            oid: {idx: kp.clone() for idx, kp in fmap.items() if not kp.is_empty()}
            for oid, fmap in resolved_prompts.items()
        }
        saved_obj_roles = dict(resolved_roles)
        self._reannotate_pending[task.id] = (task.directory, saved_obj_prompts, saved_obj_roles, target_frame)
        self._clear_restoring_preview(task.id)
        keep_prb = bool(task.backup_dir) and is_prb_file(Path(task.backup_dir))
        try:
            try:
                self._manager.restore(task.id, remove_backup=not keep_prb)
            except TypeError:
                self._manager.restore(task.id)
        except Exception as exc:
            self._reannotate_pending.pop(task.id, None)
            QMessageBox.warning(
                self,
                "Notice" if english else "提示",
                (f"Unable to restore originals: {exc}" if english else f"无法还原原图：{exc}"),
            )
        self._refresh_task_action_button()

    def _run_selected_task_action(self):
        task = self._selected_task()
        if not task:
            return
        if task.status in {"running", "preparing"}:
            self._auto_remove_cancelled.add(task.id)
            self._manager.cancel(task.id)
            if self._manager.remove(task.id):
                self._auto_remove_cancelled.discard(task.id)
        elif task.status == "queued":
            self._auto_remove_cancelled.add(task.id)
            self._manager.cancel(task.id)
            if self._manager.remove(task.id):
                self._auto_remove_cancelled.discard(task.id)
        elif task.status in TERMINAL:
            if not self._manager.remove(task.id):
                self._auto_remove_on_finish.add(task.id)
        self._refresh_task_action_button()

    def _format_device_status(self, english: bool) -> str:
        try:
            return self._manager.device_summary(english)
        except TypeError:
            raw = self._manager.device_summary()
        if english:
            return raw
        if raw.startswith("GPU: ") and raw.endswith(" GiB free"):
            mem = raw[len("GPU: "):-len(" GiB free")].replace("/", " / ")
            return f"显存 {mem} GiB 可用"
        if raw == "GPU: serial":
            return "GPU 串行模式"
        if raw.endswith(": serial"):
            return f"{raw.split(':')[0]} 串行模式"
        return raw

    def _refresh_queue_summary(self):
        for tid in list(self._auto_remove_on_finish):
            t = self._manager.tasks.get(tid)
            if t is None or (t.status in TERMINAL and self._manager.remove(tid)):
                self._auto_remove_on_finish.discard(tid)
        preparing = sum(t.status == "preparing" for t in self._manager.tasks.values())
        running = sum(t.status in {"running", "cancelling"} for t in self._manager.tasks.values())
        if preparing == 0 and running == 0:
            running = self._manager.running_count
        restoring = sum(t.status == "restoring" for t in self._manager.tasks.values())
        pending = sum(t.status == "queued" for t in self._manager.tasks.values())
        english = self._applied_language == "en"
        if preparing:
            summary = (
                f"{running} running | {preparing} prep | {pending} queued"
                if english
                else f"运行 {running} | 预备 {preparing} | 排队 {pending}"
            )
        else:
            summary = f"{running} running | {pending} queued" if english else f"运行 {running} | 排队 {pending}"
        if restoring:
            summary += f" | {restoring} restoring" if english else f" | 还原中 {restoring}"
        self.queue_status_label.setText(summary)
        self.device_status_label.setText(self._format_device_status(english))
        active = self._manager.has_active_tasks
        self.busy_indicator.set_running(active)
        if self.status_dot.property("active") != active:
            self.status_dot.setProperty("active", active)
            self.status_dot.style().unpolish(self.status_dot)
            self.status_dot.style().polish(self.status_dot)
        self.task_cancel_all_btn.setEnabled(not self._closing_tasks and any(
            t.status in {"queued", "preparing", "running"} for t in self._manager.tasks.values()
        ))
        self._sync_status_spinner()
        self._refresh_task_action_button()
        if self._closing_tasks and not self._manager.has_active_tasks:
            QTimer.singleShot(0, self.close)

    def _translate_task_controls(self):
        english = self._applied_language == "en"
        self.task_group.setTitle("Task Queue" if english else "任务队列")
        self.task_tree.setHeaderLabels(["Product", "Status" if english else "状态"])
        self.task_tree.headerItem().setTextAlignment(1, Qt.AlignmentFlag.AlignCenter)
        self.start_btn.setText("Add to Queue" if english else "添加到队列")
        self.log_btn.setText("Run Log" if english else "运行日志")
        self.settings_btn.setText("Settings" if english else "设置")
        self.log_drawer_title.setText("Run Log" if english else "运行日志")
        self.log_drawer_close_btn.setText("Hide" if english else "收起")
        self.task_cancel_all_btn.setText("Cancel All" if english else "取消全部")
        for task_id in list(self._task_rows):
            self._update_task_row(task_id)
        self._refresh_target_controls()
        self._refresh_summary_label()
        self._refresh_selected_task()
        self._refresh_queue_summary()

    def _cancel_all_tasks(self):
        if not self._manager.has_active_tasks:
            return
        if QMessageBox.question(self, "取消全部任务", "停止全部运行、预备和排队中的任务？运行中的任务可能已写入部分图片，原图已备份。") == QMessageBox.StandardButton.Yes:
            active_ids = [
                tid for tid, t in self._manager.tasks.items()
                if t.status in {"queued", "preparing", "running"}
            ]
            self._auto_remove_cancelled.update(active_ids)
            self._manager.cancel_all()
            for task_id in active_ids:
                task = self._manager.tasks.get(task_id)
                if task and task.status == "cancelled" and self._manager.remove(task_id):
                    self._auto_remove_cancelled.discard(task_id)

    def _show_restore_dialog(self):
        active_dirs = [t.directory for t in self._manager.tasks.values() if t.status in ACTIVE]
        initial_dir = self.input_dir_edit.text().strip()
        if not initial_dir:
            selected = self._selected_task()
            viewed = self._manager.tasks.get(self._viewed_task_id) if self._viewed_task_id is not None else None
            fallback = selected or viewed
            if fallback is not None:
                initial_dir = fallback.directory
        dialog = RestoreDialog(
            initial_dir,
            self,
            self._applied_language == "en",
            active_dirs=active_dirs,
        )
        for button in dialog.findChildren(MotionButton):
            button.set_theme(self._applied_theme)
            button.set_motion_enabled(self._applied_motion)
        dialog.restored.connect(self._on_manual_restored)
        dialog.exec()
        dialog.deleteLater()

    def _on_manual_restored(self, target_dir):
        target = Path(target_dir).resolve()
        current = self.input_dir_edit.text().strip()
        viewed = self._manager.tasks.get(self._viewed_task_id) if self._viewed_task_id is not None else None
        if viewed is None or Path(viewed.directory).resolve() == target:
            self.compare_widget.load_results("", [])
            self.preview_360_widget.load_sequence([])
            self._viewed_task_id = None
        for task_id, task in list(self._manager.tasks.items()):
            if Path(task.directory).resolve() == target and task.status in TERMINAL:
                self._manager.remove(task_id)
        if current and Path(current).resolve() == target:
            try:
                self._load_sequence_preview(str(target))
                self.tabs.setCurrentIndex(0)
            except Exception as exc:
                self._loaded_files = ()
                QMessageBox.warning(self, "原图已还原，请重新加载目录", str(exc))

    def _clear_restoring_preview(self, task_id):
        if self._viewed_task_id == task_id:
            self.compare_widget.load_results("", [])
            self.preview_360_widget.load_sequence([])
            self._viewed_task_id = None

    def _restore_finished(self, task_id, error):
        pending = self._reannotate_pending.pop(task_id, None)
        task = self._manager.tasks.get(task_id)
        if not task or self._closing_tasks:
            return
        if error:
            if pending is not None:
                english = self._applied_language == "en"
                QMessageBox.warning(
                    self,
                    "Restore Failed" if english else "还原失败",
                    f"Failed to restore originals: {error}" if english else f"还原原图失败：{error}",
                )
            return
        if pending is not None:
            target_dir, saved_obj_prompts, saved_obj_roles, target_frame = pending
            try:
                canonical = str(Path(target_dir).resolve())
                self._load_sequence_preview(canonical)
                self.input_dir_edit.setText(canonical)
                self._load_prompt_objects(saved_obj_prompts, saved_obj_roles, len(self._image_paths))
                marked = sorted(self._all_marked_frames())
                self.frame_dial.set_marks(marked)
                if target_frame is not None and 0 <= target_frame < len(self._image_paths):
                    start_idx = target_frame
                elif marked:
                    start_idx = marked[0]
                else:
                    start_idx = 0
                if start_idx != self.frame_dial.currentIndex():
                    self.frame_dial.setCurrentIndex(start_idx)
                else:
                    self._sync_canvas_for_frame(start_idx)
                    self.prompt_loader.request(start_idx)
                self._refresh_summary_label()
                self.tabs.setCurrentIndex(0)
                self._append_log(f"已还原原图并恢复上次关键帧标注: {canonical}")
            except Exception as exc:
                self._loaded_files = ()
                QMessageBox.warning(self, "原图已还原，请重新加载目录", str(exc))
            if task_id in self._task_rows:
                self._manager.remove(task_id)
            return
        current = self.input_dir_edit.text().strip()
        if current and Path(current) == Path(task.directory):
            try:
                if self._loaded_files == task.files and capture_sequence(task.directory) == task.files:
                    cur_idx = self.frame_dial.currentIndex()
                    self.prompt_loader.reset(
                        [(path,) for path in self._image_paths],
                        self._PROMPT_PREVIEW_DIM,
                        start_index=cur_idx,
                    )
                else:
                    self._load_sequence_preview(task.directory)
                if self._viewed_task_id is None:
                    self.tabs.setCurrentIndex(0)
            except Exception as exc:
                self._loaded_files = ()
                QMessageBox.warning(self, "原图已还原，请重新加载目录", str(exc))
        if task_id in self._task_rows:
            self._manager.remove(task_id)

    def _load_task_preview(self, task) -> bool:
        if self._viewed_task_id == task.id:
            return True
        if not task.backup_dir or not task.processed_paths:
            return False
        try:
            self._viewed_task_id = None
            self.compare_widget.load_results(task.backup_dir, task.processed_paths)
            self.preview_360_widget.load_sequence(task.processed_paths)
            self._viewed_task_id = task.id
            return True
        except Exception:
            return False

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
