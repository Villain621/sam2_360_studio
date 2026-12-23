"""Offscreen GUI smoke test; run directly with PySide6 and Pillow installed."""
import time
import os
import sys
import types
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["QT_QPA_PLATFORM"]="offscreen"
from PySide6.QtCore import QObject, Signal, QSettings, Qt
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
# UI smoke test doesn't initialise torch, SAM2 or model weights.
class FakeTaskManager(QObject):
    history_error = Signal(str)
    restore_finished = Signal(int, str)
    def can_restore(self, task_id): return False
    task_added=Signal(int); task_changed=Signal(int); task_removed=Signal(int); queue_changed=Signal()
    def __init__(self,parent=None, **kwargs):
        super().__init__(parent)
        self.tasks={}; self.has_active_tasks=False; self.running_count=0
    def device_summary(self): return "GPU: serial"
mod=types.ModuleType("core.task_manager"); mod.BatchTaskManager=FakeTaskManager
sys.modules["core.task_manager"]=mod
from ui.main_window import MainWindow
from ui.effects import MotionButton
from config import KeyframePrompt
from PIL import Image
app=QApplication([])
with tempfile.TemporaryDirectory() as tmp:
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    for fmt in (QSettings.Format.IniFormat, QSettings.Format.NativeFormat):
        for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
            QSettings.setPath(fmt, scope, tmp)
    w=MainWindow(); w.show()
    assert Path(w._settings.fileName()).is_relative_to(Path(tmp))
    assert w._applied_motion
    QTest.qWait(200)
    print("main window",w.width(),w.height(),"layout",w.centralWidget().layout().count())
    for idx in range(3):
        w.tabs.setCurrentIndex(idx); app.processEvents()
        p=w.settings_btn.mapTo(w,w.settings_btn.rect().bottomRight())
        assert w.nav.currentIndex() == idx
        assert p.x()>w.width()-60 and p.y()>w.height()-60
        assert not w.grab().isNull()
    w.tabs.setCurrentIndex(0); app.processEvents()
    orig=w.mode_box_btn.mapTo(w,w.mode_box_btn.rect().center())
    for b in (w.clear_box_btn,w.undo_pt_btn,w.clear_cur_btn,w.clear_all_btn):
        assert b.text()=="" and not b.icon().isNull() and b.toolTip()
        pos=b.mapTo(w,b.rect().center())
        assert abs(pos.y()-orig.y())<=2
    assert not w.mode_box_btn.icon().isNull() and not w.mode_point_btn.icon().isNull()
    folder=Path(tmp)/"images"; folder.mkdir()
    for i in range(2): Image.new("RGB",(100,80),(100,110,120)).save(folder/f"{i}.png")
    w.input_dir_edit.setText(str(folder)); w._load_sequence_preview(str(folder))
    def wait_frame():
        deadline = time.monotonic()+5
        while w.frames.busy and time.monotonic()<deadline:
            app.processEvents()
            time.sleep(.01)
        assert w.prompt_canvas.isEnabled() and w.prompt_canvas._pixmap
        assert w.frames.current == w.dial.index
    wait_frame()
    w.zoom_in_btn.click()
    assert w.prompt_canvas.zoom == 1.25
    rect = w.prompt_canvas._compute_draw_rect()
    pt = w.prompt_canvas._image_to_widget(50,40,rect)
    x,y = w.prompt_canvas._widget_to_image(pt,rect)
    assert abs(x-50)<1 and abs(y-40)<1
    w.fit_btn.click()
    assert w.prompt_canvas.zoom == 1
    w.log_btn.click()
    QTest.qWait(300)
    assert w.log_box.isVisible() and w.vertical.sizes()[1] > 0
    w.log_btn.click()
    QTest.qWait(300)
    assert w.log_box.isHidden()
    w.mode_point_btn.click(); assert w.prompt_canvas._mode=="point"
    w.mode_box_btn.click(); assert w.prompt_canvas._mode=="box"
    w.prompt_canvas.set_prompt(KeyframePrompt(points=[(15.0,15.0),(20.0,20.0)],labels=[1,0],box=(4.0,4.0,65.0,55.0)))
    w.clear_box_btn.click(); assert w.prompt_canvas.box is None and len(w.prompt_canvas.points)==2
    w.undo_pt_btn.click(); assert len(w.prompt_canvas.points)==1
    w.clear_cur_btn.click(); assert not w._keyframe_prompts
    w.prompt_canvas.set_prompt(KeyframePrompt(points=[(15.0,15.0)],labels=[1]))
    assert w.dial.marks == {0}
    w.dial.snap(1,0)
    assert not w.prompt_canvas.isEnabled()
    w.dial.snap(0,0)
    wait_frame()
    assert w.prompt_canvas.points == [(15.0,15.0)]
    QTest.keyClick(w.dial, Qt.Key_Left)
    QTest.qWait(250)
    wait_frame()
    assert w.dial.index == 1 and not w.prompt_canvas.points
    w.prompt_canvas.set_prompt(KeyframePrompt(points=[(20.0,20.0)],labels=[1]))
    assert len(w._keyframe_prompts)==2
    w.clear_all_btn.click(); assert not w._keyframe_prompts
    w._apply_language("en"); w._apply_theme("light"); app.processEvents()
    assert w.clear_all_btn.toolTip()=="Clear all frames"
    assert w.mode_box_btn.text()=="Box Mode"
    assert not w.grab().isNull()
    w.settings_btn.click(); app.processEvents()
    assert w.settings_dialog.isVisible()
    w.settings_dialog.motion_checkbox.setChecked(False)
    assert not w.centralWidget()._timer.isActive() and not w.clear_all_btn._motion_enabled
    w.settings_dialog.motion_checkbox.setChecked(True)
    assert w.centralWidget()._timer.isActive()
    w.settings_dialog.close(); app.processEvents()
    assert w._applied_motion
    w.settings_btn.click(); app.processEvents()
    w.settings_dialog.motion_checkbox.setChecked(False)
    dialog = w.settings_dialog
    dialog.backup_edit.setText("{bad}")
    assert not dialog.save_button.isEnabled() and not dialog.apply_button.isEnabled()
    dialog.backup_edit.setText("{parent}_backup_{folder}")
    assert dialog.save_button.isEnabled()
    assert Path(tmp).name + "_backup_images" in dialog.backup_preview.text()
    dialog.save_button.click(); app.processEvents()
    assert w._settings.value("backup_template") == "{parent}_backup_{folder}"
    w.settings_btn.click()
    dialog.backup_edit.setText("temporary")
    dialog.cancel_button.click()
    assert dialog.backup_edit.text() == "{parent}_backup_{folder}"
    from core.task_scheduler import TaskRecord
    from config import ProcessConfig
    for i in (1, 2):
        cfg = ProcessConfig(str(Path(tmp) / f"ITEM-{i}" / "spin"))
        w._manager.tasks[i] = TaskRecord(i, cfg, (), 0)
        w._add_task_row(i)
    assert w._task_rows[1].text(0) == "ITEM-1"
    assert w._task_rows[2].text(0) == "ITEM-2"
    assert not w._task_rows[1].text(1) and w._task_rows[1].toolTip(1)
    dialog.name_edit.setText("{folder}")
    assert w._task_rows[1].text(0).startswith("spin") and w._task_rows[1].text(0)!=w._task_rows[2].text(0)
    dialog.name_edit.setText("auto")
    del w._manager.tasks[2]
    w._remove_task_row(2)
    assert w._task_rows[1].text(0) == "ITEM-1"
    assert not w._settings.value("motion_enabled", True, type=bool)
    w._apply_motion(True)
    # Check animation interpolation deterministically, independent of mouse
    # movement / delayed leave events from the offscreen window manager.
    button = MotionButton("Test")
    button._animate(button._hover_animation, 0.0, 1.0, 100)
    button._hover_animation.setCurrentTime(50)
    assert 0.0 < button._hover_level < 1.0
    button._hover_animation.setCurrentTime(100)
    assert button._hover_level == 1.0
    button.pressed.emit()
    button._press_animation.setCurrentTime(85)
    assert button._press_level == 1.0
    button.setEnabled(False)
    assert button._hover_level == 0.0 and button._press_level == 0.0
    w.resize(1024, 768); app.processEvents()
    for idx in range(3):
        w.tabs.setCurrentIndex(idx); app.processEvents()
        assert w.settings_btn.isVisible()
        p=w.settings_btn.mapTo(w,w.settings_btn.rect().bottomRight())
        assert w.nav.currentIndex() == idx
        assert p.x()>w.width()-60 and p.y()>w.height()-60
    w.close()
    print("All Qt layout, actions, localization, themes, motion, and footer tests passed.")
