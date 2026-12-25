"""Offscreen GUI smoke test; run directly with PySide6 and Pillow installed."""
import os
import sys
import types
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["QT_QPA_PLATFORM"]="offscreen"
from PySide6.QtCore import QObject, Signal, QSettings
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
# UI smoke test doesn't initialise torch, SAM2 or model weights.
class FakeTaskManager(QObject):
    restore_finished = Signal(int, str)
    def can_restore(self, task_id): return False
    task_added=Signal(int); task_changed=Signal(int); task_removed=Signal(int); queue_changed=Signal()
    def __init__(self,parent=None, **kwargs):
        super().__init__(parent)
        self.tasks={}; self.has_active_tasks=False; self.running_count=0; self._next_id=10
    def device_summary(self): return "GPU: serial"
    def submit(self, cfg, expected=None):
        from core.task_scheduler import TaskRecord
        tid = self._next_id; self._next_id += 1
        self.tasks[tid] = TaskRecord(tid, cfg, expected or (), 0)
        self.task_added.emit(tid)
        return tid
    def remove(self, task_id):
        if task_id in self.tasks:
            del self.tasks[task_id]
            self.task_removed.emit(task_id)
            self.queue_changed.emit()
            return True
        return False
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
        print("tab",idx,"settings",p.x(),p.y(),"bottom_bar",w.bottom_bar.isAncestorOf(w.settings_btn))
        assert w.bottom_bar.isAncestorOf(w.settings_btn)
        assert w.bottom_bar.isAncestorOf(w.log_btn)
        assert w.bottom_bar.isAncestorOf(w.queue_status_label)
        assert w.bottom_bar.isAncestorOf(w.device_status_label)
        assert p.x()>w.width()-60 and p.y()>w.height()-60
        assert not w.grab().isNull()
    assert w.start_btn.text()=="添加到队列"
    assert not w.log_drawer.isVisible()
    w.log_btn.click(); QTest.qWait(260)
    assert w.log_drawer.isVisible() and w.log_drawer.height()>=180
    w.log_drawer_close_btn.click(); QTest.qWait(260)
    assert not w.log_drawer.isVisible() and not w.log_btn.isChecked()
    w.tabs.setCurrentIndex(0); app.processEvents()
    orig=w.frame_dial.mapTo(w,w.frame_dial.rect().center())
    for b in (w.clear_box_btn,w.undo_pt_btn,w.clear_cur_btn,w.clear_all_btn):
        assert b.text()=="" and not b.icon().isNull() and b.toolTip()
        pos=b.mapTo(w,b.rect().center())
        assert abs(pos.y()-orig.y())<=2
    assert not w.mode_box_btn.icon().isNull() and not w.mode_point_btn.icon().isNull()
    folder=Path(tmp)/"images"; folder.mkdir()
    for i in range(2): Image.new("RGB",(100,80),(100,110,120)).save(folder/f"{i}.png")
    w.input_dir_edit.setText(str(folder)); w._load_sequence_preview(str(folder))
    w.mode_point_btn.click(); assert w.prompt_canvas._mode=="point"
    w.mode_box_btn.click(); assert w.prompt_canvas._mode=="box"
    w.prompt_canvas.set_prompt(KeyframePrompt(points=[(15.0,15.0),(20.0,20.0)],labels=[1,0],box=(4.0,4.0,65.0,55.0)))
    w.clear_box_btn.click(); assert w.prompt_canvas.box is None and len(w.prompt_canvas.points)==2
    w.undo_pt_btn.click(); assert len(w.prompt_canvas.points)==1
    w.clear_cur_btn.click(); assert not w._keyframe_prompts
    w.prompt_canvas.set_prompt(KeyframePrompt(points=[(15.0,15.0)],labels=[1]))
    assert 0 in w.frame_dial._marks
    w.frame_dial.setCurrentIndex(1)
    w.prompt_canvas.set_prompt(KeyframePrompt(points=[(20.0,20.0)],labels=[1]))
    assert len(w._keyframe_prompts)==2 and w.frame_dial._marks=={0,1}
    w.clear_all_btn.click(); assert not w._keyframe_prompts and not w.frame_dial._marks
    w._apply_language("en"); w._apply_theme("light"); app.processEvents()
    assert w.start_btn.text()=="Add to Queue"
    assert w.log_btn.text()=="Run Log"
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
    assert w._task_rows[1].text(0) == "#1 ITEM-1 / spin"
    assert w._task_rows[2].text(0) == "#2 ITEM-2 / spin"
    del w._manager.tasks[2]
    w._remove_task_row(2)
    assert w._task_rows[1].text(0) == "#1 spin"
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
        assert p.x()>w.width()-60 and p.y()>w.height()-60

    # Submitting without any box or foreground point is blocked (button disabled + hard guard).
    w.tabs.setCurrentIndex(0); app.processEvents()
    w.input_dir_edit.setText(str(folder)); w._load_sequence_preview(str(folder))
    assert not w.start_btn.isEnabled()
    w.prompt_canvas.set_prompt(KeyframePrompt(points=[(10.0, 10.0)], labels=[0]))
    assert not w.start_btn.isEnabled()
    w.prompt_canvas.set_prompt(KeyframePrompt(box=(5.0, 5.0, 60.0, 50.0)))
    assert w.start_btn.isEnabled()
    w._submit_task(); app.processEvents()
    assert not w.start_btn.isEnabled()
    assert w.input_dir_edit.text() == ""
    assert not w._loaded_files and not w._image_paths and w.frame_dial.count() == 0
    tid = w._selected_task_id()
    task = w._manager.tasks[tid]
    backup_dir = folder / "backup_test"; backup_dir.mkdir()
    for i in range(2): Image.new("RGB",(100,80),(100,110,120)).save(backup_dir/f"{i}.png")
    task.status = "completed"; task.progress = 100
    task.backup_dir = str(backup_dir); task.processed_paths = [str(folder/f"{i}.png") for i in range(2)]
    w._manager.task_changed.emit(tid); app.processEvents()
    assert w.tabs.currentIndex() == 2
    # Repeated updates for the same completed task must not yank the user back from another tab.
    w.tabs.setCurrentIndex(0); app.processEvents()
    w._manager.task_changed.emit(tid); app.processEvents()
    assert w.tabs.currentIndex() == 0
    # When the user has another folder loaded for annotation, background completion stays on Tab 0.
    w.input_dir_edit.setText(str(folder)); w._load_sequence_preview(str(folder))
    tid2 = w._manager.submit(ProcessConfig(str(folder)), expected=w._loaded_files)
    t2 = w._manager.tasks[tid2]
    t2.status = "completed"; t2.progress = 100
    t2.backup_dir = str(backup_dir); t2.processed_paths = [str(folder/f"{i}.png") for i in range(2)]
    w._manager.task_changed.emit(tid2); app.processEvents()
    assert w.tabs.currentIndex() == 0

    # Clicking an in-progress task while viewing 360 preview switches to Tab 0 with that task's keyframes.
    w._clear_loaded_sequence()
    w._on_task_clicked(w._task_rows[tid], 0); app.processEvents()
    assert w.tabs.currentIndex() == 2 and w._viewed_task_id == tid
    w.input_dir_edit.setText(str(folder)); w._load_sequence_preview(str(folder))
    w.frame_dial.setCurrentIndex(1)
    w.prompt_canvas.set_prompt(KeyframePrompt(points=[(30.0, 25.0)], labels=[1]))
    w._submit_task(); app.processEvents()
    tid_run = w._selected_task_id()
    w._manager.tasks[tid_run].status = "running"
    w._on_task_clicked(w._task_rows[tid], 0); app.processEvents()
    assert w.tabs.currentIndex() == 2 and w._viewed_task_id == tid
    w.task_tree.setCurrentItem(w._task_rows[tid_run])
    w._on_task_clicked(w._task_rows[tid_run], 0); app.processEvents()
    assert w.tabs.currentIndex() == 0
    assert w._viewed_task_id is None and w.preview_360_widget.canvas._count == 0
    assert w._inspecting_task_id == tid_run and w.prompt_canvas._read_only
    assert w.frame_dial.currentIndex() == 1 and len(w.prompt_canvas.points) == 1

    # Confirming/removing a completed task clears its 360 preview instead of leaving stale frames behind.
    w.task_tree.setCurrentItem(w._task_rows[tid])
    w._on_task_clicked(w._task_rows[tid], 0); app.processEvents()
    assert w.tabs.currentIndex() == 2 and w._viewed_task_id == tid
    assert w.preview_360_widget.canvas._count == 2
    w._run_selected_task_action(); app.processEvents()
    assert tid not in w._task_rows
    assert w._viewed_task_id != tid
    # Remove remaining tasks so queue is empty -> 360 preview is cleared and Tab 0 is active.
    for rem_id in list(w._task_rows):
        w._manager.remove(rem_id)
    app.processEvents()
    assert w._viewed_task_id is None and w.preview_360_widget.canvas._count == 0
    assert w.tabs.currentIndex() == 0

    # Auto-preview selection sync: when Task A completes while Task B (preparing) is selected,
    # Tab switches to 2 AND task_tree selects Task A so Confirm acts on Task A, not Task B.
    from PySide6.QtCore import Qt, QSize
    for b in (w.clear_box_btn, w.undo_pt_btn, w.clear_cur_btn, w.clear_all_btn):
        assert b.objectName() in ("frameIconAction", "frameClearAllAction")
        assert b.width() == 40 and b.height() == 40
        assert b.iconSize() == QSize(24, 24)
    assert w.task_tree.columnCount() == 2
    assert w.task_tree.headerItem().text(0) == "Product"

    w._apply_language("zh-CN"); app.processEvents()
    assert w.task_tree.headerItem().text(0) == "Product"
    w.input_dir_edit.setText(str(folder)); w._load_sequence_preview(str(folder))
    w.prompt_canvas.set_prompt(KeyframePrompt(box=(5.0, 5.0, 60.0, 50.0)))
    w._submit_task(); app.processEvents()
    tid_a = w._selected_task_id()
    w._manager.tasks[tid_a].status = "running"
    w._manager.task_changed.emit(tid_a); app.processEvents()
    assert w._task_rows[tid_a].text(1) == ""
    assert w._task_rows[tid_a].data(1, Qt.ItemDataRole.UserRole) == "running"
    assert w._status_delegate._timer.isActive()

    w.input_dir_edit.setText(str(folder)); w._load_sequence_preview(str(folder))
    w.prompt_canvas.set_prompt(KeyframePrompt(points=[(25.0, 25.0)], labels=[1]))
    w._submit_task(); app.processEvents()
    tid_b = w._selected_task_id()
    assert tid_b != tid_a
    w._manager.tasks[tid_b].status = "preparing"
    w._manager.task_changed.emit(tid_b); app.processEvents()
    assert w._task_rows[tid_b].text(1) == ""
    assert w._task_rows[tid_b].data(1, Qt.ItemDataRole.UserRole) == "preparing"
    assert "预备中" in w._task_rows[tid_b].toolTip(1)
    assert w.task_action_btn.text() == "取消任务" and w.task_cancel_all_btn.isEnabled()

    # Custom Product display template in Settings updates task_tree column 0 and validates placeholders.
    w.settings_btn.click(); app.processEvents()
    dialog.product_name_edit.setText("{invalid_placeholder}")
    assert not dialog.save_button.isEnabled() and not dialog.apply_button.isEnabled()
    dialog.product_name_edit.setText("{parent}/{folder}")
    assert dialog.save_button.isEnabled()
    dialog.save_button.click(); app.processEvents()
    assert w._settings.value("product_name_template") == "{parent}/{folder}"
    assert w._task_rows[tid_a].text(0) == f"{Path(tmp).name}/images"
    # Render a frame with spinner & icons to ensure TaskStatusDelegate paints cleanly in both themes.
    assert not w.grab().isNull()

    # Incremental log append check on selected task B
    w._manager.tasks[tid_b].logs.append("[10:00:01] line one")
    w._manager.task_changed.emit(tid_b); app.processEvents()
    assert w.log_box.toPlainText() == "[10:00:01] line one"
    w._manager.tasks[tid_b].logs.append("[10:00:02] line two")
    w._manager.task_changed.emit(tid_b); app.processEvents()
    assert w.log_box.toPlainText() == "[10:00:01] line one\n[10:00:02] line two"

    # Now Task A finishes while Task B is currently selected in the tree.
    ta = w._manager.tasks[tid_a]
    ta.status = "completed"; ta.progress = 100
    ta.backup_dir = str(backup_dir); ta.processed_paths = [str(folder/f"{i}.png") for i in range(2)]
    w._manager.task_changed.emit(tid_a); app.processEvents()
    assert w.tabs.currentIndex() == 2
    assert w._viewed_task_id == tid_a
    assert w._selected_task_id() == tid_a
    assert w.task_action_btn.text() == "确认"
    assert not w._status_delegate._timer.isActive()

    # Keyboard selection (setCurrentItem without click) of preparing Task B switches back to Tab 0.
    w.task_tree.setCurrentItem(w._task_rows[tid_b]); app.processEvents()
    assert w.tabs.currentIndex() == 0
    assert w._viewed_task_id is None and w._inspecting_task_id == tid_b

    # Deferred confirm removal: if remove() initially returns False (worker thread exiting),
    # confirming queues _auto_remove_on_finish and removes as soon as queue_changed fires.
    w.task_tree.setCurrentItem(w._task_rows[tid_a]); app.processEvents()
    orig_remove = w._manager.remove
    w._manager.remove = lambda _id: False
    w._run_selected_task_action(); app.processEvents()
    assert tid_a in w._auto_remove_on_finish and tid_a in w._task_rows
    w._manager.remove = orig_remove
    w._manager.queue_changed.emit(); app.processEvents()
    assert tid_a not in w._task_rows and tid_a not in w._auto_remove_on_finish

    # Drag-and-drop folder / image import + last_browse_dir persistence + keyboard shortcuts.
    from PySide6.QtCore import QMimeData, QUrl
    mime_dir = QMimeData()
    mime_dir.setUrls([QUrl.fromLocalFile(str(folder))])
    assert w._extract_drop_folder(mime_dir) == str(folder)
    mime_img = QMimeData()
    mime_img.setUrls([QUrl.fromLocalFile(str(folder / "0.png"))])
    assert w._extract_drop_folder(mime_img) == str(folder)
    assert w._open_input_dir(str(folder))
    assert w._settings.value("last_browse_dir") == str(folder.resolve().parent)
    w._shortcut_point_mode(); assert w.prompt_canvas._mode == "point"
    w._shortcut_box_mode(); assert w.prompt_canvas._mode == "box"
    w.prompt_canvas.set_prompt(KeyframePrompt(points=[(12.0, 14.0), (22.0, 24.0)], labels=[1, 0], box=(4.0, 4.0, 60.0, 50.0)))
    w._shortcut_undo_point(); assert len(w.prompt_canvas.points) == 1
    w.frame_dial.setCurrentIndex(1)
    w.prompt_canvas.set_prompt(KeyframePrompt(points=[(30.0, 28.0)], labels=[1]))
    w._shortcut_submit(); app.processEvents()
    tid_re = w._selected_task_id()
    assert tid_re is not None and not w._loaded_files

    # Restore & Re-annotate: restores originals, brings back ALL saved keyframe boxes/points,
    # jumps to the inspected frame in Tab 0, enables submit, and removes the old task from queue.
    tr = w._manager.tasks[tid_re]
    tr.status = "completed"; tr.progress = 100
    tr.backup_dir = str(backup_dir); tr.processed_paths = [str(folder/f"{i}.png") for i in range(2)]
    restored_flags = []
    w._manager.can_restore = lambda task_id: task_id == tid_re and w._manager.tasks[task_id].status == "completed"
    def _fake_restore(task_id, *, remove_backup=False):
        restored_flags.append((task_id, remove_backup))
        w._manager.tasks[task_id].status = "restored"
        w._manager.restore_finished.emit(task_id, "")
    w._manager.restore = _fake_restore
    w._manager.task_changed.emit(tid_re); app.processEvents()
    assert w.tabs.currentIndex() == 2 and w._viewed_task_id == tid_re
    assert w.task_reannotate_btn.isEnabled()
    # Space shortcut toggles 360 auto-play on Tab 2
    assert not w.preview_360_widget._playing
    w._shortcut_toggle_play(); assert w.preview_360_widget._playing
    w._shortcut_toggle_play(); assert not w.preview_360_widget._playing
    # Inspect frame 1 in 360 preview, then click Restore & Re-annotate
    w.preview_360_widget.canvas.set_frame_index(1); app.processEvents()
    w.task_reannotate_btn.click(); app.processEvents()
    assert restored_flags == [(tid_re, True)]
    assert tid_re not in w._task_rows
    assert w.tabs.currentIndex() == 0
    assert w.frame_dial.currentIndex() == 1
    assert set(w._keyframe_prompts.keys()) == {0, 1}
    assert w._keyframe_prompts[0].box == (4.0, 4.0, 60.0, 50.0)
    assert len(w.prompt_canvas.points) == 1 and w.start_btn.isEnabled()

    # Multi-object foreground + interior cutout workflow, submit guard, read-only inspect, and Restore & Re-annotate.
    w.clear_all_btn.click(); app.processEvents()
    assert w.target_combo.count() == 1 and not w.remove_target_btn.isEnabled()
    # Cutout-only prompts must NOT unlock submission (needs at least one foreground target).
    w.add_cutout_btn.click(); app.processEvents()
    assert w.target_combo.count() == 2 and w.remove_target_btn.isEnabled()
    w.frame_dial.setCurrentIndex(0); app.processEvents()
    w.prompt_canvas.set_prompt(KeyframePrompt(box=(25.0, 20.0, 45.0, 40.0)))
    assert not w.start_btn.isEnabled()
    # Add a second foreground target and annotate FG 1 (frame 0 box) + FG 2 (frame 1 point).
    w.add_fg_btn.click(); app.processEvents()
    assert w.target_combo.count() == 3
    w.frame_dial.setCurrentIndex(1); app.processEvents()
    w.prompt_canvas.set_prompt(KeyframePrompt(points=[(70.0, 55.0)], labels=[1]))
    assert w.start_btn.isEnabled()
    # Switch back to FG 1 and add box on frame 0; canvas must paint overlays cleanly.
    w.target_combo.setCurrentIndex(0); app.processEvents()
    w.frame_dial.setCurrentIndex(0); app.processEvents()
    w.prompt_canvas.set_prompt(KeyframePrompt(box=(8.0, 8.0, 88.0, 72.0)))
    assert len(w.prompt_canvas._overlay_objects) == 1  # cutout overlay on frame 0
    assert not w.grab().isNull()
    w._submit_task(); app.processEvents()
    tid_mo = w._selected_task_id()
    tmo = w._manager.tasks[tid_mo]
    assert len(tmo.config.object_prompts) == 3
    assert sum(1 for r in tmo.config.object_roles.values() if r == "foreground") == 2
    assert sum(1 for r in tmo.config.object_roles.values() if r == "cutout") == 1
    # Read-only inspection of running multi-object task shows all 3 targets and disables target mutations.
    tmo.status = "running"
    w.task_tree.setCurrentItem(w._task_rows[tid_mo])
    w._on_task_clicked(w._task_rows[tid_mo], 0); app.processEvents()
    assert w._inspecting_task_id == tid_mo and w.prompt_canvas._read_only
    assert w.target_combo.count() == 3
    assert not w.add_fg_btn.isEnabled() and not w.add_cutout_btn.isEnabled() and not w.remove_target_btn.isEnabled()
    # Complete and Restore & Re-annotate -> brings back all 2 foreground + 1 cutout targets intact!
    tmo.status = "completed"; tmo.progress = 100
    tmo.backup_dir = str(backup_dir); tmo.processed_paths = [str(folder/f"{i}.png") for i in range(2)]
    w._manager.can_restore = lambda task_id: task_id == tid_mo and w._manager.tasks[task_id].status == "completed"
    w._manager.task_changed.emit(tid_mo); app.processEvents()
    assert w.tabs.currentIndex() == 2 and w.task_reannotate_btn.isEnabled()
    w.task_reannotate_btn.click(); app.processEvents()
    assert w.tabs.currentIndex() == 0 and tid_mo not in w._task_rows
    assert len(w._object_prompts) == 3
    assert sum(1 for r in w._object_roles.values() if r == "foreground") == 2
    assert sum(1 for r in w._object_roles.values() if r == "cutout") == 1
    assert w.frame_dial._marks == {0, 1} and w.start_btn.isEnabled()

    w.close()
    print("All Qt layout, actions, localization, themes, motion, submit-clear, auto-preview, task-click, pipeline-queue, icons, Product-template, drag-drop, shortcuts, re-annotate, multi-object/cutout, and footer tests passed.")
