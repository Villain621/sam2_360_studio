"""Persistent task journal and sequential undo, with per-directory isolation."""
from collections import deque

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
    QPlainTextEdit, QTreeWidget, QTreeWidgetItem, QVBoxLayout,
)
from ui.effects import MotionButton


class HistoryDialog(QDialog):
    restoring = Signal(int)

    def __init__(self, manager, parent, english=False):
        super().__init__(parent)
        self.manager = manager
        self.en = english
        self.setWindowTitle(self.t("历史记录", "Task History"))
        self.resize(960, 660)
        self.busy = False
        self.rows = {}
        self.items = {}
        self.locked = set()
        self.current_job = None
        layout = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText(self.t("搜索任务编号、产品目录或日期", "Search ID, directory or date"))
        layout.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setHeaderLabels(["ID", "提交时间", "产品目录", "写入 / 总数", "状态"] if not english
                                  else ["ID", "Submitted", "Directory", "Written / Total", "Status"])
        header = self.tree.header()
        header.setStretchLastSection(False)
        for col in range(5):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch if col == 2
                                       else QHeaderView.ResizeMode.ResizeToContents)
        self.tree.setTextElideMode(Qt.ElideMiddle)
        layout.addWidget(self.tree, 3)
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        layout.addWidget(self.details, 2)
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        self.select_all = MotionButton()
        self.single = MotionButton(self.t("撤销当前任务", "Undo Current"))
        self.batch = MotionButton()
        self.batch.setObjectName("primaryBtn")
        self.close_btn = MotionButton(self.t("关闭", "Close"))
        for btn in (self.select_all, self.single, self.batch, self.close_btn):
            btn.setAutoDefault(False)
            actions.addWidget(btn)
        actions.insertStretch(1)
        self.search.textChanged.connect(self.filter_rows)
        self.tree.currentItemChanged.connect(self.show_log)
        self.tree.itemChanged.connect(self.buttons)
        self.select_all.clicked.connect(self.toggle_all)
        self.single.clicked.connect(lambda: self.confirm([self.selected()]))
        self.batch.clicked.connect(lambda: self.confirm(self.checked()))
        self.close_btn.clicked.connect(self.reject)
        manager.restore_finished.connect(self.finished_one)
        manager.history_changed.connect(self.refresh)
        manager.queue_changed.connect(self.queue_updated)
        self.refresh()

    def t(self, zh, en):
        return en if self.en else zh

    def selected(self):
        item = self.tree.currentItem()
        return item.data(0, Qt.UserRole) if item and not item.isHidden() else None

    def checked(self):
        return [i for i, item in self.items.items()
                if not item.isHidden() and item.checkState(0) == Qt.Checked]

    def eligible(self, row):
        return (row["valid"] and row["written"] and row["backup"] and row["status"] != "restored"
                and row["folder_key"] not in self.locked)

    def queue_updated(self):
        if not self.busy and self.locked != {t.directory_key for t in self.manager.queue.active()}:
            self.refresh()

    def refresh(self):
        if self.busy:
            return
        self.locked = {t.directory_key for t in self.manager.queue.active()}
        checked, current = set(self.checked()), self.selected()
        self.rows = {r["id"]: r for r in self.manager.history.rows()}
        self.tree.blockSignals(True)
        self.tree.clear()
        self.items.clear()
        for i, row in self.rows.items():
            state = self.parent()._task_status_text(row["status"])
            if row["status"] != "restored" and not row["valid"]:
                state = self.t("已被取代", "Superseded")
            elif row["valid"] and row["folder_key"] in self.locked:
                state = self.t("目录使用中", "In use")
            item = QTreeWidgetItem([f"#{i}", row["created"], row["directory"],
                                    f"{row['written']} / {row['total']}", state])
            item.setData(0, Qt.UserRole, i)
            item.setToolTip(2, row["directory"])
            if self.eligible(row):
                item.setCheckState(0, Qt.Checked if i in checked else Qt.Unchecked)
            else:
                item.setFlags(item.flags() & ~Qt.ItemIsUserCheckable)
            self.tree.addTopLevelItem(item)
            self.items[i] = item
        self.tree.setCurrentItem(self.items.get(current))
        self.tree.blockSignals(False)
        self.filter_rows()

    def filter_rows(self):
        query = self.search.text().strip().casefold()
        first = None
        for i, item in self.items.items():
            row = self.rows[i]
            item.setHidden(query not in f"#{i} {row['created']} {row['directory']}".casefold())
            if not item.isHidden() and first is None:
                first = item
        if self.selected() is None:
            self.tree.setCurrentItem(first)
        self.show_log()

    def show_log(self):
        row = self.rows.get(self.selected())
        if row:
            self.details.setPlainText("\n".join(filter(None, [
                row["directory"],
                self.t("备份目录", "Backup") + "  " + (row["backup"] or "—"),
                self.t("模型", "Model") + "  " + row["model"],
                row["updated"] + "  " + row["stage"], row["error"],
                self.manager.history.log(row["id"]),
            ])))
        else:
            self.details.clear()
        self.buttons()

    def visible_ids(self):
        return [i for i, item in self.items.items() if not item.isHidden() and self.eligible(self.rows[i])]

    def buttons(self):
        available, count = self.visible_ids(), len(self.checked())
        self.single.setEnabled(not self.busy and self.selected() in available)
        self.select_all.setEnabled(not self.busy and bool(available))
        self.select_all.setText(self.t("取消全选", "Deselect All") if count and count == len(available)
                                else self.t("全选可撤销项", "Select Eligible"))
        self.batch.setText(self.t("批量撤销", "Undo Selected") + f" ({count})")
        self.batch.setEnabled(not self.busy and count > 0)
        if not self.busy:
            self.status.setText(self.t("勾选任务可批量撤销，仅处理当前筛选中可见的勾选项。",
                                       "Batch undo applies only to checked rows visible in this filter.")
                                if self.rows else self.t("暂无历史记录", "No task history yet"))

    def toggle_all(self):
        ids = self.visible_ids()
        check = len(ids) != len(self.checked())
        self.tree.blockSignals(True)
        for i in ids:
            self.items[i].setCheckState(0, Qt.Checked if check else Qt.Unchecked)
        self.tree.blockSignals(False)
        self.buttons()

    def confirm(self, ids):
        if self.busy or not ids or not set(ids).issubset(self.visible_ids()):
            return
        total = sum(self.rows[i]["written"] for i in ids)
        paths = "\n".join(f"#{i}  {self.rows[i]['directory']}" for i in ids)
        box = QMessageBox(self)
        box.setWindowTitle(self.t("确认撤销", "Confirm Undo"))
        box.setIcon(QMessageBox.Warning)
        box.setTextFormat(Qt.PlainText)
        box.setText(self.t(f"撤销 {len(ids)} 个任务，覆盖 {total} 张图片？",
                           f"Undo {len(ids)} tasks and replace {total} images?"))
        warning = self.t("将还原到各任务处理前，保留备份。失败的任务会跳过，已成功的撤销不会回退。",
                         "Backups are retained. Failed tasks are skipped. Successful undos stand.")
        box.setInformativeText(warning + "\n" + "\n".join(paths.splitlines()[:5]))
        if len(ids) > 5:
            box.setDetailedText(paths)
        box.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        box.setDefaultButton(QMessageBox.No)
        if box.exec() != QMessageBox.Yes:
            return
        self.busy = True
        self.pending = deque(ids)
        self.total = len(ids)
        self.failures = []
        for widget in (self.search, self.tree, self.close_btn):
            widget.setEnabled(False)
        self.buttons()
        self.next_job()

    def next_job(self):
        if self.pending:
            i = self.pending.popleft()
            self.current_job = i
            self.status.setText(self.t("正在还原", "Restoring") +
                                f"  {self.total - len(self.pending)} / {self.total}  ·  #{i}")
            try:
                self.manager.restore_history(i)
            except Exception as exc:
                self.finished_one(i, str(exc))
            else:
                self.restoring.emit(i)
            return
        self.busy = False
        for widget in (self.search, self.tree, self.close_btn):
            widget.setEnabled(True)
        self.refresh()
        failed = len(self.failures)
        ok = self.total - failed
        self.status.setText(self.t(f"已撤销 {ok} 个任务，失败 {failed} 个。", f"Undone: {ok}. Failed: {failed}."))
        if failed:
            self.details.setPlainText("\n".join(self.failures))

    def finished_one(self, number, error):
        if number != self.current_job:
            return
        if error:
            self.failures.append(f"#{number}  {self.rows[number]['directory']}  {error}")
        self.current_job = None
        QTimer.singleShot(0, self.next_job)

    def reject(self):
        if not self.busy:
            super().reject()

    def closeEvent(self, event):
        if self.busy:
            event.ignore()
        else:
            super().closeEvent(event)
