# ui/styles.py
DARK_STYLESHEET = """
QMainWindow, QWidget {
   background-color: #181a1f;
   color: #e6e8ec;
   font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
   font-size: 13px;
}
QGroupBox {
   border: 1px solid #2d323b;
   border-radius: 8px;
   margin-top: 12px;
   padding: 12px 10px 10px 10px;
   font-weight: 600;
   color: #a9b4c4;
}
QGroupBox::title {
   subcontrol-origin: margin;
   left: 10px;
   padding: 0 6px;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
   background-color: #22262e;
   border: 1px solid #353b47;
   border-radius: 6px;
   padding: 5px 8px;
   color: #f0f2f5;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
   border: 1px solid #4c8bf5;
}
QPushButton {
   background-color: #2b313c;
   border: 1px solid #3c4454;
   border-radius: 6px;
   padding: 7px 14px;
   color: #eef1f6;
   font-weight: 500;
}
QPushButton:hover {
   background-color: #363e4d;
}
QPushButton:disabled {
   background-color: #20232a;
   color: #676f7d;
   border-color: #2a2e37;
}
QPushButton#primaryBtn {
   background-color: #2f74ff;
   border: none;
   color: #ffffff;
   font-weight: 600;
   padding: 9px 18px;
}
QPushButton#primaryBtn:hover {
   background-color: #4282ff;
}
QPushButton#dangerBtn {
   background-color: #c93b4b;
   border: none;
   color: #ffffff;
   font-weight: 600;
}
QPushButton#dangerBtn:hover {
   background-color: #de4859;
}
QProgressBar {
   background-color: #22262e;
   border: 1px solid #323844;
   border-radius: 6px;
   text-align: center;
   height: 20px;
   color: #ffffff;
   font-weight: 600;
}
QProgressBar::chunk {
   background-color: #2f74ff;
   border-radius: 5px;
}
QTabWidget::pane {
   border: 1px solid #2d323b;
   border-radius: 8px;
   background-color: #1c1f26;
}
QTabBar::tab {
   background-color: #22262e;
   color: #9aa4b4;
   padding: 8px 18px;
   margin-right: 4px;
   border-top-left-radius: 6px;
   border-top-right-radius: 6px;
}
QTabBar::tab:selected {
   background-color: #2f74ff;
   color: #ffffff;
   font-weight: 600;
}
QTabWidget#previewTabs::pane { border: none; background: transparent; }
QTabWidget#previewTabs QTabBar { background: #22262e; border-radius: 20px; padding: 4px; }
QTabWidget#previewTabs QTabBar::tab { background: transparent; border-radius: 16px; padding: 9px 18px; margin: 0 2px; }
QTabWidget#previewTabs QTabBar::tab:selected { background: #2f74ff; }
QSlider::groove:horizontal {
   height: 6px;
   background: #2f3542;
   border-radius: 3px;
}
QSlider::handle:horizontal {
   background: #4c8bf5;
   width: 16px;
   height: 16px;
   margin: -5px 0;
   border-radius: 8px;
}
QCheckBox {
   spacing: 8px;
}
"""

LIGHT_STYLESHEET = """
QMainWindow, QWidget {
   background-color: #f4f6f9;
   color: #202633;
   font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
   font-size: 13px;
}
QGroupBox { border: 1px solid #d5dbe5; border-radius: 8px; margin-top: 12px; padding: 12px 10px 10px; font-weight: 600; color: #39465a; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit { background-color: #ffffff; border: 1px solid #cbd3df; border-radius: 6px; padding: 5px 8px; color: #202633; }
QPushButton { background-color: #e8edf4; border: 1px solid #cbd3df; border-radius: 6px; padding: 7px 14px; color: #202633; }
QPushButton:hover { background-color: #dce5f2; }
QPushButton:disabled { background-color: #edf0f4; color: #929baa; }
QPushButton#primaryBtn { background-color: #2f74ff; border: none; color: #ffffff; font-weight: 600; padding: 9px 18px; }
QPushButton#dangerBtn { background-color: #c93b4b; border: none; color: #ffffff; font-weight: 600; }
QProgressBar { background-color: #ffffff; border: 1px solid #cbd3df; border-radius: 6px; text-align: center; height: 20px; color: #202633; }
QProgressBar::chunk { background-color: #2f74ff; border-radius: 5px; }
QTabWidget::pane { border: 1px solid #d5dbe5; border-radius: 8px; background-color: #ffffff; }
QTabBar::tab { background-color: #e8edf4; color: #586477; padding: 8px 18px; margin-right: 4px; border-top-left-radius: 6px; border-top-right-radius: 6px; }
QTabBar::tab:selected { background-color: #2f74ff; color: #ffffff; font-weight: 600; }
QTabWidget#previewTabs::pane { border: none; background: transparent; }
QTabWidget#previewTabs QTabBar { background: #e8edf4; border-radius: 20px; padding: 4px; }
QTabWidget#previewTabs QTabBar::tab { background: transparent; border-radius: 16px; padding: 9px 18px; margin: 0 2px; }
QTabWidget#previewTabs QTabBar::tab:selected { background: #2f74ff; }
QCheckBox { spacing: 8px; }
"""



