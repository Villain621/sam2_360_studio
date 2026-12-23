# ui/styles.py
DARK_STYLESHEET = """
QMainWindow, QDialog { background-color: #181a1f; }
QWidget {
   color: #e6e8ec;
   font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
   font-size: 13px;
}
QGroupBox {
   background-color: rgba(30, 34, 43, 220);
   border: 1px solid #333b4a;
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
   background-color: #333e50;
   border-color: #5676a0;
}
QPushButton:pressed {
   background-color: #26374f;
   border-color: #74a9f5;
}
QPushButton:focus {
   border-color: #79aafe;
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
QPushButton#primaryBtn:pressed {
   background-color: #225ecc;
}
QPushButton#primaryBtn:disabled {
   background-color: #26354e; color: #7889a6;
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
QPushButton#iconAction, QPushButton#clearAllAction {
   padding: 0px;
   border-radius: 7px;
}
QPushButton#clearAllAction:hover {
   background-color: #482e3a;
   border-color: #a75468;
}
QPushButton#boxModeBtn:checked {
   background-color: #2f74ff; border-color: #64a0ff; color: #fff; font-weight: 600;
}
QPushButton#pointModeBtn:checked {
   background-color: #158552; border-color: #39ba80; color: #fff; font-weight: 600;
}
QPushButton#boxModeBtn:checked:pressed { background-color: #245fce; }
QPushButton#pointModeBtn:checked:pressed { background-color: #116d44; }
QPushButton#settingsBtn {
   padding: 6px 11px; border-radius: 7px;
   background-color: #242c38; border-color: #414f64;
}
QPushButton#settingsBtn:hover { background-color: #34435a; border-color: #6f9dd9; }
QPushButton#settingsBtn:pressed { background-color: #25364d; }
QLabel#mutedText { color: #a1afc2; font-size: 12px; }
QLabel#accentText { color: #75c8ef; font-weight: 600; }
QAbstractItemView {
   background-color: #22262e; color: #e6e8ec;
   alternate-background-color: #272d37;
   selection-background-color: #345d96; selection-color: #fff;
}
QHeaderView::section {
   background-color: #2a303b; color: #b9c5d7;
   border: none; padding: 5px 7px;
}
QToolTip { background-color: #273242; color: #f0f4fb; border: 1px solid #586b87; padding: 5px; }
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
QMainWindow, QDialog { background-color: #f4f6f9; }
QWidget {
   color: #202633;
   font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", sans-serif;
   font-size: 13px;
}
QGroupBox { background-color: rgba(253, 254, 255, 220); border: 1px solid #d5dbe5; border-radius: 8px; margin-top: 12px; padding: 12px 10px 10px; font-weight: 600; color: #39465a; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 6px; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit { background-color: #ffffff; border: 1px solid #cbd3df; border-radius: 6px; padding: 5px 8px; color: #202633; }
QPushButton { background-color: #e8edf4; border: 1px solid #cbd3df; border-radius: 6px; padding: 7px 14px; color: #202633; }
QPushButton:hover { background-color: #dce8fa; border-color: #9cb9df; }
QPushButton:pressed { background-color: #ccdcef; border-color: #6e9ce0; }
QPushButton:focus { border-color: #5286d4; }
QPushButton:disabled { background-color: #edf0f4; color: #929baa; }
QPushButton#primaryBtn { background-color: #2f74ff; border: none; color: #ffffff; font-weight: 600; padding: 9px 18px; }
QPushButton#primaryBtn:hover { background-color: #4282ff; }
QPushButton#primaryBtn:pressed { background-color: #245fcc; }
QPushButton#primaryBtn:disabled { background-color: #dce5f2; color: #929baa; }
QPushButton#dangerBtn { background-color: #c93b4b; border: none; color: #ffffff; font-weight: 600; }
QPushButton#iconAction, QPushButton#clearAllAction { padding: 0px; border-radius: 7px; }
QPushButton#clearAllAction:hover { background-color: #ffe9ed; border-color: #dc8394; }
QPushButton#boxModeBtn:checked { background-color: #2f74ff; border-color: #65a0ff; color: white; font-weight: 600; }
QPushButton#pointModeBtn:checked { background-color: #158552; border-color: #36ac77; color: white; font-weight: 600; }
QPushButton#boxModeBtn:checked:pressed { background-color: #245fce; }
QPushButton#pointModeBtn:checked:pressed { background-color: #116d44; }
QPushButton#settingsBtn { background-color: #e9eef7; border-color: #c1cfe1; padding: 6px 11px; border-radius: 7px; }
QPushButton#settingsBtn:hover { background-color: #dce8f9; border-color: #9cb7dc; }
QPushButton#settingsBtn:pressed { background-color: #ccdcef; }
QLabel#mutedText { color: #56657c; font-size: 12px; }
QLabel#accentText { color: #216b9b; font-weight: 600; }
QAbstractItemView { background-color: #fff; color: #202633; alternate-background-color: #eff3f8; selection-background-color: #d5e6ff; selection-color: #213d66; }
QHeaderView::section { background-color: #e9eef5; color: #40526b; border: none; padding: 5px 7px; }
QToolTip { background-color: #fff; color: #24334a; border: 1px solid #c3cee0; padding: 5px; }
QProgressBar { background-color: #ffffff; border: 1px solid #cbd3df; border-radius: 6px; text-align: center; height: 20px; color: #202633; }
QProgressBar::chunk { background-color: #2f74ff; border-radius: 5px; }
QTabWidget::pane { border: 1px solid #d5dbe5; border-radius: 8px; background-color: #ffffff; }
QTabBar::tab { background-color: #e8edf4; color: #586477; padding: 8px 18px; margin-right: 4px; border-top-left-radius: 6px; border-top-right-radius: 6px; }
QTabBar::tab:selected { background-color: #2f74ff; color: #ffffff; font-weight: 600; }
QTabWidget#previewTabs::pane { border: none; background: transparent; }
QTabWidget#previewTabs QTabBar { background: #e8edf4; border-radius: 20px; padding: 4px; }
QTabWidget#previewTabs QTabBar::tab { background: transparent; border-radius: 16px; padding: 9px 18px; margin: 0 2px; }
QTabWidget#previewTabs QTabBar::tab:selected { background: #2f74ff; }
QSlider::groove:horizontal { height: 6px; background: #d6dfeb; border-radius: 3px; }
QSlider::handle:horizontal { background: #4c8bf5; width: 16px; height: 16px; margin: -5px 0; border-radius: 8px; }
QCheckBox { spacing: 8px; }
"""




_WORKSPACE = """
QTreeWidget#tasks QScrollBar:vertical, QPlainTextEdit QScrollBar:vertical {width:9px; background:transparent; margin:0px;}
QTreeWidget#tasks QScrollBar::handle:vertical, QPlainTextEdit QScrollBar::handle:vertical {background:rgba(134,153,181,125); border-radius:4px; min-height:24px;}
QScrollBar::handle:vertical:hover {background:#468bff;}
QTreeWidget#tasks QScrollBar::sub-line:vertical, QTreeWidget#tasks QScrollBar::add-line:vertical, QPlainTextEdit QScrollBar::sub-line:vertical, QPlainTextEdit QScrollBar::add-line:vertical {height:0px;}
QTreeWidget#tasks QScrollBar::sub-page:vertical, QTreeWidget#tasks QScrollBar::add-page:vertical, QPlainTextEdit QScrollBar::sub-page:vertical, QPlainTextEdit QScrollBar::add-page:vertical {background:transparent;}
QPushButton#boxModeBtn, QPushButton#pointModeBtn {padding:7px 10px;}
QLabel#brand {font-size: 21px; font-weight: 700; padding: 0 8px;}
QTabBar#nav::tab {background: transparent; margin:0; padding: 12px 16px;
    border-radius:0; border-bottom: 3px solid transparent; font-size:14px;}
QTabBar#nav::tab:selected {color:#4898ff; border-bottom:3px solid #367dff;}
QPushButton#flatAction {border:1px solid transparent; background:transparent; padding:6px 10px;}
QPushButton#flatAction:hover,QPushButton#flatAction:checked {background:rgba(65,135,246,38);}
QPushButton#queueButton {padding:7px 4px; font-size:12px;}
QTreeWidget#tasks {outline:0; border:0; font-size:14px; background:transparent;}
QTreeWidget#tasks QHeaderView::section {padding:8px 4px;}
QSplitter::handle {background:rgba(120,140,170,34);}
QSplitter::handle:hover {background:#398bff;}
"""
DARK_STYLESHEET += _WORKSPACE
LIGHT_STYLESHEET += _WORKSPACE
