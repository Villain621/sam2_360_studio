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
QPushButton#confirmBtn {
   background-color: #167c52;
   border: 1px solid #229e6a;
   color: #ffffff;
   font-weight: 600;
}
QPushButton#confirmBtn:hover {
   background-color: #1c9160;
   border-color: #34bd84;
}
QPushButton#confirmBtn:pressed {
   background-color: #126643;
}
QPushButton#confirmBtn:disabled {
   background-color: #20262a;
   color: #627079;
   border-color: #2c3339;
}
QPushButton#cancelActionBtn {
   background-color: #4b2830;
   border: 1px solid #9e4252;
   color: #ffdde3;
   font-weight: 600;
}
QPushButton#cancelActionBtn:hover {
   background-color: #5e303a;
   border-color: #cf566a;
}
QPushButton#cancelActionBtn:pressed {
   background-color: #3d1f26;
}
QPushButton#cancelActionBtn:disabled {
   background-color: #242124;
   color: #6d6164;
   border-color: #332c2f;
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
   border-radius: 8px;
   background-color: #252b35;
   border: 1px solid #384152;
}
QPushButton#frameIconAction, QPushButton#frameClearAllAction {
   padding: 0px;
   border: none;
   border-radius: 8px;
   background-color: transparent;
}
QPushButton#frameIconAction:hover {
   background-color: rgba(140, 194, 255, 0.14);
}
QPushButton#frameIconAction:pressed {
   background-color: rgba(140, 194, 255, 0.24);
}
QPushButton#frameClearAllAction:hover {
   background-color: rgba(240, 104, 120, 0.16);
}
QPushButton#frameClearAllAction:pressed {
   background-color: rgba(240, 104, 120, 0.26);
}
QPushButton#frameIconAction:disabled, QPushButton#frameClearAllAction:disabled {
   background-color: transparent;
}
QPushButton#zoomIconBtn {
   padding: 0px;
   border: none;
   border-radius: 6px;
   background-color: transparent;
}
QPushButton#zoomIconBtn:hover {
   background-color: rgba(140, 194, 255, 0.14);
}
QPushButton#zoomIconBtn:pressed {
   background-color: rgba(140, 194, 255, 0.24);
}
QPushButton#zoomIconBtn:disabled {
   background-color: transparent;
}
QPushButton#sidebarToggleBtn {
   padding: 0px;
   border: none;
   border-radius: 7px;
   background-color: transparent;
}
QPushButton#sidebarToggleBtn:hover {
   background-color: rgba(140, 194, 255, 0.14);
}
QPushButton#sidebarToggleBtn:pressed {
   background-color: rgba(140, 194, 255, 0.24);
}
QPushButton#iconAction:hover {
   background-color: #2e3848;
   border-color: #5b7eb0;
}
QPushButton#clearAllAction:hover {
   background-color: #462a35;
   border-color: #b4576d;
}
QPushButton#boxModeBtn, QPushButton#pointModeBtn {
   padding: 7px 14px;
   border-radius: 8px;
}
QPushButton#boxModeBtn:checked {
   background-color: #2f74ff; border-color: #64a0ff; color: #fff; font-weight: 600;
}
QPushButton#pointModeBtn:checked {
   background-color: #158552; border-color: #39ba80; color: #fff; font-weight: 600;
}
QPushButton#boxModeBtn:checked:pressed { background-color: #245fce; }
QPushButton#pointModeBtn:checked:pressed { background-color: #116d44; }
QPushButton#settingsBtn, QPushButton#logDrawerBtn {
   padding: 4px 10px;
   border-radius: 6px;
   background-color: #252c38;
   border: 1px solid #3a4456;
   font-size: 12px;
}
QPushButton#settingsBtn:hover, QPushButton#logDrawerBtn:hover {
   background-color: #313f55;
   border-color: #638ec9;
}
QPushButton#settingsBtn:pressed, QPushButton#logDrawerBtn:pressed {
   background-color: #25364d;
}
QPushButton#logDrawerBtn:checked {
   background-color: #26487a;
   border-color: #5a94ea;
   color: #ffffff;
   font-weight: 600;
}
QPushButton#drawerCloseBtn {
   padding: 2px 8px;
   border-radius: 5px;
   background-color: transparent;
   border: 1px solid transparent;
   color: #9aa7ba;
   font-size: 12px;
}
QPushButton#drawerCloseBtn:hover {
   background-color: #2e3746;
   border-color: #46536a;
   color: #e6ecf5;
}
QFrame#bottomBar {
   background-color: rgba(24, 28, 36, 245);
   border-top: 1px solid #303746;
}
QFrame#barDivider {
   background-color: #3a4354;
   max-width: 1px;
   min-width: 1px;
}
QFrame#logDrawer {
   background-color: rgba(22, 26, 33, 248);
   border-top: 1px solid #384357;
}
QWidget#logDrawerHeader {
   background-color: rgba(30, 35, 45, 255);
   border-bottom: 1px solid #2e3645;
}
QPlainTextEdit#logBox {
   background-color: #161920;
   border: none;
   border-radius: 0px;
   padding: 8px 12px;
   color: #d6deeb;
   font-family: "Cascadia Mono", "Consolas", "Microsoft YaHei", monospace;
   font-size: 12px;
}
QLabel#queueStatusText {
   color: #dde5f0;
   font-size: 12px;
   font-weight: 500;
}
QLabel#deviceStatusText {
   color: #9fb0c8;
   font-size: 12px;
}
QLabel#statusDot {
   border-radius: 4px;
   background-color: #5b6678;
}
QLabel#statusDot[active="true"] {
   background-color: #34d399;
}
QLabel#drawerTitle {
   color: #e2e8f0;
   font-size: 12px;
   font-weight: 600;
}
QLabel#zoomReadout {
   color: #b8c4d6;
   font-size: 12px;
   font-weight: 500;
}
QLabel#mutedText { color: #a1afc2; font-size: 12px; }
QLabel#accentText { color: #75c8ef; font-weight: 600; }
QAbstractItemView {
   background-color: #22262e; color: #e6e8ec;
   alternate-background-color: #272d37;
   selection-background-color: #345d96; selection-color: #fff;
}
QHeaderView::section {
   background-color: #2a303b; color: #b9c5d7;
   border: none; padding: 6px 8px;
}
QTreeWidget#taskTree::item {
   padding: 8px 8px;
   border-bottom: 1px solid rgba(148, 163, 184, 24);
}
QTreeWidget#taskTree::item:hover {
   background-color: rgba(100, 150, 223, 28);
}
QTreeWidget#taskTree::item:selected {
   background-color: #345d96;
   color: #ffffff;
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
QTabWidget#previewTabs::tab-bar { left: 0px; }
QTabWidget#previewTabs QTabBar { background: transparent; border: none; padding: 0px; }
QTabWidget#previewTabs QTabBar::tab { background: transparent; color: #9aa4b4; border-radius: 8px; padding: 7px 16px; margin: 0 4px 0 0; }
QTabWidget#previewTabs QTabBar::tab:hover:!selected { background: rgba(140, 194, 255, 0.10); color: #dce4f0; }
QTabWidget#previewTabs QTabBar::tab:selected { background: #2f74ff; color: #ffffff; font-weight: 600; }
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
QSplitter::handle {
   background: transparent;
   width: 6px;
}
QSplitter::handle:hover {
   background-color: rgba(140, 194, 255, 0.18);
   border-radius: 3px;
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
QPushButton#confirmBtn { background-color: #148556; border: 1px solid #12734b; color: #ffffff; font-weight: 600; }
QPushButton#confirmBtn:hover { background-color: #189a64; border-color: #148556; }
QPushButton#confirmBtn:pressed { background-color: #106c46; }
QPushButton#confirmBtn:disabled { background-color: #edf1f4; color: #929baa; border-color: #d5dce6; }
QPushButton#cancelActionBtn { background-color: #fdecef; border: 1px solid #d97a89; color: #9f2336; font-weight: 600; }
QPushButton#cancelActionBtn:hover { background-color: #fad8df; border-color: #c95266; }
QPushButton#cancelActionBtn:pressed { background-color: #f4c2cc; }
QPushButton#cancelActionBtn:disabled { background-color: #f2eef0; color: #a39598; border-color: #ddd4d6; }
QPushButton#dangerBtn { background-color: #c93b4b; border: none; color: #ffffff; font-weight: 600; }
QPushButton#iconAction, QPushButton#clearAllAction {
   padding: 0px;
   border-radius: 8px;
   background-color: #f3f6fb;
   border: 1px solid #cbd5e3;
}
QPushButton#frameIconAction, QPushButton#frameClearAllAction {
   padding: 0px;
   border: none;
   border-radius: 8px;
   background-color: transparent;
}
QPushButton#frameIconAction:hover {
   background-color: rgba(47, 116, 255, 0.10);
}
QPushButton#frameIconAction:pressed {
   background-color: rgba(47, 116, 255, 0.18);
}
QPushButton#frameClearAllAction:hover {
   background-color: rgba(224, 82, 99, 0.12);
}
QPushButton#frameClearAllAction:pressed {
   background-color: rgba(224, 82, 99, 0.20);
}
QPushButton#frameIconAction:disabled, QPushButton#frameClearAllAction:disabled {
   background-color: transparent;
}
QPushButton#zoomIconBtn {
   padding: 0px;
   border: none;
   border-radius: 6px;
   background-color: transparent;
}
QPushButton#zoomIconBtn:hover {
   background-color: rgba(47, 116, 255, 0.10);
}
QPushButton#zoomIconBtn:pressed {
   background-color: rgba(47, 116, 255, 0.18);
}
QPushButton#zoomIconBtn:disabled {
   background-color: transparent;
}
QPushButton#sidebarToggleBtn {
   padding: 0px;
   border: none;
   border-radius: 7px;
   background-color: transparent;
}
QPushButton#sidebarToggleBtn:hover {
   background-color: rgba(47, 116, 255, 0.10);
}
QPushButton#sidebarToggleBtn:pressed {
   background-color: rgba(47, 116, 255, 0.18);
}
QPushButton#iconAction:hover {
   background-color: #e4eefc;
   border-color: #8eb2e3;
}
QPushButton#clearAllAction:hover {
   background-color: #ffe9ed;
   border-color: #dc8394;
}
QPushButton#boxModeBtn, QPushButton#pointModeBtn {
   padding: 7px 14px;
   border-radius: 8px;
}
QPushButton#boxModeBtn:checked { background-color: #2f74ff; border-color: #65a0ff; color: white; font-weight: 600; }
QPushButton#pointModeBtn:checked { background-color: #158552; border-color: #36ac77; color: white; font-weight: 600; }
QPushButton#boxModeBtn:checked:pressed { background-color: #245fce; }
QPushButton#pointModeBtn:checked:pressed { background-color: #116d44; }
QPushButton#settingsBtn, QPushButton#logDrawerBtn {
   background-color: #edf1f7;
   border: 1px solid #c5d0df;
   padding: 4px 10px;
   border-radius: 6px;
   font-size: 12px;
   color: #243042;
}
QPushButton#settingsBtn:hover, QPushButton#logDrawerBtn:hover {
   background-color: #dce8fa;
   border-color: #8eb0de;
}
QPushButton#settingsBtn:pressed, QPushButton#logDrawerBtn:pressed {
   background-color: #ccdcef;
}
QPushButton#logDrawerBtn:checked {
   background-color: #2f74ff;
   border-color: #5b93ff;
   color: #ffffff;
   font-weight: 600;
}
QPushButton#drawerCloseBtn {
   padding: 2px 8px;
   border-radius: 5px;
   background-color: transparent;
   border: 1px solid transparent;
   color: #536278;
   font-size: 12px;
}
QPushButton#drawerCloseBtn:hover {
   background-color: #e4eaf3;
   border-color: #c7d1e0;
   color: #1e293b;
}
QFrame#bottomBar {
   background-color: rgba(246, 248, 252, 248);
   border-top: 1px solid #d4dce8;
}
QFrame#barDivider {
   background-color: #cbd4e2;
   max-width: 1px;
   min-width: 1px;
}
QFrame#logDrawer {
   background-color: #fafbfe;
   border-top: 1px solid #cbd5e4;
}
QWidget#logDrawerHeader {
   background-color: #eef2f8;
   border-bottom: 1px solid #d6deea;
}
QPlainTextEdit#logBox {
   background-color: #ffffff;
   border: none;
   border-radius: 0px;
   padding: 8px 12px;
   color: #243042;
   font-family: "Cascadia Mono", "Consolas", "Microsoft YaHei", monospace;
   font-size: 12px;
}
QLabel#queueStatusText {
   color: #223044;
   font-size: 12px;
   font-weight: 500;
}
QLabel#deviceStatusText {
   color: #52637b;
   font-size: 12px;
}
QLabel#statusDot {
   border-radius: 4px;
   background-color: #9aa7b8;
}
QLabel#statusDot[active="true"] {
   background-color: #10b981;
}
QLabel#drawerTitle {
   color: #263449;
   font-size: 12px;
   font-weight: 600;
}
QLabel#zoomReadout {
   color: #3d4e66;
   font-size: 12px;
   font-weight: 500;
}
QLabel#mutedText { color: #56657c; font-size: 12px; }
QLabel#accentText { color: #216b9b; font-weight: 600; }
QAbstractItemView { background-color: #fff; color: #202633; alternate-background-color: #eff3f8; selection-background-color: #d5e6ff; selection-color: #213d66; }
QHeaderView::section { background-color: #e9eef5; color: #40526b; border: none; padding: 6px 8px; }
QTreeWidget#taskTree::item {
   padding: 8px 8px;
   border-bottom: 1px solid rgba(100, 116, 139, 32);
}
QTreeWidget#taskTree::item:hover {
   background-color: rgba(47, 116, 255, 18);
}
QTreeWidget#taskTree::item:selected {
   background-color: #d5e6ff;
   color: #213d66;
}
QToolTip { background-color: #fff; color: #24334a; border: 1px solid #c3cee0; padding: 5px; }
QProgressBar { background-color: #ffffff; border: 1px solid #cbd3df; border-radius: 6px; text-align: center; height: 20px; color: #202633; }
QProgressBar::chunk { background-color: #2f74ff; border-radius: 5px; }
QTabWidget::pane { border: 1px solid #d5dbe5; border-radius: 8px; background-color: #ffffff; }
QTabBar::tab { background-color: #e8edf4; color: #586477; padding: 8px 18px; margin-right: 4px; border-top-left-radius: 6px; border-top-right-radius: 6px; }
QTabBar::tab:selected { background-color: #2f74ff; color: #ffffff; font-weight: 600; }
QTabWidget#previewTabs::pane { border: none; background: transparent; }
QTabWidget#previewTabs::tab-bar { left: 0px; }
QTabWidget#previewTabs QTabBar { background: transparent; border: none; padding: 0px; }
QTabWidget#previewTabs QTabBar::tab { background: transparent; color: #526278; border-radius: 8px; padding: 7px 16px; margin: 0 4px 0 0; }
QTabWidget#previewTabs QTabBar::tab:hover:!selected { background: rgba(47, 116, 255, 0.08); color: #203048; }
QTabWidget#previewTabs QTabBar::tab:selected { background: #2f74ff; color: #ffffff; font-weight: 600; }
QSlider::groove:horizontal { height: 6px; background: #d6dfeb; border-radius: 3px; }
QSlider::handle:horizontal { background: #4c8bf5; width: 16px; height: 16px; margin: -5px 0; border-radius: 8px; }
QCheckBox { spacing: 8px; }
QSplitter::handle {
   background: transparent;
   width: 6px;
}
QSplitter::handle:hover {
   background-color: rgba(47, 116, 255, 0.18);
   border-radius: 3px;
}
"""



