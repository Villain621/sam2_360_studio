import os
import sys
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
# 防止隐藏控制台窗口打包后，tqdm / PyTorch 打印日志导致 NoneType 闪退
if sys.stdout is None:
   sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
   sys.stderr = open(os.devnull, "w", encoding="utf-8")
from ui.main_window import MainWindow
from ui.styles import DARK_STYLESHEET, LIGHT_STYLESHEET

def main() -> None:
   app = QApplication(sys.argv)
   settings = QSettings("SAM2 360 Studio", "SAM2 360 Studio")
   theme = settings.value("theme", "dark")
   app.setStyleSheet(LIGHT_STYLESHEET if theme == "light" else DARK_STYLESHEET)
   window = MainWindow()
   window.show()
   sys.exit(app.exec())

if __name__ == "__main__":
   main()




