"""Start the desktop app: python app.py"""

import sys

from PyQt6.QtWidgets import QApplication

from hallucination_checker import weights
from hallucination_checker.app import theme
from hallucination_checker.app.window import MainWindow, ensure_model
from hallucination_checker.checker import load_settings


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Hallucination Checker")
    app.setStyleSheet(theme.STYLE)
    settings = load_settings()
    repo = settings.get("model", weights.MODEL_REPO)
    if not ensure_model(None, repo):
        return 1
    window = MainWindow(weights.load_model(repo), weights.load_tokenizer(repo), settings)
    window.resize(1280, 820)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
