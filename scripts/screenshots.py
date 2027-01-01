"""README screenshots: QT_QPA_PLATFORM=offscreen python scripts/screenshots.py

Drives the real window: loads an example, checks it, traces a flagged claim and
grabs every page into assets/screenshots/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PyQt6.QtWidgets import QApplication  # noqa: E402

from hallucination_checker import weights  # noqa: E402
from hallucination_checker.app import theme  # noqa: E402
from hallucination_checker.app.window import MainWindow  # noqa: E402
from hallucination_checker.checker import SUPPORTED, load_settings  # noqa: E402
from hallucination_checker.paths import ASSETS_DIR  # noqa: E402

OUT = ASSETS_DIR / "screenshots"
NAMES = ["check", "tokens", "embeddings", "positions", "attention", "heads", "layer", "stack", "verdict"]


def main(example=3, claim=None):
    app = QApplication(sys.argv)
    app.setStyleSheet(theme.STYLE)
    settings = load_settings()
    repo = settings.get("model", weights.MODEL_REPO)
    w = MainWindow(weights.load_model(repo), weights.load_tokenizer(repo), settings)
    w.resize(1360, 860)
    w.show()
    OUT.mkdir(parents=True, exist_ok=True)

    page = w.check_page
    page.example_box.setCurrentIndex(example + 1)
    app.processEvents()
    w.check_page.stack.setCurrentIndex(0)
    app.processEvents()
    w.grab().save(str(OUT / "input.png"))

    report = w.checker.check(page.source_edit.toPlainText(), page.text_edit.toPlainText())
    # Reuse the window's own completion path.
    w.report = report
    page.show_report(report, settings)
    w.claim_box.clear()
    for k, c in enumerate(report.claims):
        w.claim_box.addItem(f"{k + 1}. {c.text[:80]}")
    if claim is None:
        claim = next((i for i, c in enumerate(report.claims) if c.verdict != SUPPORTED), 0)
    page.claims.setCurrentRow(claim)
    app.processEvents()
    w.grab().save(str(OUT / "check.png"))
    print([(c.verdict, round(c.support, 3), round(c.contradiction, 3)) for c in report.claims])

    w._trace(claim, None)
    for i, name in enumerate(NAMES[1:], 1):
        w.show_step(i)
        app.processEvents()
        if name == "attention":
            # Show a head that links the claim to the source.
            l, h = w.heads_page.best
            w.attention_page.show_head(l, h)
            app.processEvents()
        w.grab().save(str(OUT / f"{name}.png"))
    print("saved to", OUT)


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
