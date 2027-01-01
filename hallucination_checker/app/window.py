"""Main window: a step list on the left, one page at a time on the right."""

import json
import traceback

from PyQt6.QtCore import QObject, QThread, Qt, pyqtSignal
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import (QButtonGroup, QComboBox, QFrame, QHBoxLayout, QMainWindow,
                             QMessageBox, QProgressDialog, QPushButton, QScrollArea, QStackedWidget,
                             QVBoxLayout, QWidget)

from .. import weights
from ..checker import Checker, NumpyScorer
from ..paths import ASSETS_DIR
from ..walkthrough import Walkthrough
from . import pages, theme
from .widgets import label

STEPS = ["Check a text", "Tokens", "Embeddings", "Positions", "Self-attention",
         "Multi-head attention", "Encoder layer", "Six layers", "Verdict"]


class Worker(QObject):
    """Runs one function on a thread; reports progress, result or error."""

    progress = pyqtSignal(int, int)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args = fn, args

    def run(self):
        try:
            self.done.emit(self.fn(*self.args, progress=self.progress.emit))
        except Exception as e:  # shown to the user, details on the console
            traceback.print_exc()
            self.failed.emit(f"{type(e).__name__}: {e}")


def run_in_thread(owner, fn, *args, on_done, on_failed, on_progress=None):
    thread = QThread(owner)
    worker = Worker(fn, *args)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.done.connect(on_done)
    worker.failed.connect(on_failed)
    if on_progress:
        worker.progress.connect(on_progress)
    for sig in (worker.done, worker.failed):
        sig.connect(thread.quit)
    thread.finished.connect(worker.deleteLater)
    thread.start()
    owner._threads = getattr(owner, "_threads", []) + [(thread, worker)]
    return thread


class MainWindow(QMainWindow):
    def __init__(self, model, tokenizer, settings):
        super().__init__()
        self.setWindowTitle("Hallucination Checker")
        self.model, self.tokenizer, self.settings = model, tokenizer, settings
        self.checker = Checker(NumpyScorer(model, tokenizer), settings)
        self.report = None
        self.walk = None
        self.trace_claim = 0
        self.trace_window = 0

        examples_path = ASSETS_DIR / "examples.json"
        examples = json.loads(examples_path.read_text()) if examples_path.exists() else []

        root = QWidget()
        lay = QHBoxLayout(root)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._sidebar())

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(self._trace_bar())
        self.stack = QStackedWidget()
        rl.addWidget(self.stack, 1)
        lay.addWidget(right, 1)
        self.setCentralWidget(root)

        self.check_page = pages.CheckPage(examples)
        self.attention_page = pages.AttentionPage()
        self.heads_page = pages.HeadsPage()
        self.verdict_page = pages.VerdictPage()
        self.pages = [self.check_page, pages.TokensPage(), pages.EmbeddingsPage(tokenizer),
                      pages.PositionsPage(), self.attention_page, self.heads_page,
                      pages.LayerPage(), pages.StackPage(), self.verdict_page]
        for p in self.pages:
            p.go.connect(self.show_step)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(p)
            self.stack.addWidget(scroll)
        self.check_page.check_requested.connect(self._run_check)
        self.check_page.trace_requested.connect(self._trace_from_check)
        self.heads_page.open_head.connect(self._open_head)
        self.show_step(0)

    # ------------------------------------------------------------ layout

    def _sidebar(self):
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(230)
        lay = QVBoxLayout(side)
        lay.setContentsMargins(14, 20, 14, 16)
        lay.setSpacing(4)
        lay.addWidget(label("Hallucination Checker", "appname"))
        lay.addWidget(label("A Transformer you can watch, stage by stage.", "muted"))
        lay.addSpacing(16)
        self.step_group = QButtonGroup(self)
        self.step_buttons = []
        for i, name in enumerate(STEPS):
            if i == 1:
                lay.addSpacing(10)
                lay.addWidget(label("INSIDE THE TRANSFORMER", "section"))
                lay.addSpacing(2)
            text = name if i == 0 else f"{i}   {name}"
            b = QPushButton(text)
            b.setObjectName("step")
            b.setCheckable(True)
            b.setEnabled(i == 0)
            b.clicked.connect(lambda _c, i=i: self.show_step(i))
            self.step_group.addButton(b, i)
            self.step_buttons.append(b)
            lay.addWidget(b)
        lay.addStretch(1)
        model_name = self.settings.get("model", weights.MODEL_REPO).split("/")[-1]
        lay.addWidget(label(f"Model: {model_name}<br>6 layers, 12 heads, 82M parameters<br>"
                            "Runs on NumPy, on this computer.", "muted"))
        return side

    def _trace_bar(self):
        bar = QFrame()
        bar.setObjectName("card")
        bar.setStyleSheet(f"#card {{ border-radius: 0; border-width: 0 0 1px 0; background: {theme.PANEL}; }}")
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(28, 10, 28, 10)
        lay.addWidget(label("Tracing claim", "muted", wrap=False))
        self.claim_box = QComboBox()
        self.claim_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.claim_box.setMinimumContentsLength(30)
        lay.addWidget(self.claim_box, 3)
        lay.addWidget(label("against", "muted", wrap=False))
        self.window_box = QComboBox()
        lay.addWidget(self.window_box, 2)
        self.claim_box.activated.connect(lambda i: self._trace(i, None))
        self.window_box.activated.connect(lambda j: self._trace(self.trace_claim, j))
        self.trace_bar = bar
        return bar

    def show_step(self, i):
        if i < 0 or i >= len(self.pages) or not self.step_buttons[i].isEnabled():
            return
        self.stack.setCurrentIndex(i)
        self.step_buttons[i].setChecked(True)
        self.trace_bar.setVisible(i > 0)

    # ------------------------------------------------------------ checking

    def _run_check(self, source, text):
        def done(report):
            self.report = report
            self.check_page.show_report(report, self.settings)
            self.claim_box.clear()
            for k, c in enumerate(report.claims):
                short = c.text if len(c.text) < 90 else c.text[:87] + "..."
                self.claim_box.addItem(f"{k + 1}. [{pages.VERDICT_TEXT[c.verdict]}] {short}")
            for b in self.step_buttons[1:]:
                b.setEnabled(False)
            self.walk = None

        run_in_thread(self, self.checker.check, source, text, on_done=done,
                      on_failed=self.check_page.check_failed, on_progress=self.check_page.set_progress)

    def _trace_from_check(self, row):
        self._trace(max(row, 0), None)
        self.show_step(1)

    def _trace(self, claim_index, j):
        """Trace one claim against its j-th retrieved passage (default: the one that decided)."""
        if not self.report or not self.report.claims:
            return
        claim = self.report.claims[claim_index]
        if j is None:
            j = claim.best
        self.trace_claim, self.trace_window = claim_index, j
        self.claim_box.setCurrentIndex(claim_index)
        self.window_box.clear()
        for k, w in enumerate(claim.windows):
            p = claim.probs[k]
            idx = self.report.windows[w]
            where = f"sentence {idx[0] + 1}" if len(idx) == 1 else f"sentences {idx[0] + 1}-{idx[-1] + 1}"
            tag = "  (decided)" if k == claim.best else ""
            self.window_box.addItem(f"passage {k + 1}, {where}: E {p[0]:.0%} C {p[2]:.0%}{tag}")
        self.window_box.setCurrentIndex(j)
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.walk = Walkthrough.run(self.model, self.tokenizer,
                                        self.report.window_text(claim.windows[j]), claim.text)
            for p in self.pages[1:-1]:
                p.set_walk(self.walk)
            self.verdict_page.set_walk(self.walk, claim, self.settings, j)
        finally:
            QGuiApplication.restoreOverrideCursor()
        for b in self.step_buttons:
            b.setEnabled(True)

    def _open_head(self, layer, head):
        self.attention_page.show_head(layer, head)
        self.show_step(4)


def ensure_model(parent, repo):
    """Download the checkpoint on first run, with a progress dialog. Returns True when ready."""
    if weights.is_downloaded(repo):
        return True
    answer = QMessageBox.question(
        parent, "Download the model",
        f"The app needs the pretrained model {repo} (about 330 MB, Apache-2.0) from Hugging Face. "
        "It is downloaded once into the models/ folder. Download now?")
    if answer != QMessageBox.StandardButton.Yes:
        return False
    dialog = QProgressDialog("Downloading the model...", "Cancel", 0, 100, parent)
    dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
    dialog.setMinimumDuration(0)
    dialog.setAutoClose(False)
    result = {}

    def done(_):
        result["ok"] = True
        dialog.close()

    def failed(msg):
        result["error"] = msg
        dialog.close()

    def progress(d, t):
        dialog.setMaximum(max(t // (1 << 20), 1))
        dialog.setValue(d // (1 << 20))
        dialog.setLabelText(f"Downloading the model... {d / 1e6:.0f} of {t / 1e6:.0f} MB")

    run_in_thread(parent, lambda progress: weights.download(repo, progress), on_done=done,
                  on_failed=failed, on_progress=progress)
    dialog.exec()
    if "error" in result:
        QMessageBox.warning(parent, "Download failed", result["error"])
    return result.get("ok", False)
