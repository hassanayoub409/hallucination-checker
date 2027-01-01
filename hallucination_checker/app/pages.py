"""The pages: Check a text, then eight stages inside the Transformer."""

import html

import numpy as np
from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen, QTextCharFormat, QTextCursor
from PyQt6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QGridLayout, QHBoxLayout,
                             QListWidget, QListWidgetItem, QPlainTextEdit, QProgressBar, QPushButton,
                             QRadioButton, QSpinBox, QSplitter, QStackedWidget, QTextBrowser,
                             QVBoxLayout, QWidget)

from ..checker import CONTRADICTED, NOT_MENTIONED, SUPPORTED
from . import theme
from .widgets import Bars, Heatmap, LineChart, PairBars, TokenFlow, VectorStrip, card, label, scaled_font

VERDICT_TEXT = {SUPPORTED: "Supported", CONTRADICTED: "Contradicted", NOT_MENTIONED: "Not mentioned"}


def chip(verdict):
    c = theme.VERDICT_COLOURS[verdict]
    return (f'<span style="background:{c}; color:white; font-weight:600;">'
            f'&nbsp;{VERDICT_TEXT[verdict]}&nbsp;</span>')


def pct(x):
    return f"{100 * x:.0f}%"


def esc(t):
    return html.escape(t)


class Page(QWidget):
    """Title, one-line purpose, body, a computed note, Back / Next."""

    go = pyqtSignal(int)   # navigate to page index

    def __init__(self, index, title, subtitle):
        super().__init__()
        self.setObjectName("page")
        self.index = index
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 18)
        outer.setSpacing(12)
        head = QVBoxLayout()
        head.setSpacing(3)
        self.title = label(esc(title), "title")
        self.subtitle = label(esc(subtitle), "subtitle")
        head.addWidget(self.title)
        head.addWidget(self.subtitle)
        outer.addLayout(head)
        self.body = QVBoxLayout()
        self.body.setSpacing(12)
        outer.addLayout(self.body, 1)
        self.note = label("", "note")
        self.note.hide()
        outer.addWidget(self.note)
        foot = QHBoxLayout()
        self.back = QPushButton("Back")
        self.next = QPushButton("Next")
        self.back.clicked.connect(lambda: self.go.emit(self.index - 1))
        self.next.clicked.connect(lambda: self.go.emit(self.index + 1))
        foot.addWidget(self.back)
        foot.addStretch(1)
        foot.addWidget(self.next)
        outer.addLayout(foot)

    def set_note(self, text):
        self.note.setText(text)
        self.note.setVisible(bool(text))

    def set_walk(self, walk):
        pass


def section(text):
    return label(esc(text.upper()), "section")


def token_colours(walk):
    return [theme.SEGMENT_TINTS[s] for s in walk.segment]


def token_tips(walk):
    return [f"#{i}  id {tid}  ({theme.SEGMENT_NAMES[s]})"
            for i, (tid, s) in enumerate(zip(walk.encoded.ids, walk.segment))]


def legend(items):
    parts = [f'<span style="background:{c};">&nbsp;&nbsp;&nbsp;&nbsp;</span>&nbsp;{esc(n)}' for n, c in items]
    return label("&nbsp;&nbsp;&nbsp;".join(parts), "muted")


# =================================================================== 1. Check


class CheckPage(Page):
    check_requested = pyqtSignal(str, str)
    claim_selected = pyqtSignal(int)
    trace_requested = pyqtSignal(int)

    def __init__(self, examples):
        super().__init__(0, "Is it in the source?",
                         "Paste a source and an AI-written text about it. Every sentence of the AI text "
                         "is checked against the source.")
        self.examples = examples
        self.report = None
        self.current_example = None
        self.back.hide()
        self.next.setText("Inside the Transformer")
        self.next.setEnabled(False)
        self.next.clicked.disconnect()
        self.next.clicked.connect(lambda: self.trace_requested.emit(self.claims.currentRow()))

        self.stack = QStackedWidget()
        self.body.addWidget(self.stack, 1)
        self.stack.addWidget(self._input_view())
        self.stack.addWidget(self._result_view())
        # "Inside the Transformer" only makes sense once there are results.
        self.stack.currentChanged.connect(lambda i: self.next.setVisible(i == 1))
        self.next.hide()

    # ---------------------------------------------------- input view

    def _input_view(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        row = QHBoxLayout()
        row.addWidget(label("Example:", "muted", wrap=False))
        self.example_box = QComboBox()
        self.example_box.addItem("Choose an example from the RAGTruth test set")
        for ex in self.examples:
            self.example_box.addItem(ex["title"])
        self.example_box.currentIndexChanged.connect(self._load_example)
        row.addWidget(self.example_box, 1)
        clear = QPushButton("Clear")
        clear.clicked.connect(self._clear)
        row.addWidget(clear)
        lay.addLayout(row)

        editors = QHBoxLayout()
        editors.setSpacing(12)
        self.source_edit = QPlainTextEdit()
        self.source_edit.setPlaceholderText("The source: an article, report, policy or the passages a chatbot retrieved.")
        self.text_edit = QPlainTextEdit()
        self.text_edit.setPlaceholderText("The AI-written text: a summary or answer based on the source.")
        for title, edit in (("Source", self.source_edit), ("AI-written text", self.text_edit)):
            box = QVBoxLayout()
            box.setSpacing(6)
            box.addWidget(section(title))
            box.addWidget(edit, 1)
            editors.addLayout(box, 1)
        self.source_edit.textChanged.connect(self._dirty)
        self.text_edit.textChanged.connect(self._dirty)
        lay.addLayout(editors, 1)

        go = QHBoxLayout()
        self.status = label("", "muted")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(220)
        self.progress.hide()
        self.check_btn = QPushButton("Check claims")
        self.check_btn.setObjectName("primary")
        self.check_btn.clicked.connect(self._check)
        go.addWidget(self.status, 1)
        go.addWidget(self.progress)
        go.addWidget(self.check_btn)
        lay.addLayout(go)
        return w

    def _load_example(self, i):
        if i <= 0:
            return
        ex = self.examples[i - 1]
        self.source_edit.setPlainText(ex["source"])
        self.text_edit.setPlainText(ex["response"])
        self.current_example = ex

    def _clear(self):
        self.example_box.setCurrentIndex(0)
        self.source_edit.clear()
        self.text_edit.clear()

    def _dirty(self):
        ex = self.current_example
        if ex and (self.source_edit.toPlainText() != ex["source"] or self.text_edit.toPlainText() != ex["response"]):
            self.current_example = None
            self.example_box.blockSignals(True)
            self.example_box.setCurrentIndex(0)
            self.example_box.blockSignals(False)

    def _check(self):
        src, txt = self.source_edit.toPlainText().strip(), self.text_edit.toPlainText().strip()
        if not src or not txt:
            self.status.setText("Paste both a source and an AI-written text.")
            return
        self.check_btn.setEnabled(False)
        self.progress.setValue(0)
        self.progress.show()
        self.status.setText("Comparing every claim with every part of the source...")
        self.check_requested.emit(self.source_edit.toPlainText(), self.text_edit.toPlainText())

    def set_progress(self, done, total):
        self.progress.setMaximum(total)
        self.progress.setValue(done)
        self.status.setText(f"Scored {done} of {total} claim / source-passage pairs")

    def check_failed(self, message):
        self.check_btn.setEnabled(True)
        self.progress.hide()
        self.status.setText(message)

    # ---------------------------------------------------- result view

    def _result_view(self):
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        top = QHBoxLayout()
        self.summary = label("", wrap=False)
        edit = QPushButton("Edit texts")
        edit.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        top.addWidget(self.summary, 1)
        top.addWidget(edit)
        lay.addLayout(top)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(6)
        ll.addWidget(section("Claims in the AI-written text"))
        self.claims = QListWidget()
        self.claims.setWordWrap(True)
        self.claims.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.claims.currentRowChanged.connect(self._select)
        ll.addWidget(self.claims, 1)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(12, 0, 0, 0)
        rl.setSpacing(8)
        rl.addWidget(section("Selected claim"))
        self.claim_head = label("")
        rl.addWidget(self.claim_head)
        self.claim_bars = Bars(label_width=110)
        rl.addWidget(self.claim_bars)
        self.evidence_title = section("Where the model looked in the source")
        rl.addWidget(self.evidence_title)
        self.evidence = QTextBrowser()
        rl.addWidget(self.evidence, 1)
        self.annotator = label("", "muted")
        rl.addWidget(self.annotator)
        split.addWidget(right)
        split.setSizes([520, 520])
        lay.addWidget(split, 1)
        return w

    def show_report(self, report, settings):
        self.report = report
        self.settings = settings
        self.check_btn.setEnabled(True)
        self.progress.hide()
        self.status.setText("")
        n = report.counts()
        parts = [f'<b style="color:{theme.VERDICT_COLOURS[v]}">{n[v]} {VERDICT_TEXT[v].lower()}</b>'
                 for v in (SUPPORTED, CONTRADICTED, NOT_MENTIONED)]
        self.summary.setText(f'<span style="font-size:15px">{len(report.claims)} claims: '
                             + " &nbsp;·&nbsp; ".join(parts) + "</span>")
        self.claims.clear()
        for c in report.claims:
            item = QListWidgetItem(f"{VERDICT_TEXT[c.verdict]}  ·  {c.text}")
            item.setForeground(QColor(theme.TEXT))
            item.setBackground(QColor(theme.VERDICT_TINTS[c.verdict]))
            self.claims.addItem(item)
        self.stack.setCurrentIndex(1)
        self.next.setEnabled(bool(report.claims))
        if report.claims:
            first_flag = next((i for i, c in enumerate(report.claims) if c.verdict != SUPPORTED), 0)
            self.claims.setCurrentRow(first_flag)

    def _select(self, row):
        if not self.report or row < 0:
            return
        c = self.report.claims[row]
        st = self.settings
        if c.verdict == SUPPORTED:
            why = f"The highlighted passage entails it ({pct(c.support)}; {pct(st['support_threshold'])} needed)."
        elif c.verdict == CONTRADICTED:
            why = (f"No part of the source entails it (best {pct(c.support)}, needs {pct(st['support_threshold'])}), "
                   f"and this part contradicts it ({pct(c.contradiction)}).")
        else:
            why = (f"No part of the source entails it (best {pct(c.support)}, needs {pct(st['support_threshold'])}), "
                   f"and none contradicts it strongly (best {pct(c.contradiction)}).")
        self.claim_head.setText(f"{chip(c.verdict)}<p style='font-size:14px'>{esc(c.text)}</p>"
                                f"<p style='color:{theme.MUTED}'>{why}</p>")
        p = c.probs[c.best]
        self.claim_bars.set_items([("entailment", p[0], theme.GREEN, pct(p[0])),
                                   ("neutral", p[1], theme.AMBER, pct(p[1])),
                                   ("contradiction", p[2], theme.RED, pct(p[2]))])
        self.evidence_title.setText(
            f"WHERE THE MODEL LOOKED: THE DECIDING PASSAGE OF {len(c.windows)}, HIGHLIGHTED IN THE SOURCE")
        self._show_source(c)
        self.annotator.setText(self._annotator_note(c))
        self.claim_selected.emit(row)

    def _show_source(self, claim):
        """The whole source, with the deciding passage highlighted and scrolled into view."""
        r = self.report
        if r is None:
            return
        idx = r.windows[claim.best_window]
        start, end = r.sentences[idx[0]].start, r.sentences[idx[-1]].end
        self.evidence.setPlainText(r.source)
        cursor = QTextCursor(self.evidence.document())
        cursor.setPosition(start)
        cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        fmt = QTextCharFormat()
        fmt.setBackground(QColor(theme.YELLOW))
        cursor.mergeCharFormat(fmt)
        cursor.setPosition(start)
        self.evidence.setTextCursor(cursor)
        self.evidence.ensureCursorVisible()

    def _annotator_note(self, claim):
        ex = self.current_example
        if not ex:
            return ""
        for s in ex["sentences"]:
            if s["text"] == claim.text:
                return (f"RAGTruth annotators marked this sentence <b>{esc(s['label'])}</b>."
                        + (f" Their note: <i>{esc(s['note'])}</i>" if s.get("note") else ""))
        return ""


# =================================================================== 2. Tokens


class TokensPage(Page):
    def __init__(self):
        super().__init__(1, "1  Tokens",
                         "Text becomes a sequence of token ids. The source passage and the claim go in together, "
                         "separated by special tokens, so attention can compare them.")
        self.flow = TokenFlow()
        self.flow.clicked.connect(self._pick)
        row = QHBoxLayout()
        row.addWidget(legend([("evidence (source passage)", theme.SEGMENT_TINTS[1]),
                              ("claim", theme.SEGMENT_TINTS[2]),
                              ("special token", theme.SEGMENT_TINTS[0])]))
        row.addStretch(1)
        self.show_ids = QCheckBox("Show what the model receives: token ids")
        self.show_ids.toggled.connect(self._draw)
        row.addWidget(self.show_ids)
        self.body.addLayout(row)
        self.body.addWidget(card(self.flow), 0)
        self.detail = label("", "muted")
        self.body.addWidget(self.detail)
        self.body.addStretch(1)

    def _draw(self):
        w = self.walk
        text = [str(i) for i in w.encoded.ids] if self.show_ids.isChecked() else w.tokens
        self.flow.set_tokens(text, token_colours(w), token_tips(w), selected=self.flow.selected)

    def set_walk(self, walk):
        self.walk = walk
        self.flow.selected = -1
        self._draw()
        seg = walk.segment
        split = walk.split_words()
        examples = ", ".join("'" + "' + '".join(t.lstrip("·") for t in pieces) + "'" for pieces in split[:4])
        self.set_note(
            f"<b>{len(walk.tokens)} tokens</b>: {int((seg == 1).sum())} from the source, {int((seg == 2).sum())} "
            f"from the claim, {int((seg == 0).sum())} special. The model reads at most 512 tokens, and it was "
            f"trained on short premises, so the source is compared a few sentences at a time. "
            + (f"Rare words are cut into pieces from a 50,265-entry vocabulary: {esc(examples)}. " if split else "")
            + "A dot (·) marks a piece that starts with a space; 'Paris' and '·Paris' are different tokens.")
        self.detail.setText("Click a token to see its id.")

    def _pick(self, i):
        w = self.walk
        self.flow.selected = i
        self.flow.update()
        self.detail.setText(f"Token #{i}: <b>{esc(w.tokens[i])}</b> has id <b>{w.encoded.ids[i]}</b>; "
                            f"it belongs to the {theme.SEGMENT_NAMES[int(w.segment[i])]}.")


# =================================================================== 3. Embeddings


class EmbeddingsPage(Page):
    def __init__(self, tokenizer):
        super().__init__(2, "2  Embeddings",
                         "Each token id picks one row of a learned 50,265 x 768 table. A position vector is added, "
                         "then LayerNorm rescales the sum.")
        self.tokenizer = tokenizer
        self.flow = TokenFlow()
        self.flow.clicked.connect(self._pick)
        self.body.addWidget(label("Click a token:", "muted"))
        self.body.addWidget(card(self.flow))
        row = QHBoxLayout()
        row.setSpacing(12)
        self.strips = VectorStrip(label_width=150)
        left = card(section("The 768 numbers of this token, step by step"), self.strips,
                    legend([("negative", theme.RED), ("near zero", "#FFFFFF"), ("positive", theme.GREEN)]))
        self.near = Bars(label_width=120)
        right = card(section("Closest tokens in the embedding table"), self.near)
        row.addWidget(left, 3)
        row.addWidget(right, 2)
        self.body.addLayout(row)
        self.body.addStretch(1)

    def set_walk(self, walk):
        self.walk = walk
        self.flow.set_tokens(walk.tokens, token_colours(walk), token_tips(walk))
        first_claim = int(np.where(walk.segment == 2)[0][0])
        self._pick(first_claim)

    def _pick(self, i):
        w, t = self.walk, self.walk.trace
        self.flow.selected = i
        self.flow.update()
        self.strips.set_rows([
            (f"token row {w.encoded.ids[i]}", t.word[i]),
            (f"+ position {int(t.position_ids[i])}", t.position[i]),
            ("= LayerNorm(sum)", t.embedded[i]),
        ], scale=float(np.abs(t.word[i]).max() * 1.2))
        near = w.nearest_tokens(i, self.tokenizer)
        self.near.set_items([(tok, s, theme.GREEN, f"{s:.2f}") for tok, s in near], vmax=1.0)
        self.set_note(
            f"<b>{esc(w.tokens[i])}</b>: the table row alone already encodes meaning. Its nearest rows "
            f"(cosine similarity) are {esc(', '.join(n for n, _ in near[:4]))}. But it is the same row in every "
            "sentence: context only enters through attention, on the next stages. Unlike the lab's Encoder, "
            "this model does not multiply embeddings by sqrt(768); its LayerNorm sets the scale instead.")


# =================================================================== 4. Positions


class PositionsPage(Page):
    def __init__(self):
        super().__init__(3, "3  Positions",
                         "Attention by itself ignores word order, so every position adds its own vector. "
                         "Compare the vectors this model learned with the sine and cosine formula from the lab.")
        row = QHBoxLayout()
        self.group = QButtonGroup(self)
        for i, name in enumerate(("Learned (this model)", "Sinusoidal (lab and original paper)")):
            b = QRadioButton(name)
            b.setChecked(i == 0)
            self.group.addButton(b, i)
            row.addWidget(b)
        self.group.idToggled.connect(lambda _i, on: on and self._draw())
        row.addStretch(1)
        self.body.addLayout(row)
        grid = QHBoxLayout()
        grid.setSpacing(12)
        self.values = Heatmap(theme.diverging, -1, 1)
        self.values.x_title, self.values.y_title = "dimension (first 128 of 768)", "position"
        self.sim = Heatmap(theme.sequential, 0, 1)
        self.sim.x_title, self.sim.y_title = "position", "position"
        self.sim.aspect = 1.0
        self.sim.tip = lambda r, c, v: f"positions {r} and {c}: cosine {v:.2f}"
        self.values.tip = lambda r, c, v: f"position {r}, dimension {c}: {v:.3f}"
        grid.addWidget(card(section("Position vectors"), self.values), 1)
        grid.addWidget(card(section("How similar two positions are (cosine)"), self.sim), 1)
        self.body.addLayout(grid, 1)

    def set_walk(self, walk):
        self.walk = walk
        self._draw()

    def _draw(self):
        w = self.walk
        n = len(w.tokens)
        learned = self.group.checkedId() == 0
        vecs = w.learned_positions(n) if learned else w.sinusoidal_positions(n)
        scale = float(np.percentile(np.abs(vecs[:, :128]), 99)) or 1.0
        self.values.set_data(vecs[:, :128], -scale, scale)
        sim = w.cosine_matrix(vecs)
        self.sim.set_data(np.clip(sim, 0, 1), 0, 1)
        stats = []
        for name, v in (("learned", w.learned_positions(n)), ("sinusoidal", w.sinusoidal_positions(n))):
            s = w.cosine_matrix(v)
            near = np.mean([s[i, i + 1] for i in range(n - 1)])
            far = np.mean([s[i, i + 50] for i in range(n - 50)]) if n > 60 else float("nan")
            stats.append((name, near, far))
        far_txt = lambda f: "" if np.isnan(f) else f", 50 apart {f:.2f}"
        self.set_note(
            f"Average cosine between neighbouring positions: learned {stats[0][1]:.2f}{far_txt(stats[0][2])}; "
            f"sinusoidal {stats[1][1]:.2f}{far_txt(stats[1][2])}. Both give nearby positions similar vectors "
            "(the bright band along the diagonal), so the model can tell 'next to' from 'far from'. The learned "
            "version was trained, not designed, and is limited to the 512 positions seen in training. "
            "This model numbers positions from 2 (0 and 1 are reserved), which is why the first token uses row 2.")


# =================================================================== 5. Attention


class AttentionPage(Page):
    def __init__(self):
        super().__init__(4, "4  Self-attention, one head",
                         "Every token asks a question (query) and every token offers a label (key). "
                         "softmax(Q·K / sqrt(64)) decides how much of each token's value to mix in.")
        ctl = QHBoxLayout()
        ctl.addWidget(label("Layer", "muted", wrap=False))
        self.layer = QSpinBox()
        self.layer.setRange(1, 6)
        ctl.addWidget(self.layer)
        ctl.addSpacing(8)
        ctl.addWidget(label("Head", "muted", wrap=False))
        self.head = QSpinBox()
        self.head.setRange(1, 12)
        ctl.addWidget(self.head)
        ctl.addSpacing(18)
        self.mask_group = QButtonGroup(self)
        for i, name in enumerate(("Encoder mask (sees everything)", "Look-ahead mask (as in a decoder)")):
            b = QRadioButton(name)
            b.setChecked(i == 0)
            self.mask_group.addButton(b, i)
            ctl.addWidget(b)
        ctl.addStretch(1)
        self.body.addLayout(ctl)
        self.layer.valueChanged.connect(self._draw)
        self.head.valueChanged.connect(self._draw)
        self.mask_group.idToggled.connect(lambda _i, on: on and self._draw())

        self.flow = TokenFlow()
        self.flow.clicked.connect(self._pick)
        self.body.addWidget(label("Click a token to make it the query. Shading shows where it looks.", "muted"))
        self.body.addWidget(card(self.flow))
        row = QHBoxLayout()
        row.setSpacing(12)
        self.steps = QTextBrowser()
        self.steps.setMinimumHeight(250)
        self.steps.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.matrix = Heatmap(theme.sequential, 0, 1)
        self.matrix.aspect = 1.0
        self.matrix.setMinimumHeight(280)
        self.matrix.x_title, self.matrix.y_title = "key (looked at)", "query (looking)"
        self.matrix.clicked.connect(lambda r, c: self._pick(r))
        row.addWidget(card(section("The arithmetic for the strongest keys"), self.steps), 3)
        row.addWidget(card(section("Whole attention matrix"), self.matrix), 2)
        self.body.addLayout(row, 1)
        self.query = 0

    def set_walk(self, walk):
        self.walk = walk
        self.query = int(np.where(walk.segment == 2)[0][0])
        tips = [f"{t}" for t in walk.tokens]
        self.matrix.tip = lambda r, c, v: f"{tips[r]} -> {tips[c]}: {v:.3f}"
        self._draw()

    def show_head(self, layer, head):
        self.layer.blockSignals(True)
        self.head.blockSignals(True)
        self.layer.setValue(layer + 1)
        self.head.setValue(head + 1)
        self.layer.blockSignals(False)
        self.head.blockSignals(False)
        if hasattr(self, "walk"):
            self._draw()

    def _pick(self, i):
        self.query = i
        self._draw()

    def _draw(self):
        if not hasattr(self, "walk"):
            return
        w, l, h, q = self.walk, self.layer.value() - 1, self.head.value() - 1, self.query
        causal = self.mask_group.checkedId() == 1
        full = w.look_ahead_attention(l, h) if causal else w.attention(l, h)
        weights = full[q]
        top = float(weights.max()) or 1.0
        colours = [theme.sequential(0.15 + 0.85 * a / top) if a > 0.01 * top else theme.SEGMENT_TINTS[s]
                   for a, s in zip(weights, w.segment)]
        tips = [f"{t}: weight {a:.3f}" for t, a in zip(w.tokens, weights)]
        self.flow.set_tokens(w.tokens, [c.name() if isinstance(c, QColor) else c for c in colours], tips,
                             selected=q)
        self.matrix.set_data(full, 0, max(float(np.percentile(full, 99.5)), 1e-3))
        self.matrix.highlight_row = q
        raw, scaled, soft = w.attention_steps(l, h, q)
        if causal:
            masked = scaled.copy()
            masked[q + 1:] = -1e9
            soft = np.exp(masked - masked.max())
            soft /= soft.sum()
        order = np.argsort(-soft)[:6]
        rows = "".join(
            f"<tr><td>{esc(w.tokens[k])}</td><td align=right>{raw[k]:.1f}</td><td align=right>{scaled[k]:.2f}</td>"
            f"<td align=right><b>{soft[k]:.3f}</b></td></tr>" for k in order)
        self.steps.setHtml(
            f"<p>Query <b>{esc(w.tokens[q])}</b> (token #{q}), layer {l + 1}, head {h + 1}:</p>"
            "<table cellspacing=0 cellpadding=4 width='100%'>"
            "<tr style='color:#6B6E63'><td>key</td><td align=right>q·k</td><td align=right>÷ sqrt(64)</td>"
            "<td align=right>softmax</td></tr>" + rows + "</table>")
        seg = w.segment
        on_evidence = float(weights[seg == 1].sum())
        note = (f"<b>{esc(w.tokens[q])}</b> puts {pct(weights.max())} of its attention on "
                f"<b>{esc(w.tokens[int(weights.argmax())])}</b>"
                + (f" and {pct(on_evidence)} on the source passage in total." if seg[q] == 2 else ".")
                + " Dividing by sqrt(64) keeps the scores small enough that softmax does not put everything on one key.")
        if causal:
            note += (" With the look-ahead mask, each token sees only itself and earlier tokens (the triangle). "
                     "A decoder needs this while generating; this model is an encoder, so the mask changes what it "
                     "would compute and is shown only for comparison.")
        self.set_note(note)


# =================================================================== 6. Multi-head


class HeadsPage(Page):
    open_head = pyqtSignal(int, int)

    def __init__(self):
        super().__init__(5, "5  Multi-head attention",
                         "Each layer runs 12 heads side by side, each with its own Q, K and V projections (768 -> 64). "
                         "Their outputs are concatenated back to 768 numbers.")
        ctl = QHBoxLayout()
        ctl.addWidget(label("Layer", "muted", wrap=False))
        self.layer = QSpinBox()
        self.layer.setRange(1, 6)
        self.layer.valueChanged.connect(self._draw)
        ctl.addWidget(self.layer)
        ctl.addWidget(label("Click a head to open it in the attention view.", "muted", wrap=False))
        ctl.addStretch(1)
        self.body.addLayout(ctl)
        grid = QGridLayout()
        grid.setSpacing(8)
        self.minis = []
        for h in range(12):
            m = Heatmap(theme.sequential, 0, 1)
            m.setFixedSize(112, 112)
            m.aspect = 1.0
            m.clicked.connect(lambda _r, _c, h=h: self.open_head.emit(self.layer.value() - 1, h))
            m.tip = lambda r, c, v, h=h: f"head {h + 1}"
            cap = label(f"head {h + 1}", "muted")
            cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
            box = QVBoxLayout()
            box.setSpacing(2)
            box.addWidget(m, 0, Qt.AlignmentFlag.AlignHCenter)
            box.addWidget(cap)
            grid.addLayout(box, h // 6, h % 6)
            self.minis.append(m)
        grid.setRowStretch(2, 1)
        heads_card = QWidget()
        heads_card.setLayout(grid)
        row = QHBoxLayout()
        row.setSpacing(12)
        row.addWidget(card(section("Attention of every head in this layer"), heads_card), 3)
        self.cross = Heatmap(theme.sequential, 0, 1)
        self.cross.x_title, self.cross.y_title = "head", "layer"
        self.cross.tip = lambda r, c, v: f"layer {r + 1}, head {c + 1}: {v:.0%} of claim attention on the source"
        self.cross.clicked.connect(lambda r, c: self.open_head.emit(r, c))
        self.links = QTextBrowser()
        right = card(section("Which heads compare the claim with the source"), self.cross, self.links)
        row.addWidget(right, 2)
        self.body.addLayout(row, 1)

    def set_walk(self, walk):
        self.walk = walk
        share = walk.cross_attention_share()
        self.share = share
        self.cross.set_data(share, 0, 1)
        l, h = np.unravel_index(np.argmax(share), share.shape)
        self.best = (int(l), int(h))
        self._draw()

    def _draw(self):
        if not hasattr(self, "walk"):
            return
        w, l = self.walk, self.layer.value() - 1
        for h, m in enumerate(self.minis):
            a = w.attention(l, h)
            m.set_data(a, 0, max(float(np.percentile(a, 99.5)), 1e-3))
            m.tip = lambda r, c, v, h=h: f"head {h + 1}: {w.tokens[r]} -> {w.tokens[c]} {v:.3f}"
        bl, bh = self.best
        links = w.top_links(bl, bh)
        rows = "".join(f"<tr><td>{esc(w.tokens[q])}</td><td>&rarr;</td><td>{esc(w.tokens[k])}</td>"
                       f"<td align=right>{a:.2f}</td></tr>" for a, q, k in links)
        self.links.setHtml(f"<p>Strongest claim &rarr; source links of layer {bl + 1}, head {bh + 1}:</p>"
                           f"<table cellpadding=3>{rows}</table>")
        mean_by_layer = self.share.mean(1)
        self.set_note(
            f"The right-hand map shows, for every head, how much of the claim's attention goes to the source passage. "
            f"Layer {bl + 1}, head {bh + 1} looks across the most ({pct(self.share[bl, bh])}). Averaged over heads, "
            f"layers 1 to 6 send {', '.join(pct(x) for x in mean_by_layer)} across. Heads specialise: some track "
            "the next or previous token (a diagonal stripe), some collect on separators like &lt;/s&gt; when they "
            "have nothing to do (a vertical stripe), and some match claim words to source words.")


# =================================================================== 7. Encoder layer


class BlockDiagram(QWidget):
    """The encoder layer as boxes, annotated with the selected token's vector sizes."""

    def __init__(self):
        super().__init__()
        self.stats = None
        self.setMinimumHeight(330)
        self.setMinimumWidth(330)

    def set_stats(self, stats):
        self.stats = stats
        self.update()

    def paintEvent(self, _):
        if not self.stats:
            return
        s = self.stats
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        boxes = [
            ("input x", f"|x| = {s['input_norm']:.1f}", theme.SOFT),
            ("multi-head attention", f"adds a vector of size {s['attn_norm']:.1f}", "#FFF1CC"),
            ("add & LayerNorm", f"|x| = {s['after_attention_norm']:.1f}", theme.SOFT),
            ("feed-forward 768 -> 3072 -> 768", f"GELU: {pct(s['active_share'])} of 3072 units positive", "#E8EFE2"),
            ("add & LayerNorm", f"|x| = {s['output_norm']:.1f}", theme.SOFT),
        ]
        w = min(self.width() - 120, 320)
        x0 = 20
        bh, gap = 46, 18
        f = scaled_font(self.font(), 1.0)
        small = scaled_font(self.font(), 0.9)
        ys = []
        for i, (name, value, colour) in enumerate(boxes):
            y = 6 + i * (bh + gap)
            ys.append(y)
            r = QRectF(x0, y, w, bh)
            p.setPen(QPen(QColor(theme.BORDER), 1))
            p.setBrush(QColor(colour))
            p.drawRoundedRect(r, 7, 7)
            p.setPen(QColor(theme.TEXT))
            f.setBold(True)
            p.setFont(f)
            p.drawText(r.adjusted(10, 4, -10, -bh / 2), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, name)
            p.setFont(small)
            p.setPen(QColor(theme.MUTED))
            p.drawText(r.adjusted(10, bh / 2, -10, -4), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, value)
            if i:
                p.setPen(QPen(QColor(theme.MUTED), 1.4))
                cx = x0 + w / 2
                p.drawLine(int(cx), int(y - gap), int(cx), int(y))
        # Residual arrows: input -> first add, first add -> second add.
        p.setPen(QPen(QColor(theme.GREEN), 1.8))
        for a, b in ((0, 2), (2, 4)):
            xr = x0 + w + 14 + (0 if a == 0 else 26)
            ya, yb = ys[a] + bh / 2, ys[b] + bh / 2
            p.drawLine(int(x0 + w), int(ya), int(xr), int(ya))
            p.drawLine(int(xr), int(ya), int(xr), int(yb))
            p.drawLine(int(xr), int(yb), int(x0 + w), int(yb))
        p.setFont(small)
        p.setPen(QColor(theme.GREEN))
        p.drawText(QRectF(x0 + w + 44, ys[1], 90, 40), Qt.AlignmentFlag.AlignLeft, "skip\nconnections")


class LayerPage(Page):
    def __init__(self):
        super().__init__(6, "6  One encoder layer",
                         "Attention mixes information between tokens; the feed-forward network then transforms each "
                         "token on its own. Each sub-layer is added back to its input and normalised (post-LayerNorm, "
                         "the same order as the lab's EncoderLayer).")
        ctl = QHBoxLayout()
        ctl.addWidget(label("Layer", "muted", wrap=False))
        self.layer = QSpinBox()
        self.layer.setRange(1, 6)
        self.layer.valueChanged.connect(self._draw)
        ctl.addWidget(self.layer)
        ctl.addWidget(label("and click a token:", "muted", wrap=False))
        ctl.addStretch(1)
        self.body.addLayout(ctl)
        self.flow = TokenFlow()
        self.flow.clicked.connect(self._pick)
        self.body.addWidget(card(self.flow))
        row = QHBoxLayout()
        row.setSpacing(12)
        self.diagram = BlockDiagram()
        row.addWidget(card(section("Inside the layer, for the selected token"), self.diagram), 1)
        self.strips = VectorStrip(label_width=150)
        row.addWidget(card(section("The token's vector through the layer"), self.strips,
                           legend([("negative", theme.RED), ("positive", theme.GREEN)])), 1)
        self.body.addLayout(row, 1)
        self.position = 0

    def set_walk(self, walk):
        self.walk = walk
        self.position = int(np.where(walk.segment == 2)[0][0])
        self.flow.set_tokens(walk.tokens, token_colours(walk), token_tips(walk), selected=self.position)
        self._draw()

    def _pick(self, i):
        self.position = i
        self.flow.selected = i
        self.flow.update()
        self._draw()

    def _draw(self):
        if not hasattr(self, "walk"):
            return
        w, l, i = self.walk, self.layer.value() - 1, self.position
        s = w.layer_stats(l, i)
        self.diagram.set_stats(s)
        L = w.trace.layers[l]
        self.strips.set_rows([
            ("input", w.layer_input(l)[i]),
            ("+ attention", L["attn_out"][i]),
            ("LayerNorm", L["after_attention"][i]),
            ("+ feed-forward", L["ffn_out"][i]),
            ("LayerNorm = output", L["output"][i]),
        ], scale=3.0)
        self.set_note(
            f"In layer {l + 1}, <b>{esc(w.tokens[i])}</b> leaves with cosine {s['cos_in_out']:.2f} to how it came in: "
            "the skip connections keep most of the token and each layer edits it. "
            f"Only {pct(s['active_share'])} of the 3,072 feed-forward units are positive for this token. This model "
            "uses GELU, a smooth ReLU that lets small negative values through, where the lab used ReLU.")


# =================================================================== 8. Stack


class StackPage(Page):
    def __init__(self):
        super().__init__(7, "7  Six layers deep",
                         "The same block is repeated six times with different weights. "
                         "Watch the first token, <s>, gather the evidence for the decision.")
        self.chart = LineChart()
        self.change = Heatmap(theme.sequential, 0, 1)
        self.change.x_title, self.change.y_title = "token", "layer"
        self.change.setMinimumHeight(150)
        self.body.addWidget(card(section("If the classifier read <s> after each layer"), self.chart), 3)
        self.body.addWidget(card(section("How much each layer changed each token (1 - cosine)"), self.change), 2)

    def set_walk(self, walk):
        self.walk = walk
        r = walk.early_readout()
        labels = walk.model.labels
        idx = {n: labels.index(n) for n in ("entailment", "neutral", "contradiction")}
        self.chart.set_series([("entailment", r[:, idx["entailment"]], theme.GREEN, False),
                               ("neutral", r[:, idx["neutral"]], theme.AMBER, True),
                               ("contradiction", r[:, idx["contradiction"]], theme.RED, False)],
                              ["embeddings"] + [f"layer {i}" for i in range(1, walk.n_layers + 1)])
        ch = walk.layer_change()
        self.change.set_data(ch, 0, max(float(np.percentile(ch, 99)), 1e-3))
        toks = walk.tokens
        self.change.tip = lambda l, t, v: f"layer {l + 1}, {toks[t]}: changed {v:.2f}"
        final = r[-1]
        win = int(final.argmax())
        first = next((i for i in range(len(r)) if r[i].argmax() == win and r[i].max() > 0.5), len(r) - 1)
        where = "after the embeddings" if first == 0 else f"after layer {first}"
        self.set_note(
            f"The classifier was trained to read only the last layer, so earlier points show when the answer becomes "
            f"readable, not a gradual opinion. Here <b>{labels[win]}</b> first passes 50% {where}. Tokens change most in "
            f"the layers where the bottom map is brightest.")


# =================================================================== 9. Verdict


class VerdictPage(Page):
    def __init__(self):
        super().__init__(8, "8  From vectors to a verdict",
                         "A small head turns the final <s> vector into three scores. The claim is then judged "
                         "against every passage retrieved for it, and a rule turns the best scores into a verdict.")
        self.next.hide()
        self.strips = VectorStrip(label_width=170)
        self.logits = QTextBrowser()
        self.logits.setMaximumHeight(110)
        self.bars = Bars(label_width=110)
        top = QHBoxLayout()
        top.setSpacing(12)
        top.addWidget(card(section("The head: dense + tanh, then 768 -> 3"), self.strips, self.logits), 3)
        top.addWidget(card(section("softmax"), self.bars), 2)
        self.body.addLayout(top)
        self.chunks = PairBars()
        self.rule = label("")
        self.body.addWidget(card(section("The same claim against every passage retrieved for it"),
                                 self.chunks, self.rule))
        self.body.addStretch(1)

    def set_walk(self, walk, claim=None, settings=None, traced=None):
        t = walk.trace
        self.strips.set_rows([("<s> after layer 6", t.cls), ("tanh(dense(<s>))", t.pooled)])
        labels = walk.model.labels
        self.logits.setHtml("<p>logits: " + ", ".join(f"{n} <b>{v:.2f}</b>" for n, v in zip(labels, t.logits))
                            + "</p><p style='color:#6B6E63'>softmax turns them into probabilities that add up to 1.</p>")
        colour = {"entailment": theme.GREEN, "neutral": theme.AMBER, "contradiction": theme.RED}
        self.bars.set_items([(n, p, colour[n], pct(p)) for n, p in zip(labels, t.probs)])
        if claim is None or settings is None:
            return
        self.chunks.set_rows([(f"passage {i + 1}" + (" (traced)" if i == traced else ""), p[0], p[2])
                              for i, p in enumerate(claim.probs)])
        ts, tc = settings["support_threshold"], settings["contradiction_threshold"]
        self.rule.setText(
            f"<p>Rule: <b>supported</b> if the best entailment is at least {pct(ts)}; otherwise <b>contradicted</b> "
            f"if the best contradiction is at least {pct(tc)}; otherwise <b>not mentioned</b>. Both thresholds were "
            f"tuned on RAGTruth's training split.</p><p>Best entailment {pct(claim.support)}, best contradiction "
            f"{pct(claim.contradiction)} &rarr; {chip(claim.verdict)}</p>")
        self.set_note(
            "The head was fine-tuned on MNLI and SNLI, sentence pairs written by crowd workers, and not on AI "
            "summaries. That is why the thresholds matter, and why the README reports how often the verdicts are "
            "right on real LLM output.")
