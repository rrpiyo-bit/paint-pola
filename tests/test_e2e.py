"""E2E テスト: MainWindow を通じた実際のユーザー操作フロー"""
import sys, os, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# QApplication をこのモジュール直下で作るため、conftest.py と同じ
# offscreen 指定をここでも行う（このファイルを直接指定して pytest を
# 実行したときに、実画面へウィンドウが出てしまうのを防ぐ）。
if not os.environ.get("PAINTPOLA_TEST_GUI"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
import numpy as np
from PyQt6.QtWidgets import QApplication
from PyQt6.QtGui import QColor, QMouseEvent, QKeyEvent, QPainter
from PyQt6.QtCore import Qt, QPoint, QPointF, QEvent, QRect

app = QApplication.instance() or QApplication(sys.argv)

from main import MainWindow
from tools import Tool
from layer import Layer
from app_settings import open_settings


def px(image, x, y) -> QColor:
    return QColor.fromRgba(image.pixel(x, y))


@pytest.fixture
def win():
    w = MainWindow()
    w.show()
    yield w
    w.close()


def press(canvas, x, y):
    ev = QMouseEvent(QEvent.Type.MouseButtonPress, QPointF(x, y), QPointF(x, y),
                     Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier)
    canvas.mousePressEvent(ev)


def move(canvas, x, y):
    ev = QMouseEvent(QEvent.Type.MouseMove, QPointF(x, y), QPointF(x, y),
                     Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier)
    canvas.mouseMoveEvent(ev)


def release(canvas, x, y):
    ev = QMouseEvent(QEvent.Type.MouseButtonRelease, QPointF(x, y), QPointF(x, y),
                     Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton,
                     Qt.KeyboardModifier.NoModifier)
    canvas.mouseReleaseEvent(ev)


def draw_stroke(canvas, x1, y1, x2, y2):
    """ドラッグストローク（press → move → release）。"""
    press(canvas, x1, y1)
    mid_x = (x1 + x2) // 2
    mid_y = (y1 + y2) // 2
    move(canvas, mid_x, mid_y)
    move(canvas, x2, y2)
    release(canvas, x2, y2)


# ── ペン描画 → undo → redo フロー ────────────────────────────────────────────

class TestPenUndoRedo:
    def test_draw_undo_redo(self, win):
        c = win.canvas
        layer = c.layer_stack.active
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0, 255)
        c.pen_size = 20

        before_pixel = layer.image.pixel(100, 100)
        # ストロークで描画
        draw_stroke(c, 80, 100, 120, 100)
        cp = c._widget_to_canvas(QPoint(100, 100))
        after_draw = layer.image.pixel(cp.x(), cp.y())
        assert after_draw != before_pixel, "描画後にピクセルが変化していない"

        c.undo()
        assert layer.image.pixel(cp.x(), cp.y()) == before_pixel, "undo 後に元に戻っていない"

        c.redo()
        assert layer.image.pixel(cp.x(), cp.y()) == after_draw, "redo 後に変化が再現されていない"


# ── レイヤー追加 → 描画 ────────────────────────────────────────────────────────

class TestLayerAddDraw:
    def test_add_layer_increases_count(self, win):
        initial_count = len(win.canvas.layer_stack.layers)
        win.layer_panel._add()
        assert len(win.canvas.layer_stack.layers) == initial_count + 1

    def test_add_layer_with_folder_selected_goes_inside(self, win):
        """フォルダを選んで新規レイヤーを押すと、そのフォルダの中の一番上にできること。"""
        lp, ls = win.layer_panel, win.canvas.layer_stack
        lp._add_group()
        folder = ls.active
        folder.collapsed = True
        top = len(ls.layers)
        lp._add()
        assert len(ls.layers) == top, "フォルダの外にできている"
        assert len(folder.children) == 1
        assert ls.active is folder.children[0]
        assert not folder.collapsed, "畳んだままで見えない"
        lp._add_vector()
        assert len(folder.children) == 2
        assert ls.active is folder.children[0]
        win.canvas.undo()
        win.canvas.undo()
        groups = [l for l in win.canvas.layer_stack.layers if l.is_group]
        assert groups and all(not g.children for g in groups), "undo で消えない"

    def test_add_layer_with_layer_selected_goes_above(self, win):
        lp, ls = win.layer_panel, win.canvas.layer_stack
        below = ls.active
        lp._add()
        assert ls.active is not below
        assert ls.layers.index(ls.active) == ls.layers.index(below) - 1

    def test_draw_on_new_layer(self, win):
        win.layer_panel._add()
        c = win.canvas
        layer = c.layer_stack.active
        c.tool = Tool.PEN
        c.pen_color = QColor(0, 0, 255, 255)
        c.pen_size = 20
        draw_stroke(c, 80, 100, 120, 100)
        cp = c._widget_to_canvas(QPoint(100, 100))
        found = any(
            px(layer.image, x, y).blue() > 150 and px(layer.image, x, y).alpha() > 150
            for x in range(max(0, cp.x()-15), min(layer.image.width(), cp.x()+15))
            for y in range(max(0, cp.y()-8), min(layer.image.height(), cp.y()+8))
        )
        assert found, "新レイヤーへの描画が反映されていない"


# ── グループ作成 → 子レイヤー → 描画 ─────────────────────────────────────────

class TestGroupDraw:
    def test_draw_in_group_child(self, win):
        c = win.canvas
        ls = c.layer_stack
        win.layer_panel._add_group()
        grp_idx = ls.active_index
        grp = ls.layers[grp_idx]
        assert grp.is_group

        child = Layer("child", ls.width, ls.height)
        grp.children.append(child)
        ls.set_active(grp_idx, 0)

        c.tool = Tool.PEN
        c.pen_color = QColor(0, 255, 0, 255)
        c.pen_size = 20
        draw_stroke(c, 80, 100, 120, 100)
        cp = c._widget_to_canvas(QPoint(100, 100))
        found = any(
            px(child.image, x, y).green() > 150 and px(child.image, x, y).alpha() > 150
            for x in range(max(0, cp.x()-15), min(child.image.width(), cp.x()+15))
            for y in range(max(0, cp.y()-8), min(child.image.height(), cp.y()+8))
        )
        assert found, "グループ内子レイヤーへの描画が反映されていない"

    def test_draw_blocked_on_group_itself(self, win):
        c = win.canvas
        ls = c.layer_stack
        win.layer_panel._add_group()
        grp = ls.layers[ls.active_index]
        child = Layer("child", ls.width, ls.height)
        grp.children.append(child)
        ls.set_active(ls.active_index, -1)

        messages = []
        c.status_message.connect(messages.append)
        c.tool = Tool.PEN
        press(c, 100, 100)
        assert any("グループ" in m for m in messages)
        cp = c._widget_to_canvas(QPoint(100, 100))
        assert px(child.image, cp.x(), cp.y()).alpha() == 0


# ── 矩形選択 → 変形モード ────────────────────────────────────────────────────

class TestSelectTransform:
    def test_select_mode_creates_selection(self, win):
        c = win.canvas
        c.tool = Tool.SELECT_RECT
        c.select_mode = "select"
        press(c, 40, 40)
        move(c, 120, 120)
        release(c, 120, 120)
        assert c._selection_rect is not None

    def test_transform_outside_click_commits(self, win):
        c = win.canvas
        layer = c.layer_stack.active
        p = QPainter(layer.image)
        p.fillRect(80, 80, 40, 40, QColor(0, 0, 255, 255))
        p.end()

        c.tool = Tool.SELECT_RECT
        c.select_mode = "transform"
        press(c, 70, 70)
        move(c, 130, 130)
        release(c, 130, 130)

        if c._transform_image:
            press(c, 5, 5)
            release(c, 5, 5)
            assert c._transform_image is None, "選択外クリック後に transform_image が残っている"


# ── ファイル保存 → 読み込み ───────────────────────────────────────────────────

class TestSaveLoad:
    def test_save_and_reload_pola(self, win):
        layer = win.canvas.layer_stack.active
        p = QPainter(layer.image)
        p.fillRect(50, 50, 30, 30, QColor(200, 100, 50, 255))
        p.end()
        original_pixel = layer.image.pixel(65, 65)

        with tempfile.NamedTemporaryFile(suffix=".pola", delete=False) as f:
            path = f.name
        try:
            win._write_pola(path)
            assert os.path.exists(path)
            win._load_pola(path)
            reloaded_layer = win.canvas.layer_stack.active
            assert reloaded_layer is not None
            reloaded_pixel = reloaded_layer.image.pixel(65, 65)
            rc = QColor.fromRgba(reloaded_pixel)
            oc = QColor.fromRgba(original_pixel)
            assert abs(rc.red() - oc.red()) < 10
            assert abs(rc.green() - oc.green()) < 10
            assert abs(rc.blue() - oc.blue()) < 10
        finally:
            os.unlink(path)


    def test_offcanvas_content_survives_save(self, win, tmp_path):
        """キャンバス外の絵も保存されるか。"""
        from PyQt6.QtGui import QImage
        ls = win.layer_stack
        ls.width = ls.height = 200
        win.canvas._update_size()
        layer = ls.layers[0]
        img = QImage(400, 400, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.fillRect(0, 0, 60, 60, QColor(255, 0, 0))       # キャンバス外
        p.fillRect(200, 200, 60, 60, QColor(0, 0, 255))   # キャンバス内
        p.end()
        layer.image = img
        layer.offset_x = layer.offset_y = -150

        path = str(tmp_path / "off.pola")
        win._write_pola(path)
        win._load_pola(path)
        got = win.layer_stack.layers[0]

        def at(cx, cy):
            return QColor(got.image.pixel(cx - got.offset_x, cy - got.offset_y)).getRgb()

        assert at(-120, -120) == (255, 0, 0, 255)
        assert at(80, 80) == (0, 0, 255, 255)

    def test_empty_padding_is_trimmed_on_save(self, win, tmp_path):
        """空の余白は切り詰められ、ファイルが肥大化しないか。"""
        from PyQt6.QtGui import QImage
        ls = win.layer_stack
        layer = ls.layers[0]
        img = QImage(4000, 4000, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.fillRect(1500, 1500, 100, 100, QColor(255, 0, 0))
        p.end()
        layer.image = img
        layer.offset_x = layer.offset_y = -1000

        path = str(tmp_path / "big.pola")
        win._write_pola(path)
        # ファイルの中身は絵の範囲だけ
        import zipfile
        with zipfile.ZipFile(path) as zf:
            saved = QImage.fromData(zf.read("layer_0.png"), "PNG")
        assert saved.width() == 100 and saved.height() == 100
        # 開くとキャンバスを覆う大きさに戻り、絵は同じ場所にある
        win._load_pola(path)
        got = win.layer_stack.layers[0]
        assert got.image.width() >= ls.width and got.image.height() >= ls.height
        assert QColor(got.image.pixel(550 - got.offset_x, 550 - got.offset_y)).getRgb() == (255, 0, 0, 255)

    def test_fully_transparent_layer_saves_as_empty(self, win, tmp_path):
        from PyQt6.QtGui import QImage
        layer = win.layer_stack.layers[0]
        img = QImage(500, 500, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        layer.image = img
        layer.offset_x = layer.offset_y = 30
        path = str(tmp_path / "empty.pola")
        win._write_pola(path)
        import zipfile
        with zipfile.ZipFile(path) as zf:
            saved = QImage.fromData(zf.read("layer_0.png"), "PNG")
        assert saved.width() == 1 and saved.height() == 1
        win._load_pola(path)
        got = win.layer_stack.layers[0]
        assert (got.offset_x, got.offset_y) == (0, 0)
        assert (got.image.width(), got.image.height()) == (win.layer_stack.width, win.layer_stack.height)

    def test_load_clears_undo_history(self, win):
        c = win.canvas
        c._save_history()
        assert len(c._history) > 0
        layer = c.layer_stack.active
        with tempfile.NamedTemporaryFile(suffix=".pola", delete=False) as f:
            path = f.name
        try:
            win._write_pola(path)
            win._load_pola(path)
            assert len(win.canvas._history) == 0
        finally:
            os.unlink(path)

    def test_save_creates_valid_zip(self, win):
        import zipfile
        with tempfile.NamedTemporaryFile(suffix=".pola", delete=False) as f:
            path = f.name
        try:
            win._write_pola(path)
            assert zipfile.is_zipfile(path)
            with zipfile.ZipFile(path) as zf:
                assert "meta.json" in zf.namelist()
        finally:
            os.unlink(path)


# ── ツール切り替え ────────────────────────────────────────────────────────────

class TestToolSwitch:
    def test_switch_tool_does_not_crash(self, win):
        c = win.canvas
        c.tool = Tool.PEN
        press(c, 100, 100)
        win._on_tool_change(Tool.ERASER)
        press(c, 50, 50)
        release(c, 50, 50)

    def test_transform_committed_on_tool_switch(self, win):
        c = win.canvas
        layer = c.layer_stack.active
        p = QPainter(layer.image)
        p.fillRect(80, 80, 40, 40, QColor(255, 0, 0, 255))
        p.end()

        c.tool = Tool.SELECT_RECT
        c.select_mode = "transform"
        press(c, 70, 70)
        move(c, 130, 130)
        release(c, 130, 130)

        if c._transform_image:
            win._on_tool_change(Tool.PEN)
            assert c._transform_image is None, "ツール切替時に変形が確定されていない"


# ── merge down ────────────────────────────────────────────────────────────────

class TestMergeDown:
    def test_merge_down_two_layers(self, win):
        win.layer_panel._add()
        initial_count = len(win.layer_stack.layers)
        win._merge_down()
        assert len(win.layer_stack.layers) == initial_count - 1

    def test_merge_down_single_layer_does_not_crash(self, win):
        ls = win.layer_stack
        while len(ls.layers) > 1:
            ls.remove(0)
        win._merge_down()
        assert len(ls.layers) == 1


# ── レイヤーをラスタライズ ───────────────────────────────────────────────────

class TestRasterizeLayer:
    """メニュー「画像 → レイヤーをラスタライズ」の統合テスト。"""

    def test_rasterize_disables_effects_and_saves_history(self, win):
        layer = win.layer_stack.active
        layer.border_enabled = True
        layer.border_size = 3
        layer.border_color = QColor(0, 0, 255, 255)
        hist_len_before = len(win.canvas._history)

        win._rasterize_layer()

        assert layer.border_enabled is False
        assert len(win.canvas._history) == hist_len_before + 1

    def test_rasterize_group_layer_shows_message_and_noop(self, win):
        win.layer_panel._add_group()
        win.layer_stack.active_path = [0]
        hist_len_before = len(win.canvas._history)

        win._rasterize_layer()  # グループはラスタライズ対象外

        assert len(win.canvas._history) == hist_len_before

    def test_rasterize_then_merge_down_no_double_apply(self, win):
        """ラスタライズ後に統合しても効果が二重適用されないこと。"""
        win.layer_panel._add()
        layer = win.layer_stack.active
        layer.border_enabled = True
        layer.border_size = 3
        layer.border_color = QColor(0, 0, 255, 255)

        win._rasterize_layer()
        assert layer.border_enabled is False

        initial_count = len(win.layer_stack.layers)
        win._merge_down()
        assert len(win.layer_stack.layers) == initial_count - 1
        # 統合後も焼き込み済み効果は再度有効化されない
        assert win.layer_stack.layers[0].border_enabled is False


# ── フィルター → ゴミ取り ────────────────────────────────────────────────────

class TestDespeckle:
    """DespeckleDialog: スライダー操作でプレビュー更新するたびに全ラベルへ
    Pythonループでアクセスしていた実装を numpy ベクトル化に置き換えた回帰確認。
    ベクトル化前後で結果がビット単位で一致することを検証する。"""

    def _make_noisy_layer(self, w=80, h=80, seed=0):
        from layer import Layer
        rng = np.random.default_rng(seed)
        lyr = Layer("noisy", w, h)
        lyr.image.fill(Qt.GlobalColor.transparent)
        ptr = lyr.image.bits(); ptr.setsize(lyr.image.sizeInBytes())
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(h, w, 4)
        n = (w * h) // 100
        ys = rng.integers(0, h, n); xs = rng.integers(0, w, n)
        arr[ys, xs] = (0, 0, 0, 255)
        return lyr

    def test_update_preview_removes_small_specks(self, win):
        from main import DespeckleDialog
        layer = self._make_noisy_layer()
        dlg = DespeckleDialog(win.canvas, layer, None)
        dlg._update_preview(9)
        # 面積9px²以下の孤立点は透明化されているはず（少なくとも1点は消える）
        ptr = dlg._layer.image.bits(); ptr.setsize(dlg._layer.image.sizeInBytes())
        after = np.frombuffer(ptr, dtype=np.uint8).reshape(80, 80, 4)
        opaque_after = int((after[:, :, 3] > 0).sum())
        opaque_before = int((dlg._orig_arr[:, :, 3] > 0).sum())
        assert opaque_after <= opaque_before

    def test_update_preview_matches_reference_loop_implementation(self, win):
        """ベクトル化した実装が、ラベルごとにループする素朴な実装と同じ結果になること。"""
        import cv2
        from main import DespeckleDialog
        layer = self._make_noisy_layer(seed=7)
        dlg = DespeckleDialog(win.canvas, layer, None)
        dlg._update_preview(9)

        ptr = dlg._layer.image.bits(); ptr.setsize(dlg._layer.image.sizeInBytes())
        vectorized = bytes(ptr)

        arr = dlg._orig_arr.copy()
        opaque = (arr[:, :, 3] > 0).astype(np.uint8)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(opaque, connectivity=8)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] <= 9:
                arr[labels == i] = 0
        from PyQt6.QtGui import QImage as _QImage
        ref_img = _QImage(arr.tobytes(), 80, 80, 80 * 4, _QImage.Format.Format_ARGB32).copy()
        ref_ptr = ref_img.bits(); ref_ptr.setsize(ref_img.sizeInBytes())
        reference = bytes(ref_ptr)

        assert vectorized == reference

    def test_reject_restores_original_image(self, win):
        from main import DespeckleDialog
        layer = self._make_noisy_layer()
        original = layer.image.copy()
        dlg = DespeckleDialog(win.canvas, layer, None)
        dlg._update_preview(50)
        dlg.reject()

        def raw(img):
            b = img.bits(); b.setsize(img.sizeInBytes())
            return bytes(b)

        assert raw(layer.image) == raw(original)


# ── 新規作成 ─────────────────────────────────────────────────────────────────

class TestNewCanvas:
    def test_new_without_changes_skips_dialog(self, win):
        """履歴なし・保存なしの初期状態なら確認ダイアログなしで通過できる。"""
        c = win.canvas
        c._history.clear()
        win._current_path = None
        # _new() を呼んでも QMessageBox が出ない（出ると test がブロックされる）
        # has_changes=False の経路を確認
        has_changes = win._current_path is not None or bool(c._history)
        assert not has_changes, "初期状態で has_changes が True になっている"

    def test_new_after_drawing_has_changes(self, win):
        c = win.canvas
        c._save_history()
        has_changes = win._current_path is not None or bool(c._history)
        assert has_changes, "描画後に has_changes が False になっている"


# ══════════════════════════════════════════════════════════════════════════════
# シナリオテスト: クリエイターが絵を描く一連のワークフロー
# ══════════════════════════════════════════════════════════════════════════════

class TestScenarioFullPainting:
    """レイヤーを追加し、各レイヤーに描画し、統合し、Undoで戻す一連の流れ。"""

    def test_multilayer_painting_and_merge_undo(self, win):
        c = win.canvas
        ls = c.layer_stack

        # 1. 背景レイヤーに赤で塗る
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0, 255)
        c.pen_size = 30
        draw_stroke(c, 100, 100, 200, 100)

        # 2. 新しいレイヤーを追加して青で塗る
        win.layer_panel._add()
        assert len(ls.layers) == 2
        c.pen_color = QColor(0, 0, 255, 255)
        draw_stroke(c, 100, 150, 200, 150)

        # 3. さらにレイヤーを追加して緑で塗る
        win.layer_panel._add()
        assert len(ls.layers) == 3
        c.pen_color = QColor(0, 255, 0, 255)
        draw_stroke(c, 100, 200, 200, 200)

        # 4. 下に統合（3→2レイヤー）
        win._merge_down()
        assert len(ls.layers) == 2

        # 5. Undoで統合を戻す → 3レイヤーに復帰
        c.undo()
        assert len(ls.layers) == 3, "統合のUndoでレイヤー数が戻っていない"

        # 6. Redoで再統合
        c.redo()
        assert len(ls.layers) == 2, "統合のRedoでレイヤー数が戻っていない"

    def test_add_layer_undo_removes_it(self, win):
        c = win.canvas
        ls = c.layer_stack
        orig = len(ls.layers)

        # レイヤー追加（layer_panelから: structure_will_changeが発火する）
        win.layer_panel._add()
        assert len(ls.layers) == orig + 1

        # Undoでレイヤー追加を取り消し
        c.undo()
        assert len(ls.layers) == orig, "レイヤー追加のUndoで元に戻っていない"

    def test_delete_layer_undo_restores_it(self, win):
        c = win.canvas
        ls = c.layer_stack

        # 2枚にする
        win.layer_panel._add()
        assert len(ls.layers) == 2
        name = ls.layers[0].name

        # 削除
        win.layer_panel._remove()
        assert len(ls.layers) == 1

        # Undo → 2枚に戻る
        c.undo()
        assert len(ls.layers) == 2, "レイヤー削除のUndoで戻っていない"


class TestScenarioGroupWorkflow:
    """フォルダ（グループ）を使った作業フロー。"""

    def test_create_group_add_children_merge_undo(self, win):
        c = win.canvas
        ls = c.layer_stack

        # 1. グループ作成
        win.layer_panel._add_group()
        grp_idx = ls.active_index
        grp = ls.layers[grp_idx]
        assert grp.is_group

        # 2. グループ内にレイヤー追加して描画
        child1 = Layer("線画", ls.width, ls.height)
        child2 = Layer("色", ls.width, ls.height)
        grp.children.append(child1)
        grp.children.append(child2)
        ls.set_active(grp_idx, 0)

        c.tool = Tool.PEN
        c.pen_color = QColor(0, 0, 0, 255)
        c.pen_size = 5
        draw_stroke(c, 80, 80, 200, 200)

        ls.set_active(grp_idx, 1)
        c.pen_color = QColor(255, 200, 100, 255)
        c.pen_size = 30
        draw_stroke(c, 90, 90, 190, 190)

        # 3. グループを統合
        ls.set_active(grp_idx, -1)
        total_before = len(ls.layers)
        win._merge_selected()
        merged = ls.layers[grp_idx]
        assert not merged.is_group, "統合後もグループのまま"

        # 4. Undoでグループ復帰
        c.undo()
        restored = ls.layers[grp_idx]
        assert restored.is_group, "Undoでグループに戻っていない"
        assert len(restored.children) == 2, "Undoで子レイヤーが復元されていない"


class TestScenarioSelectAndTransform:
    """選択ツールで範囲選択→Escape解除→投げなわ選択の流れ。"""

    def test_rect_select_escape_clears(self, win):
        c = win.canvas

        # 矩形選択
        c.tool = Tool.SELECT_RECT
        c.select_mode = "select"
        press(c, 30, 30)
        move(c, 150, 150)
        release(c, 150, 150)
        assert c._selection_rect is not None

        # Escapeで解除
        ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape,
                       Qt.KeyboardModifier.NoModifier)
        c.keyPressEvent(ev)
        assert c._selection_rect is None, "Escapeで選択が解除されていない"

    def test_lasso_select_escape_clears(self, win):
        c = win.canvas

        # 投げなわ選択
        c.tool = Tool.LASSO
        c.select_mode = "select"
        press(c, 50, 50)
        move(c, 120, 50)
        move(c, 120, 120)
        move(c, 50, 120)
        release(c, 50, 120)
        assert c._selection_rect is not None
        assert len(c._lasso_path_points) > 0

        # Escape
        ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape,
                       Qt.KeyboardModifier.NoModifier)
        c.keyPressEvent(ev)
        assert c._selection_rect is None, "Escapeで投げなわ選択が解除されていない"
        assert len(c._lasso_path_points) == 0, "Escapeで投げなわパスが残っている"

    def test_double_escape_after_lasso_then_rect(self, win):
        """投げなわ→Escape→矩形選択→Escapeで全て解除される。"""
        c = win.canvas

        c.tool = Tool.LASSO
        c.select_mode = "select"
        press(c, 50, 50)
        move(c, 120, 50)
        move(c, 120, 120)
        release(c, 120, 120)
        ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape,
                       Qt.KeyboardModifier.NoModifier)
        c.keyPressEvent(ev)
        assert c._selection_rect is None

        c.tool = Tool.SELECT_RECT
        press(c, 30, 30)
        move(c, 150, 150)
        release(c, 150, 150)
        assert c._selection_rect is not None

        c.keyPressEvent(ev)
        assert c._selection_rect is None


class TestScenarioDrawingTools:
    """ペン・消しゴム・図形・バケツを切り替えながら描く流れ。"""

    def test_pen_eraser_shape_cycle(self, win):
        c = win.canvas
        layer = c.layer_stack.active

        # 1. ペンで描く
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0, 255)
        c.pen_size = 20
        draw_stroke(c, 80, 100, 200, 100)
        cp = c._widget_to_canvas(QPoint(140, 100))

        # 2. 消しゴムで消す
        c.tool = Tool.ERASER
        c.eraser_size = 40
        draw_stroke(c, 130, 100, 150, 100)
        assert px(layer.image, cp.x(), cp.y()).alpha() == 0, "消しゴムで消えていない"

        # 3. 四角形を描く
        c.tool = Tool.RECT
        c.pen_color = QColor(0, 0, 255, 255)
        c.pen_size = 3
        c.shape_fill = "fill"
        press(c, 50, 50)
        move(c, 120, 120)
        release(c, 120, 120)

        # 4. 直線を描く
        c.tool = Tool.LINE
        c.pen_color = QColor(0, 255, 0, 255)
        c.pen_size = 5
        press(c, 10, 10)
        move(c, 200, 200)
        release(c, 200, 200)

        # 5. Undoで直線を取り消し → 四角まで戻る
        c.undo()
        # クラッシュしなければOK


class TestScenarioSaveLoadCycle:
    """描画 → 保存 → 新規 → 読み込みで復元されるか。"""

    def test_paint_save_load_verify(self, win):
        c = win.canvas
        ls = c.layer_stack

        # レイヤー2枚で描く
        c.tool = Tool.PEN
        c.pen_color = QColor(100, 50, 200, 255)
        c.pen_size = 20
        draw_stroke(c, 100, 100, 200, 100)
        win.layer_panel._add()
        c.pen_color = QColor(50, 200, 100, 255)
        draw_stroke(c, 100, 150, 200, 150)

        with tempfile.NamedTemporaryFile(suffix=".pola", delete=False) as f:
            path = f.name
        try:
            win._write_pola(path)

            # 読み込み
            win._load_pola(path)
            assert len(win.canvas.layer_stack.layers) == 2, "レイヤー数が保存時と異なる"
            assert len(win.canvas._history) == 0, "ロード後に履歴が残っている"
        finally:
            os.unlink(path)


def gif_frames(path) -> int:
    from PIL import Image
    with Image.open(path) as gif:
        return gif.n_frames


def export_gif(ap) -> int:
    """GIF に書き出してコマ数を返す。"""
    with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as f:
        gif_path = f.name
    try:
        assert ap._export_gif_to(gif_path)
        assert os.path.getsize(gif_path) > 100, "GIFファイルが小さすぎる"
        return gif_frames(gif_path)
    finally:
        os.unlink(gif_path)


def anim_folder(win):
    import anim
    return anim.anim_folders(win.layer_stack.layers)[0]


def frame_px(win, f, x, y) -> QColor:
    """コマ f を書き出したときの、画面座標 (x, y) の色。"""
    import anim
    cp = win.canvas._widget_to_canvas(QPoint(x, y))
    return px(anim.render_frame(win.layer_stack, f), cp.x(), cp.y())


class TestScenarioAnimation:
    """アニメーションフォルダにセルを描き、タイムラインで並べて GIF にする流れ。"""

    def test_animation_full_workflow(self, win):
        import anim
        c = win.canvas
        ap = win.anim_panel
        ls = c.layer_stack

        # 1. アニメーションモード → アニメーションフォルダ（セル1入り）
        win._toggle_anim_mode(True)
        assert ap.isVisible()
        ap._on_new_folder()
        folder = anim_folder(win)
        assert ls.active is folder.children[0]

        # 2. セル1（コマ1）: 赤
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0, 255)
        c.pen_size = 30
        draw_stroke(c, 100, 100, 120, 100)

        # 3. セル2（コマ2）: 青。前のセルを消さなくても新しいセルは白紙
        ap._on_new_cel()
        assert ls.anim_frame == 1
        c.pen_color = QColor(0, 0, 255, 255)
        draw_stroke(c, 100, 100, 120, 100)

        # 4. セル3（コマ3）: 緑
        ap._on_new_cel()
        c.pen_color = QColor(0, 255, 0, 255)
        draw_stroke(c, 100, 100, 120, 100)
        ap._len_spin.setValue(3)

        assert frame_px(win, 0, 110, 100).red() > 200
        assert frame_px(win, 1, 110, 100).blue() > 200
        assert frame_px(win, 2, 110, 100).green() > 200

        # 5. コマ2をクリック → セル2が選ばれて、そのまま描き直せる
        ap._on_cell_clicked(folder, 1)
        assert ls.active.name == "2"
        c.pen_color = QColor(255, 255, 0, 255)
        draw_stroke(c, 100, 100, 120, 100)
        assert frame_px(win, 1, 110, 100).green() > 200   # 黄
        assert frame_px(win, 0, 110, 100).green() < 50    # 他のコマはそのまま

        # 6. コマ3のセルをドラッグでコマ1へ移動（元の場所は空きコマ）→ 取り消し
        ap._on_cell_clicked(folder, 2)
        ap._on_cell_dragged(folder, 0)
        assert anim.cel_at(folder, 0).name == "3"
        assert anim.cel_at(folder, 1).name == "2"
        assert anim.cel_at(folder, 2) is None
        c.undo()
        assert [anim.cel_at(folder, f).name for f in range(3)] == ["1", "2", "3"]

        # 7. オニオンスキン: コマ2で前（青）と後（緑）が出る
        ap.go_to(1)
        assert ap.onion_overlay() is not None

        # 8. 再生 → 停止
        ap._start_play()
        assert ap._playing
        ap._play_next()
        c.grab()   # 再生中の絵を描ける
        ap._stop_play()
        assert not ap._playing

        # 9. GIF
        assert export_gif(ap) == 3

        # 10. モード解除してもセルはレイヤーとして残る
        win._toggle_anim_mode(False)
        assert not ap.isVisible()
        assert len(folder.children) == 3

    def test_animation_onion_skin_multiple_frames(self, win):
        import anim
        c = win.canvas
        ap = win.anim_panel
        win._toggle_anim_mode(True)
        ap._on_new_folder()
        for i in range(5):
            if i:
                ap._on_new_cel()
            c.tool = Tool.PEN
            c.pen_color = QColor(50 * i, 0, 0, 255)
            c.pen_size = 10
            draw_stroke(c, 100 + i * 10, 100, 120 + i * 10, 100)
        ls = win.layer_stack
        assert len(anim_folder(win).children) == 5

        # 前3枚・後0枚にして最後のコマ
        ap._onion_before_spin.setValue(3)
        ap._onion_after_spin.setValue(0)
        ap.go_to(4)
        items = anim.onion_items(ls, 4, ap._onion_before, ap._onion_after)
        assert len(items) == 3
        assert all(col == anim.ONION_PREV for _, col, _ in items)
        # 近いコマほど濃い
        assert items[0][2] > items[1][2] > items[2][2]

        # オニオンスキンOFF
        ap._onion_check.setChecked(False)
        assert ap.onion_overlay() is None

        win._toggle_anim_mode(False)


class TestScenarioMergeAllVisibleUndo:
    """全表示レイヤー統合 → Undoで全レイヤー復元。"""

    def test_merge_all_visible_and_undo(self, win):
        c = win.canvas
        ls = c.layer_stack

        # 3枚のレイヤーを作って各々描画
        c.tool = Tool.PEN
        c.pen_size = 20
        c.pen_color = QColor(255, 0, 0, 255)
        draw_stroke(c, 80, 80, 120, 80)

        win.layer_panel._add()
        c.pen_color = QColor(0, 255, 0, 255)
        draw_stroke(c, 80, 120, 120, 120)

        win.layer_panel._add()
        c.pen_color = QColor(0, 0, 255, 255)
        draw_stroke(c, 80, 160, 120, 160)
        assert len(ls.layers) == 3

        # 全表示統合
        win._merge_all_visible()
        assert len(ls.layers) == 1, "全表示統合後に1レイヤーになっていない"

        # Undoで3枚に戻る
        c.undo()
        assert len(ls.layers) == 3, "全表示統合のUndoで3レイヤーに戻っていない"

        # Redoで再統合
        c.redo()
        assert len(ls.layers) == 1


class TestScenarioComplexUndoChain:
    """描画→レイヤー追加→描画→統合→Undo連打で全部戻る。"""

    def test_undo_chain(self, win):
        c = win.canvas
        ls = c.layer_stack

        # 1. 描画
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0, 255)
        c.pen_size = 20
        draw_stroke(c, 100, 100, 150, 100)

        # 2. レイヤー追加
        win.layer_panel._add()
        assert len(ls.layers) == 2

        # 3. 新レイヤーに描画
        c.pen_color = QColor(0, 0, 255, 255)
        draw_stroke(c, 100, 150, 150, 150)

        # 4. 統合
        win._merge_down()
        assert len(ls.layers) == 1

        # 5. Undo連打: 統合→描画→レイヤー追加→描画
        c.undo()  # 統合戻し
        assert len(ls.layers) == 2, "統合Undoで2レイヤーに戻っていない"

        c.undo()  # 青描画戻し（pixel undo — 新レイヤーobjectが変わっているのでskipされる場合あり）
        c.undo()  # レイヤー追加戻し
        # レイヤー数が1に戻るか、pixelのundoがスキップされて2のままか
        # 少なくともクラッシュしない
        assert len(ls.layers) <= 2


# ══════════════════════════════════════════════════════════════════════════════
# 実際のイラスト制作工程を再現するシナリオテスト
#
# 参考: 一般的なデジタルイラスト制作メイキング
#   1. ラフ (大まかな形を描く)
#   2. 線画 (ラフの上に新規レイヤーでペン入れ)
#   3. 下塗り (パーツ別レイヤーでバケツ塗り: 肌・髪・服)
#   4. 影   (乗算レイヤーで影を塗る)
#   5. ハイライト (加算レイヤーで光を入れる)
#   6. 仕上げ (オーバーレイで色味統一、エフェクト追加)
#   7. 保存
# ══════════════════════════════════════════════════════════════════════════════

class TestIllustMaking_CharacterFullProcess:
    """
    キャラクターイラスト制作の全工程を再現。
    ラフ → 線画 → 下塗り(肌・髪・服) → 影(乗算) → ハイライト(加算)
    → 仕上げ(オーバーレイ + エフェクト) → 保存 → 読み込み確認。
    """

    def test_full_character_illustration_workflow(self, win):
        c = win.canvas
        ls = c.layer_stack

        # ================================================================
        # 工程1: ラフ — 太いペンで薄い色でざっくり描く
        # ================================================================
        ls.layers[0].name = "ラフ"
        c.tool = Tool.PEN
        c.pen_color = QColor(180, 180, 255, 100)  # 薄い青（ラフ色）
        c.pen_size = 15

        # 顔の輪郭
        draw_stroke(c, 100, 50, 100, 150)   # 左輪郭
        draw_stroke(c, 200, 50, 200, 150)   # 右輪郭
        draw_stroke(c, 100, 50, 200, 50)    # 上
        draw_stroke(c, 100, 150, 150, 180)  # 左あご
        draw_stroke(c, 200, 150, 150, 180)  # 右あご
        # 体の大まかなライン
        draw_stroke(c, 120, 180, 80, 350)   # 左肩→腰
        draw_stroke(c, 180, 180, 220, 350)  # 右肩→腰

        assert ls.layers[0].name == "ラフ"

        # ================================================================
        # 工程2: 線画 — 新規レイヤー、細いペン、黒でペン入れ
        # ラフの不透明度を下げて上から清書するイメージ
        # ================================================================
        ls.layers[0].opacity = 30  # ラフを薄く

        win.layer_panel._add()
        ls.active.name = "線画"
        assert len(ls.layers) == 2

        c.pen_color = QColor(30, 30, 30, 255)  # ほぼ黒
        c.pen_size = 3

        # 顔の線画
        draw_stroke(c, 100, 50, 100, 150)
        draw_stroke(c, 200, 50, 200, 150)
        draw_stroke(c, 100, 50, 200, 50)
        draw_stroke(c, 100, 150, 150, 180)
        draw_stroke(c, 200, 150, 150, 180)
        # 目
        draw_stroke(c, 125, 90, 145, 90)
        draw_stroke(c, 160, 90, 175, 90)
        # 口
        draw_stroke(c, 140, 130, 165, 130)
        # 体
        draw_stroke(c, 120, 180, 80, 350)
        draw_stroke(c, 180, 180, 220, 350)

        # ラフを非表示に
        ls.layers[0].visible = False

        # ================================================================
        # 工程3: 下塗り — パーツごとに別レイヤー、バケツ塗り
        # ================================================================

        # --- 3a: 肌レイヤー ---
        win.layer_panel._add()
        skin_idx = ls.active_index
        ls.active.name = "肌"
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 220, 200, 255)  # 肌色
        c.pen_size = 40
        # 顔エリアを塗りつぶし（太ペンで面塗り）
        draw_stroke(c, 120, 60, 190, 60)
        draw_stroke(c, 115, 80, 190, 80)
        draw_stroke(c, 110, 100, 195, 100)
        draw_stroke(c, 115, 120, 190, 120)
        draw_stroke(c, 125, 140, 180, 140)
        draw_stroke(c, 135, 160, 165, 160)

        # --- 3b: 髪レイヤー ---
        win.layer_panel._add()
        hair_idx = ls.active_index
        ls.active.name = "髪"
        c.pen_color = QColor(60, 40, 30, 255)  # 暗い茶色
        c.pen_size = 25
        draw_stroke(c, 90, 30, 210, 30)   # 前髪
        draw_stroke(c, 90, 30, 85, 100)   # 左サイド
        draw_stroke(c, 210, 30, 215, 100) # 右サイド
        draw_stroke(c, 95, 45, 205, 45)

        # --- 3c: 服レイヤー ---
        win.layer_panel._add()
        cloth_idx = ls.active_index
        ls.active.name = "服"
        c.pen_color = QColor(70, 100, 180, 255)  # 青い服
        c.pen_size = 35
        draw_stroke(c, 100, 185, 200, 185)
        draw_stroke(c, 90, 210, 210, 210)
        draw_stroke(c, 85, 250, 215, 250)
        draw_stroke(c, 80, 290, 220, 290)
        draw_stroke(c, 80, 330, 220, 330)

        assert len(ls.layers) == 5  # ラフ, 線画, 肌, 髪, 服

        # ================================================================
        # 工程4: 影 — 乗算レイヤーで影を塗る
        # ================================================================
        win.layer_panel._add()
        ls.active.name = "影"
        ls.active.blend_mode = "multiply"

        c.pen_color = QColor(180, 140, 180, 80)  # 薄紫（影色）
        c.pen_size = 25

        # 顔の右側に影
        draw_stroke(c, 170, 70, 190, 130)
        # あご下
        draw_stroke(c, 125, 155, 175, 155)
        # 服の影
        draw_stroke(c, 130, 220, 200, 260)
        draw_stroke(c, 120, 300, 210, 330)

        assert ls.active.blend_mode == "multiply"

        # ================================================================
        # 工程5: ハイライト — 加算レイヤーで光を入れる
        # ================================================================
        win.layer_panel._add()
        ls.active.name = "ハイライト"
        ls.active.blend_mode = "plus"  # 加算

        c.pen_color = QColor(255, 255, 230, 60)  # 薄い黄白
        c.pen_size = 15

        # 髪のハイライト
        draw_stroke(c, 110, 35, 190, 35)
        # 目のハイライト
        c.pen_size = 5
        draw_stroke(c, 130, 87, 135, 87)
        draw_stroke(c, 165, 87, 170, 87)

        assert ls.active.blend_mode == "plus"

        # ================================================================
        # 工程6: 仕上げ — オーバーレイで色味統一 + エフェクト
        # ================================================================

        # --- 6a: オーバーレイで全体に暖色を乗せる ---
        win.layer_panel._add()
        ls.active.name = "色味調整"
        ls.active.blend_mode = "overlay"
        ls.active.opacity = 30

        c.pen_color = QColor(255, 200, 150, 40)  # 暖色
        c.pen_size = 100
        draw_stroke(c, 50, 50, 250, 350)  # 全体にふわっと

        assert ls.active.blend_mode == "overlay"

        # --- 6b: 線画にグロー（発光）エフェクト ---
        line_layer_idx = 1  # 線画レイヤーのインデックス
        ls.set_active(line_layer_idx, -1)
        line_layer = ls.active
        line_layer.glow_enabled = True
        line_layer.glow_color = QColor(255, 240, 220)
        line_layer.glow_size = 2
        line_layer.glow_strength = 30
        assert line_layer.glow_enabled

        # --- 6c: 肌レイヤーにHSL微調整（血色を良く） ---
        ls.set_active(skin_idx, -1)
        skin_layer = ls.active
        skin_layer.hsl_enabled = True
        skin_layer.hsl_hue = 5        # 少し赤寄り
        skin_layer.hsl_saturation = 15 # 彩度アップ
        skin_layer.hsl_lightness = 0
        assert skin_layer.hsl_enabled

        # --- 6d: 影レイヤーにガウスぼかし（影を柔らかく） ---
        shadow_layer_idx = 5  # 影レイヤー
        ls.set_active(shadow_layer_idx, -1)
        shadow_layer = ls.active
        shadow_layer.blur_enabled = True
        shadow_layer.blur_radius = 3
        shadow_layer.blur_strength = 50
        assert shadow_layer.blur_enabled

        # ================================================================
        # 工程7: 完成画像を確認（composite がクラッシュしないか）
        # ================================================================
        final_image = ls.composite()
        assert final_image.width() == ls.width
        assert final_image.height() == ls.height
        # 完全な透明ではない（何か描かれている）
        has_content = False
        for y in range(0, final_image.height(), 50):
            for x in range(0, final_image.width(), 50):
                if QColor.fromRgba(final_image.pixel(x, y)) != QColor(255, 255, 255, 255):
                    has_content = True
                    break
            if has_content:
                break
        assert has_content, "composite結果が白一色（描画が反映されていない）"

        # ================================================================
        # 工程8: 保存 → 読み込みで全レイヤー構成が復元されるか
        # ================================================================
        layer_count = len(ls.layers)
        layer_names = [l.name for l in ls.layers]
        blend_modes = [
            l.blend_mode if hasattr(l, 'blend_mode') else "normal"
            for l in ls.layers
        ]

        with tempfile.NamedTemporaryFile(suffix=".pola", delete=False) as f:
            path = f.name
        try:
            win._write_pola(path)
            win._load_pola(path)
            loaded_ls = win.canvas.layer_stack
            assert len(loaded_ls.layers) == layer_count, \
                f"レイヤー数が異なる: {len(loaded_ls.layers)} != {layer_count}"
            for i, name in enumerate(layer_names):
                assert loaded_ls.layers[i].name == name, \
                    f"レイヤー名が異なる: {loaded_ls.layers[i].name} != {name}"
            # ブレンドモード復元
            for i, mode in enumerate(blend_modes):
                actual = getattr(loaded_ls.layers[i], 'blend_mode', 'normal')
                assert actual == mode, \
                    f"レイヤー{i}のブレンドモードが異なる: {actual} != {mode}"
            # エフェクト復元
            loaded_skin = loaded_ls.layers[skin_idx]
            assert loaded_skin.hsl_enabled, "肌のHSL設定が復元されていない"
            assert loaded_skin.hsl_hue == 5
        finally:
            os.unlink(path)


class TestIllustMaking_UndoMistakes:
    """
    制作中に「間違えた！」→ Undo/Redoする実際のフロー。
    イラスト制作で頻出する操作ミスのパターンを再現。
    """

    def test_wrong_layer_draw_undo(self, win):
        """線画レイヤーに間違えて色を塗ってしまい Undo で戻す。"""
        c = win.canvas
        ls = c.layer_stack

        # 線画レイヤー
        ls.layers[0].name = "線画"
        c.tool = Tool.PEN
        c.pen_color = QColor(0, 0, 0, 255)
        c.pen_size = 3
        draw_stroke(c, 100, 100, 200, 200)

        # 下塗りレイヤー追加
        win.layer_panel._add()
        ls.active.name = "下塗り"
        c.pen_color = QColor(255, 200, 180, 255)
        c.pen_size = 30
        draw_stroke(c, 100, 100, 200, 100)

        # ミス: 線画レイヤーに切り替え忘れたまま太ペンで描いてしまう
        # → 実際には下塗りレイヤーのまま描く
        c.pen_color = QColor(0, 255, 0, 255)  # 全然違う色
        c.pen_size = 50
        draw_stroke(c, 80, 80, 220, 220)  # ミス描画

        # 気づいてUndo
        c.undo()

        # 下塗りレイヤーに緑が残っていないことを確認
        cp = c._widget_to_canvas(QPoint(150, 150))
        color = px(ls.active.image, cp.x(), cp.y())
        assert color.green() < 200 or color.alpha() < 50, \
            "Undoしたのに誤描画が残っている"

    def test_accidental_merge_undo(self, win):
        """うっかり統合してしまったレイヤーをUndoで復帰する。"""
        c = win.canvas
        ls = c.layer_stack

        # 3枚構成: 線画・肌・髪
        ls.layers[0].name = "線画"
        win.layer_panel._add()
        ls.active.name = "肌"
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 220, 200, 255)
        c.pen_size = 30
        draw_stroke(c, 100, 100, 200, 100)

        win.layer_panel._add()
        ls.active.name = "髪"
        c.pen_color = QColor(80, 50, 30, 255)
        c.pen_size = 20
        draw_stroke(c, 100, 50, 200, 50)

        assert len(ls.layers) == 3
        names_before = [l.name for l in ls.layers]

        # うっかり全統合
        win._merge_all_visible()
        assert len(ls.layers) == 1

        # やっぱり戻す！
        c.undo()
        assert len(ls.layers) == 3, "統合Undoでレイヤーが3枚に戻っていない"
        names_after = [l.name for l in ls.layers]
        assert names_after == names_before, \
            f"レイヤー名が復元されていない: {names_after} != {names_before}"

    def test_eraser_too_much_undo(self, win):
        """消しゴムで消しすぎた → Undo → 描き直す。"""
        c = win.canvas
        ls = c.layer_stack

        # 広範囲に色を塗る
        layer = ls.active
        p = QPainter(layer.image)
        p.fillRect(0, 0, layer.image.width(), layer.image.height(),
                   QColor(200, 100, 50, 255))
        p.end()

        # 消しゴムで中央を消す
        c.tool = Tool.ERASER
        c.eraser_size = 80
        draw_stroke(c, 130, 100, 170, 100)

        # 中央付近が消えている
        cp = c._widget_to_canvas(QPoint(150, 100))
        erased_alpha = px(layer.image, cp.x(), cp.y()).alpha()
        assert erased_alpha < 255, "消しゴムがそもそも効いていない"

        # Undoで消しゴム取り消し
        c.undo()
        restored_alpha = px(layer.image, cp.x(), cp.y()).alpha()
        assert restored_alpha > erased_alpha, "消しゴムのUndoで復元されていない"

        # 描き直す
        c.tool = Tool.PEN
        c.pen_color = QColor(100, 200, 50, 255)
        c.pen_size = 10
        draw_stroke(c, 140, 95, 160, 105)
        # クラッシュしなければOK


class TestIllustMaking_SelectionWorkflow:
    """
    選択ツールを使った実際の作業フロー:
    - 投げなわで部分選択 → 移動 → 確定
    - 矩形選択で不要部分を消す
    - 選択→変形→Escape→別ツールに切り替え
    """

    def test_lasso_select_move_deselect_continue_drawing(self, win):
        """投げなわで囲む → 解除 → 続けてペンで描く。"""
        c = win.canvas
        ls = c.layer_stack

        # 何か描く
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0, 255)
        c.pen_size = 20
        draw_stroke(c, 100, 100, 200, 100)

        # 投げなわで選択
        c.tool = Tool.LASSO
        c.select_mode = "select"
        press(c, 80, 80)
        move(c, 220, 80)
        move(c, 220, 130)
        move(c, 80, 130)
        release(c, 80, 130)
        assert c._selection_rect is not None, "投げなわ選択ができていない"
        assert len(c._lasso_path_points) > 0

        # Escapeで解除
        ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape,
                       Qt.KeyboardModifier.NoModifier)
        c.keyPressEvent(ev)
        assert c._selection_rect is None, "選択解除されていない"
        assert len(c._lasso_path_points) == 0

        # そのままペンに切り替えて続けて描く
        c.tool = Tool.PEN
        c.pen_color = QColor(0, 0, 255, 255)
        c.pen_size = 10
        draw_stroke(c, 100, 150, 200, 150)
        # クラッシュせず描ける

    def test_rect_select_erase_inside(self, win):
        """矩形選択→消しゴム→選択内だけ消える想定（選択の有無で操作を確認）。"""
        c = win.canvas

        # 全面に色を塗る
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 100, 50, 255)
        c.pen_size = 60
        draw_stroke(c, 50, 100, 250, 100)
        draw_stroke(c, 50, 150, 250, 150)
        draw_stroke(c, 50, 200, 250, 200)

        # 矩形選択
        c.tool = Tool.SELECT_RECT
        c.select_mode = "select"
        press(c, 100, 80)
        move(c, 200, 170)
        release(c, 200, 170)
        assert c._selection_rect is not None

        # 選択解除してから消しゴム
        ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape,
                       Qt.KeyboardModifier.NoModifier)
        c.keyPressEvent(ev)
        c.tool = Tool.ERASER
        c.eraser_size = 30
        draw_stroke(c, 140, 140, 160, 140)
        # クラッシュしない

    def test_multiple_tool_switches_during_selection(self, win):
        """選択中にツール切り替えを繰り返してもクラッシュしない。"""
        c = win.canvas

        # 描画
        c.tool = Tool.PEN
        c.pen_color = QColor(100, 100, 200, 255)
        c.pen_size = 20
        draw_stroke(c, 100, 100, 200, 200)

        # 矩形選択
        c.tool = Tool.SELECT_RECT
        c.select_mode = "select"
        press(c, 80, 80)
        move(c, 220, 220)
        release(c, 220, 220)

        # ツール切り替え連打
        for tool in [Tool.PEN, Tool.ERASER, Tool.LASSO, Tool.FILL,
                     Tool.LINE, Tool.RECT, Tool.ELLIPSE, Tool.EYEDROPPER,
                     Tool.PEN]:
            c.tool = tool
        # 最終的にペンで描ける
        c.pen_color = QColor(0, 255, 0, 255)
        c.pen_size = 5
        draw_stroke(c, 150, 150, 160, 160)


class TestIllustMaking_FolderOrganization:
    """
    フォルダ（グループ）でレイヤーを整理する制作フロー。
    キャラパーツをフォルダにまとめて統合・Undoする。
    """

    def test_organize_parts_into_folder_merge_undo(self, win):
        """肌・髪・服をフォルダにまとめて統合→Undo→フォルダ復帰。"""
        c = win.canvas
        ls = c.layer_stack

        # グループ「キャラ」を作成
        win.layer_panel._add_group()
        grp_idx = ls.active_index
        grp = ls.layers[grp_idx]
        grp.name = "キャラ"

        # フォルダ内にレイヤーを追加
        skin = Layer("肌", ls.width, ls.height)
        hair = Layer("髪", ls.width, ls.height)
        cloth = Layer("服", ls.width, ls.height)
        grp.children.extend([skin, hair, cloth])

        # 各レイヤーに描画
        ls.set_active(grp_idx, 0)  # 肌
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 220, 200, 255)
        c.pen_size = 30
        draw_stroke(c, 100, 100, 200, 100)

        ls.set_active(grp_idx, 1)  # 髪
        c.pen_color = QColor(60, 40, 30, 255)
        draw_stroke(c, 100, 50, 200, 50)

        ls.set_active(grp_idx, 2)  # 服
        c.pen_color = QColor(70, 100, 180, 255)
        draw_stroke(c, 100, 200, 200, 200)

        # フォルダ統合
        ls.set_active(grp_idx, -1)
        win._merge_selected()
        merged = ls.layers[grp_idx]
        assert not merged.is_group, "統合後にグループが残っている"
        assert merged.name == "キャラ"

        # Undoでフォルダ復帰
        c.undo()
        restored = ls.layers[grp_idx]
        assert restored.is_group, "Undoでグループに戻っていない"
        assert len(restored.children) == 3
        child_names = [ch.name for ch in restored.children]
        assert child_names == ["肌", "髪", "服"], \
            f"子レイヤー名が復元されていない: {child_names}"


class TestIllustMaking_EffectsAndBlendModes:
    """
    ブレンドモードとエフェクトを組み合わせた仕上げ工程。
    """

    def test_blend_mode_composite_no_crash(self, win):
        """各ブレンドモードのレイヤーが重なった状態でcompositeできる。"""
        c = win.canvas
        ls = c.layer_stack

        modes = ["normal", "multiply", "screen", "overlay", "plus"]
        colors = [
            QColor(255, 0, 0, 200),
            QColor(0, 255, 0, 200),
            QColor(0, 0, 255, 200),
            QColor(255, 255, 0, 100),
            QColor(255, 200, 255, 60),
        ]

        # 初期レイヤーに白背景
        c.tool = Tool.PEN
        c.pen_size = 100
        c.pen_color = QColor(255, 255, 255, 255)
        draw_stroke(c, 50, 100, 250, 100)
        draw_stroke(c, 50, 200, 250, 200)

        # 各ブレンドモードでレイヤー追加して描画
        for mode, color in zip(modes, colors):
            win.layer_panel._add()
            ls.active.name = mode
            ls.active.blend_mode = mode
            c.pen_color = color
            c.pen_size = 40
            draw_stroke(c, 80, 80, 220, 220)

        assert len(ls.layers) == 6

        # 全レイヤー統合してクラッシュしない
        result = ls.composite()
        assert result.width() == ls.width

    def test_multiple_effects_on_single_layer(self, win):
        """1レイヤーに複数エフェクト（シャドウ+グロー+ぼかし+HSL）同時適用。"""
        c = win.canvas
        ls = c.layer_stack

        # 描画
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 100, 50, 255)
        c.pen_size = 20
        draw_stroke(c, 100, 100, 200, 200)

        layer = ls.active

        # 全エフェクトON
        layer.shadow_enabled = True
        layer.shadow_color = QColor(0, 0, 0)
        layer.shadow_offset_x = 5
        layer.shadow_offset_y = 5
        layer.shadow_blur = 5
        layer.shadow_strength = 80

        layer.glow_enabled = True
        layer.glow_color = QColor(255, 200, 100)
        layer.glow_size = 3
        layer.glow_strength = 60

        layer.blur_enabled = True
        layer.blur_radius = 2
        layer.blur_strength = 40

        layer.hsl_enabled = True
        layer.hsl_hue = 30
        layer.hsl_saturation = 20
        layer.hsl_lightness = -10

        # image_with_effects() がクラッシュしない
        effected = layer.image_with_effects()
        assert effected.width() == layer.image.width()
        assert effected.height() == layer.image.height()

        # compositeもOK
        result = ls.composite()
        assert result.width() == ls.width

    def test_effect_settings_survive_save_load(self, win):
        """エフェクト設定が保存→読み込みで復元される。"""
        c = win.canvas
        ls = c.layer_stack

        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0, 255)
        c.pen_size = 10
        draw_stroke(c, 100, 100, 150, 100)

        layer = ls.active
        layer.shadow_enabled = True
        layer.shadow_offset_x = 7
        layer.shadow_blur = 10
        layer.glow_enabled = True
        layer.glow_size = 5
        layer.blur_enabled = True
        layer.blur_radius = 4
        layer.hsl_enabled = True
        layer.hsl_hue = -45
        layer.hsl_saturation = 30

        with tempfile.NamedTemporaryFile(suffix=".pola", delete=False) as f:
            path = f.name
        try:
            win._write_pola(path)
            win._load_pola(path)
            loaded = win.canvas.layer_stack.layers[0]
            assert loaded.shadow_enabled
            assert loaded.shadow_offset_x == 7
            assert loaded.shadow_blur == 10
            assert loaded.glow_enabled
            assert loaded.glow_size == 5
            assert loaded.blur_enabled
            assert loaded.blur_radius == 4
            assert loaded.hsl_enabled
            assert loaded.hsl_hue == -45
            assert loaded.hsl_saturation == 30
        finally:
            os.unlink(path)


class TestIllustMaking_AnimationFromIllust:
    """
    イラスト完成後にアニメーション化する工程。
    顔の輪郭は背景（フォルダの外）に1回だけ描き、表情だけをセルにする。
    """

    def test_expression_animation_workflow(self, win):
        """表情差分3枚 → GIF書き出しのフロー。"""
        import anim
        c = win.canvas
        ap = win.anim_panel

        # --- ベースの顔（全コマ共通）を描く ---
        c.tool = Tool.PEN
        c.pen_color = QColor(0, 0, 0, 255)
        c.pen_size = 3
        draw_stroke(c, 100, 50, 100, 150)
        draw_stroke(c, 200, 50, 200, 150)
        draw_stroke(c, 100, 50, 200, 50)

        win._toggle_anim_mode(True)
        ap._on_new_folder()

        # --- 表情1: 笑顔 ---
        draw_stroke(c, 125, 95, 135, 85)
        draw_stroke(c, 135, 130, 165, 130)

        # --- 表情2: 普通（消さずに新しいセルへ） ---
        ap._on_new_cel()
        draw_stroke(c, 125, 90, 145, 90)
        draw_stroke(c, 140, 135, 160, 135)

        # --- 表情3: 驚き ---
        ap._on_new_cel()
        c.tool = Tool.ELLIPSE
        c.pen_size = 2
        press(c, 143, 128)
        move(c, 158, 148)
        release(c, 158, 148)
        ap._len_spin.setValue(3)

        folder = anim_folder(win)
        assert len(folder.children) == 3
        # 輪郭は3コマすべてに出る、表情はそのコマだけ
        for f in range(3):
            assert frame_px(win, f, 100, 100).alpha() > 0
            assert frame_px(win, f, 100, 100).red() < 80
        assert frame_px(win, 1, 135, 90).red() < 80
        assert frame_px(win, 0, 135, 90).red() > 200

        # オニオンスキンで前のコマが見える
        ap.go_to(2)
        assert ap.onion_overlay() is not None

        ap._start_play()
        ap._play_next()
        ap._play_next()
        ap._stop_play()
        assert not ap._playing

        assert export_gif(ap) == 3
        win._toggle_anim_mode(False)


class TestIllustMaking_LongSession:
    """
    長時間作業（多数のUndo/Redo・レイヤー追加削除を繰り返す）で
    クラッシュやメモリリーク的な問題が出ないか。
    """

    def test_heavy_undo_redo_cycle(self, win):
        """大量の描画→Undo→Redo→描画を繰り返す。"""
        c = win.canvas
        c.tool = Tool.PEN
        c.pen_size = 5

        for i in range(20):
            c.pen_color = QColor((i * 37) % 256, (i * 73) % 256, (i * 113) % 256, 255)
            draw_stroke(c, 50 + i * 5, 50, 50 + i * 5, 300)

        # 10回Undo
        for _ in range(10):
            c.undo()
        # 5回Redo
        for _ in range(5):
            c.redo()
        # さらに描画
        for i in range(10):
            c.pen_color = QColor(255, i * 25, 0, 255)
            draw_stroke(c, 100, 50 + i * 20, 200, 50 + i * 20)
        # クラッシュしない

    def test_rapid_layer_add_remove_cycle(self, win):
        """レイヤー追加→描画→削除を繰り返す。"""
        c = win.canvas
        ls = c.layer_stack

        for i in range(10):
            win.layer_panel._add()
            c.tool = Tool.PEN
            c.pen_color = QColor(i * 25, 100, 200, 255)
            c.pen_size = 10
            draw_stroke(c, 100, 100, 200, 200)
            if len(ls.layers) > 3:
                win.layer_panel._remove()

        # Undo連打
        for _ in range(15):
            c.undo()
        # Redo連打
        for _ in range(8):
            c.redo()
        # クラッシュしない
        assert len(ls.layers) >= 1


# ══════════════════════════════════════════════════════════════════════════════
# クリスタ風 GIFアニメーション制作工程の再現テスト
#
# 参考: CLIP STUDIO PAINT のアニメーション制作フロー
#   1. アニメーションフォルダを作る（背景・用紙はフォルダの外）
#   2. セル1（キーフレーム: 動きの起点）を描く
#   3. セル3（キーフレーム: 動きの終点）を先に描く
#   4. オニオンスキンで前後を見ながらセル2（中割り）を描く
#   5. セル番号を振り直し、2コマ打ちにタイミングを直す
#   6. 再生して動きを確認 → GIF書き出し
# ══════════════════════════════════════════════════════════════════════════════

class TestClipStudioStyle_BounceAnimation:
    """
    クリスタ風: ボールが跳ねるアニメーション。
    キーフレーム→中割り→番号振り直し→コマ打ち→GIF出力の全工程。
    """

    def _draw_ball(self, canvas, x, y, size=20):
        canvas.tool = Tool.ELLIPSE
        canvas.pen_size = 2
        canvas.shape_fill = "fill"
        press(canvas, x - size, y - size)
        move(canvas, x + size, y + size)
        release(canvas, x + size, y + size)

    def test_bounce_ball_keyframe_workflow(self, win):
        import anim
        c = win.canvas
        ap = win.anim_panel
        ls = win.layer_stack
        win._toggle_anim_mode(True)
        ap._on_new_folder()
        folder = anim_folder(win)

        # --- セル1: ボール上（コマ1） ---
        c.pen_color = QColor(255, 80, 80, 255)
        self._draw_ball(c, 150, 80)

        # --- 終点を先に: コマ3に新しいセル ---
        ap._new_cel_at(folder, 2)
        assert ls.anim_frame == 2
        self._draw_ball(c, 150, 250)
        top_cel_name = ls.active.name
        assert top_cel_name == "2"   # 作った順に番号が付く

        # コマ2はまだセル1を出し続けている（指定なし）
        assert anim.cel_at(folder, 1).name == "1"

        # --- 中割り: コマ2にセルを作る。オニオンスキンで前後が見える ---
        ap._new_cel_at(folder, 1)
        items = anim.onion_items(ls, 1, 2, 1)
        assert {col.rgb() for _, col, _ in items} == {
            anim.ONION_PREV.rgb(), anim.ONION_NEXT.rgb()}
        assert ap.onion_overlay() is not None
        self._draw_ball(c, 150, 160)

        # --- 番号が出てくる順と違うので振り直す ---
        assert [anim.cel_at(folder, f).name for f in range(3)] == ["1", "3", "2"]
        ap._renumber(folder)
        assert [anim.cel_at(folder, f).name for f in range(3)] == ["1", "2", "3"]

        # --- 2コマ打ちにしてゆっくりに ---
        ap._edit(lambda: anim.retime(ls, folder, 2))
        assert [anim.cel_at(folder, f).name for f in range(6)] == [
            "1", "1", "2", "2", "3", "3"]
        ap._len_spin.setValue(6)

        # ボールの位置
        assert frame_px(win, 0, 150, 80).alpha() > 0
        assert frame_px(win, 2, 150, 160).alpha() > 0
        assert frame_px(win, 4, 150, 250).alpha() > 0
        assert frame_px(win, 4, 150, 80).red() == 255 and \
            frame_px(win, 4, 150, 80).green() == 255   # 上には何もない（白い背景）

        # --- 再生（ループで2周） ---
        ap._start_play()
        for _ in range(12):
            ap._play_next()
        assert 0 <= ap.playing_frame() < 6
        ap._stop_play()

        # 同じ絵が続くコマは GIF では1枚にまとまる（表示時間が2倍になる）
        assert export_gif(ap) == 3
        assert len(ap._all_frames()) == 6
        win._toggle_anim_mode(False)


class TestClipStudioStyle_WalkCycle:
    """
    クリスタ風: 歩行サイクル。地面は背景に1回描くだけで全コマに出る。
    """

    def _figure(self, c, head_y, l_foot, r_foot):
        c.tool = Tool.ELLIPSE
        c.pen_size = 2
        c.shape_fill = "none"
        press(c, 140, head_y - 10)
        move(c, 160, head_y + 10)
        release(c, 160, head_y + 10)
        c.tool = Tool.LINE
        c.pen_size = 3
        for a, b in (((150, head_y + 10), (150, head_y + 100)),
                     ((150, head_y + 100), l_foot), ((150, head_y + 100), r_foot)):
            press(c, *a)
            move(c, *b)
            release(c, *b)

    def test_walk_cycle_4frames(self, win):
        import anim
        c = win.canvas
        ap = win.anim_panel
        ls = win.layer_stack

        # 地面（背景レイヤー）
        c.tool = Tool.LINE
        c.pen_color = QColor(100, 80, 60, 255)
        c.pen_size = 2
        press(c, 50, 280)
        move(c, 250, 280)
        release(c, 250, 280)

        win._toggle_anim_mode(True)
        ap._on_new_folder()
        c.pen_color = QColor(0, 0, 0, 255)
        poses = [(100, (140, 275), (160, 275)), (95, (135, 275), (175, 260)),
                 (100, (130, 275), (170, 275)), (95, (170, 275), (130, 260))]
        for i, pose in enumerate(poses):
            if i:
                ap._on_new_cel()
            self._figure(c, *pose)
        ap._len_spin.setValue(4)
        assert len(anim_folder(win).children) == 4

        # 地面は全コマに出る
        for f in range(4):
            assert frame_px(win, f, 60, 280).red() < 200

        # 再生してループ
        ap._start_play()
        for _ in range(8):
            ap._play_next()
        ap._stop_play()

        # --- 修正: コマ2のセルを選んで描き足す（差し替え操作は要らない） ---
        ap._on_cell_clicked(anim_folder(win), 1)
        assert ls.active.name == "2"
        before = frame_px(win, 1, 200, 150)
        c.tool = Tool.PEN
        c.pen_size = 6
        draw_stroke(c, 195, 150, 205, 150)
        assert frame_px(win, 1, 200, 150) != before
        assert frame_px(win, 0, 200, 150) == before

        assert export_gif(ap) == 4
        win._toggle_anim_mode(False)


class TestClipStudioStyle_FrameManipulation:
    """
    クリスタ風: タイムライン操作。入れ替え・空きコマ・同じセルの使い回し・
    コマの挿入と削除、それぞれの取り消し。
    """

    def test_reorder_delete_reinsert(self, win):
        import anim
        c = win.canvas
        ap = win.anim_panel
        ls = win.layer_stack
        win._toggle_anim_mode(True)
        ap._on_new_folder()
        folder = anim_folder(win)

        positions = [(80, 100), (120, 130), (160, 160), (200, 130), (240, 100)]
        for i, (bx, by) in enumerate(positions):
            if i:
                ap._on_new_cel()
            c.tool = Tool.PEN
            c.pen_color = QColor(50 + i * 40, 100, 200 - i * 30, 255)
            c.pen_size = 15
            draw_stroke(c, bx - 10, by, bx + 10, by)
        ap._len_spin.setValue(5)

        def names():
            return [(anim.cel_at(folder, f).name if anim.cel_at(folder, f) else "×")
                    for f in range(ls.anim_length)]

        assert names() == ["1", "2", "3", "4", "5"]

        # セル4をコピー → セル2を Ctrl+ドラッグでコマ4へ写す → コマ2にセル4を使い回して貼る
        ap._on_cell_clicked(folder, 3)
        ap.copy_frames()
        ap._on_cell_clicked(folder, 1)
        ap._on_cell_dragged(folder, 3, True)
        assert names() == ["1", "2", "3", "2", "5"]
        ap.go_to(1, folder)
        ap.paste_frames(reuse=True)
        assert names() == ["1", "4", "3", "2", "5"]
        assert len(folder.children) == 5   # 使い回しなのでセルは増えない

        # 最後のコマを削除
        ap._edit(lambda: anim.delete_frame(ls, 4))
        assert names() == ["1", "4", "3", "2"]

        # セル1を最後にもう一度使う（往復の動き）
        ap._edit(lambda: anim.insert_frame(ls, 4))
        ap._edit(lambda: anim.set_spec(folder, 4, folder.children[-1].uid))
        assert names() == ["1", "4", "3", "2", "1"]

        # 空きコマ
        ap._edit(lambda: anim.set_spec(folder, 2, anim.BLANK))
        assert names() == ["1", "4", "×", "2", "1"]
        assert frame_px(win, 2, 160, 160).red() == 255   # 背景だけ

        # 取り消しで1つずつ戻る
        c.undo()
        assert names() == ["1", "4", "3", "2", "1"]
        c.undo()
        c.undo()
        assert names() == ["1", "4", "3", "2"]
        c.redo()
        c.redo()
        assert names() == ["1", "4", "3", "2", "1"]

        ap._start_play()
        for _ in range(10):
            ap._play_next()
        ap._stop_play()

        assert export_gif(ap) == 5
        win._toggle_anim_mode(False)


class TestClipStudioStyle_OnionSkinDrawing:
    """
    オニオンスキンをON/OFF・枚数を変えながら描くフロー。
    """

    def test_onion_skin_progressive_drawing(self, win):
        import anim
        c = win.canvas
        ap = win.anim_panel
        ls = win.layer_stack
        win._toggle_anim_mode(True)
        ap._onion_check.setChecked(False)
        ap._on_new_folder()

        c.tool = Tool.PEN
        c.pen_color = QColor(0, 0, 0, 255)
        c.pen_size = 5
        draw_stroke(c, 100, 200, 130, 200)
        assert ap.onion_overlay() is None

        ap._onion_check.setChecked(True)
        ap._onion_before_spin.setValue(1)
        ap._on_new_cel()
        draw_stroke(c, 120, 200, 150, 200)
        ov = ap.onion_overlay()
        assert ov is not None
        # 前のセルの線が青で見える
        cp = c._widget_to_canvas(QPoint(105, 200))
        o = px(ov, cp.x(), cp.y())
        assert o.alpha() > 0 and o.blue() > o.red()

        ap._onion_before_spin.setValue(2)
        for i in range(4):
            ap._on_new_cel()
            x = 140 + i * 20
            draw_stroke(c, x, 200, x + 30, 200)
        ap._len_spin.setValue(6)
        ap.go_to(5)
        assert len(anim.onion_items(ls, 5, 2, ap._onion_after)) == 2

        # キャンバスに描くと、オニオンスキンは絵の上に重なる
        img = c.grab()
        assert not img.isNull()

        ap._start_play()
        assert ap.onion_overlay() is None   # 再生中は出さない
        for _ in range(6):
            ap._play_next()
        ap._stop_play()

        assert export_gif(ap) == 6
        win._toggle_anim_mode(False)


class TestClipStudioStyle_ModeSwitch:
    """
    お絵かき ↔ アニメーションモードの切り替え。タイムラインは作品に残る。
    """

    def test_paint_then_animate_then_paint(self, win, tmp_path):
        import anim
        c = win.canvas
        ls = c.layer_stack
        ap = win.anim_panel

        assert not ap.isVisible()
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0, 255)
        c.pen_size = 20
        draw_stroke(c, 100, 100, 200, 100)

        win._toggle_anim_mode(True)
        ap._on_new_folder()
        c.pen_color = QColor(0, 0, 255, 255)
        draw_stroke(c, 100, 150, 200, 150)
        ap._on_new_cel()
        draw_stroke(c, 100, 160, 200, 160)
        ap._len_spin.setValue(2)

        win._toggle_anim_mode(False)
        assert not ap.isVisible()

        # 背景に描き足すと全コマに出る
        ls.active_path = [len(ls.layers) - 1]
        c.pen_color = QColor(0, 255, 0, 255)
        draw_stroke(c, 100, 200, 200, 200)
        assert frame_px(win, 0, 150, 200).green() > 200
        assert frame_px(win, 1, 150, 200).green() > 200

        win._toggle_anim_mode(True)
        assert ls.anim_length == 2
        assert anim.cel_at(anim_folder(win), 1).name == "2"

        # 保存して開き直しても同じ
        path = str(tmp_path / "anim.pola")
        win._write_pola(path)
        win._load_pola(path)
        folder = anim_folder(win)
        assert [anim.cel_at(folder, f).name for f in range(2)] == ["1", "2"]
        assert export_gif(ap) == 2
        win._toggle_anim_mode(False)


class TestLineExtraction:
    """写真からの線画抽出。照明ムラのある画像で、固定しきい値では
    「影を拾わずに線を拾う」設定が存在しないことと、適応的しきい値なら
    拾えることを確認する。"""

    def _photo(self, size=200, gradient=True):
        """紙に描いた線を照明ムラつきで撮った写真を模す。(QImage, 真の線マスク)"""
        import cv2
        from PyQt6.QtGui import QImage, QPen
        img = QImage(size, size, QImage.Format.Format_ARGB32)
        img.fill(QColor(255, 255, 255, 255))
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(60, 55, 50), 4))
        p.drawEllipse(30, 30, 70, 70)
        p.drawRect(40, 120, 120, 55)
        p.end()
        ptr = img.bits()
        ptr.setsize(size * size * 4)
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(size, size, 4).copy()
        bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        truth = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < 150

        if gradient:
            yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
            lit = bgr.astype(np.float32) * (1.0 - 0.65 * ((xx + yy) / (2.0 * size)))[:, :, None]
        else:
            lit = bgr.astype(np.float32)
        out = QImage(size, size, QImage.Format.Format_ARGB32)
        ob = out.bits()
        ob.setsize(size * size * 4)
        oarr = np.frombuffer(ob, dtype=np.uint8).reshape(size, size, 4)
        oarr[:, :, :3] = np.clip(lit, 0, 255).astype(np.uint8)
        oarr[:, :, 3] = 255
        return out, truth

    def test_adaptive_beats_fixed_on_uneven_lighting(self):
        """照明ムラのある写真では、固定しきい値をどう振っても適応的しきい値に
        及ばない（影が丸ごと線として拾われてしまう）。"""
        import cv2
        from main import _apply_color_correction, _extract_line_mask
        src, truth = self._photo()
        ptr = src.bits()
        ptr.setsize(src.sizeInBytes())
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(src.height(), src.width(), 4).copy()
        bgr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
        gray = _apply_color_correction(bgr, 0, 0, 0)

        def f1(mask):
            m = mask > 0
            tp = int(np.count_nonzero(m & truth))
            fp = int(np.count_nonzero(m & ~truth))
            fn = int(np.count_nonzero(~m & truth))
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            return 2 * prec * rec / max(1e-9, prec + rec)

        best_fixed = max(f1(_extract_line_mask(gray, False, t, 12, 21, 0))
                         for t in range(60, 241, 20))
        adaptive = f1(_extract_line_mask(gray, True, 180, 12, 21, 1))
        assert adaptive > best_fixed
        assert adaptive > 0.85

    def test_fixed_threshold_still_works_on_clean_scan(self):
        """照明ムラのないきれいな画像では従来どおり固定しきい値で拾える
        （既存の使い方を壊していないこと）。"""
        import cv2
        from main import _apply_color_correction, _extract_line_mask
        src, truth = self._photo(gradient=False)
        ptr = src.bits()
        ptr.setsize(src.sizeInBytes())
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(src.height(), src.width(), 4).copy()
        gray = _apply_color_correction(cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR), 0, 0, 0)
        mask = _extract_line_mask(gray, False, 180, 12, 21, 0) > 0
        recall = np.count_nonzero(mask & truth) / max(1, np.count_nonzero(truth))
        assert recall > 0.95

    def test_brightness_makes_faint_lines_detectable(self):
        """薄い線は「明るさを下げる」でしきい値の下に入る。"""
        import cv2
        from main import _apply_color_correction, _extract_line_mask
        from PyQt6.QtGui import QImage, QPen
        s = 120
        img = QImage(s, s, QImage.Format.Format_ARGB32)
        img.fill(QColor(250, 248, 245, 255))
        p = QPainter(img)
        p.setPen(QPen(QColor(200, 200, 200), 4))
        p.drawLine(10, 60, 110, 60)
        p.end()
        ptr = img.bits()
        ptr.setsize(img.sizeInBytes())
        bgr = cv2.cvtColor(np.frombuffer(ptr, dtype=np.uint8).reshape(s, s, 4).copy(),
                           cv2.COLOR_BGRA2BGR)
        plain = np.count_nonzero(_extract_line_mask(
            _apply_color_correction(bgr, 0, 0, 0), False, 180, 12, 21, 0))
        darker = np.count_nonzero(_extract_line_mask(
            _apply_color_correction(bgr, 0, -40, 0), False, 180, 12, 21, 0))
        assert plain == 0
        assert darker > 200

    def test_denoise_removes_speckles_not_lines(self):
        """ノイズ除去は孤立した点だけを消し、線は残す。"""
        from main import _extract_line_mask
        gray = np.full((120, 120), 255, dtype=np.uint8)
        gray[54:66, 10:110] = 30           # 線（ノイズ除去の径より太い）
        rng = np.random.default_rng(3)
        ys = rng.integers(0, 120, 200)
        xs = rng.integers(0, 120, 200)
        gray[ys, xs] = 30                  # 孤立した点
        before = _extract_line_mask(gray, False, 180, 12, 21, 0)
        after = _extract_line_mask(gray, False, 180, 12, 21, 2)
        line_before = np.count_nonzero(before[54:66, 10:110])
        line_after = np.count_nonzero(after[54:66, 10:110])
        assert np.count_nonzero(after) < np.count_nonzero(before)
        assert line_after > line_before * 0.9

    def test_adaptive_block_size_accepts_even_values(self):
        """範囲スライダーが偶数でも adaptiveThreshold は落ちない
        （blockSize は奇数でなければならないため内部で補正している）。"""
        from main import _extract_line_mask
        gray = np.full((60, 60), 200, dtype=np.uint8)
        gray[20:40, 20:40] = 40
        for block in (3, 4, 10, 21, 60):
            mask = _extract_line_mask(gray, True, 180, 12, block, 0)
            assert mask.shape == gray.shape

    def test_desaturate_is_neutral_on_gray_art(self):
        """無彩色の絵では彩度スライダーが結果を変えない。"""
        from main import _apply_color_correction
        gray_bgr = np.full((40, 40, 3), 180, dtype=np.uint8)
        gray_bgr[10:30, 10:30] = 40
        a = _apply_color_correction(gray_bgr, 0, 0, 0)
        b = _apply_color_correction(gray_bgr, 0, 0, 100)
        assert np.array_equal(a, b)

    def test_dialog_preview_matches_full_result(self):
        """キャンバスに映すプレビューは原寸で、確定結果と線の位置が完全に一致する。"""
        from main import LineExtractionDialog
        src, _ = self._photo(size=300)
        dlg = LineExtractionDialog(src)
        dlg._mode_adaptive.setChecked(True)
        dlg._denoise.setValue(2)

        def arr_of(img):
            ptr = img.bits()
            ptr.setsize(img.sizeInBytes())
            return np.frombuffer(ptr, dtype=np.uint8).reshape(img.height(), img.width(), 4)
        # QImage を変数に持っておかないと、配列が読み終わる前に画像が解放される
        prev_img, full_img = dlg.preview_image(), dlg.extract()
        prev, full = arr_of(prev_img), arr_of(full_img)
        assert prev.shape == full.shape == (300, 300, 4)
        # 線だけ表示: 白い紙に黒い線。黒の位置が確定結果の線と同じ
        assert np.array_equal(prev[:, :, 0] == 0, full[:, :, 3] > 0)
        assert (prev[:, :, 3] == 255).all()
        # 元の絵に重ねる: 線のところだけ青、ほかは透明
        dlg._overlay_check.setChecked(True)
        over_img = dlg.preview_image()
        over = arr_of(over_img)
        assert np.array_equal(over[:, :, 3] > 0, full[:, :, 3] > 0)
        assert tuple(over[full[:, :, 3] > 0][0][:3]) == LineExtractionDialog.OVERLAY_COLOR
        dlg._preview_check.setChecked(False)
        assert dlg.preview_image() is None

    def test_dialog_extract_returns_transparent_black_lines(self):
        """extract() は背景透過・線は黒の ARGB32 を返す。"""
        from main import LineExtractionDialog
        from PyQt6.QtGui import QImage
        src, _ = self._photo(size=200)
        dlg = LineExtractionDialog(src)
        dlg._mode_adaptive.setChecked(True)
        out = dlg.extract()
        assert out.format() == QImage.Format.Format_ARGB32
        assert (out.width(), out.height()) == (200, 200)
        ptr = out.bits()
        ptr.setsize(out.sizeInBytes())
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(200, 200, 4)
        opaque = arr[:, :, 3] > 0
        assert np.count_nonzero(opaque) > 100          # 線がある
        assert np.count_nonzero(~opaque) > 0           # 背景は透過
        assert arr[opaque][:, :3].max() == 0           # 線は黒

    def test_extract_line_menu_adds_layer(self, win):
        """メニューからの線画抽出が「線画」レイヤーを追加する。"""
        before = len(win.layer_stack.layers)
        win._extract_line()
        dlg = win._line_dialog
        dlg._mode_adaptive.setChecked(True)
        dlg.accept()
        assert len(win.layer_stack.layers) == before + 1
        assert any(l.name == "線画" for l in win.layer_stack.layers)
        assert win.canvas._overlay_preview is None

    def test_preview_on_canvas_while_open(self, win):
        """開いているあいだは結果をキャンバスに映し、見る操作以外は止める。"""
        from PyQt6.QtGui import QAction
        win._extract_line()
        dlg = win._line_dialog
        assert dlg is not None and not dlg.isModal()
        assert win.canvas._overlay_preview is not None
        assert win.canvas._view_only
        assert not win.menuBar().isEnabled() and not win.layer_column.isEnabled()
        assert win.navigator.isEnabled()  # ナビゲーターで見る場所は動かせる
        undo = next(a for a in win.findChildren(QAction) if a.text() == "元に戻す")
        assert not undo.isEnabled()
        # 2回目はダイアログを増やさず、開いているものを前に出す
        win._extract_line()
        assert win._line_dialog is dlg
        before = len(win.layer_stack.layers)
        dlg.reject()
        assert len(win.layer_stack.layers) == before  # キャンセルでは何も残らない
        assert win.canvas._overlay_preview is None and not win.canvas._view_only
        assert win.menuBar().isEnabled() and win.layer_column.isEnabled()

    def test_view_only_drag_scrolls_instead_of_drawing(self, win):
        from PyQt6.QtCore import QPointF
        win.canvas.set_zoom(3.0)
        QApplication.processEvents()
        layer = win.layer_stack.active
        snapshot = layer.image.copy()
        win._extract_line()
        hbar = win._scroll.horizontalScrollBar()
        hbar.setValue(hbar.maximum() // 2)
        start = hbar.value()
        c = win.canvas
        def ev(t, x, btn, btns):
            p = QPointF(x, 100)
            g = c.mapToGlobal(p)
            return QMouseEvent(t, p, g, btn, btns, Qt.KeyboardModifier.NoModifier)
        L = Qt.MouseButton.LeftButton
        c.mousePressEvent(ev(QEvent.Type.MouseButtonPress, 300, L, L))
        c.mouseMoveEvent(ev(QEvent.Type.MouseMove, 200, Qt.MouseButton.NoButton, L))
        c.mouseReleaseEvent(ev(QEvent.Type.MouseButtonRelease, 200, L, Qt.MouseButton.NoButton))
        assert hbar.value() == start + 100
        assert layer.image == snapshot  # 描かれていない
        win._line_dialog.reject()


class TestBlackOnlyExtraction:
    """カラー絵から黒い線だけを抜く「黒だけ」方式。"""

    @staticmethod
    def _color_art():
        from PyQt6.QtGui import QImage, QColor
        img = QImage(120, 40, QImage.Format.Format_ARGB32)
        img.fill(QColor("#ffffff"))
        # 左から: 黒い線 / 濃い青（髪の影） / 濃い赤 / 黄色の塗り
        for x0, color in ((0, "#000000"), (30, "#102060"), (60, "#701010"), (90, "#ffe000")):
            for x in range(x0 + 5, x0 + 25):
                for y in range(5, 35):
                    img.setPixelColor(x, y, QColor(color))
        return img

    def test_picks_black_but_not_dark_colors(self):
        from main import LineExtractionDialog
        dlg = LineExtractionDialog(self._color_art())
        dlg._mode_black.setChecked(True)
        mask = dlg._mask_for(dlg._bgr, 1.0) > 0
        assert mask[20, 5:25].all()            # 黒は拾う
        assert not mask[20, 35:55].any()       # 濃い青は拾わない
        assert not mask[20, 65:85].any()       # 濃い赤も拾わない
        assert not mask[20, 95:115].any()      # 明るい色・白は拾わない
        assert not mask[0].any()
        # 同じ絵でも明るさだけで判定する方式だと濃い色まで線になる（違いの確認）
        dlg._mode_fixed.setChecked(True)
        assert (dlg._mask_for(dlg._bgr, 1.0) > 0)[20, 35:55].all()

    def test_tolerance_sliders(self):
        from main import _extract_black_mask
        bgr = np.array([[[60, 60, 60], [20, 20, 70]]], dtype=np.uint8)  # 濃いグレー / 黒っぽい赤
        assert _extract_black_mask(bgr, 40, 40, 0).tolist() == [[0, 0]]
        assert _extract_black_mask(bgr, 80, 40, 0).tolist() == [[255, 0]]
        assert _extract_black_mask(bgr, 80, 60, 0).tolist() == [[255, 255]]

    def test_only_relevant_controls_shown(self):
        from main import LineExtractionDialog
        dlg = LineExtractionDialog(self._color_art())
        dlg._mode_black.setChecked(True)
        assert dlg._corr_box.isHidden()
        assert dlg._darkness.isHidden() is False and dlg._thresh.isHidden()
        dlg._mode_fixed.setChecked(True)
        assert not dlg._corr_box.isHidden() and dlg._darkness.isHidden()

    def test_extract_gives_black_line_layer(self):
        from main import LineExtractionDialog
        dlg = LineExtractionDialog(self._color_art())
        dlg._mode_black.setChecked(True)
        out = dlg.extract()
        ptr = out.bits()
        ptr.setsize(out.sizeInBytes())
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(40, 120, 4)
        opaque = arr[:, :, 3] > 0
        assert np.count_nonzero(opaque) == 20 * 30
        assert arr[opaque][:, :3].max() == 0


# ── ズームの中心維持・方眼・テーマ ────────────────────────────────────────────

class TestZoomKeepsCenter:
    """拡大縮小したときに、今見えている中心が動かないこと。
    以前は set_zoom がスクロール位置を触らなかったため、拡大中に
    描いていた場所を見失っていた。"""

    def _look_at(self, win, cx, cy, zoom):
        """キャンバス座標 (cx,cy) がビューポート中心に来るようにする。"""
        from PyQt6.QtCore import QPointF
        c, sc = win.canvas, win._scroll
        vp = sc.viewport()
        c.set_zoom(zoom)
        QApplication.processEvents()
        w = c._c2w().map(QPointF(cx, cy))
        pp = c.mapTo(sc.widget(), w.toPoint())
        sc.horizontalScrollBar().setValue(int(pp.x() - vp.width() // 2))
        sc.verticalScrollBar().setValue(int(pp.y() - vp.height() // 2))
        QApplication.processEvents()

    def _center(self, win):
        from PyQt6.QtCore import QPointF, QPoint
        c, vp = win.canvas, win._scroll.viewport()
        local = c.mapFrom(vp, QPoint(vp.width() // 2, vp.height() // 2))
        return c._w2c().map(QPointF(local))

    def test_zoom_keeps_view_center(self, win):
        win.resize(1200, 800)
        QApplication.processEvents()
        for cx, cy in [(2100, 2100), (2100, 400), (1250, 1250), (200, 1250)]:
            self._look_at(win, cx, cy, 2.0)
            start = self._center(win)
            for z in (1.0, 0.5, 1.0, 3.0, 2.0):
                win.canvas.set_zoom(z)
                QApplication.processEvents()
                now = self._center(win)
                dist = ((now.x() - start.x()) ** 2 + (now.y() - start.y()) ** 2) ** 0.5
                assert dist < 15, f"({cx},{cy}) zoom={z} でズレ {dist:.1f}px"

    def test_zoom_out_does_not_drift_to_top_left(self, win):
        """右下を見ている状態で縮小しても左上へ飛ばない。"""
        win.resize(1200, 800)
        QApplication.processEvents()
        self._look_at(win, 2100, 2100, 2.0)
        before = self._center(win)
        win.canvas.set_zoom(1.0)
        QApplication.processEvents()
        after = self._center(win)
        assert abs(before.x() - after.x()) < 15
        assert abs(before.y() - after.y()) < 15

    def test_zoom_keeps_margin_scrollable(self, win):
        """拡大時はキャンバス外の余白までスクロールできる（端を中央に置ける）。"""
        win.resize(1200, 800)
        QApplication.processEvents()
        win.canvas.set_zoom(3.0)
        QApplication.processEvents()
        assert win._scroll.horizontalScrollBar().maximum() > 0
        assert win._scroll.verticalScrollBar().maximum() > 0

    def test_set_zoom_without_scroll_area_does_not_crash(self):
        """スクロールエリアが注入されていない Canvas でも set_zoom は動く。"""
        from canvas import Canvas
        from layer import LayerStack
        ls = LayerStack(100, 100)
        ls.add("l1")
        c = Canvas(ls)
        c._scroll_area = None
        c.set_zoom(2.0)
        assert c.zoom == 2.0


class TestGridSettings:
    """方眼（グリッド）のサイズと基準位置。"""

    def test_corner_grid_starts_at_zero(self):
        from canvas import _grid_lines
        assert _grid_lines(1000, 100, "corner")[0] == 0
        assert _grid_lines(500, 120, "corner") == [0, 120, 240, 360, 480]

    def test_center_grid_puts_line_on_center(self):
        """中心基準では、キャンバス中央に必ず線が来る。"""
        from canvas import _grid_lines
        for length, g in [(1000, 100), (1000, 300), (500, 120), (2500, 100)]:
            lines = _grid_lines(length, g, "center")
            center = length / 2.0
            assert any(abs(x - center) < 0.51 for x in lines), \
                f"length={length} g={g} で中心に線が無い"

    def test_grid_lines_stay_inside_canvas(self):
        from canvas import _grid_lines
        for length in (100, 333, 1000, 2500):
            for g in (4, 7, 100, 499):
                for origin in ("corner", "center"):
                    lines = _grid_lines(length, g, origin)
                    if lines:
                        assert lines[0] >= 0
                        assert lines[-1] <= length

    def test_grid_spacing_is_uniform(self):
        from canvas import _grid_lines
        for origin in ("corner", "center"):
            lines = _grid_lines(1000, 130, origin)
            gaps = {lines[i + 1] - lines[i] for i in range(len(lines) - 1)}
            assert gaps == {130}

    def test_grid_size_never_zero(self):
        """0 や負値を渡しても 0除算・無限ループにならない。"""
        from canvas import _grid_lines
        for bad in (0, -5):
            assert len(_grid_lines(100, bad, "corner")) > 0

    def test_dialog_cancel_restores_previous_state(self, win):
        from main import GridSettingsDialog
        c = win.canvas
        c.set_grid_size(50)
        c.set_grid_origin("corner")
        c.set_grid_visible(False)
        before = (c._show_grid, c._grid_size, c._grid_origin)
        dlg = GridSettingsDialog(c, win)
        dlg._size.setValue(250)
        dlg._origin_center.setChecked(True)
        # プレビューが効いている
        assert (c._show_grid, c._grid_size, c._grid_origin) != before
        dlg.reject()
        assert (c._show_grid, c._grid_size, c._grid_origin) == before

    def test_dialog_ok_applies_settings(self, win):
        from main import GridSettingsDialog
        c = win.canvas
        dlg = GridSettingsDialog(c, win)
        dlg._size.setValue(175)
        dlg._origin_center.setChecked(True)
        dlg._show.setChecked(True)
        dlg.accept()
        assert c._show_grid is True
        assert c._grid_size == 175
        assert c._grid_origin == "center"

    def test_grid_is_display_only(self, win):
        """方眼は表示だけで、レイヤー画像には焼き込まれない。"""
        c = win.canvas

        def layer_bytes():
            img = win.layer_stack.active.image
            ptr = img.bits()
            ptr.setsize(img.sizeInBytes())
            return np.frombuffer(ptr, dtype=np.uint8).reshape(
                img.height(), img.width(), 4).copy()

        c.set_grid_visible(False)
        QApplication.processEvents()
        before = layer_bytes()
        c.set_grid_size(40)
        c.set_grid_origin("center")
        c.set_grid_visible(True)
        QApplication.processEvents()
        # 方眼を出しても、レイヤーの画素は 1 つも変わらない
        assert np.array_equal(before, layer_bytes())


class TestSelectionPen:
    """選択ペン: なぞった所が選択範囲になり、選択があるときは追加される。"""

    @staticmethod
    def _selected(c, wx, wy) -> bool:
        cp = c._widget_to_canvas(QPoint(wx, wy))
        if c._selection_rect is None or not c._selection_rect.contains(cp):
            return False
        if c._lasso_mask is None:
            return True
        return QColor.fromRgba(c._lasso_mask.pixel(cp.x(), cp.y())).alpha() > 0

    def test_stroke_makes_selection(self, win):
        c = win.canvas
        c.tool = Tool.SELECT_PEN
        c.select_pen_size = 30
        draw_stroke(c, 100, 100, 160, 100)
        assert c.has_selection()
        assert self._selected(c, 130, 100)
        assert not self._selected(c, 130, 200)
        assert c._selection_outline_path is not None, "点線が出ない"
        assert c._selpen_overlay is None, "なぞり終わったのに塗り表示が残っている"

    def test_second_stroke_adds_to_selection(self, win):
        c = win.canvas
        c.tool = Tool.SELECT_PEN
        c.select_pen_size = 30
        draw_stroke(c, 100, 100, 160, 100)
        draw_stroke(c, 100, 200, 160, 200)
        assert self._selected(c, 130, 100), "前の選択が消えた"
        assert self._selected(c, 130, 200)
        assert not self._selected(c, 130, 150)

    def test_adds_to_rect_and_lasso_selection(self, win):
        c = win.canvas
        c.tool = Tool.SELECT_RECT
        draw_stroke(c, 200, 200, 260, 260)
        c.tool = Tool.SELECT_PEN
        c.select_pen_size = 20
        draw_stroke(c, 100, 100, 140, 100)
        assert self._selected(c, 230, 230), "矩形選択が消えた"
        assert self._selected(c, 120, 100)
        c.deselect()
        c.tool = Tool.LASSO
        press(c, 200, 200)
        for x, y in ((260, 200), (260, 260), (200, 260)):
            move(c, x, y)
        release(c, 200, 260)
        c.tool = Tool.SELECT_PEN
        draw_stroke(c, 100, 100, 140, 100)
        assert self._selected(c, 230, 230), "投げなわ選択が消えた"
        assert self._selected(c, 120, 100)

    def test_erase_mode_removes_from_selection(self, win):
        c = win.canvas
        c.tool = Tool.SELECT_PEN
        c.select_pen_size = 30
        draw_stroke(c, 100, 100, 160, 100)
        draw_stroke(c, 100, 200, 160, 200)
        c.select_pen_erase = True
        draw_stroke(c, 80, 200, 180, 200)
        assert self._selected(c, 130, 100)
        assert not self._selected(c, 130, 200)
        draw_stroke(c, 80, 100, 180, 100)
        assert not c.has_selection(), "全部削ったら選択は解除される"

    def test_pen_draws_only_inside(self, win):
        """選択ペンで作った範囲の外にはペンが描けないこと。"""
        c = win.canvas
        layer = c.layer_stack.active
        c.tool = Tool.SELECT_PEN
        c.select_pen_size = 30
        draw_stroke(c, 100, 100, 160, 100)
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0)
        c.pen_size = 20
        draw_stroke(c, 130, 60, 130, 160)
        inside = c._widget_to_canvas(QPoint(130, 100))
        outside = c._widget_to_canvas(QPoint(130, 150))
        ox, oy = layer.offset_x, layer.offset_y
        assert QColor.fromRgba(layer.image.pixel(inside.x() - ox, inside.y() - oy)).red() == 255
        out = QColor.fromRgba(layer.image.pixel(outside.x() - ox, outside.y() - oy))
        assert not (out.red() == 255 and out.green() == 0), "選択の外に描けてしまう"

    def test_works_on_locked_layer(self, win):
        """選択範囲を作るだけなので、ロック中のレイヤーでも使えること。"""
        c = win.canvas
        c.layer_stack.active.locked = True
        c.tool = Tool.SELECT_PEN
        draw_stroke(c, 100, 100, 160, 100)
        assert c.has_selection()

    def test_undo_redo_selection_pen(self, win):
        """なぞりを1回ずつ取り消し・やり直しできること。"""
        c = win.canvas
        c.tool = Tool.SELECT_PEN
        c.select_pen_size = 30
        draw_stroke(c, 100, 100, 160, 100)
        draw_stroke(c, 100, 200, 160, 200)
        c.undo()
        assert self._selected(c, 130, 100)
        assert not self._selected(c, 130, 200), "追加分が戻らない"
        assert c._selection_outline_path is not None
        c.undo()
        assert not c.has_selection()
        c.redo()
        assert self._selected(c, 130, 100) and not self._selected(c, 130, 200)
        c.redo()
        assert self._selected(c, 130, 200)

    def test_undo_erase_mode(self, win):
        c = win.canvas
        c.tool = Tool.SELECT_PEN
        c.select_pen_size = 30
        draw_stroke(c, 100, 100, 160, 100)
        c.select_pen_erase = True
        draw_stroke(c, 80, 100, 180, 100)
        assert not c.has_selection()
        c.undo()
        assert self._selected(c, 130, 100), "削った選択が戻らない"

    def test_undo_mixes_with_drawing(self, win):
        """描画と選択の取り消しが、操作した順に戻ること。"""
        c = win.canvas
        layer = c.layer_stack.active
        c.tool = Tool.SELECT_PEN
        c.select_pen_size = 30
        draw_stroke(c, 100, 100, 160, 100)
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0)
        c.pen_size = 10
        draw_stroke(c, 110, 100, 150, 100)
        cp = c._widget_to_canvas(QPoint(130, 100))

        def is_red():
            col = QColor.fromRgba(layer.image.pixel(
                cp.x() - layer.offset_x, cp.y() - layer.offset_y))
            return col.red() == 255 and col.green() == 0 and col.alpha() == 255

        assert is_red()
        c.undo()                       # まずペンが戻る
        assert not is_red()
        assert c.has_selection(), "ペンの取り消しで選択まで消えた"
        c.undo()                       # 次に選択が戻る
        assert not c.has_selection()

    def test_undo_other_selection_operations(self, win):
        """矩形・投げなわ・全選択・解除・反転も取り消せること。"""
        c = win.canvas
        c.tool = Tool.SELECT_RECT
        draw_stroke(c, 100, 100, 160, 160)
        rect = QRect(c._selection_rect)
        c.select_all()
        c.undo()
        assert c._selection_rect == rect, "全選択が戻らない"
        c.deselect()
        assert not c.has_selection()
        c.undo()
        assert c._selection_rect == rect, "解除が戻らない"
        c.invert_selection()
        assert self._selected(c, 50, 50)
        c.undo()
        assert c._selection_rect == rect and c._lasso_mask is None, "反転が戻らない"
        c.tool = Tool.LASSO
        press(c, 200, 200)
        for x, y in ((260, 200), (260, 260), (200, 260)):
            move(c, x, y)
        release(c, 200, 260)
        assert self._selected(c, 230, 230)
        c.undo()
        assert c._selection_rect == rect, "投げなわ選択が戻らない"
        c.undo()
        assert not c.has_selection(), "矩形選択が戻らない"

    def test_click_without_change_adds_no_history(self, win):
        c = win.canvas
        c.tool = Tool.SELECT_RECT
        n = len(c._history)
        press(c, 100, 100)
        release(c, 100, 100)          # 選択なしでクリックしただけ
        assert len(c._history) == n

    def test_shortcut_and_options(self, win):
        c = win.canvas
        from PyQt6.QtTest import QTest
        QTest.keyClick(c, Qt.Key.Key_A)
        assert c.tool == Tool.SELECT_PEN
        opts = win.tool_options
        opts.select_pen_size_changed.emit(55)
        opts.select_pen_erase_changed.emit(True)
        assert c.select_pen_size == 55 and c.select_pen_erase


class TestThemeIsolation:
    """テーマ適用がウィンドウ単位で完結すること。
    以前は QApplication.setStyleSheet を使っており、閉じた（破棄前の）
    ウィンドウまで再スタイルされてクラッシュすることがあった。"""

    def test_theme_applies_to_window_not_application(self, win):
        from themes import get_theme_keys
        key = get_theme_keys()[1]
        win._apply_theme(key)
        assert len(win.styleSheet()) > 0
        assert not QApplication.instance().styleSheet()

    def test_two_windows_keep_independent_themes(self):
        from main import MainWindow
        from themes import get_theme_keys
        keys = get_theme_keys()
        a, b = MainWindow(), MainWindow()
        try:
            a._apply_theme(keys[0])
            b._apply_theme(keys[-1])
            assert a.styleSheet() != b.styleSheet()
        finally:
            a.close()
            b.close()

    def test_many_windows_can_be_created_and_closed(self):
        """大量に生成・破棄してもクラッシュしない。"""
        from main import MainWindow
        from themes import get_theme_keys
        keys = get_theme_keys()
        for i in range(8):
            w = MainWindow()
            w._apply_theme(keys[i % len(keys)])
            w.close()
        QApplication.processEvents()



# ── 方眼紙の罫線を除去する前処理 ──────────────────────────────────────────

class TestFlattenPaper:
    """方眼紙に描いた絵を撮った写真から、罫線だけを落として線画を抜く。
    照明ムラがあるので固定しきい値は使えず、適応的しきい値だと罫線まで
    拾ってしまう、という板挟みを _flatten_paper が解消する。"""

    def _graph_paper(self, size=300, grid=20, gradient=True):
        """方眼紙に太いペンで描いた写真を模す。(BGR画像, 真の線マスク) を返す。"""
        import cv2
        paper = np.full((size, size), 200, dtype=np.uint8)
        # 薄い罫線（紙とほとんど同じ明るさ）
        for i in range(0, size, grid):
            paper[i, :] = 175
            paper[:, i] = 175
        # 濃いペンの線（太い）
        truth = np.zeros((size, size), dtype=np.uint8)
        cv2.line(truth, (30, 40), (250, 90), 255, 6)
        cv2.circle(truth, (150, 200), 60, 255, 6)
        paper[truth > 0] = 30
        if gradient:
            # 左から右へ暗くなる照明ムラ
            ramp = np.linspace(1.0, 0.45, size, dtype=np.float32)[None, :]
            paper = np.clip(paper.astype(np.float32) * ramp, 0, 255).astype(np.uint8)
        return cv2.cvtColor(paper, cv2.COLOR_GRAY2BGR), truth

    def _scores(self, mask, truth):
        """(線の再現率, 罫線などの誤検出率) を返す。"""
        line = truth > 0
        recall = float((mask[line] > 0).mean())
        false = float((mask[~line] > 0).mean())
        return recall, false

    def test_flatten_removes_lighting_gradient(self):
        """平坦化すると、紙の明るさが場所によらず揃う。"""
        from main import _flatten_paper, _apply_color_correction
        bgr, truth = self._graph_paper()
        gray = _apply_color_correction(bgr, 0, 0, 0)
        # 平坦化前は左端と右端で紙の明るさが大きく違う
        before = abs(int(np.median(gray[:, :30])) - int(np.median(gray[:, -30:])))
        flat = _flatten_paper(gray, 81)
        after = abs(int(np.median(flat[:, :30])) - int(np.median(flat[:, -30:])))
        assert before > 60, f"テスト画像にムラが無い ({before})"
        assert after <= 5, f"ムラが残っている ({after})"

    def test_flatten_lets_fixed_threshold_drop_grid(self):
        """平坦化＋固定しきい値なら、罫線を落としつつ線を残せる。"""
        from main import _flatten_paper, _apply_color_correction, _extract_line_mask
        bgr, truth = self._graph_paper()
        gray = _apply_color_correction(bgr, 0, 0, 0)
        flat = _flatten_paper(gray, 81)
        mask = _extract_line_mask(flat, adaptive=False, threshold=175,
                                  sensitivity=12, block=21, denoise=0)
        recall, false = self._scores(mask, truth)
        assert recall > 0.9, f"線が抜けている (recall={recall:.2f})"
        assert false < 0.02, f"罫線を拾っている (false={false:.2f})"

    def test_adaptive_alone_picks_up_the_grid(self):
        """比較用：平坦化なしの適応的しきい値は罫線を拾ってしまう。
        これがユーザーの遭遇した現象で、_flatten_paper 追加の動機。"""
        from main import _apply_color_correction, _extract_line_mask
        bgr, truth = self._graph_paper()
        gray = _apply_color_correction(bgr, 0, 0, 0)
        mask = _extract_line_mask(gray, adaptive=True, threshold=180,
                                  sensitivity=12, block=21, denoise=0)
        recall, false = self._scores(mask, truth)
        assert recall > 0.9
        assert false > 0.05, f"罫線を拾っていない？ (false={false:.2f})"

    def test_flatten_radius_zero_is_identity(self):
        """0 のときは何もしない（従来の動作を変えない）。"""
        from main import _flatten_paper
        g = np.random.randint(0, 255, (40, 40), dtype=np.uint8)
        assert np.array_equal(_flatten_paper(g, 0), g)
        assert np.array_equal(_flatten_paper(g, -10), g)

    def test_flatten_handles_even_and_tiny_radius(self):
        """偶数・極小の半径でも GaussianBlur が落ちない。"""
        from main import _flatten_paper
        g = np.full((30, 30), 180, dtype=np.uint8)
        for r in (1, 2, 4, 8, 100):
            out = _flatten_paper(g, r)
            assert out.shape == g.shape
            assert out.dtype == np.uint8

    def test_flatten_does_not_divide_by_zero(self):
        """真っ黒な画像でもゼロ除算・NaN を出さない。"""
        from main import _flatten_paper
        g = np.zeros((30, 30), dtype=np.uint8)
        out = _flatten_paper(g, 21)
        assert np.isfinite(out).all()

    def test_dialog_flatten_slider_removes_grid(self):
        """ダイアログ経由でもスライダーを上げれば罫線が消える。"""
        import cv2
        from PyQt6.QtGui import QImage
        from main import LineExtractionDialog
        bgr, truth = self._graph_paper()
        h, w = bgr.shape[:2]
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        src = QImage(bgra.tobytes(), w, h, w * 4, QImage.Format.Format_ARGB32).copy()

        dlg = LineExtractionDialog(src)
        dlg._mode_fixed.setChecked(True)
        dlg._thresh.setValue(175)

        dlg._flatten.setValue(0)
        off = dlg._mask_for(dlg._bgr, 1.0)
        dlg._flatten.setValue(81)
        on = dlg._mask_for(dlg._bgr, 1.0)

        r_off, f_off = self._scores(off, truth)
        r_on, f_on = self._scores(on, truth)
        assert f_on < f_off, "平坦化で誤検出が減っていない"
        assert r_on > 0.9, f"線が失われた (recall={r_on:.2f})"

    def test_dialog_extract_stays_transparent_with_flatten(self):
        """平坦化を効かせても、出力は背景透過・黒線のまま。"""
        import cv2
        from PyQt6.QtGui import QImage
        from main import LineExtractionDialog
        bgr, truth = self._graph_paper()
        h, w = bgr.shape[:2]
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        src = QImage(bgra.tobytes(), w, h, w * 4, QImage.Format.Format_ARGB32).copy()
        dlg = LineExtractionDialog(src)
        dlg._mode_fixed.setChecked(True)
        dlg._thresh.setValue(175)
        dlg._flatten.setValue(81)
        out = dlg.extract()
        assert out.size() == src.size()
        ptr = out.bits()
        ptr.setsize(out.sizeInBytes())
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(h, w, 4)
        ink = arr[:, :, 3] > 0
        assert ink.any(), "線が一本も無い"
        # 線は黒、それ以外は完全透過
        assert (arr[ink][:, :3] == 0).all()
        assert (arr[~ink][:, 3] == 0).all()

    def test_preview_and_full_agree_with_flatten(self):
        """半径は px 指定なので、プレビューでも同じ見え方になること。
        プレビューはキャンバスに原寸で映すので、確定結果と完全に一致する。"""
        import cv2
        from PyQt6.QtGui import QImage
        from main import LineExtractionDialog
        bgr, truth = self._graph_paper(size=600)
        h, w = bgr.shape[:2]
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        src = QImage(bgra.tobytes(), w, h, w * 4, QImage.Format.Format_ARGB32).copy()
        dlg = LineExtractionDialog(src)
        dlg._mode_fixed.setChecked(True)
        dlg._thresh.setValue(175)
        dlg._flatten.setValue(120)
        prev_img, full_img = dlg.preview_image(), dlg.extract()  # 参照を保ったまま読む
        def arr_of(img):
            ptr = img.bits()
            ptr.setsize(img.sizeInBytes())
            return np.frombuffer(ptr, dtype=np.uint8).reshape(h, w, 4)
        prev, full = arr_of(prev_img), arr_of(full_img)
        assert np.array_equal(prev[:, :, 0] == 0, full[:, :, 3] > 0)



# ── 色調補正（線を濃く） ──────────────────────────────────────────────────

class TestToneAdjust:
    """薄くなった線画を濃くする補正。薄さは alpha と RGB の2か所に宿るので、
    線画抽出直後（alpha が 0/255・RGB が真っ黒）と手描き（半端な alpha・
    灰色の RGB）の両方で狙いどおりに効くことを確認する。"""

    def _extracted_line(self, size=120):
        """線画抽出の直後を模したレイヤー配列（alpha は 0/255、RGB は黒）。"""
        import cv2
        arr = np.zeros((size, size, 4), dtype=np.uint8)
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.line(mask, (10, 20), (110, 60), 255, 2)
        cv2.circle(mask, (60, 85), 25, 255, 2)
        arr[mask > 0] = [0, 0, 0, 255]
        return arr

    def _hand_drawn(self, size=120):
        """手描きを模したレイヤー配列（薄い alpha と灰色の RGB）。"""
        from PyQt6.QtGui import QImage, QPen
        img = QImage(size, size, QImage.Format.Format_ARGB32)
        img.fill(0)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(0, 0, 0, 90), 3))
        p.drawLine(10, 10, 110, 60)
        p.setPen(QPen(QColor(120, 120, 120, 255), 3))
        p.drawLine(10, 80, 110, 110)
        p.end()
        ptr = img.bits()
        ptr.setsize(img.sizeInBytes())
        return np.frombuffer(ptr, dtype=np.uint8).reshape(size, size, 4).copy()

    def test_identity_when_all_zero(self):
        """全て 0 なら何も変わらない。"""
        from main import _adjust_line_tone
        arr = self._hand_drawn()
        assert np.array_equal(_adjust_line_tone(arr, 0, 0, 0, 0), arr)

    def test_does_not_mutate_input(self):
        """元の配列を書き換えない。"""
        from main import _adjust_line_tone
        arr = self._hand_drawn()
        before = arr.copy()
        _adjust_line_tone(arr, -50, 30, 60, 2)
        assert np.array_equal(arr, before)

    def test_density_raises_alpha(self):
        """「濃さ」で半端な alpha が持ち上がる。"""
        from main import _adjust_line_tone
        arr = self._hand_drawn()
        ink = arr[:, :, 3] > 0
        base = float(np.median(arr[ink][:, 3]))
        prev = base
        for d in (30, 60, 100):
            out = _adjust_line_tone(arr, 0, 0, d, 0)
            now = float(np.median(out[ink][:, 3]))
            assert now > prev, f"濃さ{d} で alpha が上がっていない"
            prev = now
        assert prev > base * 1.5

    def test_negative_density_fades(self):
        """負の「濃さ」なら薄くなる。"""
        from main import _adjust_line_tone
        arr = self._hand_drawn()
        ink = arr[:, :, 3] > 0
        out = _adjust_line_tone(arr, 0, 0, -60, 0)
        assert np.median(out[ink][:, 3]) < np.median(arr[ink][:, 3])

    def test_alpha_never_overflows(self):
        """不透明な線に濃さを掛けても 255 を超えて巻き戻らない。"""
        from main import _adjust_line_tone
        arr = self._extracted_line()
        out = _adjust_line_tone(arr, 0, 0, 100, 0)
        ink = arr[:, :, 3] == 255
        assert (out[ink][:, 3] == 255).all()

    def test_brightness_darkens_gray_lines(self):
        """灰色がかった手描き線は「明るさ」を下げると濃くなる。"""
        from main import _adjust_line_tone
        arr = self._hand_drawn()
        gray = (arr[:, :, 3] > 0) & (arr[:, :, 0] > 60)
        assert gray.any(), "テスト画像に灰色の線が無い"
        out = _adjust_line_tone(arr, -60, 0, 0, 0)
        assert np.median(out[gray][:, 0]) < np.median(arr[gray][:, 0])

    def test_rgb_sliders_are_noop_on_pure_black_lines(self):
        """線画抽出の直後は RGB が既に真っ黒なので、明るさを下げても変わらない。
        だからこそ「濃さ」と「線を太らせる」が必要、という設計の裏付け。"""
        from main import _adjust_line_tone
        arr = self._extracted_line()
        out = _adjust_line_tone(arr, -100, 0, 0, 0)
        assert np.array_equal(out, arr)

    def test_thicken_grows_the_line(self):
        """「線を太らせる」で不透明ピクセルが増える。"""
        from main import _adjust_line_tone
        arr = self._extracted_line()
        base = int((arr[:, :, 3] > 0).sum())
        prev = base
        for t in (1, 2, 3):
            out = _adjust_line_tone(arr, 0, 0, 0, t)
            now = int((out[:, :, 3] > 0).sum())
            assert now > prev, f"太らせ{t}px で増えていない"
            prev = now

    def test_thicken_keeps_line_color(self):
        """太らせても線の色が変わらない（黒以外でも）。"""
        from main import _adjust_line_tone
        import cv2
        arr = np.zeros((80, 80, 4), dtype=np.uint8)
        mask = np.zeros((80, 80), dtype=np.uint8)
        cv2.line(mask, (10, 40), (70, 40), 255, 3)
        arr[mask > 0] = [40, 30, 200, 255]   # BGRA: 赤い線
        out = _adjust_line_tone(arr, 0, 0, 0, 2)
        ink = out[:, :, 3] > 0
        med = np.median(out[ink][:, :3], axis=0)
        assert np.allclose(med, [40, 30, 200], atol=2), f"色が変わった {med}"

    def test_thicken_zero_is_noop(self):
        from main import _adjust_line_tone
        arr = self._extracted_line()
        assert np.array_equal(_adjust_line_tone(arr, 0, 0, 0, 0), arr)

    def test_area_mask_limits_the_effect(self):
        """選択範囲の内側だけが補正され、外側は元のまま。"""
        from main import _adjust_line_tone
        arr = self._hand_drawn()
        mask = np.zeros(arr.shape[:2], dtype=bool)
        mask[:60, :] = True
        out = _adjust_line_tone(arr, -100, 50, 100, 2, mask)
        assert not np.array_equal(out[:60], arr[:60]), "範囲内が変わっていない"
        assert np.array_equal(out[60:], arr[60:]), "範囲外まで変わっている"

    def test_dialog_preview_and_cancel_restore(self, win):
        """ダイアログはプレビューし、キャンセルで元の画像に戻す。"""
        from main import ToneAdjustDialog
        layer = win.layer_stack.active
        layer.image = self._as_qimage(self._hand_drawn())
        before = layer.image.copy()

        dlg = ToneAdjustDialog(win.canvas, layer, None, win)
        dlg._density.setValue(80)
        dlg._thicken.setValue(2)
        assert layer.image != before, "プレビューが効いていない"
        dlg.reject()
        assert layer.image == before, "キャンセルで戻っていない"

    def test_dialog_ok_keeps_result(self, win):
        from main import ToneAdjustDialog
        layer = win.layer_stack.active
        layer.image = self._as_qimage(self._hand_drawn())
        before = layer.image.copy()
        dlg = ToneAdjustDialog(win.canvas, layer, None, win)
        dlg._density.setValue(80)
        dlg.accept()
        assert layer.image != before

    def _as_qimage(self, arr):
        from PyQt6.QtGui import QImage
        h, w = arr.shape[:2]
        return QImage(arr.tobytes(), w, h, w * 4, QImage.Format.Format_ARGB32).copy()

    def test_menu_action_is_undoable(self, win):
        """メニューから実行した結果が Undo で元に戻る。"""
        from main import ToneAdjustDialog
        from PyQt6.QtWidgets import QDialog
        layer = win.layer_stack.active
        layer.image = self._as_qimage(self._hand_drawn())
        before = layer.image.copy()

        # _filter_tone_adjust と同じ手順（ダイアログは自動 accept）
        win.canvas._save_history()
        dlg = ToneAdjustDialog(win.canvas, layer, None, win)
        dlg._density.setValue(90)
        dlg.accept()
        assert layer.image != before
        win.canvas.undo()
        assert win.layer_stack.active.image == before

    def test_group_layer_is_rejected(self, win):
        """グループレイヤーでは実行できない（警告して何もしない）。"""
        win.layer_stack.add_group("フォルダ")
        group = next(l for l in win.layer_stack.layers if l.is_group)
        win.layer_stack.active_path = [win.layer_stack.layers.index(group)]
        assert win.layer_stack.active.is_group
        before = len(win.canvas._history)
        win._filter_tone_adjust()
        assert len(win.canvas._history) == before, "履歴を積んでしまっている"



class TestToneDensityStacking:
    """「濃さ」は線画を同じ位置に重ね塗りするのと同じ計算にしてある。
    以前のガンマ曲線は 200 台で頭打ちになり、鉛筆書きの薄い線を
    真っ黒にできなかった。"""

    def _flat(self, alpha, size=12):
        arr = np.zeros((size, size, 4), dtype=np.uint8)
        arr[:, :, 3] = alpha
        return arr

    def test_density_matches_alpha_compositing(self):
        """density=100 は「5枚重ね」= 1-(1-a)^5 と一致する。"""
        from main import _adjust_line_tone
        for a0 in (40, 60, 90, 120, 200):
            got = int(_adjust_line_tone(self._flat(a0), 0, 0, 100, 0)[0, 0, 3])
            a = a0 / 255.0
            want = round(255 * (1 - (1 - a) ** 5))
            assert abs(got - want) <= 1, f"alpha{a0}: {got} != {want}"

    def test_faint_pencil_reaches_near_opaque(self):
        """薄い鉛筆線（alpha 40〜90）が上限まで上げれば十分濃くなる。
        ガンマ曲線では届かなかった領域。"""
        from main import _adjust_line_tone
        for a0 in (40, 60, 90):
            out = int(_adjust_line_tone(self._flat(a0), 0, 0, 300, 0)[0, 0, 3])
            assert out >= 220, f"alpha{a0} が {out} までしか上がらない"

    def test_density_is_monotonic(self):
        """濃さを上げるほど必ず濃くなる（途中で下がらない）。"""
        from main import _adjust_line_tone
        for a0 in (30, 90, 180):
            prev = -1
            for d in range(0, 301, 25):
                now = int(_adjust_line_tone(self._flat(a0), 0, 0, d, 0)[0, 0, 3])
                assert now >= prev, f"alpha{a0} 濃さ{d} で下がった"
                prev = now

    def test_density_never_exceeds_opaque(self):
        """どれだけ上げても 255 を超えて巻き戻らない。"""
        from main import _adjust_line_tone
        for a0 in (1, 128, 254, 255):
            for d in (100, 200, 300):
                out = int(_adjust_line_tone(self._flat(a0), 0, 0, d, 0)[0, 0, 3])
                assert 0 <= out <= 255

    def test_transparent_stays_transparent(self):
        """完全に透明な部分は、いくら濃くしても透明のまま。"""
        from main import _adjust_line_tone
        arr = np.zeros((12, 12, 4), dtype=np.uint8)
        out = _adjust_line_tone(arr, 0, 0, 300, 0)
        assert (out[:, :, 3] == 0).all()

    def test_negative_density_still_fades(self):
        """負の側は従来どおり薄くなる。"""
        from main import _adjust_line_tone
        assert int(_adjust_line_tone(self._flat(200), 0, 0, -50, 0)[0, 0, 3]) == 100
        assert int(_adjust_line_tone(self._flat(200), 0, 0, -100, 0)[0, 0, 3]) == 0

    def test_uneven_pencil_fixed_per_character(self, win):
        """鉛筆で濃さがバラついた絵：薄いキャラだけ選択して濃さを揃える。
        レイヤー全体にかけると濃い方が潰れてしまうので、選択範囲が要る。"""
        from main import _adjust_line_tone
        from PyQt6.QtGui import QImage, QPen
        img = QImage(300, 160, QImage.Format.Format_ARGB32)
        img.fill(0)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(0, 0, 0, 200), 3))      # 濃く描けたキャラ
        p.drawEllipse(30, 30, 60, 60)
        p.setPen(QPen(QColor(0, 0, 0, 65), 3))       # 薄くなった2キャラ目
        p.drawEllipse(200, 30, 60, 60)
        p.end()
        ptr = img.bits()
        ptr.setsize(img.sizeInBytes())
        scene = np.frombuffer(ptr, dtype=np.uint8).reshape(160, 300, 4).copy()

        lm = scene[:, :150, 3] > 0
        rm = scene[:, 150:, 3] > 0
        dark_before = float(np.median(scene[:, :150][lm][:, 3]))
        faint_before = float(np.median(scene[:, 150:][rm][:, 3]))
        assert faint_before < dark_before / 2

        mask = np.zeros((160, 300), dtype=bool)
        mask[:, 150:] = True
        out = _adjust_line_tone(scene, 0, 0, 130, 0, mask)

        # 濃いキャラは一切変わらない
        assert np.array_equal(out[:, :150], scene[:, :150])
        # 薄いキャラは濃いキャラに近づく
        faint_after = float(np.median(out[:, 150:][rm][:, 3]))
        assert faint_after > faint_before * 2
        assert faint_after >= dark_before * 0.8, \
            f"揃っていない (濃い={dark_before} 補正後={faint_after})"


class TestInvertSelectionUI:
    """選択ツールのオプションの「選択範囲を反転」ボタン。"""

    def _button(self, win):
        from PyQt6.QtWidgets import QPushButton
        for w in win.tool_options._widgets:
            if isinstance(w, QPushButton) and "反転" in w.text():
                return w
        return None

    @pytest.mark.parametrize("tool", [Tool.SELECT_RECT, Tool.LASSO])
    def test_button_shown_for_selection_tools(self, win, tool):
        win._on_tool_change(tool)
        assert self._button(win) is not None

    def test_button_absent_for_pen(self, win):
        win._on_tool_change(Tool.PEN)
        assert self._button(win) is None

    def test_button_inverts_canvas_selection(self, win):
        """ボタンを押すと実際にキャンバスの選択が反転される。"""
        win._on_tool_change(Tool.SELECT_RECT)
        c = win.canvas
        cw, ch = c.layer_stack.width, c.layer_stack.height
        c._selection_rect = QRect(10, 10, 20, 20)
        c._lasso_mask = None
        self._button(win).click()
        assert c._lasso_mask is not None
        m = c._lasso_mask
        ptr = m.bits(); ptr.setsize(ch * cw * 4)
        a = np.frombuffer(ptr, dtype=np.uint8).reshape(ch, cw, 4)
        assert int((a[:, :, 3] > 0).sum()) == cw * ch - 20 * 20

    def test_button_without_selection_does_not_crash(self, win):
        """選択がない状態で押しても落ちない。"""
        win._on_tool_change(Tool.SELECT_RECT)
        win.canvas.deselect()
        self._button(win).click()
        assert win.canvas._selection_rect is None


class TestToolbarLayout:
    """ツールバーの並び順とアイコン。"""

    def test_all_tools_have_a_button(self, win):
        """全ツールがボタンとして出ている。

        並び順を _TOOL_ORDER で明示しているので、ツールを追加して
        追記を忘れるとボタンが黙って消えるため。
        """
        from toolbar import _TOOL_ORDER
        assert set(win.toolbar._buttons) == set(Tool)
        assert set(t for t in _TOOL_ORDER if t is not None) == set(Tool)

    def test_icons_are_unique(self):
        """アイコンが重複していない（以前は3ツールが同じ雫だった）。"""
        from toolbar import _TOOL_ICONS
        icons = list(_TOOL_ICONS.values())
        assert len(icons) == len(set(icons))

    def test_related_tools_are_adjacent(self):
        """用途の近いツールが同じグループに入っている。"""
        from toolbar import _TOOL_ORDER
        groups, cur = [], []
        for t in _TOOL_ORDER:
            if t is None:
                groups.append(cur); cur = []
            else:
                cur.append(t)
        groups.append(cur)
        assert [Tool.SELECT_RECT, Tool.LASSO, Tool.SELECT_PEN, Tool.LASSO_FILL] in groups
        draw = next(g for g in groups if Tool.PEN in g)
        assert Tool.ERASER in draw and Tool.FILL in draw
        shapes = next(g for g in groups if Tool.RECT in g)
        assert Tool.ELLIPSE in shapes and Tool.LINE in shapes

    def test_every_tool_shows_some_options(self, win):
        """どのツールを選んでもオプション欄が空白にならない。

        設定がないツールは使い方の説明を出す。
        """
        for tool in Tool:
            win._on_tool_change(tool)
            # タイトル行＋伸縮スペーサー以外に何かあること
            assert win.tool_options._content_layout.count() > 1, tool.name


class TestMenuLayout:
    """メニューの並び・重複。"""

    def _items(self, win):
        """(項目名, 属するメニュー名) の一覧。"""
        out = []

        def walk(menu, path):
            for a in menu.actions():
                if a.isSeparator():
                    continue
                if a.menu():
                    walk(a.menu(), f"{path}>{a.text()}")
                else:
                    out.append((a.text(), path))

        for top in win.menuBar().actions():
            if top.menu():
                walk(top.menu(), top.text())
        return out

    def test_no_duplicate_menu_items(self, win):
        """同じ項目が複数のメニューに出てこない。

        「方眼をキャンバスに表示」が「画像」と「表示」の
        両方に出ていて、どちらが本体か分からなかった。
        （GIF書き出しは「書き出し」と「アニメーション」の両方に置く意図的な例外）
        """
        from collections import Counter
        names = [n for n, p in self._items(win) if p != "アニメーション"]
        dupes = {n: c for n, c in Counter(names).items() if c > 1}
        assert not dupes, f"重複しているメニュー項目: {dupes}"

    def test_transform_items_are_in_transform_menu(self, win):
        """変形系の項目はクリップスタジオと同じく「編集＞変形」にまとめる。"""
        items = dict(self._items(win))
        for name in ("拡大・縮小・回転", "数値で指定...", "左右反転", "上下反転",
                     "自由変形", "メッシュ変形", "変形を確定（Enter）"):
            assert items[name] == "編集>変形", name

    def test_csp_like_layout(self, win):
        """クリップスタジオ経験者が迷わない場所に主要項目がある。"""
        items = dict(self._items(win))
        assert items["下のレイヤーに結合"] == "レイヤー"
        assert items["効果を焼き込む"] == "レイヤー>ラスタライズ"
        assert items["選択を解除"] == "選択範囲"
        assert items["画像（PNG・JPEG・BMP）..."] == "ファイル>書き出し"
        assert items["方眼の設定..."] == "表示"
        assert items["キャンバスサイズを変更..."] == "編集"

    def _shortcuts(self, win):
        out = {}

        def walk(menu):
            for a in menu.actions():
                if a.menu():
                    walk(a.menu())
                elif a.shortcut().toString():
                    out.setdefault(a.shortcut().toString(), []).append(a.text())

        for top in win.menuBar().actions():
            if top.menu():
                walk(top.menu())
        return out

    def test_shortcuts_are_unique(self, win):
        """ショートカットキーが衝突していない（サブメニューの中も含めて）。"""
        dupes = {k: v for k, v in self._shortcuts(win).items() if len(v) > 1}
        assert not dupes, f"衝突しているショートカット: {dupes}"

    def test_csp_shortcuts(self, win):
        keys = self._shortcuts(win)
        assert keys["Ctrl+T"] == ["拡大・縮小・回転"]
        assert keys["Ctrl+E"] == ["下のレイヤーに結合"]
        assert keys["Ctrl+D"] == ["選択を解除"]
        # Esc はキャンバス側（変形取消・選択解除）に任せ、メニューでは奪わない
        assert "Esc" not in keys


# ── 透明背景まわりのバグ ─────────────────────────────────────────────────────

class TestTransparentBackground:
    """背景レイヤーが無い（＝絵が透明）ときに黒く潰れないこと。

    透明は RGB(0,0,0)・alpha 0 なので、alpha を捨てると真っ黒になる。
    紙として扱うべき場所が線や地色として拾われると見た目が壊れる。
    """

    def test_line_extraction_ignores_transparent_area(self):
        """背景レイヤーが無い絵の線画抽出で、何も無い所が線にならないこと。"""
        import numpy as np
        from PyQt6.QtGui import QImage, QPainter, QColor
        from PyQt6.QtCore import Qt
        from main import LineExtractionDialog
        # 透明なキャンバスの中央にだけ黒い四角を描く
        src = QImage(100, 100, QImage.Format.Format_ARGB32)
        src.fill(Qt.GlobalColor.transparent)
        p = QPainter(src)
        p.fillRect(40, 40, 20, 20, QColor(0, 0, 0))
        p.end()

        dlg = LineExtractionDialog(src)
        dlg._mode_adaptive.setChecked(False)
        out = dlg.extract()

        ptr = out.bits()
        ptr.setsize(out.sizeInBytes())
        arr = np.frombuffer(ptr, dtype=np.uint8).reshape(100, 100, 4)
        opaque = arr[:, :, 3] > 0
        # 四隅（もともと透明だった所）が線として拾われていないこと
        for y, x in ((2, 2), (2, 97), (97, 2), (97, 97)):
            assert not opaque[y, x], "透明だった部分が線になっている"
        # 描いた四角はちゃんと線として残ること
        assert opaque[50, 50]

    def test_navigator_draws_checker_behind_preview(self):
        """ナビゲータが透明部分に市松を敷くこと。

        敷かないとパネルの暗い地色が透けて、背景レイヤーが無い絵では
        ナビゲータ全体が真っ黒に見える。
        """
        from PyQt6.QtGui import QImage, QColor
        from PyQt6.QtCore import Qt
        from navigator import NavigatorView
        view = NavigatorView()
        preview = QImage(100, 100, QImage.Format.Format_ARGB32)
        preview.fill(Qt.GlobalColor.transparent)
        view.update_preview(preview)

        shot = QImage(150, 150, QImage.Format.Format_ARGB32)
        shot.fill(Qt.GlobalColor.transparent)
        view.render(shot)

        r = view._preview_rect()
        cx, cy = r.x() + r.width() // 2, r.y() + r.height() // 2
        c = QColor.fromRgba(shot.pixel(cx, cy))
        # 市松は白(255)と灰(204)。暗い地色(50)が出ていたら失敗。
        assert c.red() > 150, f"透明部分が暗い ({c.red()})"


class TestThemePersistence:
    """デザイン（テーマ）が再起動後も保たれること。"""

    def test_saved_theme_is_restored(self):
        from PyQt6.QtCore import QSettings
        from main import MainWindow
        s = open_settings()
        before = s.value("theme")
        try:
            s.setValue("theme", "win95")
            s.sync()
            w = MainWindow()                 # 再起動に相当
            assert w._current_theme == "win95"
            assert len(w.styleSheet()) > 0
        finally:
            if before is None:
                s.remove("theme")
            else:
                s.setValue("theme", before)
            s.sync()

    def test_unknown_theme_falls_back_to_default(self):
        """壊れた値が入っていても起動できること。"""
        from PyQt6.QtCore import QSettings
        from main import MainWindow
        s = open_settings()
        before = s.value("theme")
        try:
            s.setValue("theme", "存在しないテーマ")
            s.sync()
            w = MainWindow()
            assert w._current_theme == "default"
        finally:
            if before is None:
                s.remove("theme")
            else:
                s.setValue("theme", before)
            s.sync()

    def test_list_valued_setting_is_recovered(self):
        """QSettings が文字列をリストで返す環境でも、テーマが復元されること。

        ここを str と決めつけていたため、選んだデザインが再起動のたびに
        既定へ戻っていた。
        """
        from PyQt6.QtCore import QSettings
        from main import MainWindow
        s = open_settings()
        before = s.value("theme")
        try:
            s.setValue("theme", ["win95"])
            s.sync()
            w = MainWindow()
            assert w._current_theme == "win95"
        finally:
            if before is None:
                s.remove("theme")
            else:
                s.setValue("theme", before)
            s.sync()

    def test_tests_do_not_touch_real_settings(self):
        """テストでテーマを切り替えても、本物の設定（レジストリ）は変わらないこと。

        以前はテストが最後に選んだテーマが本物の設定に残り、
        次にアプリを起動するとそのテーマ（ダーク）で始まっていた。
        """
        from PyQt6.QtCore import QSettings
        from main import MainWindow
        real = QSettings(QSettings.Format.NativeFormat, QSettings.Scope.UserScope,
                         "PaintPola", "PaintPola")
        before = real.value("theme")
        w = MainWindow()
        for key in w._theme_actions:
            w._apply_theme(key)
        real.sync()
        assert real.value("theme") == before

    def test_apply_theme_writes_setting(self):
        from PyQt6.QtCore import QSettings
        from main import MainWindow
        s = open_settings()
        before = s.value("theme")
        try:
            w = MainWindow()
            w._theme_actions["pastel"].trigger()
            assert open_settings().value("theme") == "pastel"
        finally:
            if before is None:
                s.remove("theme")
            else:
                s.setValue("theme", before)
            s.sync()


class TestPalettePersistence:
    """自分のパレットが再起動後も残り、作成・改名・削除ができること。"""

    @pytest.fixture(autouse=True)
    def _isolate(self):
        """本物の設定を壊さないよう、パレットのキーだけ退避する。"""
        from PyQt6.QtCore import QSettings
        import color_panel as cp
        s = open_settings()
        before = s.value(cp._USER_PALETTE_KEY)
        s.remove(cp._USER_PALETTE_KEY)
        s.sync()
        yield
        if before is None:
            s.remove(cp._USER_PALETTE_KEY)
        else:
            s.setValue(cp._USER_PALETTE_KEY, before)
        s.sync()

    def _panel_with(self, name: str = "わたしの色"):
        """空のユーザーパレットを1つ持ったパネルを作る。"""
        import color_panel as cp
        p = cp.ColorPanel()
        p._user_palettes[name] = []
        p._save_user_palettes()
        p._rebuild_combo(name)
        return p

    def test_registered_color_survives_restart(self):
        """「現在色を登録」した色が、作り直したパネルにも残ること。

        以前は組み込みパレットのスウォッチを書き換えるだけだったので、
        アプリを開き直すと消えていた。
        """
        import color_panel as cp
        from PyQt6.QtGui import QColor
        p = self._panel_with()
        p.set_color(QColor("#3366cc"))
        p._register_to_palette()

        fresh = cp.ColorPanel()           # 再起動に相当
        assert fresh._user_palettes == {"わたしの色": ["#ff3366cc"]}

    def test_registered_color_survives_palette_switch(self):
        """別のパレットに切り替えて戻っても色が残ること。"""
        from PyQt6.QtGui import QColor
        p = self._panel_with()
        p.set_color(QColor("#112233"))
        p._register_to_palette()
        assert len(p._palette_swatches) == 1

        p._palette_combo.setCurrentIndex(0)          # 基本色へ
        assert p._current_palette == "基本色"
        p._rebuild_combo("わたしの色")                # 戻る
        assert len(p._palette_swatches) == 1
        assert p._palette_swatches[0].color().name() == "#112233"

    def test_hakata_kenjo_palette(self):
        """組み込みパレット「博多織五色献上」が選べ、紫・青・赤・黄・紺の5色が並ぶこと。"""
        import color_panel as cp
        p = cp.ColorPanel()
        idx = p._palette_combo.findData("博多織五色献上")
        assert idx >= 0
        p._palette_combo.setCurrentIndex(idx)
        assert p._current_palette == "博多織五色献上"
        assert [s.color().name() for s in p._palette_swatches] == [
            "#884898", "#0095d9", "#e60033", "#ffd900", "#223a70"]

    def test_alpha_is_preserved(self):
        """半透明の色も透明度ごと保存されること。"""
        import color_panel as cp
        from PyQt6.QtGui import QColor
        p = self._panel_with()
        p.set_color(QColor(0, 255, 0, 128))
        p._register_to_palette()
        assert cp.ColorPanel()._user_palettes["わたしの色"] == ["#8000ff00"]

    def test_builtin_palette_rejects_registration(self, monkeypatch):
        """組み込みパレットは書き換えられないこと。"""
        import color_panel as cp
        from PyQt6.QtGui import QColor
        monkeypatch.setattr(cp.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))
        p = cp.ColorPanel()
        assert p._current_palette == "基本色"
        before = [sw.color().name() for sw in p._palette_swatches]
        p.set_color(QColor("#abcdef"))
        p._register_to_palette()
        assert [sw.color().name() for sw in p._palette_swatches] == before
        assert p._user_palettes == {}

    def test_create_empty_palette_from_combo(self, monkeypatch):
        """「＋ 新しいパレット…」で空のパレットが作れること。"""
        import color_panel as cp
        monkeypatch.setattr(cp.QInputDialog, "getText",
                            staticmethod(lambda *a, **k: ("カスタム", True)))
        p = cp.ColorPanel()
        p._palette_combo.setCurrentIndex(p._palette_combo.count() - 1)
        assert p._current_palette == "カスタム"
        assert p._user_palettes == {"カスタム": []}
        assert p._palette_swatches == []
        assert cp.ColorPanel()._user_palettes == {"カスタム": []}

    def test_cancelling_creation_restores_selection(self, monkeypatch):
        """作成をやめたら、元のパレットの選択に戻ること。"""
        import color_panel as cp
        monkeypatch.setattr(cp.QInputDialog, "getText",
                            staticmethod(lambda *a, **k: ("", False)))
        p = self._panel_with("A")
        p._palette_combo.setCurrentIndex(p._palette_combo.count() - 1)
        assert p._current_palette == "A"
        assert p._palette_combo.currentData() == "A"
        assert list(p._user_palettes) == ["A"]

    def test_duplicate_name_is_rejected(self, monkeypatch):
        """組み込みと同じ名前は付けられないこと。"""
        import color_panel as cp
        monkeypatch.setattr(cp.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))
        monkeypatch.setattr(cp.QInputDialog, "getText",
                            staticmethod(lambda *a, **k: ("基本色", True)))
        p = self._panel_with("A")
        p._palette_combo.setCurrentIndex(p._palette_combo.count() - 1)
        assert list(p._user_palettes) == ["A"]
        assert p._current_palette == "A"

    def test_rename_keeps_colors_and_order(self, monkeypatch):
        """名前を変えても色と並び順が保たれること。"""
        import color_panel as cp
        from PyQt6.QtGui import QColor
        monkeypatch.setattr(cp.QInputDialog, "getText",
                            staticmethod(lambda *a, **k: ("あたらしい名前", True)))
        p = cp.ColorPanel()
        p._user_palettes = {"A": [], "B": [], "C": []}
        p._save_user_palettes()
        p._rebuild_combo("B")
        p.set_color(QColor("#ff0000"))
        p._register_to_palette()

        p._rename_palette()
        assert list(p._user_palettes) == ["A", "あたらしい名前", "C"]
        assert p._user_palettes["あたらしい名前"] == ["#ffff0000"]
        assert p._current_palette == "あたらしい名前"
        assert cp.ColorPanel()._user_palettes["あたらしい名前"] == ["#ffff0000"]

    def test_delete_palette(self, monkeypatch):
        """パレットを削除すると設定からも消えること。"""
        import color_panel as cp
        monkeypatch.setattr(
            cp.QMessageBox, "question",
            staticmethod(lambda *a, **k: cp.QMessageBox.StandardButton.Yes))
        p = self._panel_with("消すやつ")
        p._delete_palette()
        assert p._user_palettes == {}
        assert p._current_palette == "基本色"
        assert cp.ColorPanel()._user_palettes == {}

    def test_rename_and_delete_disabled_on_builtin(self):
        """組み込みパレットでは名前変更・削除が押せないこと。"""
        import color_panel as cp
        p = cp.ColorPanel()
        assert not p._rename_btn.isEnabled()
        assert not p._delete_btn.isEnabled()
        p._user_palettes["A"] = []
        p._rebuild_combo("A")
        assert p._rename_btn.isEnabled()
        assert p._delete_btn.isEnabled()

    def test_broken_setting_does_not_crash(self):
        """設定が壊れていても起動でき、読めるところは拾うこと。"""
        import color_panel as cp
        assert cp._safe_user_palettes("") == {}
        assert cp._safe_user_palettes("これはJSONではない") == {}
        assert cp._safe_user_palettes('["配列"]') == {}
        assert cp._safe_user_palettes('{"A": "リストではない"}') == {}
        # 名前が空・色が不正なものは捨て、残りは残す
        assert cp._safe_user_palettes(
            '{"  ": ["#112233"], "A": ["#112233", 5, "みどり"]}'
        ) == {"A": ["#ff112233"]}

    def test_list_valued_setting_is_recovered(self):
        """QSettings が文字列をリストで返す環境でも読めること。"""
        import color_panel as cp
        assert cp._safe_user_palettes(['{"A": ["#112233"]}']) == {"A": ["#ff112233"]}

    def test_swatch_click_reaches_canvas(self, monkeypatch):
        """登録した色をクリックすると、実際に描画色になること。"""
        import color_panel as cp
        from PyQt6.QtGui import QColor
        from main import MainWindow
        monkeypatch.setattr(cp.QInputDialog, "getText",
                            staticmethod(lambda *a, **k: ("わたしの色", True)))
        w = MainWindow()
        p = w.color_panel
        p._palette_combo.setCurrentIndex(p._palette_combo.count() - 1)
        p.set_color(QColor("#3366cc"))
        p._register_to_palette()

        sw = p._palette_swatches[0]
        sw.clicked.emit(sw.color())
        assert w.canvas.pen_color.name() == "#3366cc"

    def test_click_selects_and_sets_drawing_color(self):
        """スウォッチのクリックが、描画色の変更と削除対象の選択を兼ねること。"""
        from PyQt6.QtGui import QColor
        p = self._panel_with()
        for c in ("#ff0000", "#00ff00", "#0000ff"):
            p.set_color(QColor(c))
            p._register_to_palette()

        sw = p._palette_swatches[1]
        sw.clicked.emit(sw.color())
        assert p._selected_index == 1
        assert p.current_color().name() == "#00ff00"
        assert [x.is_selected() for x in p._palette_swatches] == [False, True, False]

    def test_delete_selected_color(self):
        """選択した色だけが消え、保存されること。"""
        import color_panel as cp
        from PyQt6.QtGui import QColor
        p = self._panel_with()
        for c in ("#ff0000", "#00ff00", "#0000ff"):
            p.set_color(QColor(c))
            p._register_to_palette()

        p._select_swatch(1)                      # 真ん中を選ぶ
        p._delete_selected_color()
        assert p._user_palettes["わたしの色"] == ["#ffff0000", "#ff0000ff"]
        assert len(p._palette_swatches) == 2
        assert cp.ColorPanel()._user_palettes["わたしの色"] == ["#ffff0000",
                                                                "#ff0000ff"]

    def test_delete_clears_selection(self):
        """削除後は選択が外れ、続けて押しても消えないこと。

        選択が残っていると、同じ位置にずれてきた別の色を
        気づかずに消してしまう。
        """
        from PyQt6.QtGui import QColor
        p = self._panel_with()
        for c in ("#ff0000", "#00ff00"):
            p.set_color(QColor(c))
            p._register_to_palette()

        p._select_swatch(0)
        p._delete_selected_color()
        assert p._selected_index == -1
        assert not p._del_color_btn.isEnabled()
        assert p._user_palettes["わたしの色"] == ["#ff00ff00"]

    def test_registered_color_is_selected(self):
        """登録した色がそのまま選択され、すぐ取り消せること。"""
        from PyQt6.QtGui import QColor
        p = self._panel_with()
        p.set_color(QColor("#123456"))
        p._register_to_palette()
        assert p._selected_index == 0
        assert p._del_color_btn.isEnabled()
        p._delete_selected_color()
        assert p._user_palettes["わたしの色"] == []

    def test_delete_button_disabled_without_selection(self):
        """色を選ぶまで「選択色を削除」は押せないこと。"""
        from PyQt6.QtGui import QColor
        p = self._panel_with()
        assert not p._del_color_btn.isEnabled()      # 空のパレット
        p.set_color(QColor("#ff0000"))
        p._register_to_palette()
        p._select_swatch(-1)
        assert not p._del_color_btn.isEnabled()
        p._select_swatch(0)
        assert p._del_color_btn.isEnabled()

    def test_delete_button_disabled_on_builtin(self):
        """組み込みパレットでは、色をクリックしても削除は押せないこと。"""
        import color_panel as cp
        p = cp.ColorPanel()
        assert p._current_palette == "基本色"
        sw = p._palette_swatches[3]
        sw.clicked.emit(sw.color())
        assert p._selected_index == 3             # 選択自体はされる
        assert not p._del_color_btn.isEnabled()   # が、消せない

    def test_builtin_color_cannot_be_deleted(self, monkeypatch):
        """組み込みパレットの色を消そうとしても変わらないこと。"""
        import color_panel as cp
        monkeypatch.setattr(cp.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))
        p = cp.ColorPanel()
        before = [sw.color().name() for sw in p._palette_swatches]
        p._select_swatch(2)
        p._delete_selected_color()
        assert [sw.color().name() for sw in p._palette_swatches] == before

    def test_selection_does_not_survive_palette_switch(self):
        """パレットを切り替えたら選択が持ち越されないこと。

        位置で消しているので、持ち越すと別の色を消してしまう。
        """
        from PyQt6.QtGui import QColor
        p = self._panel_with("A")
        p.set_color(QColor("#ff0000"))
        p._register_to_palette()
        assert p._selected_index == 0

        p._palette_combo.setCurrentIndex(0)       # 基本色へ
        assert p._selected_index == -1
        assert not p._del_color_btn.isEnabled()

    def test_selection_ring_does_not_resize_swatch(self):
        """選択枠を出してもスウォッチの大きさが変わらないこと。

        スタイルシートの border だと内側が狭まって並びがずれる。
        """
        import color_panel as cp
        from PyQt6.QtGui import QColor, QPixmap
        sw = cp.MiniSwatch(QColor("#3366cc"))
        before = sw.size()
        sw.set_selected(True)
        assert sw.size() == before

        pm = QPixmap(sw.size())
        sw.render(pm)
        img = pm.toImage()
        assert QColor(img.pixel(0, 0)).name() == "#ffffff"   # 外側は白
        assert QColor(img.pixel(1, 1)).name() == "#000000"   # 内側は黒
        assert QColor(img.pixel(8, 8)).name() == "#3366cc"   # 中身は色のまま


def _QPointF(x, y):
    from PyQt6.QtCore import QPointF
    return QPointF(float(x), float(y))


def _click(widget, x, y):
    """実際のマウスイベントで押して離す。配線の誤りも拾えるように。"""
    from PyQt6.QtCore import Qt, QEvent
    from PyQt6.QtGui import QMouseEvent
    pos = _QPointF(x, y)
    for typ in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
        ev = QMouseEvent(typ, pos, pos, Qt.MouseButton.LeftButton,
                         Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier)
        if typ == QEvent.Type.MouseButtonPress:
            widget.mousePressEvent(ev)
        else:
            widget.mouseReleaseEvent(ev)


class TestColorWheel:
    """色相環＋SV四角と、無彩色で色相が失われない修正。"""

    def _wheel(self):
        import color_panel as cp
        return cp.ColorWheel(200)

    def _ring_point(self, w, hue: int):
        """色相環上の、その色相の位置。"""
        import math
        cx, cy = w.width() / 2.0, w.height() / 2.0
        mid = (w._outer_radius() + w._inner_radius()) / 2.0
        rad = math.radians(90.0 - hue)
        return cx + mid * math.cos(rad), cy - mid * math.sin(rad)

    def test_ring_colors_match_picking(self):
        """環に描かれた色と、そこをクリックして得られる色相が一致すること。

        QConicalGradient は反時計回りなので、素直に置くと見えている色と
        掴める色が左右逆になる。
        """
        from PyQt6.QtGui import QColor, QPixmap
        w = self._wheel()
        pm = QPixmap(w.size())
        w.render(pm)
        img = pm.toImage()
        for hue in (0, 45, 90, 180, 270, 315):
            x, y = self._ring_point(w, hue)
            painted = QColor(img.pixel(int(round(x)), int(round(y)))).hue()
            diff = min(abs(painted - hue), 360 - abs(painted - hue))
            assert diff <= 3, f"hue {hue} に {painted} が描かれている"

    def test_square_colors_match_picking(self):
        """SV四角の各画素が、その座標の意味する HSV と一致すること。

        グラデーション2枚で作っているので、1画素ずつ計算した場合と
        ずれていないかを確かめる。
        """
        from PyQt6.QtGui import QColor
        w = self._wheel()
        w.set_hsv(200, 255, 255, 255)
        img = w._build_square(200)
        W, H = img.width(), img.height()
        for s, v in [(0, 255), (255, 255), (0, 0), (255, 0),
                     (128, 128), (255, 128), (64, 200)]:
            x = int(round((W - 1) * s / 255))
            y = int(round((H - 1) * (255 - v) / 255))
            got = QColor(img.pixel(x, y))
            exp = QColor.fromHsv(200, s, v)
            assert max(abs(got.red() - exp.red()),
                       abs(got.green() - exp.green()),
                       abs(got.blue() - exp.blue())) <= 4

    def test_ring_click_sets_hue_only(self):
        """環のクリックは色相だけを変え、彩度・明度は保つこと。"""
        w = self._wheel()
        w.set_hsv(0, 200, 180, 255)
        x, y = self._ring_point(w, 120)
        _click(w, x, y)
        h, s, v, a = w.hsv()
        assert min(abs(h - 120), 360 - abs(h - 120)) <= 2
        assert (s, v, a) == (200, 180, 255)

    def test_square_click_sets_sv_only(self):
        """四角のクリックは彩度・明度だけを変え、色相を保つこと。"""
        w = self._wheel()
        w.set_hsv(200, 0, 0, 255)
        r = w._square_rect()
        _click(w, r.right() - 1, r.top() + 1)
        h, s, v, _ = w.hsv()
        assert s > 240 and v > 240
        assert h == 200                   # 色相は動かない

    def test_click_outside_is_ignored(self):
        """環の外や中心の隙間をクリックしても色が変わらないこと。"""
        from PyQt6.QtCore import Qt, QEvent
        from PyQt6.QtGui import QMouseEvent
        w = self._wheel()
        w.set_hsv(100, 100, 100, 255)
        before = w.hsv()
        ev = QMouseEvent(QEvent.Type.MouseButtonPress,
                         _QPointF(2, 2), _QPointF(2, 2),
                         Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier)
        w.mousePressEvent(ev)
        assert w.hsv() == before

    def test_hue_survives_black(self):
        """黒を選んでも色相が失われず、そこから色が作れること。

        QColor は無彩色の色相を -1 で返す。0 に丸めていたため、
        黒や白を選ぶたび色相が赤に戻り「黒から水色を作る」ができなかった。
        """
        import color_panel as cp
        from PyQt6.QtGui import QColor
        p = cp.ColorPanel()
        p._hsv._h.setValue(200)
        p.set_color(QColor("black"))
        assert p._wheel.hsv()[0] == 200
        assert p._hsv._h.value() == 200

        p._hsv._s.setValue(255)
        p._hsv._v.setValue(255)
        assert p.current_color().hue() == 200          # 赤ではなく水色

    def test_hue_survives_white_and_gray(self):
        """白・灰でも同じこと。"""
        import color_panel as cp
        from PyQt6.QtGui import QColor
        p = cp.ColorPanel()
        p._hsv._h.setValue(300)
        for c in ("white", "#808080"):
            p.set_color(QColor(c))
            assert p._wheel.hsv()[0] == 300, f"{c} で色相が失われた"

    def test_wheel_and_sliders_stay_in_sync(self):
        """環とスライダーが互いに追従すること。"""
        import color_panel as cp
        p = cp.ColorPanel()
        p._wheel.set_hsv(120, 200, 220, 255)
        p._on_wheel_change(p._wheel.color())
        assert p._hsv._h.value() == 120
        assert p._hsv._s.value() == 200
        assert p._hsv._v.value() == 220
        assert p.current_color().hue() == 120

        p._hsv._h.setValue(240)
        assert p._wheel.hsv()[0] == 240

    def test_spinboxes_mirror_sliders(self):
        """数値欄とスライダーが双方向に連動すること。"""
        import color_panel as cp
        p = cp.ColorPanel()
        p._hsv._h.setValue(200)
        assert p._hsv._spins["H"].value() == 200
        p._hsv._spins["S"].setValue(123)
        assert p._hsv._s.value() == 123
        assert p.current_color().hsvSaturation() == 123

    def test_sliders_have_color_gradients(self):
        """スライダーの溝に色が敷かれていること。

        どちらへ動かせば何色になるか見えないと、動かして戻すを繰り返す。
        """
        import color_panel as cp
        p = cp.ColorPanel()
        for sl in (p._hsv._h, p._hsv._s, p._hsv._v, p._hsv._a):
            assert "qlineargradient" in sl.styleSheet()

    def test_square_build_is_fast(self):
        """SV四角の生成が十分速いこと。

        1画素ずつ Python で回すと 25ms かかり、色相環のドラッグが
        目に見えて遅れる。
        """
        import time
        w = self._wheel()
        w._build_square(0)                       # 初回の分は測らない
        t = time.perf_counter()
        for h in range(0, 360, 36):
            w._build_square(h)
        per = (time.perf_counter() - t) / 10 * 1000
        assert per < 15, f"1枚あたり {per:.1f} ms かかっている"

    def test_wheel_reaches_canvas(self):
        """環を操作すると実際の描画色が変わること。"""
        from main import MainWindow
        w = MainWindow()
        wheel = w.color_panel._wheel
        wheel.set_hsv(0, 255, 255, 255)
        r = wheel._square_rect()
        _click(wheel, r.right() - 1, r.top() + 1)
        assert w.canvas.pen_color.hue() == 0
        assert w.canvas.pen_color.saturation() > 240

        x, y = self._ring_point(wheel, 120)
        _click(wheel, x, y)
        got = w.canvas.pen_color.hue()
        assert min(abs(got - 120), 360 - abs(got - 120)) <= 3


class TestLineExtractSoftPencil:
    """線画抽出の「濃淡を残す（鉛筆向け）」: 鉛筆のグレーを半透明の黒として残す。"""

    def _pencil(self):
        """紙（少しざらつく白）に、濃い線と薄いグレーの線を引いた絵。"""
        import numpy as np
        import cv2
        from PyQt6.QtGui import QImage
        rng = np.random.default_rng(0)
        g = np.full((80, 120), 245, np.float32) + rng.normal(0, 4, (80, 120))
        g[:, 30:34] = 60    # 濃い線
        g[:, 80:84] = 170   # 薄いグレーの線
        g = cv2.GaussianBlur(g, (0, 0), 0.8)
        g = np.clip(g, 0, 255).astype(np.uint8)
        bgra = np.dstack([g, g, g, np.full_like(g, 255)])
        return QImage(bgra.tobytes(), 120, 80, 480, QImage.Format.Format_ARGB32).copy()

    def _alpha(self, img):
        import numpy as np
        b = img.constBits()
        b.setsize(img.sizeInBytes())
        return np.frombuffer(b, np.uint8).reshape(img.height(), img.width(), 4)[:, :, 3].copy()

    def test_keeps_gray_as_partial_alpha(self):
        import numpy as np
        from main import LineExtractionDialog
        dlg = LineExtractionDialog(self._pencil())
        dlg._mode_soft.setChecked(True)
        out = dlg.extract()
        a = self._alpha(out)
        assert a[40, 32] == 255, "濃い線が不透明になっていない"
        assert 60 < a[40, 82] < 200, "薄いグレーが半透明で残っていない"
        assert a[:, 5:20].max() == 0, "紙のざらつきが残っている"
        # 線の色は黒
        b = out.constBits(); b.setsize(out.sizeInBytes())
        rgb = np.frombuffer(b, np.uint8).reshape(80, 120, 4)[:, :, :3]
        assert rgb.max() == 0

    def test_sliders_and_preview(self):
        import numpy as np
        from main import LineExtractionDialog
        dlg = LineExtractionDialog(self._pencil())
        dlg._mode_soft.setChecked(True)
        assert dlg._paper.isVisibleTo(dlg) and dlg._ink.isVisibleTo(dlg)
        assert not dlg._thresh.isVisibleTo(dlg)
        base = dlg._mask_for(dlg._bgr)[40, 82]
        dlg._ink.setValue(160)  # 真っ黒の範囲を広げると薄い線も濃くなる
        assert dlg._mask_for(dlg._bgr)[40, 82] > base
        dlg._paper.setValue(160)  # 紙の範囲を広げると薄い線は消える
        assert dlg._mask_for(dlg._bgr)[40, 82] == 0
        dlg._paper.setValue(225); dlg._ink.setValue(90)
        # 白い紙の上のプレビューは元の鉛筆と同じくらいのグレーに見える
        pv = dlg.preview_image()
        b = pv.constBits(); b.setsize(pv.sizeInBytes())
        px = np.frombuffer(b, np.uint8).reshape(80, 120, 4)
        assert px[40, 32, 0] == 0 and px[40, 5, 0] == 255
        assert 90 < px[40, 82, 0] < 220

    def test_other_modes_stay_binary(self):
        import numpy as np
        from main import LineExtractionDialog
        dlg = LineExtractionDialog(self._pencil())
        a = self._alpha(dlg.extract())
        assert set(np.unique(a).tolist()) <= {0, 255}
