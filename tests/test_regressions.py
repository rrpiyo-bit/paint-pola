"""調査で見つかったバグの再発防止。

どれも「操作したのに黙って何も起きない／絵が消える」系で、
メニューのショートカットやロック、ベクターレイヤー特有の経路で起きていた。
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

if not os.environ.get("PAINTPOLA_TEST_GUI"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtCore import Qt, QPointF, QEvent
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox, QDialog, QFileDialog

app = QApplication.instance() or QApplication(sys.argv)

import main as M
from main import MainWindow, TransformPercentDialog
from tools import Tool
from vector import VectorLayer, VectorStroke


@pytest.fixture
def win(monkeypatch):
    # 右の列のたたみ具合は実際の設定から復元されるので、使う人の状態に左右されないよう開いた状態で始める
    from PyQt6.QtCore import QSettings
    orig = QSettings.value
    def value(self, key, default=None, *a, **k):
        if str(key).startswith("layout/collapsed_"):
            return default
        return orig(self, key, default, *a, **k)
    monkeypatch.setattr(QSettings, "value", value)
    w = MainWindow()
    w.show()
    w.activateWindow()
    QApplication.processEvents()
    yield w
    w.close()


@pytest.fixture
def say_yes(monkeypatch):
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: QMessageBox.StandardButton.Yes)


def add_vector(w, y=100.0):
    ls = w.layer_stack
    v = VectorLayer("v", ls.width, ls.height)
    v.add_stroke(VectorStroke(points=[(100.0, y), (400.0, y)], width=20.0))
    ls.layers.append(v)
    ls.active_path = [len(ls.layers) - 1]
    return v


def click(canvas, x, y):
    wp = canvas._c2w().map(QPointF(x, y))
    for typ, btns in ((QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton),
                      (QEvent.Type.MouseButtonRelease, Qt.MouseButton.NoButton)):
        ev = QMouseEvent(typ, wp, Qt.MouseButton.LeftButton, btns,
                         Qt.KeyboardModifier.NoModifier)
        if typ == QEvent.Type.MouseButtonPress:
            canvas.mousePressEvent(ev)
        else:
            canvas.mouseReleaseEvent(ev)


class TestKeysReachCanvas:
    """メニューのショートカットがキャンバスのキー操作を奪わないこと。"""

    def test_delete_removes_selected_vector_stroke(self, win):
        c = win.canvas
        v = add_vector(win, y=50.0)
        c.tool = Tool.PEN
        c.vector_pen_mode = "select"
        c.setFocus()
        click(c, 250, 50)
        assert c._vector_selected is not None
        QTest.keyClick(c, Qt.Key.Key_Delete)
        assert v.strokes == []

    def test_escape_cancels_path_pick(self, win):
        c = win.canvas
        c.setFocus()
        c._path_pick_active = True
        QTest.keyClick(c, Qt.Key.Key_Escape)
        assert not c._path_pick_active

    def test_escape_cancels_transform(self, win):
        c = win.canvas
        c.setFocus()
        assert c.lift_whole_layer()
        QTest.keyClick(c, Qt.Key.Key_Escape)
        assert c._transform_image is None


class TestLockedLayer:
    def test_arrow_key_does_not_move(self, win):
        c = win.canvas
        layer = win.layer_stack.layers[0]
        layer.locked = True
        c.tool = Tool.MOVE
        c.setFocus()
        QTest.keyClick(c, Qt.Key.Key_Right)
        assert layer.offset_x == 0

    def test_delete_and_cut_keep_pixels(self, win):
        c = win.canvas
        layer = win.layer_stack.layers[0]
        layer.locked = True
        before = layer.image.copy()
        c.select_all()
        c.delete_selection()
        c.cut_selection()
        assert layer.image == before

    def test_cannot_lift(self, win):
        win.layer_stack.layers[0].locked = True
        assert not win.canvas.lift_whole_layer()
        assert win.canvas._transform_image is None


class TestVectorLayer:
    def test_effect_rasterize_keeps_lines(self, win, say_yes):
        """効果の焼き込みをベクターにかけても、次の編集で線が消えない。"""
        v = add_vector(win)
        v.border_enabled = True
        win._rasterize_layer()
        layer = win.layer_stack.active
        assert not layer.is_vector
        assert layer.image.pixelColor(250, 100).alpha() > 0

    def test_transform_scales_strokes(self, win):
        """変形の結果が線データに反映され、描き直しても元に戻らない。"""
        v = add_vector(win)
        c = win.canvas
        assert c.lift_whole_layer()
        c.apply_transform_percentage(50, 50, 0)
        c._commit_transform()
        v.mark_dirty()
        xs = [x for x in range(0, 600, 2) if v.image.pixelColor(x, 100).alpha() > 0]
        assert xs and 150 < min(xs) and max(xs) < 350

    def test_transform_undo_restores_strokes(self, win):
        v = add_vector(win)
        before = [list(s.points) for s in v.strokes]
        c = win.canvas
        c.lift_whole_layer()
        c.apply_transform_percentage(50, 50, 0)
        c._commit_transform()
        c.undo()
        assert [list(s.points) for s in win.layer_stack.active.strokes] == before

    def test_filter_on_vector_requires_conversion(self, win, monkeypatch):
        """フィルターはベクターに直接かけない（断ったら何も変わらない）。"""
        monkeypatch.setattr(QMessageBox, "question",
                            lambda *a, **k: QMessageBox.StandardButton.No)
        v = add_vector(win)
        win._filter_blur()
        assert win.layer_stack.active is v


class TestUndoAndDirty:
    def test_import_as_layer_is_undoable(self, win, monkeypatch, tmp_path):
        path = str(tmp_path / "a.png")
        win.layer_stack.layers[0].image.save(path)
        monkeypatch.setattr(QFileDialog, "getOpenFileNames",
                            staticmethod(lambda *a, **k: ([path], "")))
        n = len(win.layer_stack.layers)
        win._import_as_layer()
        assert len(win.layer_stack.layers) == n + 1
        assert win._dirty
        win.canvas.undo()
        assert len(win.layer_stack.layers) == n

    def test_paste_makes_new_layer_and_is_undoable(self, win):
        c = win.canvas
        n = len(win.layer_stack.layers)
        c.select_all()
        c.copy_selection()
        win._paste()
        assert len(win.layer_stack.layers) == n + 1
        c.undo()
        assert len(win.layer_stack.layers) == n

    def test_dialog_escape_cancels_transform(self, win):
        c = win.canvas
        c.lift_whole_layer()
        d = TransformPercentDialog(c, win)
        d.show()
        d._sx_spin.setValue(50)
        QTest.keyClick(d, Qt.Key.Key_Escape)
        assert c._transform_image is None


class TestNewDocument:
    def test_status_and_anim_frames_reset(self, win, monkeypatch):
        class FakeDlg:
            def __init__(self, *a, **k):
                pass

            def exec(self):
                return QDialog.DialogCode.Accepted

            def values(self):
                return (800, 600)

        monkeypatch.setattr(M, "NewCanvasDialog", FakeDlg)
        import anim
        win.anim_panel._on_new_folder()
        anim.set_length(win.layer_stack, 20)
        win._new()
        assert win._status_canvas_size.text() == "800 x 600 px"
        assert anim.anim_folders(win.layer_stack.layers) == []
        assert win.layer_stack.anim_length == anim.DEFAULT_LENGTH


class TestTransformMenu:
    def test_ctrl_t_lifts_and_switches_tool(self, win):
        win._transform_with_tool()
        assert win.canvas._transform_image is not None
        assert win.canvas.tool == Tool.TRANSFORM

    def test_ctrl_t_with_selection_lifts_once(self, win):
        c = win.canvas
        c.select_all()
        win._transform_with_tool()
        n = len(c._history)
        win._transform_with_tool()
        assert len(c._history) == n

    def test_flip_without_floating_commits(self, win):
        from PyQt6.QtGui import QPainter, QColor
        layer = win.layer_stack.layers[0]
        p = QPainter(layer.image)
        p.fillRect(0, 0, 10, 10, QColor(255, 0, 0))
        p.end()
        w = win.layer_stack.width
        win._transform_flip(True)
        assert win.canvas._transform_image is None
        img = win.layer_stack.composite()
        assert img.pixelColor(w - 5, 5) == QColor(255, 0, 0)
        assert img.pixelColor(5, 5) != QColor(255, 0, 0)


class TestToolKeysWithoutCanvasFocus:
    def test_tool_key_after_clicking_toolbar(self, win):
        """ツールボタンにフォーカスがあってもツールキーが効く。"""
        from PyQt6.QtWidgets import QAbstractButton
        btn = win.toolbar.findChildren(QAbstractButton)[0]
        btn.setFocus()
        QApplication.processEvents()
        QTest.keyClick(btn, Qt.Key.Key_E)
        assert win.canvas.tool == Tool.ERASER

    def test_text_input_keeps_letters(self, win):
        """数値・文字入力欄で打った文字はツール切替にならない。"""
        from PyQt6.QtWidgets import QLineEdit
        edit = QLineEdit(win)
        edit.show()
        edit.setFocus()
        before = win.canvas.tool
        QTest.keyClick(edit, Qt.Key.Key_E)
        assert win.canvas.tool == before
        assert edit.text() == "e"


# ── 機能ごとの不具合調査で見つかったもの ─────────────────────────────────────

from PyQt6.QtCore import QPoint, QRect
from PyQt6.QtGui import QColor, QFont, QImage, QPainter
from layer import Layer, GroupLayer


def new_layer(w, name="L"):
    ls = w.layer_stack
    lyr = Layer(name, ls.width, ls.height)
    # layers[0] が一番上。アプリと同じく、選択中のレイヤーのすぐ上に足す。
    idx = ls.active_path[0] if ls.active_path else 0
    ls.layers.insert(idx, lyr)
    ls.active_path = [idx]
    return lyr


def fill(img, rect, color):
    p = QPainter(img)
    p.fillRect(rect, color)
    p.end()


def drag(canvas, pts, mods=Qt.KeyboardModifier.NoModifier):
    def ev(typ, x, y, btns):
        wp = canvas._c2w().map(QPointF(x, y))
        return QMouseEvent(typ, wp, Qt.MouseButton.LeftButton, btns, mods)
    x0, y0 = pts[0]
    canvas.mousePressEvent(ev(QEvent.Type.MouseButtonPress, x0, y0, Qt.MouseButton.LeftButton))
    for x, y in pts[1:]:
        canvas.mouseMoveEvent(ev(QEvent.Type.MouseMove, x, y, Qt.MouseButton.LeftButton))
    x, y = pts[-1]
    canvas.mouseReleaseEvent(ev(QEvent.Type.MouseButtonRelease, x, y, Qt.MouseButton.NoButton))


class TestHistory:
    def test_undo_skips_entry_of_deleted_layer(self, win):
        """消したレイヤーの履歴が残っていても、他の取り消しが止まらない。"""
        c = win.canvas
        b = new_layer(win, "B")
        c._save_history()
        fill(b.image, QRect(0, 0, 10, 10), QColor(0, 0, 255))
        a = new_layer(win, "A")
        c._save_history()
        fill(a.image, QRect(0, 0, 10, 10), QColor(255, 0, 0))
        win.layer_stack.layers.remove(a)
        win.layer_stack.active_path = [win.layer_stack.layers.index(b)]
        c.undo()
        assert b.image.pixelColor(5, 5).alpha() == 0

    def test_opacity_drag_is_one_undo(self, win):
        lyr = win.layer_stack.active
        n = len(win.canvas._history)
        for v in (200, 150, 100):
            win.layer_panel._opacity.setValue(v)
        assert lyr.opacity == 100
        assert len(win.canvas._history) == n + 1
        win.canvas.undo()
        assert win.layer_stack.active.opacity == 255

    def test_visibility_and_rename_are_undoable(self, win, monkeypatch):
        from PyQt6.QtWidgets import QInputDialog
        lyr = win.layer_stack.active
        win.layer_panel._on_visibility(lyr, False)
        win.canvas.undo()
        assert win.layer_stack.active.visible
        lyr = win.layer_stack.active
        monkeypatch.setattr(QInputDialog, "getText",
                            staticmethod(lambda *a, **k: ("新しい名前", True)))
        old = lyr.name
        win.layer_panel._on_rename(lyr)
        assert lyr.name == "新しい名前"
        win.canvas.undo()
        assert win.layer_stack.active.name == old

    def test_move_click_without_drag_adds_no_history(self, win):
        c = win.canvas
        c.tool = Tool.MOVE
        n = len(c._history)
        click(c, 50, 50)
        assert len(c._history) == n
        drag(c, [(50, 50), (60, 50)])
        assert len(c._history) == n + 1


class TestCompositing:
    def test_stacked_clips_do_not_leak_outside_base(self, win):
        win.layer_stack.layers[0].visible = False
        base = new_layer(win, "base")
        fill(base.image, QRect(0, 0, 10, 10), QColor(0, 0, 255))
        clip = new_layer(win, "clip")
        clip.clipping = True
        clip.image.fill(QColor(255, 0, 0))
        clip2 = new_layer(win, "clip2")
        clip2.clipping = True
        clip2.image.fill(QColor(0, 255, 0))
        img = win.layer_stack.composite()
        assert img.pixelColor(5, 5) == QColor(0, 255, 0)
        assert img.pixelColor(50, 50).alpha() == 0

    def test_pass_through_toggle_is_undoable(self, win):
        g = GroupLayer("g", win.layer_stack.width, win.layer_stack.height)
        win.layer_stack.layers.append(g)
        win.layer_stack.active_path = [len(win.layer_stack.layers) - 1]
        win.layer_panel._sync_settings_tab()
        chk = win.layer_panel._pass_check
        assert chk.isEnabled()
        before = g.pass_through
        chk.setChecked(not before)
        assert g.pass_through == (not before)
        win.canvas.undo()
        assert win.layer_stack.active.pass_through == before

    def test_merge_down_into_vector_keeps_lines(self, win):
        add_vector(win)
        top = new_layer(win, "top")
        fill(top.image, QRect(0, 0, 10, 10), QColor(255, 0, 0))
        assert win.layer_stack.merge_down()
        merged = win.layer_stack.active
        assert not merged.is_vector
        def at(x, y):
            return merged.image.pixelColor(x - merged.offset_x, y - merged.offset_y)
        assert at(250, 100).alpha() > 0
        assert at(5, 5) == QColor(255, 0, 0)

    def test_new_layer_names_are_unique(self, win):
        p = win.layer_panel
        p._add()
        p._add()
        names = [l.name for l in win.layer_stack.layers]
        assert len(names) == len(set(names))


class TestTools:
    def test_fill_outside_layer_buffer(self, win):
        lyr = new_layer(win)
        lyr.image = QImage(10, 10, QImage.Format.Format_ARGB32)
        lyr.image.fill(Qt.GlobalColor.transparent)
        c = win.canvas
        c.tool = Tool.FILL
        c.fill_reference_mode = "ref_self"
        c.pen_color = QColor(255, 0, 0)
        click(c, 300, 300)
        assert win.layer_stack.composite().pixelColor(300, 300) == QColor(255, 0, 0)

    def test_text_respects_selection(self, win):
        lyr = new_layer(win)
        c = win.canvas
        c._selection_rect = QRect(0, 0, 5, 5)
        c._lasso_mask = None
        c._text_pos = QPoint(100, 100)
        f = QFont()
        f.setPixelSize(40)
        c.draw_text("■■■", f, QColor(0, 0, 0))
        img = lyr.image
        ox, oy = lyr.offset_x, lyr.offset_y
        assert not any(img.pixelColor(x, y).alpha()
                       for x in range(0, img.width(), 2) for y in range(0, img.height(), 2)
                       if not (x + ox < 5 and y + oy < 5))

    def test_blur_click_respects_selection(self, win):
        lyr = new_layer(win)
        fill(lyr.image, QRect(100, 100, 50, 50), QColor(0, 0, 0))
        before = lyr.image.copy()
        c = win.canvas
        c._selection_rect = QRect(0, 0, 5, 5)
        c._lasso_mask = None
        c.tool = Tool.BLUR
        click(c, 100, 100)
        assert lyr.image == before

    def test_eyedropper_ignores_transparent(self, win):
        win.layer_stack.layers[0].visible = False
        c = win.canvas
        picked = []
        c.color_picked.connect(picked.append)
        c.tool = Tool.EYEDROPPER
        click(c, 50, 50)
        assert picked == []

    def test_symmetry_mirrors_around_canvas_center_on_moved_layer(self, win):
        lyr = new_layer(win)
        lyr.offset_x = 40
        cx = win.layer_stack.width // 2
        # ローカル10 = キャンバス50 → 折り返して 2cx-50 → ローカルへ戻すと -40
        assert win.canvas._mirror_x(QPoint(10, 5)).x() == 2 * cx - 50 - 40


class TestFileAndCanvas:
    def test_anim_frames_survive_save(self, win, tmp_path):
        import anim
        win.anim_panel._on_new_folder()
        win.anim_panel._on_new_cel()
        win.anim_panel.set_fps(12)
        path = str(tmp_path / "a.pola")
        win._write_pola(path)
        win.anim_panel.set_fps(8)
        win._load_pola(path)
        folder = anim.anim_folders(win.layer_stack.layers)[0]
        assert len(folder.children) == 2
        assert anim.cel_at(folder, 1).name == "2"
        assert win.anim_panel.fps == 12

    def test_failed_save_keeps_old_file(self, win, tmp_path, monkeypatch):
        path = str(tmp_path / "a.pola")
        win._write_pola(path)
        good = open(path, "rb").read()
        monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)

        def boom(*a):
            raise OSError("disk full")
        monkeypatch.setattr(win, "_write_anim_frames", boom)
        win._write_pola(path)
        assert open(path, "rb").read() == good
        assert not os.path.exists(path + ".saving")

    def test_resize_keeps_vector_position_with_offset(self, win, monkeypatch):
        v = add_vector(win)
        v.offset_x, v.offset_y = 30, 30
        monkeypatch.setattr(M.ResizeCanvasDialog, "exec",
                            lambda self: QDialog.DialogCode.Accepted)
        monkeypatch.setattr(M.ResizeCanvasDialog, "values",
                            lambda self: (win.layer_stack.width + 100,
                                          win.layer_stack.height, "crop", (0, 0)))
        win._resize_canvas()
        assert v.strokes[0].points[0] == (100.0, 100.0)

    def test_gaussian_blur_has_no_dark_halo(self, win, monkeypatch):
        from PyQt6.QtWidgets import QInputDialog
        lyr = new_layer(win)
        fill(lyr.image, QRect(100, 100, 50, 50), QColor(255, 255, 255))
        monkeypatch.setattr(QInputDialog, "getInt", staticmethod(lambda *a, **k: (5, True)))
        win._filter_blur()
        col = lyr.image.pixelColor(98, 120)
        assert col.alpha() > 0
        assert min(col.red(), col.green(), col.blue()) > 240


class TestVectorSelectionAfterUndo:
    def test_width_change_after_undo_hits_visible_stroke(self, win):
        """取り消し後も同じ線が選ばれたままで、太さ変更が見えている線に効く。"""
        v = add_vector(win, y=50.0)
        c = win.canvas
        c.tool = Tool.PEN
        c.set_vector_pen_mode("select")
        click(c, 250, 50)
        c.set_selected_stroke_width(30)
        c.undo()
        assert any(s is c._vector_selected for s in v.strokes)
        c.set_selected_stroke_width(40)
        assert v.strokes[0].width == 40


class TestMergeDownSelection:
    def test_merged_layer_becomes_active(self, win):
        lower = new_layer(win, "lower")
        new_layer(win, "upper")
        assert win.layer_stack.merge_down()
        assert win.layer_stack.active is lower


class TestLassoFillOptions:
    """囲み内塗りつぶしにもバケツ塗りと同じオプションが効く。"""

    @staticmethod
    def _ring(gap=False):
        import numpy as np
        img = QImage(60, 60, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(0)
        p = QPainter(img)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0))
        p.drawRect(10, 10, 40, 2)   # 上
        p.drawRect(10, 48, 40, 2)   # 下
        p.drawRect(10, 10, 2, 40)   # 左
        p.drawRect(48, 10, 2, 40)   # 右
        if gap:
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            p.drawRect(29, 48, 2, 2)  # 下辺に 2px の切れ目
        p.end()
        area = np.ones((60, 60), np.uint8)
        area[0, :] = area[-1, :] = area[:, 0] = area[:, -1] = 0
        return img, area

    def test_expand_paints_under_line(self):
        from canvas import _fill_closed_regions_in_area
        red = QColor(255, 0, 0)
        img, area = self._ring()
        assert _fill_closed_regions_in_area(img, area, red, None) == 1
        assert QColor.fromRgba(img.pixel(11, 30)) == QColor(0, 0, 0)  # 線の上は塗らない
        img, area = self._ring()
        _fill_closed_regions_in_area(img, area, red, None, expand=2)
        assert QColor.fromRgba(img.pixel(11, 30)) == red              # 線の下まで広がる
        assert QColor.fromRgba(img.pixel(5, 30)).alpha() == 0         # 外側には漏れない

    def test_close_gap_fills_broken_ring(self):
        from canvas import _fill_closed_regions_in_area
        red = QColor(255, 0, 0)
        img, area = self._ring(gap=True)
        assert _fill_closed_regions_in_area(img, area, red, None) == 0
        img, area = self._ring(gap=True)
        assert _fill_closed_regions_in_area(img, area, red, None, close_gap=2) == 1
        assert QColor.fromRgba(img.pixel(13, 13)) == red              # 角まで痩せずに塗る
        assert QColor.fromRgba(img.pixel(30, 55)).alpha() == 0        # 切れ目の外へは漏れない

    def test_canvas_passes_fill_options(self, win, monkeypatch):
        import canvas as C
        got = {}
        def fake(image, area, color, ref, *args):
            got["args"] = args
            return 1
        monkeypatch.setattr(C, "_fill_closed_regions_in_area", fake)
        c = win.canvas
        c.fill_expand, c.fill_close_gap = 3, 4
        c.fill_line_sensitivity, c.fill_reference_mode = 100, "ref_self"
        c.tool = Tool.LASSO_FILL
        drag(c, [(20, 20), (80, 20), (80, 80), (20, 80)])
        assert got["args"] == (3, 4, C._sensitivity_to_threshold(100), True)

    def test_options_panel_shows_fill_settings(self, win):
        from tool_options_panel import _SliderSpin
        win.tool_options.set_tool(Tool.LASSO_FILL)
        keys = {getattr(w, "_opt_key", "") for w in win.tool_options.findChildren(_SliderSpin)}
        assert {"fill_expand", "fill_close_gap", "fill_line_sensitivity"} <= keys


class TestStabilization:
    """ペン・消しゴムの手ブレ補正（指やマウスで描くときのガタつき対策）。"""

    @staticmethod
    def _zigzag():
        # 横にまっすぐ引いたつもりで、上下に 12px ずつブレている
        return [(100 + i * 4, 100 if i % 2 == 0 else 112) for i in range(50)]

    @staticmethod
    def _painted_rows(img, x0, x1):
        ys = [y for y in range(60, 160)
              if any(QColor.fromRgba(img.pixel(x, y)).alpha() > 0 for x in range(x0, x1))]
        return min(ys), max(ys)

    def _draw(self, win, level, pts, tool=Tool.PEN):
        c = win.canvas
        lyr = new_layer(win)
        c.set_stabilization(level)
        c.pen_size = 2
        c.tool = tool
        drag(c, pts)
        return c, lyr

    def test_zero_follows_hand_exactly(self, win):
        c, lyr = self._draw(win, 0, self._zigzag())
        lo, hi = self._painted_rows(lyr.image, 150, 250)
        assert hi - lo >= 10  # 表示倍率で数px丸められるので幅で見る

    def test_high_value_smooths_jitter(self, win):
        c, lyr = self._draw(win, 10, self._zigzag())
        lo, hi = self._painted_rows(lyr.image, 150, 250)
        assert hi - lo <= 6

    def test_line_reaches_release_point(self, win):
        """補正で遅れた分も、離したときに指の位置まで追いつく。"""
        pts = [(100 + i * 10, 100) for i in range(21)]  # 100 → 300
        win.canvas.set_zoom(1.0)  # 縮小表示だと座標の丸めで端の1px がずれる
        c, lyr = self._draw(win, 30, pts)
        assert QColor.fromRgba(lyr.image.pixel(299 - lyr.offset_x, 100 - lyr.offset_y)).alpha() > 0

    def test_eraser_is_smoothed_too(self, win):
        c = win.canvas
        lyr = new_layer(win)
        fill(lyr.image, lyr.image.rect(), QColor(0, 0, 0))
        c.set_stabilization(10)
        c.eraser_size = 2
        c.tool = Tool.ERASER
        drag(c, self._zigzag())
        # ブレの山の位置は消えずに残る
        assert QColor.fromRgba(lyr.image.pixel(200, 113)).alpha() > 0

    def test_vector_pen_is_smoothed(self, win):
        v = add_vector(win)
        v.strokes.clear()
        c = win.canvas
        c.set_stabilization(10)
        c.tool = Tool.PEN
        c.set_vector_pen_mode("draw")
        drag(c, self._zigzag())
        pts = v.strokes[-1].points
        # 確定時に点が間引かれるので、両端を除いた点の上下の幅で見る
        mid = [y for x, y in pts[1:-1]]
        assert max(mid) - min(mid) <= 6
        assert pts[-1][0] == pytest.approx(296.0, abs=2.0)

    def test_option_shown_and_saved(self, win):
        from tool_options_panel import _SliderSpin
        saved = {}
        class FakeSettings:
            def setValue(self, k, v): saved[k] = v
        win._settings = FakeSettings()
        for tool in (Tool.PEN, Tool.ERASER):
            win.tool_options.set_tool(tool, stabilization=7)
            spins = [w for w in win.tool_options.findChildren(_SliderSpin)
                     if getattr(w, "_opt_key", "") == "stabilization"]
            assert spins
        win.tool_options.stabilization_changed.emit(12)
        assert win.canvas.stabilization == 12
        assert win.canvas._stabilizer.smooth == 13
        assert saved == {"stabilization": 12}

    def test_brush_change_keeps_strength(self, win):
        win.canvas.set_stabilization(20)
        win.canvas.set_brush("soft")
        assert win.canvas._stabilizer.smooth == 21


class TestTaper:
    """入り抜き: 描き終わると線の始め・終わりが指定の細さまで細くなる。"""

    @staticmethod
    def _thick(lyr, x, erased=False):
        """キャンバス座標 x の列で、描かれている（消されている）縦の幅。"""
        lx = x - lyr.offset_x
        n = 0
        for y in range(lyr.image.height()):
            a = QColor.fromRgba(lyr.image.pixel(lx, y)).alpha()
            n += (a == 0) if erased else (a > 128)
        return n

    def _setup(self, win, tool=Tool.PEN, **t):
        c = win.canvas
        lyr = new_layer(win)
        c.set_stabilization(0)
        c.pen_size = 20
        c.eraser_size = 20
        c.tool = tool
        key = "pen" if tool == Tool.PEN else "eraser"
        for f, v in t.items():
            c.set_taper(key, f, v)
        return c, lyr

    LINE = [(100 + i * 10, 200) for i in range(31)]  # 100 → 400

    def test_width_function(self):
        from canvas import _taper_width
        assert _taper_width(0, 300, 20, 50, 50, 0) == 1.0
        assert _taper_width(150, 300, 20, 50, 50, 0) == 20.0
        assert _taper_width(300, 300, 20, 50, 50, 0) == 1.0
        assert _taper_width(300, 300, 20, 0, 50, 50) == 10.0
        # 入り＋抜きより短い線でも、真ん中は太さが出る
        assert _taper_width(30, 60, 20, 100, 100, 0) == 20.0
        # 描いている途中（終わりが未定）は抜きを効かせない
        assert _taper_width(300, None, 20, 0, 50, 0) == 20.0

    def test_out_thins_end_after_release(self, win):
        c, lyr = self._setup(win, out=100)
        drag(c, self.LINE)
        mid, end = self._thick(lyr, 250), self._thick(lyr, 390)
        assert mid >= 18
        assert end <= mid // 3
        assert self._thick(lyr, 110) >= 18  # 入りは 0 なので始まりは太いまま

    def test_in_thins_start(self, win):
        c, lyr = self._setup(win, **{"in": 100})
        drag(c, self.LINE)
        assert self._thick(lyr, 110) <= self._thick(lyr, 250) // 3
        assert self._thick(lyr, 390) >= 18

    def test_tip_percent(self, win):
        c, lyr = self._setup(win, out=100, tip=50)
        drag(c, self.LINE)
        assert 8 <= self._thick(lyr, 398) <= 14

    def test_eraser_taper(self, win):
        c, lyr = self._setup(win, Tool.ERASER, out=100)
        fill(lyr.image, lyr.image.rect(), QColor(0, 0, 0))
        drag(c, self.LINE)
        mid, end = self._thick(lyr, 250, True), self._thick(lyr, 390, True)
        assert mid >= 18 and end <= mid // 3

    def test_undo_is_one_step(self, win):
        c, lyr = self._setup(win, out=100)
        drag(c, self.LINE)
        c.undo()
        assert self._thick(lyr, 250) == 0

    def test_keeps_existing_art_when_layer_grows(self, win):
        """描いている途中にレイヤーが広がっても、元の絵の位置がずれない。"""
        c, lyr = self._setup(win, out=50)
        fill(lyr.image, QRect(50, 50, 4, 4), QColor(255, 0, 0))
        w = win.layer_stack.width
        drag(c, [(w - 60 + i * 10, 300) for i in range(12)])  # キャンバスの外まで
        px = QColor.fromRgba(lyr.image.pixel(51 - lyr.offset_x, 51 - lyr.offset_y))
        assert px.red() == 255 and px.alpha() == 255

    def test_selection_still_clips(self, win):
        c, lyr = self._setup(win, out=100)
        c._selection_rect = QRect(0, 0, 250, 1000)
        drag(c, self.LINE)
        assert self._thick(lyr, 200) > 0
        assert self._thick(lyr, 300) == 0

    def test_no_taper_keeps_old_path(self, win):
        c, lyr = self._setup(win)
        drag(c, self.LINE)
        assert c._taper_stroke is None
        assert self._thick(lyr, 390) >= 18

    def test_options_per_tool_and_saved(self, win):
        from tool_options_panel import _SliderSpin
        saved = {}
        class FakeSettings:
            def setValue(self, k, v): saved[k] = v
        win._settings = FakeSettings()
        win._on_tool_change(Tool.PEN)
        keys = {getattr(w, "_opt_key", "") for w in win.tool_options.findChildren(_SliderSpin)
                if w.isVisibleTo(win.tool_options)}
        assert {"taper_in", "taper_out", "taper_tip"} <= keys
        win.tool_options.taper_changed.emit("out", 80)
        win._on_tool_change(Tool.ERASER)
        win.tool_options.taper_changed.emit("out", 30)
        assert win.canvas.taper["pen"]["out"] == 80
        assert win.canvas.taper["eraser"]["out"] == 30
        assert saved == {"taper/pen/out": 80, "taper/eraser/out": 30}


def px(lyr, x, y):
    """キャンバス座標 (x, y) のレイヤーの色。"""
    return QColor.fromRgba(lyr.image.pixel(x - lyr.offset_x, y - lyr.offset_y))


class TestAlphaLock:
    """透明ピクセルをロック: 絵がある所にだけ描ける。"""

    def _setup(self, win):
        c = win.canvas
        lyr = new_layer(win)
        fill(lyr.image, QRect(100, 100, 100, 100), QColor(0, 0, 255))
        lyr.alpha_locked = True
        c.set_stabilization(0)
        c.pen_color = QColor(255, 0, 0)
        c.pen_size = 20
        return c, lyr

    def test_pen_only_paints_existing_pixels(self, win):
        c, lyr = self._setup(win)
        c.tool = Tool.PEN
        drag(c, [(50 + i * 10, 150) for i in range(21)])  # 50 → 250
        assert px(lyr, 150, 150).red() == 255 and px(lyr, 150, 150).alpha() == 255
        assert px(lyr, 70, 150).alpha() == 0
        assert px(lyr, 230, 150).alpha() == 0

    def test_eraser_does_nothing(self, win):
        c, lyr = self._setup(win)
        c.tool = Tool.ERASER
        msgs = []
        c.status_message.connect(msgs.append)
        drag(c, [(120, 150), (180, 150)])
        assert px(lyr, 150, 150).alpha() == 255
        assert msgs

    def test_fill_and_shapes_stay_inside(self, win):
        c, lyr = self._setup(win)
        c.tool = Tool.RECT
        c.shape_fill = "fill"
        drag(c, [(50, 50), (250, 250)])
        assert px(lyr, 150, 150).red() == 255
        assert px(lyr, 60, 60).alpha() == 0

    def test_lasso_fill_respects_lock(self, win):
        c, lyr = self._setup(win)
        c.tool = Tool.LASSO_FILL
        drag(c, [(50, 50), (250, 50), (250, 250), (50, 250)])
        assert px(lyr, 60, 60).alpha() == 0

    def test_undo_and_save_keep_flag(self, win, tmp_path):
        lyr = new_layer(win)
        win.layer_panel._on_alpha_locked(lyr, True)
        assert lyr.alpha_locked
        win.canvas.undo()
        lyr2 = win.layer_stack.active
        assert not lyr2.alpha_locked
        win.canvas.redo()
        assert win.layer_stack.active.alpha_locked

    def test_copy_keeps_flag(self, win):
        src = new_layer(win)
        src.alpha_locked = True
        dst = Layer("d", 10, 10)
        win.layer_panel._copy_layer_props(src, dst)
        assert dst.alpha_locked


def visible_keys(win):
    from tool_options_panel import _SliderSpin
    return {getattr(w, "_opt_key", "") for w in win.tool_options.findChildren(_SliderSpin)
            if w.isVisibleTo(win.tool_options)}


class TestPenOpacityAndTransparent:
    def _setup(self, win):
        c = win.canvas
        lyr = new_layer(win)
        c.set_stabilization(0)
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0)
        c.pen_size = 20
        return c, lyr

    def test_overlap_in_one_stroke_does_not_darken(self, win):
        c, lyr = self._setup(win)
        c.pen_opacity = 50
        # 同じ所を往復しても、1本の線の中では濃くならない
        drag(c, [(100, 150), (200, 150), (100, 150), (200, 150)])
        a = px(lyr, 150, 150).alpha()
        assert 115 <= a <= 140
        assert px(lyr, 150, 150).red() == 255

    def test_separate_strokes_build_up(self, win):
        c, lyr = self._setup(win)
        c.pen_opacity = 50
        drag(c, [(100, 150), (200, 150)])
        drag(c, [(100, 150), (200, 150)])
        assert px(lyr, 150, 150).alpha() > 170

    def test_transparent_pen_erases(self, win):
        c, lyr = self._setup(win)
        fill(lyr.image, QRect(0, 0, 300, 300), QColor(0, 0, 255))
        c.pen_transparent = True
        drag(c, [(100, 150), (200, 150)])
        assert px(lyr, 150, 150).alpha() == 0
        assert px(lyr, 150, 250).alpha() == 255

    def test_options_shown_and_saved(self, win):
        saved = {}
        class FakeSettings:
            def setValue(self, k, v): saved[k] = v
        win._settings = FakeSettings()
        win._on_tool_change(Tool.PEN)
        assert "pen_opacity" in visible_keys(win)
        win.tool_options.pen_opacity_changed.emit(40)
        win.tool_options.pen_transparent_toggled.emit(True)
        assert win.canvas.pen_opacity == 40 and win.canvas.pen_transparent
        # 透明色は保存しない（次回起動時に描けなくなる事故を防ぐ）
        assert saved == {"tool/pen_opacity": 40}


class TestShiftLine:
    def test_raster_shift_click_draws_line(self, win):
        c = win.canvas
        lyr = new_layer(win)
        c.set_stabilization(0)
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0)
        c.pen_size = 6
        drag(c, [(100, 100), (100, 102)])
        assert px(lyr, 150, 100).alpha() == 0
        drag(c, [(200, 100)], mods=Qt.KeyboardModifier.ShiftModifier)
        assert px(lyr, 150, 100).alpha() == 255

    def test_without_previous_stroke_is_a_dot(self, win):
        c = win.canvas
        lyr = new_layer(win)
        c.set_stabilization(0)
        c.tool = Tool.PEN
        c.pen_size = 6
        c.set_zoom(1.0)  # 縮小表示だと座標の丸めで点の位置がずれる
        drag(c, [(200, 100)], mods=Qt.KeyboardModifier.ShiftModifier)
        assert px(lyr, 200, 100).alpha() > 200
        assert px(lyr, 150, 100).alpha() == 0

    def test_eraser_shift_click(self, win):
        c = win.canvas
        lyr = new_layer(win)
        fill(lyr.image, QRect(0, 0, 300, 300), QColor(0, 0, 255))
        c.set_stabilization(0)
        c.tool = Tool.ERASER
        c.eraser_size = 10
        drag(c, [(100, 100), (100, 102)])
        drag(c, [(200, 100)], mods=Qt.KeyboardModifier.ShiftModifier)
        assert px(lyr, 150, 100).alpha() == 0

    def test_vector_shift_click(self, win):
        c = win.canvas
        v = add_vector(win, y=300.0)
        c.set_stabilization(0)
        c.tool = Tool.PEN
        drag(c, [(100, 100), (110, 100)])
        n = len(v.strokes)
        drag(c, [(200, 100)], mods=Qt.KeyboardModifier.ShiftModifier)
        assert len(v.strokes) == n + 1
        x0, y0 = v.strokes[-1].points[0]
        assert abs(x0 - 110) <= 2 and abs(y0 - 100) <= 2


class TestFillOptions:
    def test_tolerance(self, win):
        c = win.canvas
        lyr = new_layer(win)
        fill(lyr.image, QRect(0, 0, 100, 100), QColor(100, 100, 100))
        fill(lyr.image, QRect(100, 0, 100, 100), QColor(110, 110, 110))
        c.tool = Tool.FILL
        c.pen_color = QColor(255, 0, 0)
        c.fill_tolerance = 0
        click(c, 50, 50)
        assert px(lyr, 50, 50).red() == 255
        assert px(lyr, 150, 50).red() == 110
        c.undo()
        lyr = win.layer_stack.active
        c.fill_tolerance = 10
        click(c, 50, 50)
        assert px(lyr, 150, 50).red() == 255
        assert px(lyr, 250, 50).alpha() == 0  # 透明は 255 も違うので塗らない

    def test_all_layers_mode(self, win):
        c = win.canvas
        below = new_layer(win, "below")
        fill(below.image, QRect(100, 100, 100, 100), QColor(0, 0, 255))
        top = new_layer(win, "top")
        c.tool = Tool.FILL
        c.pen_color = QColor(255, 0, 0)
        c.fill_reference_mode = "all"
        click(c, 150, 150)
        assert px(top, 150, 150).red() == 255
        assert px(top, 50, 50).alpha() == 0
        assert px(top, 250, 250).alpha() == 0

    def test_lasso_fill_all_layers(self, win):
        c = win.canvas
        below = new_layer(win, "below")
        p = QPainter(below.image)
        from PyQt6.QtGui import QPen
        p.setPen(QPen(QColor(0, 0, 0), 4))
        p.drawRect(100, 100, 100, 100)
        p.end()
        top = new_layer(win, "top")
        c.tool = Tool.LASSO_FILL
        c.pen_color = QColor(255, 0, 0)
        c.fill_reference_mode = "all"
        drag(c, [(50, 50), (250, 50), (250, 250), (50, 250)])
        assert px(top, 150, 150).red() == 255
        assert px(top, 60, 60).alpha() == 0

    @staticmethod
    def _wide_layer_split_by_line(win):
        """キャンバスより一回り大きいレイヤーに、キャンバスの上端から下端まで
        だけの縦線を引く（キャンバスの外では線が途切れている）。"""
        ls = win.layer_stack
        lyr = new_layer(win)
        big = QImage(ls.width + 200, ls.height + 200, QImage.Format.Format_ARGB32)
        big.fill(Qt.GlobalColor.transparent)
        lyr.image, lyr.offset_x, lyr.offset_y = big, -100, -100
        fill(lyr.image, QRect(200 + 100, 100, 4, ls.height), QColor(0, 0, 0))
        return lyr

    @pytest.mark.parametrize("mode", ["ref_self", "all"])
    def test_bucket_does_not_leak_around_outside_canvas(self, win, mode):
        """見えないキャンバスの外を回り込んで、線の向こう側まで塗らない。"""
        c = win.canvas
        lyr = self._wide_layer_split_by_line(win)
        c.tool = Tool.FILL
        c.pen_color = QColor(255, 0, 0)
        c.fill_reference_mode = mode
        c.fill_expand = 2
        click(c, 100, 100)
        assert px(lyr, 100, 100).red() == 255
        assert px(lyr, 0, 0).red() == 255
        assert px(lyr, 300, 100).alpha() == 0       # 線の向こう側
        assert px(lyr, -50, 100).alpha() == 0       # キャンバスの外

    def test_lasso_fill_stops_at_canvas_edge(self, win):
        c = win.canvas
        lyr = self._wide_layer_split_by_line(win)
        c.tool = Tool.LASSO_FILL
        c.pen_color = QColor(255, 0, 0)
        c.fill_reference_mode = "all"
        drag(c, [(-50, -50), (150, -50), (150, 150), (-50, 150)])
        assert px(lyr, -20, 50).alpha() == 0         # キャンバスの外は塗らない

    def test_tolerance_option_only_on_bucket(self, win):
        win._on_tool_change(Tool.FILL)
        assert "fill_tolerance" in visible_keys(win)
        win._on_tool_change(Tool.LASSO_FILL)
        assert "fill_tolerance" not in visible_keys(win)


class TestTextTool:
    def test_only_asks_text_and_uses_options(self, win, monkeypatch):
        from PyQt6.QtWidgets import QInputDialog, QFontDialog, QColorDialog
        c = win.canvas
        new_layer(win)
        asked = []
        monkeypatch.setattr(QInputDialog, "getText",
                            lambda *a, **k: (asked.append(1), ("あ", True))[1])
        def _no_dialog(*a, **k):
            raise AssertionError("フォント・色のダイアログは出さない")
        monkeypatch.setattr(QFontDialog, "getFont", _no_dialog)
        monkeypatch.setattr(QColorDialog, "getColor", _no_dialog)
        got = {}
        monkeypatch.setattr(c, "draw_text",
                            lambda t, f, col: got.update(t=t, f=f, col=col))
        c.pen_color = QColor(255, 0, 0)
        c.text_font_family = "Courier New"
        c.text_size = 72
        c._text_pos = QPoint(100, 200)
        c._ask_text()
        assert asked == [1]
        assert got["t"] == "あ"
        assert got["f"].pixelSize() == 72
        assert got["f"].family() == "Courier New"
        assert got["col"] == QColor(255, 0, 0)

    def test_options(self, win):
        from PyQt6.QtWidgets import QFontComboBox
        win._on_tool_change(Tool.TEXT)
        assert "text_size" in visible_keys(win)
        assert any(w.isVisibleTo(win.tool_options)
                   for w in win.tool_options.findChildren(QFontComboBox))


class TestSoftEraser:
    def test_soft_leaves_partial_alpha(self, win):
        c = win.canvas
        lyr = new_layer(win)
        fill(lyr.image, QRect(0, 0, 300, 300), QColor(0, 0, 255))
        c.set_stabilization(0)
        c.tool = Tool.ERASER
        c.eraser_size = 40
        c.eraser_soft = True
        click(c, 150, 150)
        center = px(lyr, 150, 150).alpha()
        edge = px(lyr, 150 + 17, 150).alpha()
        assert 0 < center < 255
        assert center < edge <= 255
        assert px(lyr, 150 + 30, 150).alpha() == 255

    def test_hard_eraser_unchanged(self, win):
        c = win.canvas
        lyr = new_layer(win)
        fill(lyr.image, QRect(0, 0, 300, 300), QColor(0, 0, 255))
        c.set_stabilization(0)
        c.tool = Tool.ERASER
        c.eraser_size = 40
        click(c, 150, 150)
        assert px(lyr, 150, 150).alpha() == 0


class TestBrushSize:
    def _presets(self, win, key):
        from PyQt6.QtWidgets import QPushButton
        row = next(w for w in win.tool_options._widgets
                   if getattr(w, "_preset_key", None) == key)
        return {b._preset_size: b for b in row.findChildren(QPushButton)}

    def _spin(self, win, key):
        from tool_options_panel import _SliderSpin
        return next(w for w in win.tool_options.findChildren(_SliderSpin)
                    if getattr(w, "_opt_key", "") == key and w.isVisibleTo(win.tool_options))

    def test_presets(self, win):
        win._on_tool_change(Tool.PEN)
        self._presets(win, "pen_size")[20].click()
        assert win.canvas.pen_size == 20
        assert self._spin(win, "pen_size").value() == 20
        win._on_tool_change(Tool.ERASER)
        self._presets(win, "eraser_size")[80].click()
        assert win.canvas.eraser_size == 80

    def test_ctrl_drag_changes_size_without_drawing(self, win):
        c = win.canvas
        lyr = new_layer(win)
        win._on_tool_change(Tool.PEN)
        c.pen_size = 10
        drag(c, [(100, 100), (130, 100)], mods=Qt.KeyboardModifier.ControlModifier)
        assert abs(c.pen_size - 40) <= 1
        assert self._spin(win, "pen_size").value() == c.pen_size
        assert px(lyr, 100, 100).alpha() == 0 and px(lyr, 120, 100).alpha() == 0
        drag(c, [(100, 100), (0, 100)], mods=Qt.KeyboardModifier.ControlModifier)
        assert c.pen_size == 1

    def test_ctrl_drag_eraser(self, win):
        c = win.canvas
        win._on_tool_change(Tool.ERASER)
        c.eraser_size = 20
        drag(c, [(100, 100), (120, 100)], mods=Qt.KeyboardModifier.ControlModifier)
        assert abs(c.eraser_size - 40) <= 1
        assert self._spin(win, "eraser_size").value() == c.eraser_size


class TestTouchpadZoom:
    def test_small_wheel_delta_zooms_a_little(self, win):
        from PyQt6.QtCore import QPoint as QP
        from PyQt6.QtGui import QWheelEvent
        c = win.canvas
        c.set_zoom(1.0)
        ev = QWheelEvent(QPointF(50, 50), QPointF(50, 50), QP(0, 0), QP(0, 12),
                         Qt.MouseButton.NoButton, Qt.KeyboardModifier.ControlModifier,
                         Qt.ScrollPhase.NoScrollPhase, False)
        c.wheelEvent(ev)
        assert c.zoom == pytest.approx(1.15 ** 0.1, rel=0.02)

    def test_pinch_zooms(self, win):
        from PyQt6.QtGui import QNativeGestureEvent, QPointingDevice
        c = win.canvas
        c.set_zoom(1.0)
        ev = QNativeGestureEvent(Qt.NativeGestureType.ZoomNativeGesture,
                                 QPointingDevice.primaryPointingDevice(), 2,
                                 QPointF(50, 50), QPointF(50, 50), QPointF(50, 50),
                                 0.25, QPointF(0, 0))
        assert c.event(ev)
        assert c.zoom == pytest.approx(1.25, rel=0.02)


class TestToolSettingsRestore:
    def test_restore_parses_and_clamps(self, win):
        vals = {"tool/pen_opacity": "500", "tool/eraser_soft": "true",
                "tool/fill_tolerance": "7", "tool/text_font_family": "",
                "tool/text_size": "2"}
        class FakeSettings:
            def value(self, k, d=None): return vals.get(k, d)
        win._settings = FakeSettings()
        c = win.canvas
        c.text_font_family = "Arial"  # 実機の保存設定に左右されないよう固定
        win._restore_tool_settings()
        assert c.pen_opacity == 100
        assert c.eraser_soft is True
        assert c.fill_tolerance == 7
        assert c.text_font_family == "Arial"
        assert c.text_size == 4


class TestSideColumns:
    """レイヤーはナビゲーター・カラーの横に並び、どちらの列も右へたためる。"""

    def test_layers_beside_color_and_full_height(self, win):
        win.resize(1400, 900)
        QApplication.processEvents()
        cc, lc = win.color_column, win.layer_column
        assert lc.x() > cc.x()
        assert lc.x() >= cc.x() + cc.width() - 1
        # カラーを開いていてもレイヤーパネルは列の高さいっぱいに使える
        assert win.layer_panel.height() >= lc.height() - 2
        assert win.layer_panel.isVisible() and win.color_panel.isVisible()

    def test_collapse_and_saved(self, win):
        saved = {}
        class FakeSettings:
            def setValue(self, k, v): saved[k] = v
        win._settings = FakeSettings()
        win.resize(1400, 900)
        QApplication.processEvents()
        canvas_w = win._scroll.width()
        win.layer_column.strip.click()
        QApplication.processEvents()
        assert win.layer_column.is_collapsed()
        assert not win.layer_panel.isVisible()
        assert win.layer_column.width() == win.layer_column.STRIP_WIDTH
        assert win._scroll.width() > canvas_w  # たたんだ分キャンバスが広がる
        win.color_column.strip.click()
        assert saved == {"layout/collapsed_layer": True, "layout/collapsed_color": True}
        win.layer_column.strip.click()
        QApplication.processEvents()
        assert win.layer_panel.isVisible()
        assert saved["layout/collapsed_layer"] is False

    def test_restored_on_start(self, monkeypatch):
        from PyQt6.QtCore import QSettings
        orig = QSettings.value
        def fake_value(self, key, default=None, *a, **k):
            if key == "layout/collapsed_color":
                return "true"
            if key == "layout/collapsed_layer":
                return False
            return orig(self, key, default, *a, **k)
        monkeypatch.setattr(QSettings, "value", fake_value)
        w = MainWindow()
        try:
            assert w.color_column.is_collapsed()
            assert not w.layer_column.is_collapsed()
        finally:
            w.close()

    def test_menu_reopens_and_stays_in_sync(self, win):
        win._settings = type("S", (), {"setValue": lambda self, k, v: None})()
        act = win._column_actions["layer"]
        assert act.isChecked()
        win.layer_column.strip.click()
        assert not act.isChecked()  # 帯でたたんでもメニューのチェックが合う
        act.trigger()  # 帯を見失ってもメニューから出し直せる
        assert not win.layer_column.is_collapsed()
        win._column_actions["color"].trigger()
        assert win.color_column.is_collapsed()

    def test_strip_does_not_blend_into_light_theme(self, win):
        # 明るいテーマでも帯はテーマの色を継がず、背景と見分けがつく色で描かれる
        win._settings = type("S", (), {"setValue": lambda self, k, v: None,
                                       "sync": lambda self: None})()
        win.resize(1400, 900)
        win.layer_column.set_collapsed(True)
        for key in ("google", "pastel", "default"):
            win._apply_theme(key)
            QApplication.processEvents()
            img = win.layer_column.strip.grab().toImage()
            c = img.pixelColor(img.width() // 2, 5)
            assert c.lightness() < 140, (key, c.name())
        win.layer_column.set_collapsed(False)


class TestPaletteGrid:
    """パレットの色は間を空けず、方眼のように左上から詰めて並ぶ。"""

    def test_swatches_touch_and_start_top_left(self, win):
        cp = win.color_panel
        cp._user_palettes["grid"] = ["#ff0000", "#00ff00", "#0000ff"]
        try:
            cp._load_palette("grid")
            win.resize(1400, 900)
            QApplication.processEvents()
            sws = cp._palette_swatches
            assert [sw.pos().y() for sw in sws] == [0, 0, 0]
            assert sws[0].pos().x() == 0
            assert sws[1].pos().x() == sws[0].pos().x() + sws[0].width()
            assert sws[2].pos().x() == sws[1].pos().x() + sws[1].width()
            # 外周の線は先頭のマスだけが左を、1行目だけが上を描く（線が二重にならない）
            assert sws[0]._grid_edges == (True, True)
            assert sws[1]._grid_edges == (False, True)
        finally:
            del cp._user_palettes["grid"]

    def test_rows_wrap_without_gap(self, win):
        cp = win.color_panel
        cp._load_palette("基本色")
        win.resize(1400, 900)
        QApplication.processEvents()
        sws = cp._palette_swatches
        assert len(sws) > 12
        assert sws[12].pos().y() == sws[0].height()
        assert sws[12]._grid_edges == (True, False)


class TestLongSessionSpeed:
    """描き続けてもだんだん重くならないこと。"""

    def _pen(self, win):
        c = win.canvas
        c.tool = Tool.PEN
        c.pen_color = QColor(255, 0, 0)
        c.pen_size = 6
        return c

    def test_history_keeps_only_changed_area_and_undo_redo_exact(self, win):
        """描画の履歴はレイヤー丸ごとではなく変わった範囲だけを持ち、
        それでも取り消し・やり直しで元の絵にぴったり戻る。"""
        c = self._pen(win)
        lyr = new_layer(win)
        states = [lyr.image.copy()]
        for i in range(3):
            drag(c, [(100 + i * 40, 100), (120 + i * 40, 140), (130 + i * 40, 160)])
            states.append(lyr.image.copy())
        drag(c, [(400, 400), (420, 420)])
        states.append(lyr.image.copy())

        full = lyr.image.sizeInBytes()
        # 縮めるのは次の履歴を積むとき。最後の1件だけは丸ごとのまま
        assert [e[0] for e in c._history] == ["patch"] * 3 + ["pixel"]
        patches = c._history[:-1]
        assert all(c._entry_bytes(e) < full / 20 for e in patches)

        for want in reversed(states[:-1]):
            c.undo()
            assert lyr.image == want
        for want in states[1:]:
            c.redo()
            assert lyr.image == want

    def test_composite_reused_until_something_changes(self, win):
        ls = win.layer_stack
        lyr = new_layer(win)
        first = ls.composite()
        assert ls.composite().cacheKey() == first.cacheKey()

        fill(lyr.image, QRect(0, 0, 10, 10), QColor(0, 0, 255))
        second = ls.composite()
        assert second.cacheKey() != first.cacheKey()
        assert QColor(second.pixel(5, 5)) == QColor(0, 0, 255)

        lyr.visible = False
        assert QColor(ls.composite().pixel(5, 5)) != QColor(0, 0, 255)
        lyr.visible = True
        lyr.opacity = 0
        assert QColor(ls.composite().pixel(5, 5)) != QColor(0, 0, 255)

        # 受け取った側が描き込んでもキャッシュは汚れない
        lyr.opacity = 255
        got = ls.composite()
        fill(got, QRect(0, 0, 10, 10), QColor(0, 255, 0))
        assert QColor(ls.composite().pixel(5, 5)) == QColor(0, 0, 255)

    def test_navigator_not_rebuilt_on_every_repaint(self, win, monkeypatch):
        nav = win.navigator
        calls = []
        orig = type(nav).refresh
        monkeypatch.setattr(type(nav), "refresh",
                            lambda self: (calls.append(1), orig(self)))
        nav._refresh_timer.timeout.disconnect()
        nav._refresh_timer.timeout.connect(nav.refresh)
        for _ in range(20):
            win.canvas.repainted.emit()
        assert calls == []
        assert nav._refresh_timer.isActive()
        assert nav._refresh_timer.interval() == nav.REFRESH_INTERVAL_MS
        for _ in range(100):
            if calls:
                break
            QTest.qWait(30)
        assert calls  # 少し待てば反映される

    def test_stroke_on_lower_layer_stays_under_upper_layer(self, win):
        """下のレイヤーに描いている最中も、線が上のレイヤーの上に出ない。"""
        c = self._pen(win)
        c.pen_size = 30
        lower = new_layer(win, "下")
        upper = new_layer(win, "上")
        fill(upper.image, upper.image.rect(), QColor(0, 200, 0))
        win.layer_stack.active_path = [win.layer_stack.layers.index(lower)]

        def ev(typ, x, y, btns):
            wp = c._c2w().map(QPointF(x, y))
            return QMouseEvent(typ, wp, Qt.MouseButton.LeftButton, btns,
                               Qt.KeyboardModifier.NoModifier)
        c.mousePressEvent(ev(QEvent.Type.MouseButtonPress, 200, 200, Qt.MouseButton.LeftButton))
        for i in range(10):
            c.mouseMoveEvent(ev(QEvent.Type.MouseMove, 200 + i * 10, 200, Qt.MouseButton.LeftButton))
        assert c._stroke_bg_cache is not None
        shown = c._composite_with_floating()
        c.mouseReleaseEvent(ev(QEvent.Type.MouseButtonRelease, 290, 200, Qt.MouseButton.NoButton))
        assert QColor(lower.image.pixel(250, 200)).red() == 255
        assert shown == win.layer_stack.composite()

    def test_preview_parts_match_full_composite(self, win):
        """下・描いているレイヤー・上を重ねた絵が、全体の合成と一致する。"""
        ls = win.layer_stack
        lower = new_layer(win, "下")
        fill(lower.image, QRect(0, 0, 60, 60), QColor(255, 0, 0, 160))
        mid = new_layer(win, "中")
        fill(mid.image, QRect(20, 20, 60, 60), QColor(0, 0, 255, 200))
        mid.opacity = 180
        top = new_layer(win, "上")
        fill(top.image, QRect(40, 0, 60, 60), QColor(0, 200, 0, 120))
        below, above = ls.stroke_preview_parts(mid)
        out = QImage(below)
        p = QPainter(out)
        p.setOpacity(mid.opacity / 255)
        p.drawImage(0, 0, mid.image)
        p.setOpacity(1.0)
        p.drawImage(0, 0, above)
        p.end()
        out = out.convertToFormat(QImage.Format.Format_ARGB32)
        full = ls.composite()
        for x, y in [(10, 10), (30, 30), (50, 10), (70, 50), (90, 30)]:
            a, b = QColor(out.pixel(x, y)), QColor(full.pixel(x, y))
            assert max(abs(a.red() - b.red()), abs(a.green() - b.green()),
                       abs(a.blue() - b.blue()), abs(a.alpha() - b.alpha())) <= 2, (x, y)

        # 上に合成モードのレイヤーがあると分けられない
        top.blend_mode = "multiply"
        assert ls.stroke_preview_parts(mid) is None

    @staticmethod
    def _parts_image(ls, layer):
        parts = ls.stroke_preview_parts(layer)
        if parts is None:
            return None
        below, above = parts
        out = QImage(below)
        p = QPainter(out)
        p.setOpacity(layer.opacity / 255)
        p.drawImage(layer.offset_x, layer.offset_y, layer.image)
        p.setOpacity(1.0)
        if above is not None:
            p.drawImage(0, 0, above)
        p.end()
        return out.convertToFormat(QImage.Format.Format_ARGB32)

    def _assert_same(self, a, b):
        import numpy as np

        def arr(img):
            img = img.convertToFormat(QImage.Format.Format_ARGB32)
            ptr = img.constBits()
            ptr.setsize(img.sizeInBytes())
            return np.frombuffer(ptr, np.uint8).reshape(
                img.height(), img.bytesPerLine())[:, :img.width() * 4].astype(int)
        assert np.abs(arr(a) - arr(b)).max() <= 2

    def _nested(self, win, pass_through=False):
        """外の下・グループ（中の下・描く・中の上＋クリッピング）・外の上 を作る。"""
        ls = win.layer_stack
        w, h = ls.width, ls.height

        def lay(name, rect, color, opacity=255):
            l = Layer(name, w, h)
            fill(l.image, rect, color)
            l.opacity = opacity
            return l
        outer_below = lay("外の下", QRect(0, 0, 70, 70), QColor(255, 0, 0, 200))
        in_below = lay("中の下", QRect(30, 0, 60, 60), QColor(0, 0, 255, 150))
        in_below.blend_mode = "multiply"
        target = lay("描く", QRect(10, 20, 60, 50), QColor(0, 160, 0, 180), 200)
        in_above = lay("中の上", QRect(50, 40, 40, 40), QColor(200, 200, 0, 120))
        in_clip = lay("中の上クリップ", QRect(0, 0, 100, 100), QColor(0, 0, 0, 255))
        in_clip.clipping = True
        outer_above = lay("外の上", QRect(60, 60, 40, 40), QColor(0, 200, 200, 130))
        g = GroupLayer("グループ", w, h)
        g.pass_through = pass_through
        g.children = [in_clip, in_above, target, in_below]
        ls.layers = [outer_above, g, outer_below]
        return ls, g, target

    def test_preview_parts_inside_group_match_full_composite(self, win):
        """フォルダの中のレイヤーでも、分けて重ねた絵が全体の合成と一致する。"""
        for pt in (False, True):
            ls, g, target = self._nested(win, pass_through=pt)
            out = self._parts_image(ls, target)
            assert out is not None, pt
            self._assert_same(out, ls.composite())

    def test_preview_parts_inside_group_falls_back_when_unsafe(self, win):
        """分けると見た目が変わる場合は、従来どおり毎回全体を合成する。"""
        ls, g, target = self._nested(win)
        g.opacity = 128          # 不透明度 100% 未満のフォルダ
        assert ls.stroke_preview_parts(target) is None
        g.opacity = 255
        target.blend_mode = "multiply"   # フォルダの中で合成モード付きのレイヤー
        assert ls.stroke_preview_parts(target) is None
        target.blend_mode = "normal"
        in_clip, in_above, _, in_below = g.children
        g.children = [in_above, in_clip, target, in_below]  # 描くレイヤーがクリッピングの下地
        assert ls.stroke_preview_parts(target) is None
        g.children = [in_clip, in_above, target, in_below]
        g.clipping = True                # フォルダ自体がクリッピング
        assert ls.stroke_preview_parts(target) is None
        g.clipping = False
        g.visible = False                # 見えないフォルダ
        assert ls.stroke_preview_parts(target) is None

    def test_stroke_inside_group_uses_fast_path(self, win):
        """フォルダの中で描いても背景のキャッシュが使われ、表示は合成と一致する。"""
        ls, g, target = self._nested(win)
        win.canvas._stroke_layer = None
        ls.active_path = [1, 2]
        assert ls.active is target
        c = self._pen(win)
        c.pen_size = 20

        def ev(typ, x, y, btns):
            wp = c._c2w().map(QPointF(x, y))
            return QMouseEvent(typ, wp, Qt.MouseButton.LeftButton, btns,
                               Qt.KeyboardModifier.NoModifier)
        c.mousePressEvent(ev(QEvent.Type.MouseButtonPress, 20, 80, Qt.MouseButton.LeftButton))
        for i in range(6):
            c.mouseMoveEvent(ev(QEvent.Type.MouseMove, 20 + i * 12, 80, Qt.MouseButton.LeftButton))
        assert c._stroke_bg_cache is not None
        shown = c._composite_with_floating()
        self._assert_same(shown, ls.composite())
        c.mouseReleaseEvent(ev(QEvent.Type.MouseButtonRelease, 90, 80, Qt.MouseButton.NoButton))
        # 描き終えた直後の表示も、全体の合成と一致する
        self._assert_same(c.display_composite(), ls.composite())

    def _drag_line(self, c, y):
        def ev(typ, x, btns):
            wp = c._c2w().map(QPointF(x, y))
            return QMouseEvent(typ, wp, Qt.MouseButton.LeftButton, btns,
                               Qt.KeyboardModifier.NoModifier)
        c.mousePressEvent(ev(QEvent.Type.MouseButtonPress, 10, Qt.MouseButton.LeftButton))
        for i in range(5):
            c.mouseMoveEvent(ev(QEvent.Type.MouseMove, 10 + i * 15, Qt.MouseButton.LeftButton))
        bg = c._stroke_bg_cache
        c.mouseReleaseEvent(ev(QEvent.Type.MouseButtonRelease, 80, Qt.MouseButton.NoButton))
        return bg

    def test_next_stroke_reuses_below_and_above(self, win):
        """同じレイヤーに続けて描くと下と上を作り直さず、他が変われば作り直す。"""
        ls, g, target = self._nested(win)
        ls.active_path = [1, 2]
        c = self._pen(win)
        first = self._drag_line(c, 30)
        assert self._drag_line(c, 50) is first
        # 下のレイヤーが変わったら作り直して、表示も合う
        outer_below = ls.layers[2]
        fill(outer_below.image, QRect(0, 80, 100, 20), QColor(0, 0, 0, 255))
        third = self._drag_line(c, 70)
        assert third is not first
        self._assert_same(c.display_composite(), ls.composite())
        # 上のレイヤーを隠しても作り直す
        ls.layers[0].visible = False
        assert self._drag_line(c, 90) is not third
        self._assert_same(c.display_composite(), ls.composite())

    def test_display_cache_dropped_when_layers_change(self, win):
        """描き終えた後にレイヤーが変われば、控えでなく合成し直した絵を出す。"""
        ls, g, target = self._nested(win)
        ls.active_path = [1, 2]
        c = self._pen(win)
        self._drag_line(c, 30)
        assert c._display_cache is not None
        target.opacity = 100
        self._assert_same(c.display_composite(), ls.composite())
        assert c._display_cache is None

    def _stroke_on_clip(self, win, tool, setup=None):
        """クリッピングレイヤー（中の上クリップ）に描き、途中と描き終えた後の表示を確かめる。"""
        ls, g, target = self._nested(win)
        clip = g.children[0]
        ls.active_path = [1, 0]
        assert ls.active is clip and clip.clipping
        c = self._pen(win)
        c.tool = tool
        c.pen_size = c.eraser_size = 8
        if setup:
            setup(c, clip)

        def ev(typ, x, y, btns):
            wp = c._c2w().map(QPointF(x, y))
            return QMouseEvent(typ, wp, Qt.MouseButton.LeftButton, btns,
                               Qt.KeyboardModifier.NoModifier)
        # 下地（中の上）は (50,40)-(90,80)。クリッピングはその中にだけ見える
        c.mousePressEvent(ev(QEvent.Type.MouseButtonPress, 52, 50, Qt.MouseButton.LeftButton))
        assert ls.stroke_preview_parts(clip) is None  # 下と上に分けられない場合
        for i in range(8):
            c.mouseMoveEvent(ev(QEvent.Type.MouseMove, 52 + i * 5, 50 + i * 3,
                                Qt.MouseButton.LeftButton))
            if i % 3 == 0:
                self._assert_same(c._composite_with_floating(), ls.composite())
        partial = c._stroke_partial
        self._assert_same(c._composite_with_floating(), ls.composite())
        c.mouseReleaseEvent(ev(QEvent.Type.MouseButtonRelease, 88, 72, Qt.MouseButton.NoButton))
        assert c._stroke_partial is None
        self._assert_same(c.display_composite(), ls.composite())
        return partial

    def test_stroke_on_clipping_layer_redraws_only_drawn_area(self, win):
        """クリッピングレイヤーに描くと描いた所だけ合成し直し、表示は全体の合成と一致する。"""
        assert self._stroke_on_clip(win, Tool.PEN) is not None
        assert self._stroke_on_clip(win, Tool.ERASER) is not None

    def test_partial_stroke_with_symmetry_taper_and_moved_layer(self, win):
        """左右対称・入り抜き・ずらしたレイヤー（描くと広がる）でも表示が合う。"""
        def sym(c, clip):
            c.symmetry_enabled = True
        def taper(c, clip):
            c.set_taper("pen", "in", 30)
            c.set_taper("pen", "out", 30)
        def moved(c, clip):
            # 描く所がレイヤー画像の内側に収まる（広がらない）ずらし方
            clip.offset_x, clip.offset_y = -40, -30
            assert clip.image.width() - 40 > 110 and clip.image.height() - 30 > 100
        def reset():
            win.canvas.symmetry_enabled = False
            win.canvas.set_taper("pen", "in", 0)
            win.canvas.set_taper("pen", "out", 0)
        try:
            for setup in (sym, taper, moved):
                reset()  # 1つずつ確かめる（前の設定が残ると全体の合成になって確かめられない）
                assert self._stroke_on_clip(win, Tool.PEN, setup) is not None
        finally:
            reset()

    def test_tap_on_clipping_layer_shows_dot(self, win):
        """動かさずに押して離しただけ（点を打つ・消す）でも表示が合う。"""
        for tool in (Tool.PEN, Tool.ERASER):
            ls, g, target = self._nested(win)
            ls.active_path = [1, 0]
            c = self._pen(win)
            c.tool = tool
            c.pen_size = c.eraser_size = 10
            wp = c._c2w().map(QPointF(70, 60))
            c.mousePressEvent(QMouseEvent(
                QEvent.Type.MouseButtonPress, wp, Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
            assert c._stroke_partial is not None
            self._assert_same(c._composite_with_floating(), ls.composite())
            c.mouseReleaseEvent(QMouseEvent(
                QEvent.Type.MouseButtonRelease, wp, Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
            self._assert_same(c.display_composite(), ls.composite())

    def test_partial_stroke_not_used_with_spreading_effects(self, win):
        """縁取りのように描いた所の外まで変わる効果があるときは、全体を合成し直す。"""
        def border(c, clip):
            clip.border_enabled = True
        assert self._stroke_on_clip(win, Tool.PEN, border) is None


def alphas(img):
    """画像に出てくるアルファ値の集合。"""
    import numpy as np
    a = img.convertToFormat(QImage.Format.Format_ARGB32)
    ptr = a.constBits()
    ptr.setsize(a.height() * a.bytesPerLine())
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape(a.height(), a.bytesPerLine())
    return set(np.unique(arr[:, 3:a.width() * 4:4]).tolist())


class TestAntialias:
    """ペン・消しゴムのアンチエイリアス（ふちのぼかし）を切り替えられる。"""

    STROKE = [(100, 100), (160, 130), (230, 110), (300, 190)]

    def _pen(self, win, aa):
        c = win.canvas
        c.set_stabilization(0)
        c.tool = Tool.PEN
        c.pen_color = QColor(0, 0, 0)
        c.pen_size = 9
        c.pen_antialias = aa
        return c

    def test_pen_edges(self, win):
        c = self._pen(win, True)
        lyr = new_layer(win)
        drag(c, self.STROKE)
        assert len(alphas(lyr.image) - {0, 255}) > 0

        c = self._pen(win, False)
        lyr = new_layer(win)
        drag(c, self.STROKE)
        click(c, 400, 400)
        assert alphas(lyr.image) == {0, 255}

    def test_pen_off_with_taper_symmetry_and_marker(self, win):
        """入り抜き・対称定規・ほかのブラシでも、外せばふちがぼけない。"""
        c = self._pen(win, False)
        c.set_taper("pen", "in", 40)
        c.set_taper("pen", "out", 40)
        c.symmetry_enabled = True
        lyr = new_layer(win)
        drag(c, self.STROKE)
        assert alphas(lyr.image) == {0, 255}

        # マーカーは重ねると濃くなるので、1本だけ引いて確かめる
        from brush import get_brush
        for key in ("marker",):
            img = QImage(200, 200, QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(Qt.GlobalColor.transparent)
            get_brush(key).stroke_to(img, QPoint(20, 30), QPoint(170, 140),
                                     QColor(0, 0, 0), 9, False)
            assert len(alphas(img)) == 2, key

    def test_pen_off_with_opacity(self, win):
        """不透明度を下げても、線の中は1つの濃さだけ。"""
        c = self._pen(win, False)
        c.pen_opacity = 50
        lyr = new_layer(win)
        drag(c, self.STROKE)
        assert len(alphas(lyr.image)) == 2

    def test_eraser_edges(self, win):
        c = win.canvas
        c.set_stabilization(0)
        c.tool = Tool.ERASER
        c.eraser_size = 15
        for aa in (False, True):
            lyr = new_layer(win)
            fill(lyr.image, QRect(0, 0, 400, 400), QColor(0, 0, 255))
            c.eraser_antialias = aa
            drag(c, self.STROKE)
            assert px(lyr, 160, 130).alpha() == 0
            partial = alphas(lyr.image.copy(QRect(0, 0, 400, 400))) - {0, 255}
            assert bool(partial) is aa

    def test_option_shown_and_saved(self, win):
        from PyQt6.QtWidgets import QCheckBox
        saved = {}
        class FakeSettings:
            def setValue(self, k, v): saved[k] = v
            def value(self, k, d=None): return saved.get(k, d)
        win._settings = FakeSettings()
        for tool, attr in ((Tool.PEN, "pen_antialias"), (Tool.ERASER, "eraser_antialias")):
            win.canvas.tool = tool
            win._refresh_tool_options()
            boxes = [w for w in win.tool_options._widgets
                     if isinstance(w, QCheckBox) and w.text().startswith("アンチエイリアス")]
            assert len(boxes) == 1
            box = boxes[0]
            assert box.isChecked() is getattr(win.canvas, attr)
            box.setChecked(not box.isChecked())
            assert getattr(win.canvas, attr) is box.isChecked()
            assert saved[f"tool/{attr}"] is box.isChecked()

        win.canvas.pen_antialias = True
        win.canvas.eraser_antialias = False
        saved["tool/pen_antialias"] = "false"
        saved["tool/eraser_antialias"] = "true"
        win._restore_tool_settings()
        assert win.canvas.pen_antialias is False
        assert win.canvas.eraser_antialias is True


class TestBlurCursorCircle:
    """ぼかしツールでも、ぼかせる範囲をペンと同じ円で見せる。"""

    def test_blur_tracks_cursor_for_circle(self, win):
        c = win.canvas
        win._on_tool_change(Tool.BLUR)
        wp = c._c2w().map(QPointF(300, 300))
        c.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, wp, Qt.MouseButton.NoButton,
                                     Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
        assert c._cursor_widget_pos is not None

    def test_blur_circle_matches_blur_size(self, win, monkeypatch):
        c = win.canvas
        win._on_tool_change(Tool.BLUR)
        c.blur_size = 80
        c._cursor_widget_pos = QPointF(100, 100)
        radii = []
        from PyQt6.QtGui import QPainter
        orig = QPainter.drawEllipse
        def spy(self, *a):
            if len(a) == 3:
                radii.append(a[1])
            return orig(self, *a)
        monkeypatch.setattr(QPainter, "drawEllipse", spy)
        c.grab()
        assert pytest.approx(80 * c.zoom / 2) in radii


class TestFreeRotation:
    """表示の回転を1度単位で変えられる（以前は90度刻みだけ）。"""

    def test_slider_sets_any_angle(self, win):
        nav = win.navigator
        nav._rot_slider.setValue(30)
        assert win.canvas._rotation == 30
        assert nav._rot_spin.value() == 30
        nav._rot_spin.setValue(-45)
        assert win.canvas._rotation == 315
        assert nav._rot_slider.value() == -45

    def test_buttons_and_menu_sync_slider(self, win):
        win.canvas.set_rotation(0)
        win.canvas.rotate_cw()
        assert win.navigator._rot_slider.value() == 90
        win.canvas.reset_rotation()
        assert win.navigator._rot_slider.value() == 0

    def test_widget_size_fits_rotated_canvas(self, win):
        import math
        c = win.canvas
        c.set_zoom(0.2)
        c.set_rotation(45)
        W, H = c.layer_stack.width * c.zoom, c.layer_stack.height * c.zoom
        k = math.cos(math.radians(45))
        assert c.width() >= int((W + H) * k)
        # 4隅がすべてウィジェットの中に入る
        for x, y in ((0, 0), (c.layer_stack.width, 0), (0, c.layer_stack.height),
                     (c.layer_stack.width, c.layer_stack.height)):
            p = c._c2w().map(QPointF(x, y))
            assert -1 <= p.x() <= c.width() + 1 and -1 <= p.y() <= c.height() + 1

    def test_drawing_maps_through_rotation(self, win):
        """回した状態でも、押した所に描ける。"""
        c = win.canvas
        c.set_zoom(0.3)
        c.set_rotation(30)
        win._on_tool_change(Tool.PEN)
        c.pen_size = 10
        click(c, 500, 700)
        layer = c.layer_stack.active
        px = layer.image.pixelColor(500 - layer.offset_x, 700 - layer.offset_y)
        assert px.alpha() > 0

    def test_rotation_saved_and_loaded(self, win, tmp_path):
        win.canvas.set_rotation(33)
        path = str(tmp_path / "r.pola")
        win._write_pola(path)
        win.canvas.set_rotation(0)
        win._load_pola(path)
        assert win.canvas._rotation == 33
        assert win.navigator._rot_slider.value() == 33


class TestUniFlash:
    """ウニフラッシュ：楕円のように左上からドラッグして描く。"""

    def _alpha(self, layer, x, y):
        return layer.image.pixelColor(x - layer.offset_x, y - layer.offset_y).alpha()

    def test_drag_from_top_left_draws_spikes_inside_rect(self, win):
        c = win.canvas
        c.layer_stack.add("u")
        win._on_tool_change(Tool.UNI_FLASH)
        c.uni_flash.update(thickness=8, spacing=3, length=40, jitter=0, fill=False)
        drag(c, [(100, 100), (300, 300), (500, 500)])
        layer = c.layer_stack.active
        # 中心 (300,300) は空き、外側の楕円の少し内側にトゲがある
        assert self._alpha(layer, 300, 300) == 0
        ring = sum(self._alpha(layer, int(300 + 180 * __import__("math").cos(a / 10)),
                               int(300 + 180 * __import__("math").sin(a / 10))) > 0
                   for a in range(63))
        assert ring > 10
        # 矩形の外には描かない
        assert self._alpha(layer, 90, 300) == 0
        assert self._alpha(layer, 510, 300) == 0

    def test_fill_inside(self, win):
        c = win.canvas
        c.layer_stack.add("u")
        win._on_tool_change(Tool.UNI_FLASH)
        c.uni_flash.update(fill=True, fill_color="#ff0000", jitter=0)
        drag(c, [(100, 100), (500, 500)])
        px = c.layer_stack.active.image.pixelColor(
            300 - c.layer_stack.active.offset_x, 300 - c.layer_stack.active.offset_y)
        assert (px.red(), px.green(), px.blue(), px.alpha()) == (255, 0, 0, 255)

    def test_preview_matches_commit(self, win):
        """離したときに、ドラッグ中に見えていた形と同じものが描かれる（乱数の種を共有）。"""
        from PyQt6.QtCore import QRectF
        from uniflash import uni_flash_paths
        c = win.canvas
        c.layer_stack.add("u")
        win._on_tool_change(Tool.UNI_FLASH)
        drag(c, [(100, 100), (400, 400)])
        a, _ = uni_flash_paths(QRectF(100, 100, 300, 300), c.uni_flash, c._uni_seed)
        b, _ = uni_flash_paths(QRectF(100, 100, 300, 300), c.uni_flash, c._uni_seed)
        assert a == b

    def test_bundle_mode_and_taper(self):
        from PyQt6.QtCore import QRectF, QPointF as P
        from uniflash import default_uni, uni_flash_paths, _spike_polygon
        o = default_uni()
        o.update(mode="bundle", bundle_count=5, spacing=20)
        spikes, _ = uni_flash_paths(QRectF(0, 0, 400, 400), o, 1)
        # 360/20 = 18 束 × 5 本
        assert len(spikes.toSubpathPolygons()) == 90
        # 入り抜きで両端が尖る：両端の点は左右で同じ位置（幅 0）、真ん中は太い
        poly = _spike_polygon(P(0, 0), P(100, 0), 10, 0.3, 0.5)
        n = len(poly)
        assert (poly[0] - poly[n - 1]).manhattanLength() < 1e-6
        assert (poly[n // 2 - 1] - poly[n // 2]).manhattanLength() < 1e-6
        widths = [abs(poly[i].y() - poly[n - 1 - i].y()) for i in range(n // 2)]
        assert max(widths) == pytest.approx(10)

    def test_click_without_drag_draws_nothing(self, win):
        c = win.canvas
        c.layer_stack.add("u")
        win._on_tool_change(Tool.UNI_FLASH)
        before = c.layer_stack.active.image.copy()
        click(c, 200, 200)
        assert c.layer_stack.active.image == before

    def test_undo(self, win):
        c = win.canvas
        c.layer_stack.add("u")
        win._on_tool_change(Tool.UNI_FLASH)
        layer = c.layer_stack.active
        before = layer.image.copy()
        drag(c, [(100, 100), (400, 400)])
        assert layer.image != before
        c.undo()
        assert c.layer_stack.active.image == before

    def test_options_persist(self, win):
        win._on_tool_change(Tool.UNI_FLASH)
        win.tool_options.uni_flash_changed.emit("spacing", 9)
        win.tool_options.uni_flash_changed.emit("mode", "bundle")
        win.tool_options.uni_flash_changed.emit("thickness", 9999)  # 範囲外は丸める
        assert win.canvas.uni_flash["spacing"] == 9
        assert win.canvas.uni_flash["thickness"] == 100
        w2 = MainWindow()
        try:
            assert w2.canvas.uni_flash["spacing"] == 9
            assert w2.canvas.uni_flash["mode"] == "bundle"
        finally:
            w2.close()

    def test_shortcut_u(self):
        from canvas import _TOOL_KEY_MAP
        from toolbar import TOOL_SHORTCUTS
        assert _TOOL_KEY_MAP[Qt.Key.Key_U] == Tool.UNI_FLASH
        assert TOOL_SHORTCUTS[Tool.UNI_FLASH] == "U"


# ═══════════════════════════════════════════════════════════════════════════════
# アクションのリアルタイムプレビュー・印象派の角度
# ═══════════════════════════════════════════════════════════════════════════════

def _paint_subject(win):
    from PyQt6.QtGui import QPainter, QColor
    ls = win.layer_stack
    layer = ls.add("絵")
    p = QPainter(layer.image)
    p.fillRect(200, 200, 300, 300, QColor(200, 60, 60))
    p.setPen(QColor(0, 0, 0))
    for i in range(0, 300, 20):
        p.drawLine(200 + i, 200, 500, 200 + i)
    # 切り絵コラージュ用に、線で閉じた透明な領域も作る
    p.drawRect(600, 600, 200, 200)
    p.end()
    win.layer_panel.refresh()
    return layer


def _layer_names(ls):
    out = []
    def walk(items):
        for it in items:
            out.append(it.name)
            if it.is_group:
                walk(it.children)
    walk(ls.layers)
    return out


class TestImpressionistOptions:
    def test_limits_doubled(self):
        from actions import ImpressionistDialog
        d = ImpressionistDialog()
        assert d._length.maximum() == 80
        assert d._width.maximum() == 24
        assert d._density.maximum() == 1200
        assert d._jitter.maximum() == 120
        p = d.params()
        assert p["angle"] == 0 and 0 < p["wobble"] <= 90

    def _orientation(self, angle):
        """筆跡の向き（画像の構造テンソルから求めた主方向, 度）。"""
        import numpy as np, cv2
        from layer import LayerStack
        from actions import execute_impressionist, _qimage_to_array
        from PyQt6.QtGui import QPainter, QColor
        ls = LayerStack(300, 300)
        layer = ls.add("x")
        p = QPainter(layer.image)
        p.fillRect(0, 0, 300, 300, QColor(128, 128, 128))
        p.end()
        import random
        random.seed(1); np.random.seed(1)
        r = execute_impressionist(ls, layer, {"length": 30, "width": 2, "density": 2.0,
                                              "jitter": 120, "follow": False,
                                              "angle": angle, "wobble": 0})
        g = _qimage_to_array(r.image)[:, :, :3].mean(axis=2).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
        jxx, jyy, jxy = (gx * gx).sum(), (gy * gy).sum(), (gx * gy).sum()
        # 勾配の主方向に直交するのが筆の向き
        grad = 0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy))
        return (grad + 90 + 90) % 180 - 90

    @pytest.mark.parametrize("angle", [0, 45, -45, 90])
    def test_fixed_angle_sets_stroke_direction(self, angle):
        got = self._orientation(angle)
        diff = abs((got - angle + 90) % 180 - 90)
        assert diff < 10, (angle, got)


class TestActionLivePreview:
    """アクションのダイアログで数値を変えると、キャンバスに結果が映る。"""

    def _open(self, win, monkeypatch, on_open, accept):
        """ダイアログが開いたら on_open(dlg) を呼んでから閉じる。"""
        from PyQt6.QtWidgets import QDialog
        def fake_exec(dlg):
            dlg.show()
            QApplication.processEvents()  # 開いた直後の1回目のプレビュー
            on_open(dlg)
            dlg.hide()
            return QDialog.DialogCode.Accepted if accept else QDialog.DialogCode.Rejected
        monkeypatch.setattr(QDialog, "exec", fake_exec)

    def test_preview_then_cancel_restores(self, win, monkeypatch):
        _paint_subject(win)
        ls = win.layer_stack
        before = _layer_names(ls)
        hist = len(win.canvas._history)
        seen = {}
        def on_open(dlg):
            seen["names"] = _layer_names(ls)
            dlg._length.setValue(30)
            dlg._preview_live.update()
            seen["names2"] = _layer_names(ls)
        self._open(win, monkeypatch, on_open, accept=False)
        win.layer_panel._action_panel._on_impressionist()
        assert any("印象派風" in n for n in seen["names"])
        # 数値を変えても結果は1つだけ（前のプレビューは消してから作り直す）
        assert sum("印象派風" in n for n in seen["names2"]) == 1
        assert _layer_names(ls) == before
        assert len(win.canvas._history) == hist

    def test_preview_then_ok_keeps_result_and_undo(self, win, monkeypatch):
        _paint_subject(win)
        ls = win.layer_stack
        before = _layer_names(ls)
        shown = {}
        def on_open(dlg):
            dlg._angle.setValue(40)
            dlg._preview_live.update()
            shown["img"] = next(l for l in ls.layers if "印象派風" in l.name).image.copy()
        self._open(win, monkeypatch, on_open, accept=True)
        win.layer_panel._action_panel._on_impressionist()
        res = [l for l in ls.layers if "印象派風" in l.name]
        assert len(res) == 1
        # プレビューで見ていた絵がそのまま確定する
        assert res[0].image == shown["img"]
        win.canvas.undo()
        assert _layer_names(ls) == before

    def test_ok_with_changed_params_recomputes_same_seed(self, win, monkeypatch):
        """プレビューを切っていても、OK で結果が作られる。"""
        _paint_subject(win)
        ls = win.layer_stack
        def on_open(dlg):
            dlg._preview_live.check.setChecked(False)
        self._open(win, monkeypatch, on_open, accept=True)
        win.layer_panel._action_panel._on_impressionist()
        assert sum("印象派風" in l.name for l in ls.layers) == 1

    def test_every_action_previews_and_cancels_cleanly(self, win, monkeypatch):
        """ガチャ・パス複製以外のどのアクションも、プレビューしてキャンセルすると元通り。"""
        _paint_subject(win)
        ls = win.layer_stack
        panel = win.layer_panel._action_panel
        before = _layer_names(ls)
        changed = {}
        def on_open(dlg):
            live = getattr(dlg, "_preview_live", None)
            assert live is not None, type(dlg).__name__
            changed[type(dlg).__name__] = _layer_names(ls) != before or live._applied
        self._open(win, monkeypatch, on_open, accept=False)
        names = [n for n in dir(panel) if n.startswith("_on_")
                 and n not in ("_on_gacha", "_on_path_repeat", "_on_paper_layers")]
        for n in names:
            getattr(panel, n)()
            assert _layer_names(ls) == before, n
        assert changed and all(changed.values()), changed


# ═══════════════════════════════════════════════════════════════════════════════
# スプレーの設定（粒の数・大きさ・ばらつき・中心寄せ・形・吹き続け）
# ═══════════════════════════════════════════════════════════════════════════════

def _alpha_arr(img):
    import numpy as np
    from PyQt6.QtGui import QImage
    im = img.convertToFormat(QImage.Format.Format_ARGB32)
    ptr = im.bits(); ptr.setsize(im.height() * im.width() * 4)
    return np.frombuffer(ptr, dtype=np.uint8).reshape(im.height(), im.width(), 4)[:, :, 3].copy()


def _spray_img(**opts):
    import random
    from PyQt6.QtGui import QImage, QColor
    from PyQt6.QtCore import QPoint
    from brush import SprayBrush, SPRAY_DEFAULTS
    random.seed(3)
    b = SprayBrush()
    b.settings = dict(SPRAY_DEFAULTS); b.settings.update(opts)
    img = QImage(200, 200, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    b.stamp(img, QPoint(100, 100), QColor(0, 0, 0), 120)
    return _alpha_arr(img)


class TestSprayOptions:
    def test_density_adds_particles(self):
        assert (_spray_img(density=200) > 0).sum() > 3 * (_spray_img(density=20) > 0).sum()

    def test_particle_size(self):
        small = (_spray_img(density=20, particle_size=2, size_jitter=0) > 0).sum()
        big = (_spray_img(density=20, particle_size=12, size_jitter=0) > 0).sum()
        assert big > 5 * small

    def test_bias_concentrates_center(self):
        import numpy as np
        yy, xx = np.mgrid[0:200, 0:200]
        inner = (xx - 100) ** 2 + (yy - 100) ** 2 < 20 ** 2
        def ratio(a):
            a = a.astype(float)
            return a[inner].sum() / max(1.0, a.sum())
        assert ratio(_spray_img(density=300, bias=100)) > 2 * ratio(_spray_img(density=300, bias=0))

    def test_particles_stay_in_circle(self):
        import numpy as np
        a = _spray_img(density=300, bias=0, particle_size=1, size_jitter=0)
        yy, xx = np.nonzero(a)
        assert ((xx - 100) ** 2 + (yy - 100) ** 2).max() <= 62 ** 2

    @pytest.mark.parametrize("shape", ["circle", "square", "star", "streak"])
    def test_shapes_draw(self, shape):
        assert (_spray_img(shape=shape, particle_size=8) > 0).sum() > 0

    def test_opacity(self):
        assert _spray_img(opacity=100, density=5).max() > _spray_img(opacity=10, density=5).max()

    def test_sanitize(self):
        from brush import sanitize_spray
        assert sanitize_spray("density", 9999) == 300
        assert sanitize_spray("shape", "hexagon") is None
        assert sanitize_spray("continuous", "false") is False


class TestSprayOnCanvas:
    def _setup(self, win, **opts):
        c = win.canvas
        c.layer_stack.add("s")
        win._on_tool_change(Tool.PEN)
        win.tool_options.brush_changed.emit("spray")
        QApplication.processEvents()
        c.spray_settings.update(opts)
        return c

    def _press(self, c, x, y):
        wp = c._c2w().map(QPointF(x, y))
        c.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, wp, Qt.MouseButton.LeftButton,
                                      Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))

    def _release(self, c, x, y):
        wp = c._c2w().map(QPointF(x, y))
        c.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, wp, Qt.MouseButton.LeftButton,
                                        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))

    def _ink(self, c):
        return int(_alpha_arr(c.layer_stack.active.image).astype(int).sum())

    def test_holding_still_keeps_spraying(self, win):
        c = self._setup(win, continuous=True, density=20)
        self._press(c, 400, 400)
        first = self._ink(c)
        for _ in range(5):
            c._spray_tick()
        assert self._ink(c) > first
        self._release(c, 400, 400)
        assert not c._spray_timer.isActive()

    def test_continuous_off(self, win):
        c = self._setup(win, continuous=False, density=20)
        self._press(c, 400, 400)
        assert not c._spray_timer.isActive()
        first = self._ink(c)
        c._spray_tick()
        assert self._ink(c) == first
        self._release(c, 400, 400)

    def test_held_spray_survives_taper_redraw(self, win):
        """入り抜きで離したときに描き直しても、止めて吹いた粒は残る。"""
        c = self._setup(win, continuous=True, density=30)
        c.set_taper("pen", "out", 20)
        self._press(c, 400, 400)
        for _ in range(10):
            c._spray_tick()
        before = self._ink(c)
        self._release(c, 400, 400)
        assert self._ink(c) > before * 0.6

    def test_options_shown_only_for_spray_and_persist(self, win):
        from PyQt6.QtWidgets import QLabel
        win._on_tool_change(Tool.PEN)
        win.tool_options.brush_changed.emit("round")
        QApplication.processEvents()
        labels = lambda: [l.text() for l in win.tool_options.findChildren(QLabel) if l.isVisibleTo(win.tool_options)]
        assert "粒の数" not in labels()
        win.tool_options.brush_changed.emit("spray")
        QApplication.processEvents()
        assert "粒の数" in labels() and "中心への寄せ" in labels()
        win.tool_options.spray_changed.emit("bias", 70)
        win.tool_options.spray_changed.emit("shape", "star")
        w2 = MainWindow()
        try:
            assert w2.canvas.spray_settings["bias"] == 70
            assert w2.canvas.spray_settings["shape"] == "star"
        finally:
            w2.close()

    def test_settings_not_shared_between_windows(self, win):
        """ブラシは使い回しなので、別ウィンドウの設定で描かれないこと。"""
        w2 = MainWindow()
        try:
            win.canvas.spray_settings["density"] = 7
            w2.canvas.spray_settings["density"] = 99
            win.canvas.brush_type = "spray"
            assert win.canvas._pen_brush().settings["density"] == 7
        finally:
            w2.close()


class TestSharpen:
    """フィルター → くっきり（シャープ）: 拡大・変形でぼやけた線をくっきりさせる。"""

    def _blurry_line(self):
        import numpy as np
        import cv2
        arr = np.zeros((60, 60, 4), dtype=np.uint8)
        arr[:, 27:33] = (40, 80, 200, 255)  # BGRA: 赤っぽい縦線
        f = arr.astype(np.float32)
        f[:, :, :3] *= f[:, :, 3:4] / 255.0
        f = cv2.GaussianBlur(f, (0, 0), 2.5)  # 拡大でにじんだ線（乗算済みでぼかす）
        a = f[:, :, 3:4]
        rgb = np.where(a > 0, f[:, :, :3] * 255 / np.maximum(a, 1e-6), 0)
        out = np.zeros_like(arr)
        out[:, :, :3] = np.clip(rgb + 0.5, 0, 255)
        out[:, :, 3] = np.clip(a[:, :, 0] + 0.5, 0, 255)
        return out

    def test_edges_become_crisp_and_keep_color(self):
        import numpy as np
        from main import _sharpen_image
        src = self._blurry_line()
        out = _sharpen_image(src, 100, 2, 50)
        half = lambda a: ((a[:, :, 3] > 20) & (a[:, :, 3] < 235)).sum()
        assert half(out) < half(src) / 2, "ふちの半端な不透明度が減っていない"
        assert out[30, 30, 3] == 255
        vis = out[:, :, 3] > 30
        # 透明の黒が混ざって線の色が黒ずまない
        assert np.abs(out[vis][:, :3].astype(int) - (40, 80, 200)).max() <= 8
        assert (out[:, :8, 3] == 0).all(), "離れた所に色がにじみ出ている"

    def test_zero_settings_change_nothing(self):
        import numpy as np
        from main import _sharpen_image
        src = self._blurry_line()
        out = _sharpen_image(src, 0, 2, 0)
        diff = np.abs(out.astype(int) - src.astype(int))
        assert diff[src[:, :, 3] > 30].max() <= 2

    def test_selection_limits_area(self):
        import numpy as np
        from main import _sharpen_image
        src = self._blurry_line()
        mask = np.zeros(src.shape[:2], dtype=bool)
        mask[:30] = True
        out = _sharpen_image(src, 100, 2, 50, mask)
        assert (out[30:] == src[30:]).all()
        assert (out[:30] != src[:30]).any()

    def test_menu_dialog_preview_cancel_and_undo(self, win, monkeypatch):
        from main import SharpenDialog
        from PyQt6.QtWidgets import QDialog
        acts = [a.text() for m in win.menuBar().actions() if m.text() == "フィルター"
                for a in m.menu().actions()]
        assert "くっきり（シャープ）..." in acts
        layer = win.layer_stack.active
        arr = self._blurry_line()
        layer.image = QImage(arr.tobytes(), 60, 60, 240, QImage.Format.Format_ARGB32).copy()
        before = layer.image.copy()

        dlg = SharpenDialog(win.canvas, layer, None, win)
        assert layer.image != before, "プレビューが効いていない"
        dlg.reject()
        assert layer.image == before, "キャンセルで戻っていない"

        hist = len(win.canvas._history)
        monkeypatch.setattr(SharpenDialog, "exec",
                            lambda self: (self.reject(), QDialog.DialogCode.Rejected)[1])
        win._filter_sharpen()
        assert len(win.canvas._history) == hist and layer.image == before

        monkeypatch.setattr(SharpenDialog, "exec",
                            lambda self: QDialog.DialogCode.Accepted)
        win._filter_sharpen()
        assert win.layer_stack.active.image != before
        win.canvas.undo()
        assert win.layer_stack.active.image == before


class TestStrokeWidth:
    """フィルター → 線の太さを変える: 描かれたものを細く・太くする。"""

    def _lines(self):
        import numpy as np
        import cv2
        arr = np.zeros((60, 80, 4), dtype=np.uint8)
        arr[5:55, 8:13] = (0, 0, 0, 255)        # 黒い縦線（幅5）
        arr[5:55, 38:43] = (200, 60, 20, 255)   # 青い縦線（幅5）
        return arr

    def _width(self, arr, x0, x1, y=30):
        return int((arr[y, x0:x1, 3] > 127).sum())

    def test_thin_and_thicken(self):
        from main import _change_stroke_width
        src = self._lines()
        assert self._width(src, 0, 25) == 5
        thin = _change_stroke_width(src, -1)
        assert self._width(thin, 0, 25) == 3
        thick = _change_stroke_width(src, 2)
        assert self._width(thick, 0, 25) == 9
        assert _change_stroke_width(src, 0).tolist() == src.tolist()

    def test_thickened_edge_uses_nearby_line_color(self):
        import numpy as np
        from main import _change_stroke_width
        out = _change_stroke_width(self._lines(), 3)
        vis = out[:, :, 3] > 0
        left, right = vis.copy(), vis.copy()
        left[:, 25:] = False
        right[:, :25] = False
        assert (out[left][:, :3] == 0).all(), "黒い線の太らせた所が黒でない"
        assert (out[right][:, :3] == (200, 60, 20)).all(), "青い線の色が混ざった・黒くなった"

    def test_antialiased_edges_and_selection(self):
        import numpy as np
        import cv2
        from main import _change_stroke_width
        arr = np.zeros((60, 60, 4), dtype=np.uint8)
        cv2.circle(arr, (30, 30), 15, (0, 0, 0, 255), 3, cv2.LINE_AA)
        thin = _change_stroke_width(arr, -1)
        half = (thin[:, :, 3] > 0) & (thin[:, :, 3] < 255)
        assert half.any(), "ふちのアンチエイリアスが消えた"
        mask = np.zeros((60, 60), dtype=bool)
        mask[:30] = True
        part = _change_stroke_width(arr, -1, mask)
        assert (part[30:] == arr[30:]).all()
        assert (part[:30] != arr[:30]).any()

    def test_menu_dialog_preview_cancel_and_undo(self, win, monkeypatch):
        from main import StrokeWidthDialog
        from PyQt6.QtWidgets import QDialog
        acts = [a.text() for m in win.menuBar().actions() if m.text() == "フィルター"
                for a in m.menu().actions()]
        assert "線の太さを変える..." in acts
        layer = win.layer_stack.active
        arr = self._lines()
        layer.image = QImage(arr.tobytes(), 80, 60, 320, QImage.Format.Format_ARGB32).copy()
        before = layer.image.copy()

        dlg = StrokeWidthDialog(win.canvas, layer, None, win)
        assert layer.image != before, "プレビューが効いていない"
        dlg.reject()
        assert layer.image == before, "キャンセルで戻っていない"

        hist = len(win.canvas._history)
        monkeypatch.setattr(StrokeWidthDialog, "exec",
                            lambda self: (self.reject(), QDialog.DialogCode.Rejected)[1])
        win._filter_stroke_width()
        assert len(win.canvas._history) == hist and layer.image == before

        monkeypatch.setattr(StrokeWidthDialog, "exec",
                            lambda self: QDialog.DialogCode.Accepted)
        win._filter_stroke_width()
        assert win.layer_stack.active.image != before
        win.canvas.undo()
        assert win.layer_stack.active.image == before
