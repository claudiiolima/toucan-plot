import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib as mpl
import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6 import QtCore, QtWidgets

from toucan_plot.main import MainWindow


class PlotTitleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.rc_context = mpl.rc_context()
        self.rc_context.__enter__()
        self.addCleanup(self.rc_context.__exit__, None, None, None)
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        x = np.arange(3.0)
        self.window._all_columns = {'Time': x}
        self.window._x_col_name = 'Time'
        self.window.series_list = [('Speed', lambda x, f: x, x)]
        self.window.subplot_series = [[0], [0]]
        self.window.subplot_series_props = [[{}], [{'yaxis': 2}]]
        self.window.subplot_axes_labels = [{}, {}]
        self.window.update_plot()

    def edit_figure_title(self, text, accepted=True):
        with patch.object(QtWidgets.QInputDialog, 'getText', return_value=(text, accepted)):
            menu_actions = self.window.menuBar().actions()
            style_action = next(action for action in menu_actions if action.text() == 'Style')
            style_menu = style_action.menu()
            next(action for action in style_menu.actions()
                 if action.text() == 'Edit figure title').trigger()

    def edit_yaxis_title(self, subplot, axis, text, accepted=True):
        with patch.object(QtWidgets.QInputDialog, 'getText', return_value=(text, accepted)):
            self.window._edit_yaxis_title(subplot, axis)

    def test_figure_title_survives_redraw_theme_and_export(self):
        self.edit_figure_title('Motor test')
        self.edit_yaxis_title(0, 1, 'Speed [rpm]')
        self.window.update_plot()
        self.window._apply_theme('light')
        self.window._apply_theme('dark')
        self.assertEqual('Motor test', self.window.fig._suptitle.get_text())
        self.assertEqual(mpl.colors.to_rgba(mpl.rcParams['text.color']),
                         mpl.colors.to_rgba(self.window.fig._suptitle.get_color()))
        with mpl.rc_context({'svg.fonttype': 'none'}):
            output = io.StringIO()
            self.window.fig.savefig(output, format='svg')
        self.assertIn('Motor test', output.getvalue())
        self.assertIn('Speed [rpm]', output.getvalue())
        self.window.canvas.draw()
        renderer = self.window.canvas.get_renderer()
        title_box = self.window.fig._suptitle.get_window_extent(renderer)
        self.assertLessEqual(title_box.y1, self.window.fig.bbox.y1)
        self.assertGreater(title_box.y0, self.window.current_axes[0].get_window_extent(renderer).y1)

    def test_cancel_and_clear_figure_title_including_empty_canvas(self):
        self.edit_figure_title('Original')
        self.edit_figure_title('Cancelled', accepted=False)
        self.assertEqual('Original', self.window.figure_title)
        self.edit_figure_title('')
        self.assertIsNone(self.window.fig._suptitle)
        self.window.subplot_series = []
        self.edit_figure_title('Empty canvas')
        self.assertEqual('Empty canvas', self.window.fig._suptitle.get_text())

    def test_yaxis_titles_are_independent_and_can_be_cleared(self):
        self.edit_yaxis_title(0, 1, 'Speed [rpm]')
        self.edit_yaxis_title(1, 2, 'Torque [Nm]')
        self.edit_yaxis_title(0, 1, 'Cancelled', accepted=False)
        self.window.update_plot()
        self.assertEqual('Speed [rpm]', self.window.current_axes[0].get_ylabel())
        self.assertEqual('Torque [Nm]', self.window._subplot_axes_map[1][2].get_ylabel())
        self.edit_yaxis_title(0, 1, '')
        self.window.update_plot()
        self.assertEqual('', self.window.current_axes[0].get_ylabel())
        self.assertEqual('Torque [Nm]', self.window._subplot_axes_map[1][2].get_ylabel())

    def test_context_menu_edits_the_selected_yaxis(self):
        errors = []

        def choose_title():
            menu = self.app.activePopupWidget()
            try:
                menu_actions = menu.actions()
                axes_action = next(action for action in menu_actions if action.text() == 'Y axis control')
                axes_menu = axes_action.menu()
                axes_actions = axes_menu.actions()
                secondary_action = next(action for action in axes_actions if action.text() == 'Y2')
                secondary_menu = secondary_action.menu()
                next(action for action in secondary_menu.actions()
                     if action.text() == 'Edit Y-axis title').trigger()
            except Exception as exc:
                errors.append(exc)
            finally:
                if menu:
                    menu.close()

        event = SimpleNamespace(inaxes=self.window._subplot_axes_map[1][2],
                                button=3, dblclick=False, x=100, y=100)
        QtCore.QTimer.singleShot(0, choose_title)
        with patch.object(QtWidgets.QInputDialog, 'getText', return_value=('Torque', True)):
            self.window.on_canvas_click(event)
        if errors:
            raise errors[0]
        self.assertEqual('Torque', self.window._subplot_axes_map[1][2].get_ylabel())
        self.assertEqual('', self.window.current_axes[0].get_ylabel())

    def test_customize_updates_and_clears_existing_titles(self):
        self.window.subplot_series = [[0]]
        self.window.update_plot()
        self.edit_yaxis_title(0, 1, 'Old Y title')
        self.edit_figure_title('Old figure title')
        errors = []

        def interact():
            dialog = self.app.activeModalWidget()
            try:
                edits = {}
                for form in dialog.findChildren(QtWidgets.QWidget):
                    layout = form.layout()
                    if isinstance(layout, QtWidgets.QFormLayout):
                        for field in form.findChildren(QtWidgets.QLineEdit):
                            label = layout.labelForField(field)
                            if label:
                                edits[label.text()] = field
                edits['Figure title'].setText('New figure title')
                edits['Y-axis title'].setText('')
                dialog.findChild(QtWidgets.QDialogButtonBox).button(
                    QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
            except Exception as exc:
                errors.append(exc)
                dialog.reject()

        QtCore.QTimer.singleShot(0, interact)
        self.window._show_subplot_options_dialog()
        if errors:
            raise errors[0]
        self.assertEqual('New figure title', self.window.fig._suptitle.get_text())
        self.assertEqual('', self.window.current_axes[0].get_ylabel())

    def test_settings_round_trip_and_legacy_settings(self):
        self.edit_figure_title('Motor & drive <test>')
        self.edit_yaxis_title(0, 1, 'Speed [rpm]')
        self.edit_yaxis_title(1, 2, 'Torque [Nm]')
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / 'recording.csv'
            self.window._main_opened_file_path = str(data_path)
            with patch.object(QtWidgets.QMessageBox, 'information'):
                self.window.save_plot_settings()
            other = MainWindow()
            self.addCleanup(other.close)
            other._all_columns = self.window._all_columns
            other._x_col_name = 'Time'
            other.series_list = list(self.window.series_list)
            self.assertTrue(other._try_load_plot_settings(str(data_path)))
            self.assertEqual('Motor & drive <test>', other.fig._suptitle.get_text())
            self.assertEqual('Speed [rpm]', other.current_axes[0].get_ylabel())
            self.assertEqual('Torque [Nm]', other._subplot_axes_map[1][2].get_ylabel())
            data_path.with_suffix('.xml').write_text(
                '<toucan_plot_settings version="1"><subplots /></toucan_plot_settings>',
                encoding='utf-8')
            self.assertTrue(other._try_load_plot_settings(str(data_path)))
            self.assertEqual('', other.figure_title)
            self.assertIsNone(other.fig._suptitle)

    def test_opening_another_file_clears_previous_title(self):
        self.edit_figure_title('Previous recording')
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / 'next.csv'
            data_path.write_text('Time,Speed\n0,10\n1,20\n', encoding='utf-8')
            with patch.object(self.window, 'show_series_selector'):
                self.window._load_csv(str(data_path))
        self.assertEqual('', self.window.figure_title)
        self.assertIsNone(self.window.fig._suptitle)


if __name__ == '__main__':
    unittest.main()
