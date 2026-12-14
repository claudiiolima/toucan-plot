import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import matplotlib as mpl
import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6 import QtWidgets

from toucan_plot.main import MainWindow


class PrintStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        context = mpl.rc_context()
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        self.x = np.arange(205.0)
        self.y = self.x ** 2
        self.window._all_columns = {'Time': self.x, 'Speed': self.y}
        self.window._x_col_name = 'Time'
        self.window.series_list = [('Speed', lambda x, f: self.y, self.x)]
        self.window.subplot_series = [[0], [0]]
        self.window.subplot_series_props = [[{}], [{'yaxis': 2}]]
        self.window.subplot_config = [{'plot_mode': 'plot'}, {'plot_mode': 'step'}]
        self.window.update_plot()

    def choose_print_step(self, value, accepted=True):
        menu_actions = self.window.menuBar().actions()
        options_action = next(action for action in menu_actions if action.text() == 'Options')
        options_menu = options_action.menu()
        with patch.object(QtWidgets.QInputDialog, 'getInt', return_value=(value, accepted)):
            next(action for action in options_menu.actions()
                 if action.text() == 'Print step…').trigger()

    def test_default_draws_every_sample(self):
        self.assertEqual(1, self.window.print_step)
        np.testing.assert_array_equal(self.x, self.window._plotted_line_artists[0][0].get_xdata())

    def test_menu_applies_interval_to_every_subplot_and_plot_mode(self):
        for interval in (100, 3, 1, 1000):
            self.choose_print_step(interval)
            self.window.update_plot()
            for lines in self.window._plotted_line_artists:
                np.testing.assert_array_equal(self.x[::interval], lines[0].get_xdata())
                np.testing.assert_array_equal(self.y[::interval], lines[0].get_ydata())

    def test_cancel_preserves_current_interval(self):
        self.choose_print_step(100)
        self.choose_print_step(1, accepted=False)
        self.assertEqual(100, self.window.print_step)
        self.assertEqual(3, len(self.window._plotted_line_artists[0][0].get_xdata()))

    def test_can_interval_counts_native_samples(self):
        indices = np.array([0, 1, 50, 70, 99, 150, 201])
        values = np.arange(7.0)
        self.window._loaded_files = [{'name': 'recording.blf', 'series_indices': [0],
                                      'can_samples': {'Speed': (indices, values)}}]
        self.choose_print_step(3)
        line = self.window._plotted_line_artists[0][0]
        np.testing.assert_array_equal(self.x[indices][::3], line.get_xdata())
        np.testing.assert_array_equal(values[::3], line.get_ydata())

    def test_measurements_and_source_data_keep_full_resolution(self):
        self.y[1] = 999.0
        self.choose_print_step(100)
        x_data, y_data = self.window._get_series_plot_data(0, 1.0)
        np.testing.assert_array_equal(self.x, x_data)
        np.testing.assert_array_equal(self.y, y_data)
        self.window._measure_x = [1.0, 2.0]
        self.window._show_measure_dialog()
        self.assertEqual(999.0, float(self.window._measure_table.item(0, 1).text()))

    def test_settings_round_trip_legacy_and_invalid_interval(self):
        self.choose_print_step(100)
        with tempfile.TemporaryDirectory() as directory:
            data_path = Path(directory) / 'recording.csv'
            self.window._main_opened_file_path = str(data_path)
            with patch.object(QtWidgets.QMessageBox, 'information'):
                self.window.save_plot_settings()
            settings_path = data_path.with_suffix('.xml')
            root = ET.parse(settings_path).getroot()
            self.assertEqual('100', root.get('print_step'))
            self.choose_print_step(1)
            self.assertTrue(self.window._try_load_plot_settings(str(data_path)))
            self.assertEqual(100, self.window.print_step)
            self.assertEqual(3, len(self.window._plotted_line_artists[0][0].get_xdata()))
            for value in (None, '0', '-5', 'invalid', '1.5'):
                with self.subTest(value=value):
                    if value is None:
                        root.attrib.pop('print_step', None)
                    else:
                        root.set('print_step', value)
                    ET.ElementTree(root).write(settings_path, encoding='utf-8')
                    self.assertTrue(self.window._try_load_plot_settings(str(data_path)))
                    self.assertEqual(1, self.window.print_step)


if __name__ == '__main__':
    unittest.main()
