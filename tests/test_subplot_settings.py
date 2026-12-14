import os
import unittest

import matplotlib as mpl
import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6 import QtCore, QtWidgets

from toucan_plot.main import MainWindow


class SubplotSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        context = mpl.rc_context()
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        x = np.arange(1.0, 4.0)
        self.window.series_list = [('Speed', lambda x, f: x, x)]
        self.window.subplot_series = [[0, 0]]
        self.window.subplot_series_props = [[{'yaxis': 1}, {'yaxis': 2}]]
        self.window.subplot_axes_labels = [{}]
        self.window.update_plot()

    def customize(self, interact):
        errors = []

        def run():
            dialog = self.app.activeModalWidget()
            try:
                fields = {}
                for widget in dialog.findChildren(QtWidgets.QWidget):
                    form = widget.layout()
                    if isinstance(form, QtWidgets.QFormLayout):
                        for row in range(form.rowCount()):
                            label = form.itemAt(row, QtWidgets.QFormLayout.ItemRole.LabelRole)
                            field = form.itemAt(row, QtWidgets.QFormLayout.ItemRole.FieldRole)
                            if label and field:
                                fields[label.widget().text()] = field.widget()
                buttons = dialog.findChild(QtWidgets.QDialogButtonBox)
                interact(fields, buttons)
            except Exception as exc:
                errors.append(exc)
            finally:
                dialog.reject()

        QtCore.QTimer.singleShot(0, run)
        self.window._show_subplot_options_dialog()
        if errors:
            raise errors[0]

    def test_repeated_apply_and_ok_update_yaxis_title(self):
        def interact(fields, buttons):
            for title in ('First title', 'Second title', ''):
                fields['Y-axis title'].setText(title)
                buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Apply).click()
                self.assertEqual(title, self.window.current_axes[0].get_ylabel())
            fields['Y-axis title'].setText('Final title')
            buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()

        self.customize(interact)
        self.window.update_plot()
        self.assertEqual('Final title', self.window.current_axes[0].get_ylabel())

    def test_primary_limits_apply_repeatedly_and_survive_redraw(self):
        def interact(fields, buttons):
            for low, high in ((-20, 20), (-50, 100)):
                fields['Y min'].setText(str(low))
                fields['Y max'].setText(str(high))
                buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Apply).click()
                self.assertEqual((low, high), self.window.current_axes[0].get_ylim())

        self.customize(interact)
        self.window.update_plot()
        self.assertEqual((-50, 100), self.window.current_axes[0].get_ylim())

    def test_secondary_axis_settings_apply_repeatedly_independently(self):
        primary_limits = self.window.current_axes[0].get_ylim()

        def interact(fields, buttons):
            fields['Y axis target'].setCurrentText('Y2')
            for title, low, high, scale in (
                    ('Torque', 1, 100, 'log'), ('Updated torque', -10, 10, 'linear')):
                fields['Y-axis title'].setText(title)
                fields['Y min'].setText(str(low))
                fields['Y max'].setText(str(high))
                fields['Y scale'].setCurrentText(scale)
                buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Apply).click()
                axis = self.window._subplot_axes_map[0][2]
                self.assertEqual(title, axis.get_ylabel())
                self.assertEqual((low, high), axis.get_ylim())
                self.assertEqual(scale, axis.get_yscale())
                self.assertEqual(primary_limits, self.window.current_axes[0].get_ylim())

        self.customize(interact)
        self.window.update_plot()
        axis = self.window._subplot_axes_map[0][2]
        self.assertEqual('Updated torque', axis.get_ylabel())
        self.assertEqual((-10, 10), axis.get_ylim())


if __name__ == '__main__':
    unittest.main()
