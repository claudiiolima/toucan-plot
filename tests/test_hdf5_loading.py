import os
import queue
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6 import QtCore, QtWidgets

from toucan_plot.utils import loaders
from toucan_plot.main import MainWindow


class Hdf5ReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'scope.h5'

    def output(self):
        worker = getattr(loaders, 'hdf5_load_worker', None)
        self.assertTrue(callable(worker), 'HDF5 loading worker is not implemented')
        messages = queue.Queue()
        worker(str(self.path), messages)
        result = {}
        while not messages.empty():
            msg = messages.get_nowait()
            if msg[0] != 'progress':
                result[msg[0]] = msg[1]
        return result

    def successful(self):
        result = self.output()
        self.assertNotIn('error', result)
        self.assertIn('result', result)
        return result

    def test_flat_channels_share_explicit_time(self):
        with h5py.File(self.path, 'w') as f:
            f['Time'] = [-0.1, 0, 0.1]
            f['CH1'] = [1., 2., 3.]
            f['CH2'] = [4., 5., 6.]
            f['description'] = 'Oscilloscope recording'
        result = self.successful()
        x_col, columns = result['result']
        self.assertEqual('Time', x_col)
        self.assertEqual({'Time', 'CH1', 'CH2'}, set(columns))
        np.testing.assert_allclose(columns['Time'], [-0.1, 0, 0.1])
        np.testing.assert_allclose(result['can_samples']['CH2'][1], [4, 5, 6])

    def test_nested_channels_retain_different_native_timelines(self):
        with h5py.File(self.path, 'w') as f:
            for name, times, values in [('CH1', [0, 1, 2], [10, 20, 30]),
                                         ('CH2', [0.5, 1.5], [40, 50])]:
                group = f.create_group('Waveforms/' + name)
                group['time'] = times
                group['values'] = values
        result = self.successful()
        self.assertEqual(2, len(result['can_samples']))
        np.testing.assert_allclose(result['can_samples']['Waveforms/CH2/values'][0], [0.5, 1.5])
        np.testing.assert_allclose(result['result'][1]['Time'], [0, 0.5, 1, 1.5, 2])

    def test_keysight_style_integer_scaling_and_time_metadata(self):
        with h5py.File(self.path, 'w') as f:
            group = f.create_group('Waveforms/Channel 1')
            group.attrs.update(XInc=0.25, XOrg=-0.5, XReference=1,
                               YInc=0.1, YOrg=2., YReference=10)
            group['Channel 1 Data'] = np.array([10, 20, 30], dtype=np.int16)
        result = self.successful()
        times, values = result['can_samples']['Waveforms/Channel 1/Channel 1 Data']
        np.testing.assert_allclose(times, [-0.75, -0.5, -0.25])
        np.testing.assert_allclose(values, [2, 3, 4])

    def test_sample_rate_and_tektronix_scaling(self):
        with h5py.File(self.path, 'w') as f:
            f.attrs.update(sample_rate=4., start_time=-1.)
            dataset = f.create_dataset('CH1', data=np.array([1, 2, 3], dtype=np.int16))
            dataset.attrs.update(YMULT=0.5, YOFF=1, YZERO=2)
        times, values = self.successful()['can_samples']['CH1']
        np.testing.assert_allclose(times, [-1, -0.75, -0.5])
        np.testing.assert_allclose(values, [2, 2.5, 3])

    def test_calibrated_floats_are_not_scaled_again(self):
        with h5py.File(self.path, 'w') as f:
            data = f.create_dataset('CH1', data=[1., 2., 3.])
            data.attrs.update(XInc=1., YInc=0.1, YOrg=2.)
        np.testing.assert_allclose(self.successful()['can_samples']['CH1'][1], [1, 2, 3])

    def test_structured_time_and_values(self):
        data = np.array([(0., 1., 4.), (0.5, 2., 5.)],
                        dtype=[('timestamp', 'f8'), ('voltage', 'f8'), ('current', 'f8')])
        with h5py.File(self.path, 'w') as f:
            f['capture'] = data
        samples = self.successful()['can_samples']
        self.assertEqual({'capture/voltage', 'capture/current'}, set(samples))
        np.testing.assert_allclose(samples['capture/voltage'][0], [0, 0.5])

    def test_labeled_time_value_matrix(self):
        with h5py.File(self.path, 'w') as f:
            data = f.create_dataset('capture', data=[[0., 10.], [0.5, 20.], [1., 30.]])
            data.attrs['columns'] = ['Time', 'Voltage']
        samples = self.successful()['can_samples']
        np.testing.assert_allclose(samples['capture/Voltage'][0], [0, 0.5, 1])

    def test_unknown_timing_uses_labeled_sample_index(self):
        with h5py.File(self.path, 'w') as f:
            f['CH1'] = [4., 5., 6.]
        result = self.successful()
        self.assertEqual('Sample index', result['result'][0])
        np.testing.assert_array_equal(result['result'][1]['Sample index'], [0, 1, 2])
        self.assertIn('warnings', result)

    def test_ambiguous_time_is_not_guessed(self):
        with h5py.File(self.path, 'w') as f:
            f['Time'] = [0., 1., 2.]
            f['timestamp'] = [0., 2., 4.]
            f['CH1'] = [4., 5., 6.]
        result = self.successful()
        self.assertEqual('Sample index', result['result'][0])
        self.assertIn('ambiguous', ' '.join(result['warnings']).lower())

    def test_unknown_timing_does_not_mix_samples_with_seconds(self):
        with h5py.File(self.path, 'w') as f:
            f['CH1/time'] = [0., 0.5]
            f['CH1/values'] = [4., 5.]
            f['CH2/values'] = [6., 7., 8.]
        result = self.successful()
        self.assertEqual({'CH1/values'}, set(result['can_samples']))
        self.assertIn('warnings', result)

    def test_empty_unsupported_and_corrupt_files_report_error(self):
        for kind in ('empty', 'matrix', 'corrupt'):
            with self.subTest(kind=kind):
                if kind == 'corrupt':
                    self.path.write_bytes(b'not HDF5')
                else:
                    with h5py.File(self.path, 'w') as f:
                        f['metadata'] = 'scope'
                        if kind == 'matrix':
                            f['unlabeled'] = np.ones((3, 4))
                result = self.output()
                self.assertIn('error', result)
                self.assertNotIn('result', result)

    def test_dimension_scale_is_used_as_axis_and_not_plotted_as_channel(self):
        with h5py.File(self.path, 'w') as f:
            axis = f.create_dataset('acquisition_axis', data=[0., 1., 2.])
            axis.make_scale('time')
            axis.attrs['units'] = 'ms'
            values = f.create_dataset('CH1', data=[4., 5., 6.])
            values.dims[0].label = 'time'
            values.dims[0].attach_scale(axis)
        result = self.successful()
        self.assertEqual({'CH1'}, set(result['can_samples']))
        np.testing.assert_allclose(result['can_samples']['CH1'][0], [0., .001, .002])
        self.assertNotIn('warnings', result)

    def test_singleton_attribute_arrays_and_explicit_raw_floats(self):
        with h5py.File(self.path, 'w') as f:
            data = f.create_dataset('CH1', data=[10., 20., 30.])
            data.attrs.update(XInc=np.array([2.]), XUnits=np.array([b'ms']),
                              encoding=np.array([b'raw']), YInc=0.5, YOrg=-1.)
        result = self.successful()
        self.assertEqual('Time', result['result'][0])
        times, values = result['can_samples']['CH1']
        np.testing.assert_allclose(times, [0., .002, .004])
        np.testing.assert_allclose(values, [4., 9., 14.])

    def test_named_time_dimension_scale_without_axis_label(self):
        with h5py.File(self.path, 'w') as f:
            axis = f.create_dataset('axis', data=[-1., 0., 1.])
            axis.make_scale('time')
            data = f.create_dataset('CH1', data=[4., 5., 6.])
            data.dims[0].attach_scale(axis)
        result = self.successful()
        self.assertEqual('Time', result['result'][0])
        np.testing.assert_allclose(result['can_samples']['CH1'][0], [-1., 0., 1.])

    def test_unreadable_dataset_does_not_discard_readable_channels(self):
        with h5py.File(self.path, 'w') as f:
            f['time'] = [0., 1., 2.]
            f['CH1'] = [4., 5., 6.]
            f.create_dataset('broken', shape=(3,), dtype='f8',
                             external=[(str(self.path.with_name('missing.raw')), 0, h5py.h5f.UNLIMITED)])
        result = self.successful()
        self.assertEqual({'CH1'}, set(result['can_samples']))
        self.assertIn('broken', ' '.join(result['warnings']))

    def test_duplicate_timestamps_are_preserved_in_native_samples(self):
        with h5py.File(self.path, 'w') as f:
            f['time'] = [0., 1., 1., 2.]
            f['CH1'] = [4., 5., 6., 7.]
        result = self.successful()
        np.testing.assert_allclose(result['can_samples']['CH1'][0], [0., 1., 1., 2.])
        np.testing.assert_allclose(result['can_samples']['CH1'][1], [4., 5., 6., 7.])

    def test_invalid_time_falls_back_to_sample_index(self):
        with h5py.File(self.path, 'w') as f:
            f['time'] = [2., 1., float('nan')]
            f['CH1'] = [4., 5., 6.]
        result = self.successful()
        self.assertEqual('Sample index', result['result'][0])
        self.assertIn('invalid', ' '.join(result['warnings']))

    def test_channel_timing_alias_overrides_inherited_interval(self):
        with h5py.File(self.path, 'w') as f:
            f.attrs['XInc'] = 1.
            data = f.create_dataset('CH1', data=[4., 5., 6.])
            data.attrs['sample_interval'] = 0.001
        np.testing.assert_allclose(self.successful()['can_samples']['CH1'][0], [0., .001, .002])

    def test_channel_calibration_alias_overrides_inherited_multiplier(self):
        with h5py.File(self.path, 'w') as f:
            f.attrs['YMULT'] = 2.
            data = f.create_dataset('CH1', data=np.array([2, 4, 6], dtype='i2'))
            data.attrs.update(YInc=0.5, YOrg=1.)
        np.testing.assert_allclose(self.successful()['can_samples']['CH1'][1], [2., 3., 4.])

    def test_rate_in_hertz_is_not_rescaled_by_time_units(self):
        with h5py.File(self.path, 'w') as f:
            data = f.create_dataset('CH1', data=[4., 5., 6.])
            data.attrs.update(sample_rate=1000., time_units='ms', start_time=-2.)
        np.testing.assert_allclose(self.successful()['can_samples']['CH1'][0], [-.002, -.001, 0.])

    def test_ambiguous_attached_time_scales_prevent_name_based_guessing(self):
        with h5py.File(self.path, 'w') as f:
            data = f.create_dataset('CH1', data=[4., 5., 6.])
            for name, times in [('time', [0., 1., 2.]), ('other_time', [0., 10., 20.])]:
                axis = f.create_dataset(name, data=times)
                axis.make_scale('time')
                data.dims[0].attach_scale(axis)
        result = self.successful()
        self.assertEqual('Sample index', result['result'][0])
        self.assertIn('ambiguous', ' '.join(result['warnings']))


class Hdf5WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'scope.h5'
        with h5py.File(self.path, 'w') as f:
            f['CH1/time'] = [0., 1., 2.]
            f['CH1/values'] = [10., 20., 30.]
            f['CH2/time'] = [0.5, 1.5]
            f['CH2/values'] = [40., 50.]
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        selector = patch.object(self.window, 'show_series_selector')
        selector.start()
        self.addCleanup(selector.stop)

    def assert_native(self, prefix=''):
        curves = {name: self.window._get_series_plot_data(i, 1.)
                  for i, (name, _, _) in enumerate(self.window.series_list)}
        self.assertIn(prefix + 'CH2/values', curves)
        times, values = curves[prefix + 'CH2/values']
        np.testing.assert_allclose(times, [0.5, 1.5])
        np.testing.assert_allclose(values, [40., 50.])

    def test_open_files_loads_native_waveforms(self):
        self.window.open_files([str(self.path)])
        self.assert_native()
        self.assertEqual(str(self.path), self.window._main_opened_file_path)

    def test_open_multiple_files_and_merge_dialog(self):
        second = self.path.with_name('second.HDF5')
        with h5py.File(second, 'w') as f:
            f['time'] = [0., 1.]
            f['voltage'] = [4., 5.]
        self.window.open_files([str(self.path), str(second)])
        self.assertEqual(3, len(self.window.series_list))
        self.assert_native()
        self.assertIn('second.HDF5: voltage', [name for name, _, _ in self.window.series_list])
        with patch.object(QtWidgets.QFileDialog, 'getOpenFileNames', return_value=([str(self.path)], '')):
            self.window.merge_file()
        self.assertEqual(5, len(self.window.series_list))

    def test_both_dialogs_and_drops_accept_hdf5(self):
        for method in (self.window.open_file, self.window.merge_file):
            with patch.object(QtWidgets.QFileDialog, 'getOpenFileNames', return_value=([], '')) as dialog:
                method()
            filters = dialog.call_args.args[-1]
            self.assertIn('*.h5', filters)
            self.assertIn('*.hdf5', filters)
        mime = QtCore.QMimeData()
        paths = [str(self.path), str(self.path.with_suffix('.HDF5'))]
        mime.setUrls([QtCore.QUrl.fromLocalFile(p) for p in paths])
        self.assertEqual([Path(p) for p in paths],
                         [Path(p) for p in self.window._extract_dropped_paths(mime)])

    def test_failed_import_keeps_existing_session(self):
        self.window.open_files([str(self.path)])
        self.assert_native()
        original = self.window._main_opened_file_path
        invalid = self.path.with_name('broken.h5')
        invalid.write_bytes(b'broken')
        with patch.object(QtWidgets.QMessageBox, 'warning') as warning:
            self.window.open_files([str(invalid)])
        warning.assert_called_once()
        self.assertEqual(original, self.window._main_opened_file_path)
        self.assert_native()

    def test_index_fallback_is_visible_without_dialog(self):
        with h5py.File(self.path, 'w') as f:
            f['CH1'] = [1., 2., 3.]
        self.window.open_files([str(self.path)])
        self.assertEqual('Sample index', self.window._x_col_name)
        self.assertIn('sample index', self.window.statusBar().currentMessage().lower())

    def test_failed_merge_keeps_session_and_merge_mode(self):
        self.window.open_files([str(self.path)])
        original_title = self.window.windowTitle()
        original_names = [name for name, _, _ in self.window.series_list]
        invalid = self.path.with_name('broken.h5')
        invalid.write_bytes(b'broken')
        with patch.object(QtWidgets.QFileDialog, 'getOpenFileNames', return_value=([str(invalid)], '')):
            with patch.object(QtWidgets.QMessageBox, 'warning') as warning:
                self.window.merge_file()
        warning.assert_called_once()
        self.assertFalse(self.window._merged_mode)
        self.assertEqual(original_names, [name for name, _, _ in self.window.series_list])
        self.assertEqual(original_title, self.window.windowTitle())

    def test_merge_does_not_mix_sample_indices_and_time(self):
        self.window.open_files([str(self.path)])
        untimed = self.path.with_name('untimed.h5')
        with h5py.File(untimed, 'w') as f:
            f['CH1'] = [1., 2., 3.]
        with patch.object(QtWidgets.QFileDialog, 'getOpenFileNames', return_value=([str(untimed)], '')):
            with patch.object(QtWidgets.QMessageBox, 'warning') as warning:
                self.window.merge_file()
        warning.assert_called_once()
        self.assertEqual(2, len(self.window.series_list))
        self.assertFalse(self.window._merged_mode)

    def test_successful_timed_import_clears_previous_fallback_notice(self):
        untimed = self.path.with_name('untimed.h5')
        with h5py.File(untimed, 'w') as f:
            f['CH1'] = [1., 2., 3.]
        self.window.open_files([str(untimed)])
        self.assertIn('sample index', self.window.statusBar().currentMessage().lower())
        self.window.open_files([str(self.path)])
        self.assertNotIn('sample index', self.window.statusBar().currentMessage().lower())

    def test_merging_csv_into_sample_index_session_is_rejected(self):
        with h5py.File(self.path, 'w') as f:
            f['CH1'] = [1., 2., 3.]
        self.window.open_files([str(self.path)])
        incoming = self.path.with_name('timed.csv')
        incoming.write_text('Time,Voltage\n0,4\n1,5\n', encoding='utf-8')
        with patch.object(QtWidgets.QFileDialog, 'getOpenFileNames', return_value=([str(incoming)], '')):
            with patch.object(QtWidgets.QMessageBox, 'warning') as warning:
                self.window.merge_file()
        warning.assert_called_once()
        self.assertEqual('Sample index', self.window._x_col_name)
        self.assertEqual(1, len(self.window.series_list))
        self.assertFalse(self.window._merged_mode)

    def test_batch_import_retains_partial_import_notice(self):
        with h5py.File(self.path, 'a') as f:
            f['unrecognized'] = np.ones((3, 4))
        second = self.path.with_name('clean.h5')
        with h5py.File(second, 'w') as f:
            f['time'] = [0., 1.]
            f['CH1'] = [4., 5.]
        self.window.open_files([str(self.path), str(second)])
        self.assertIn('unrecognized', self.window.statusBar().currentMessage())

    def test_saved_settings_preserve_native_samples_and_autoscale(self):
        self.path.with_suffix('.xml').write_text(
            '<toucan_plot_settings version="1" x_axis_column="Time"><subplots><subplot>'
            '<limits x_min="0.8" x_max="1.2" y_min="41" y_max="42"/>'
            '<series><item name="CH2/values" yaxis="1" label="Voltage" color="red"/></series>'
            '</subplot></subplots></toucan_plot_settings>', encoding='utf-8')
        self.window.open_files([str(self.path)])
        self.assert_native()
        self.assertEqual(1, len(self.window.current_axes))
        axis = self.window.current_axes[0]
        low, high = axis.get_xlim()
        self.assertLessEqual(low, 0.5)
        self.assertGreaterEqual(high, 1.5)
        self.assertEqual('red', axis.lines[0].get_color())


if __name__ == '__main__':
    unittest.main()
