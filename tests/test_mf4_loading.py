import os
import queue
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import can
import numpy as np
from asammdf import MDF, Signal

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets

from toucan_plot.main import MainWindow
from toucan_plot.utils.loaders import can_log_load_worker, mf4_load_worker


DBC_HEADER = 'VERSION ""\n\nNS_ :\n\nBS_:\n\nBU_: Logger\n\n'


class Mf4LoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.path = Path(self.temp_dir.name)
        self.dbc_paths = []
        for frame_id, name in ((0x80000000 | 0x18FF0150, "Status"), (512, "Debug")):
            dbc = self.path / (name + ".dbc")
            dbc.write_text(DBC_HEADER + f'BO_ {frame_id} {name}: 8 Logger\n'
                           ' SG_ Value : 0|16@1+ (1,0) [0|65535] "" Logger\n', encoding="utf-8")
            self.dbc_paths.append(str(dbc))
        self.log = self.path / "recording.mf4"
        with can.MF4Writer(self.log) as writer:
            for offset, channel, frame_id, value in (
                (0.0, 1, 0x18FF0150, 10), (0.25, 1, 512, 50),
                (0.5, 1, 0x18FF0150, 10), (0.75, 1, 512, 60),
                (1.0, 1, 0x18FF0150, 20), (1.0, 1, 0x18FF0150, 30),
                (1.25, 2, 0x18FF0150, 40),
            ):
                writer.on_message_received(can.Message(
                    timestamp=1_700_000_000.0 + offset, channel=channel,
                    arbitration_id=frame_id, is_extended_id=frame_id > 0x7FF,
                    data=[value, 0, 0, 0, 0, 0, 0, 0],
                ))
            writer.on_message_received(can.Message(
                timestamp=1_700_000_001.5, channel=1, is_error_frame=True))
            writer.on_message_received(can.Message(
                timestamp=1_700_000_001.75, channel=1, arbitration_id=512,
                is_extended_id=False, is_remote_frame=True, dlc=8))

    def window(self):
        window = MainWindow()
        self.addCleanup(window.close)
        for method in ("_show_can_statistics", "show_series_selector"):
            patcher = patch.object(window, method)
            patcher.start()
            self.addCleanup(patcher.stop)
        return window

    def output(self, worker, *args):
        messages = queue.Queue()
        worker(*args, messages)
        result = []
        while not messages.empty():
            result.append(messages.get_nowait())
        self.assertFalse(any(msg[0] == "error" for msg in result), result)
        return {msg[0]: msg[1] for msg in result if msg[0] != "progress"}

    def assert_curves(self, window, prefix="", origin=0.0):
        curves = {name: window._get_series_plot_data(i, 1.0)
                  for i, (name, _, _) in enumerate(window.series_list)}
        self.assertIn(prefix + "CH1.Status.Value", curves)
        self.assertIn(prefix + "CH2.Status.Value", curves)
        for name, times, values in (
            ("CH1.Status.Value", [0, 0.5, 1, 1], [10, 10, 20, 30]),
            ("CH2.Status.Value", [1.25], [40]),
            ("Debug.Value", [0.25, 0.75], [50, 60]),
        ):
            x, y = curves[prefix + name]
            np.testing.assert_allclose(origin + np.array(times), x, atol=1e-6, rtol=0)
            np.testing.assert_array_equal(values, y)

    def test_can_worker_decodes_both_dbcs_and_preserves_bus_and_native_samples(self):
        output = self.output(can_log_load_worker, str(self.log), self.dbc_paths)
        self.assertEqual({"CH1.Status.Value", "CH2.Status.Value", "Debug.Value"},
                         set(output["can_samples"]))
        stats = output["can_statistics"]
        self.assertEqual(7, stats["decoded_frames"])
        self.assertEqual(1, stats["error_frames"])
        self.assertEqual(1, stats["remote_frames"])
        self.assertAlmostEqual(1_700_000_000.0, output["result"][2], places=6)

    def test_open_uses_explicit_dbcs_and_native_samples(self):
        window = self.window()
        with patch.object(QtWidgets.QFileDialog, "getOpenFileNames",
                          side_effect=AssertionError("Explicit DBCs should be used")):
            window.open_files([str(self.log), *self.dbc_paths])
        self.assert_curves(window)
        self.assertTrue(window._is_can_series(0))
        self.assertEqual(self.dbc_paths, window._dbc_paths)

    def test_open_prompts_for_dbcs_and_can_reuse_previous_selection(self):
        window = self.window()
        with patch.object(QtWidgets.QFileDialog, "getOpenFileNames", return_value=(self.dbc_paths, "")) as picker:
            window.open_files([str(self.log)])
        picker.assert_called_once()
        self.assert_curves(window)
        def reuse(dialog):
            next(button for button in dialog.buttons() if button.text() == "Reuse DBC files").click()
            return 0
        with patch.object(QtWidgets.QMessageBox, "exec", reuse), patch.object(
            QtWidgets.QFileDialog, "getOpenFileNames", side_effect=AssertionError("Reuse should skip picker"),
        ):
            window.open_files([str(self.log)])
        self.assert_curves(window)

    def test_merge_preserves_absolute_native_samples(self):
        window = self.window()
        window._append_merged_columns("Time", {
            "Time": np.array([1_700_000_000.0, 1_700_000_002.0]), "Temperature": np.array([1., 2.]),
        }, "data.csv")
        with patch.object(QtWidgets.QFileDialog, "getOpenFileNames", side_effect=[
            ([str(self.log)], ""), (self.dbc_paths, ""),
        ]):
            window.merge_file()
        self.assert_curves(window, "recording.mf4: ", 1_700_000_000.0)

    def test_cancelling_mf4_dbc_selection_preserves_existing_session(self):
        for merge in (False, True):
            with self.subTest(merge=merge):
                window = self.window()
                window._append_merged_columns("Time", {
                    "Time": np.array([0., 1.]), "Temperature": np.array([1., 2.]),
                }, "data.csv")
                original = list(window.series_list)
                replies = [([str(self.log)], ""), ([], "")] if merge else [([], "")]
                with patch.object(QtWidgets.QFileDialog, "getOpenFileNames", side_effect=replies):
                    if merge:
                        window.merge_file()
                    else:
                        window.open_files([str(self.log)])
                self.assertEqual(original, window.series_list)
                self.assertFalse(window._merged_mode)

    def make_measurement(self):
        path = self.path / "measurements.mf4"
        with MDF() as recording:
            recording.append(Signal(name="Metadata", samples=np.array([7, 8, 9]), timestamps=np.zeros(3)))
            recording.append(Signal(name="Speed", samples=np.array([10, 20, 30, 40]),
                                    timestamps=np.array([0., 1., 1., 2.])))
            recording.append(Signal(name="Torque", samples=np.array([5, 6]), timestamps=np.array([0.5, 1.5])))
            recording.save(path, overwrite=True)
        return path

    def test_measurement_time_axis_includes_all_channels_after_zero_time_metadata(self):
        path = self.make_measurement()
        output = self.output(mf4_load_worker, str(path))
        np.testing.assert_array_equal([0., 0.5, 1., 1.5, 2.], output["result"][1]["Time"])
        window = self.window()
        with patch.object(QtWidgets.QFileDialog, "getOpenFileNames",
                          side_effect=AssertionError("Measurements do not need DBCs")):
            window.open_files([str(path)])
        speed = next(i for i, series in enumerate(window.series_list) if series[0] == "Speed")
        x, y = window._get_series_plot_data(speed, 1.)
        np.testing.assert_array_equal([0., 1., 1., 2.], x)
        np.testing.assert_array_equal([10, 20, 30, 40], y)
        self.assertFalse(window._is_can_series(speed))

    def test_duplicate_channel_names_remain_independent(self):
        path = self.path / "duplicates.mf4"
        with MDF() as recording:
            for value in (10, 20):
                recording.append(Signal(name="Speed", samples=np.array([value, value+1]),
                                        timestamps=np.array([0., 1.])))
            recording.save(path, overwrite=True)
        output = self.output(mf4_load_worker, str(path))
        columns = output["result"][1]
        self.assertEqual(3, len(columns))
        self.assertEqual({(10., 11.), (20., 21.)},
                         {tuple(values) for name, values in columns.items() if name != "Time"})

    def test_mixed_recording_keeps_measurements_with_and_without_matching_dbcs(self):
        mixed = self.path / "mixed.mf4"
        with MDF(self.log) as recording:
            offset = 1_700_000_000.0 - recording.header.start_time.timestamp()
            recording.append(Signal(name="Temperature", samples=np.array([12., 13.]),
                                    timestamps=offset + np.array([0.1, 1.1])))
            recording.save(mixed, overwrite=True)
        for databases in (self.dbc_paths, []):
            with self.subTest(databases=databases):
                output = self.output(can_log_load_worker, str(mixed), databases)
                self.assertIn("Temperature", output["result"][1])
                x, y = output["can_samples"]["Temperature"]
                origin = output["result"][2]
                np.testing.assert_allclose([1_700_000_000.1, 1_700_000_001.1], x + origin, atol=1e-6, rtol=0)
                np.testing.assert_array_equal([12., 13.], y)

    def test_measurement_named_like_can_frame_does_not_prompt_for_dbc(self):
        path = self.path / "named-like-can.mf4"
        with MDF() as recording:
            recording.append(Signal(name="CAN_DataFrame", samples=np.array([10., 20.]),
                                    timestamps=np.array([0., 1.])))
            recording.save(path, overwrite=True)
        window = self.window()
        with patch.object(QtWidgets.QFileDialog, "getOpenFileNames",
                          side_effect=AssertionError("This is an ordinary measurement")):
            window.open_files([str(path)])
        self.assertEqual(["CAN_DataFrame"], [series[0] for series in window.series_list])

    def test_compressed_can_recording_uses_dbcs(self):
        archive = self.path / "recording.mf4z"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
            zipped.write(self.log, "recording.mf4")
        window = self.window()
        window.open_files([str(archive), *self.dbc_paths])
        self.assert_curves(window)

    def test_mf4_inspection_runs_off_the_ui_thread(self):
        from toucan_plot.utils.loaders import is_can_log
        main_thread = threading.get_ident()
        inspected_threads = []
        def inspect(path):
            inspected_threads.append(threading.get_ident())
            return is_can_log(path)
        window = self.window()
        with patch("toucan_plot.main.is_can_log", side_effect=inspect):
            window.open_files([str(self.log), *self.dbc_paths])
        self.assertTrue(inspected_threads)
        self.assertNotIn(main_thread, inspected_threads)

    def test_merging_measurements_retains_native_samples(self):
        window = self.window()
        window._append_merged_columns("Time", {
            "Time": np.array([0., 1.]), "Temperature": np.array([1., 2.]),
        }, "data.csv")
        path = self.make_measurement()
        with patch.object(QtWidgets.QFileDialog, "getOpenFileNames", return_value=([str(path)], "")):
            window.merge_file()
        speed = next(i for i, series in enumerate(window.series_list) if series[0] == "measurements.mf4: Speed")
        x, y = window._get_series_plot_data(speed, 1.)
        np.testing.assert_array_equal([0., 1., 1., 2.], x)
        np.testing.assert_array_equal([10, 20, 30, 40], y)


if __name__ == "__main__":
    unittest.main()
