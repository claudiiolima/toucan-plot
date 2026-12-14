"""Automatic discovery of numeric oscilloscope waveforms in HDF5 containers.

Interpret documented metadata conventions, rather than choosing a reader by
instrument brand. Unknown layouts deliberately fall back to sample indices.
"""

import posixpath
import re

import h5py
import numpy as np


def _key(value):
    return re.sub(r'[^a-z0-9]', '', str(value).casefold())


_TIME_NAMES = {'time', 'times', 'timestamp', 'timestamps', 't', 'x', 'xdata'}
_INTERVAL = ('xinc', 'xincrement', 'xincr', 'sampleinterval', 'samplinginterval', 'dt', 'timestep')
_RATE = ('samplerate', 'samplingrate', 'samplefrequency', 'samplingfrequency', 'fs')
_ORIGIN = ('xorg', 'xorigin', 'xzero', 'starttime', 'timeorigin', 't0')
_ALIAS_GROUPS = (_INTERVAL + _RATE, _ORIGIN, ('xunits', 'timeunits'),
                 ('xreference', 'xref', 'ptoff'),
                 ('ymult', 'yinc', 'yincrement', 'yincr'),
                 ('yoff', 'yreference', 'yref'), ('yzero', 'yorg', 'yorigin'))
_TIME_UNITS = {'s': 1., 'second': 1., 'seconds': 1., 'sec': 1.,
               'ms': 1e-3, 'millisecond': 1e-3, 'milliseconds': 1e-3,
               'us': 1e-6, 'µs': 1e-6, 'μs': 1e-6, 'microsecond': 1e-6,
               'ns': 1e-9, 'nanosecond': 1e-9, 'ps': 1e-12}


def _text(value):
    if isinstance(value, np.ndarray) and value.size == 1:
        value = value.reshape(-1)[0]
    return value.decode('utf-8', errors='replace') if isinstance(value, bytes) else str(value)


def _number(metadata, names, default=None):
    for name in names:
        if name in metadata:
            try:
                value = np.asarray(metadata[name])
                if value.size == 1:
                    number = float(value.reshape(-1)[0])
                    if np.isfinite(number):
                        return number
            except (TypeError, ValueError):
                pass
    return default


def _metadata(dataset):
    """Inherit attributes from root to dataset, allowing local overrides."""
    chain = [dataset]
    while chain[-1].name != '/':
        chain.append(chain[-1].parent)
    metadata = {}
    for obj in reversed(chain):
        local = {_key(k): v for k, v in obj.attrs.items()}
        # Aliases describe the same quantity: a channel-local sample_interval
        # must override an inherited XInc just as a local XInc would.
        for aliases in _ALIAS_GROUPS:
            if any(alias in local for alias in aliases):
                for alias in aliases:
                    metadata.pop(alias, None)
        metadata.update(local)
    return metadata


def _time_factor(metadata, names):
    for name in names:
        if name in metadata:
            return _TIME_UNITS.get(_text(metadata[name]).strip().casefold())
    return 1.


def _scaled_values(values, metadata):
    # Floating point exports generally already contain physical values. A raw
    # encoding declaration is required before applying ADC scaling to floats.
    raw = _text(metadata.get('encoding', '')).casefold() in ('raw', 'adc', 'integer')
    result = values.astype(float)
    if values.dtype.kind not in 'iu' and not raw:
        return result
    multiplier = _number(metadata, ('ymult',))
    if multiplier is not None:
        return ((result - _number(metadata, ('yoff',), 0.)) * multiplier
                + _number(metadata, ('yzero',), 0.))
    increment = _number(metadata, ('yinc', 'yincrement', 'yincr'))
    if increment is not None:
        return ((result - _number(metadata, ('yreference', 'yref'), 0.)) * increment
                + _number(metadata, ('yorg', 'yorigin'), 0.))
    return result


def _generated_time(count, metadata):
    factor = _time_factor(metadata, ('xunits', 'timeunits'))
    if factor is None:
        return None
    interval = _number(metadata, _INTERVAL)
    if interval is not None:
        interval *= factor
    else:
        rate = _number(metadata, _RATE)
        if rate is not None and rate > 0:
            # Sample rates are in Hz; their reciprocal is already seconds.
            interval = 1. / rate
    if interval is None or interval <= 0:
        return None
    origin = _number(metadata, _ORIGIN, 0.) * factor
    reference = _number(metadata, ('xreference', 'xref', 'ptoff'), 0.)
    return origin + (np.arange(count, dtype=float) - reference) * interval


def _is_time(name):
    return _key(posixpath.basename(name)) in _TIME_NAMES


def _valid_time(values, count):
    return (values.ndim == 1 and len(values) == count and np.all(np.isfinite(values))
            and (count < 2 or np.all(np.diff(values) >= 0)))


def _explicit_time(name, values, vectors, warnings):
    parent = posixpath.dirname(name)
    while True:
        candidates = [(path, data, attrs) for path, (data, attrs) in vectors.items()
                      if posixpath.dirname(path) == parent and _is_time(path)
                      and len(data) == len(values)]
        if len(candidates) > 1:
            warnings.append(f'{name}: ambiguous time datasets; no time association was guessed.')
            return None
        if candidates:
            path, data, attrs = candidates[0]
            factor = _time_factor(attrs, ('units', 'unit', 'xunits', 'timeunits'))
            if factor is not None:
                timestamps = data.astype(float) * factor
                if _valid_time(timestamps, len(values)):
                    return timestamps
            warnings.append(f'{name}: invalid or unsupported time axis {path}.')
            return None
        if not parent:
            return None
        parent = posixpath.dirname(parent)


def _discover(file, warnings, queue):
    vectors = {}
    datasets = []
    file.visititems(lambda name, obj: datasets.append((name, obj)) if isinstance(obj, h5py.Dataset) else None)
    for index, (name, dataset) in enumerate(datasets):
        queue.put(('progress', 10 + int(55 * (index + 1) / max(len(datasets), 1)), f'Reading {name}...'))
        if dataset.shape is None or dataset.ndim == 0 or dataset.size == 0:
            continue
        if dataset.dtype.kind not in 'biufV':
            continue
        try:
            metadata = _metadata(dataset)
            metadata['_isaxis'] = dataset.is_scale
            data = dataset[()]
            if data.dtype.names and data.ndim == 1:
                for field in data.dtype.names:
                    values = data[field]
                    if values.dtype.kind in 'biuf' and values.ndim == 1:
                        vectors[f'{name}/{field}'] = (values, metadata)
            elif data.dtype.kind in 'biuf':
                if data.ndim > 1:
                    data = np.squeeze(data)
                if data.ndim == 1:
                    vectors[name] = (data, metadata)
                    # HDF5 dimension scales explicitly associate an axis with a
                    # waveform even when its name does not resemble "time".
                    if dataset.ndim == 1:
                        scales = list(dataset.dims[0].values())
                        if len(scales) == 1:
                            scale = scales[0]
                            label = dataset.dims[0].label
                            scale_name = _text(scale.attrs.get('NAME', ''))
                            if (_is_time(scale.name) or _key(label) in _TIME_NAMES
                                    or _key(scale_name) in _TIME_NAMES):
                                metadata['_dimensiontime'] = np.asarray(scale[()], dtype=float)
                                metadata['_dimensionunits'] = _metadata(scale)
                        elif len(scales) > 1:
                            warnings.append(f'{name}: ambiguous dimension scales.')
                            metadata['_ambiguoustime'] = True
                elif data.ndim == 2:
                    labels = metadata.get('columns', metadata.get('columnnames', []))
                    if not isinstance(labels, (str, bytes)) and len(labels) == data.shape[1]:
                        labels = [_text(label) for label in labels]
                        if len(set(labels)) == len(labels) and any(_is_time(label) for label in labels):
                            for col, label in enumerate(labels):
                                vectors[f'{name}/{label}'] = (data[:, col], metadata)
                        else:
                            warnings.append(f'{name}: unsupported matrix column labels; skipped.')
                    else:
                        warnings.append(f'{name}: unlabeled multidimensional data; skipped.')
                else:
                    warnings.append(f'{name}: unsupported waveform dimensions; skipped.')
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            warnings.append(f'{name}: could not read dataset ({exc}); skipped.')
    return vectors


def hdf5_load_worker(path, queue):
    """Emit native samples, aligned columns, and notices using the loader protocol."""
    try:
        warnings = []
        queue.put(('progress', 5, 'Opening HDF5 file...'))
        with h5py.File(path, 'r') as file:
            vectors = _discover(file, warnings, queue)

        channels = {}
        for name, (values, metadata) in vectors.items():
            if _is_time(name) or metadata.get('_isaxis'):
                continue
            timestamps = None
            if '_dimensiontime' in metadata:
                factor = _time_factor(metadata['_dimensionunits'], ('units', 'unit', 'timeunits'))
                if factor is not None:
                    candidate = metadata['_dimensiontime'] * factor
                    if _valid_time(candidate, len(values)):
                        timestamps = candidate
            if timestamps is None and not metadata.get('_ambiguoustime'):
                timestamps = _explicit_time(name, values, vectors, warnings)
            if timestamps is None and not metadata.get('_ambiguoustime'):
                timestamps = _generated_time(len(values), metadata)
            channels[name] = (timestamps, _scaled_values(values, metadata))

        if not channels:
            detail = ' '.join(warnings[:3])
            raise ValueError('No supported numeric waveforms found in the HDF5 file. ' + detail)

        timed = any(t is not None for t, _ in channels.values())
        native = {}
        for name, (timestamps, values) in channels.items():
            if timestamps is None:
                if timed:
                    warnings.append(f'{name}: timing unknown; skipped to avoid mixing sample indices with time.')
                    continue
                timestamps = np.arange(len(values), dtype=float)
                warnings.append(f'{name}: timing unknown; using sample index.')
            if not _valid_time(timestamps, len(values)):
                warnings.append(f'{name}: invalid timestamps; skipped.')
                continue
            native[name] = (timestamps, values)

        if not native:
            raise ValueError('No waveforms with usable axes were found in the HDF5 file.')
        x_col = 'Time' if timed else 'Sample index'
        # A waveform may itself be named Time or Sample index in a nested
        # record. Keep the generated axis name reserved.
        if x_col in native:
            native[f'{x_col} (waveform)'] = native.pop(x_col)
        queue.put(('progress', 80, 'Aligning waveform samples...'))
        timeline = np.unique(np.concatenate([t for t, _ in native.values()]))
        columns = {x_col: timeline}
        for name, (timestamps, values) in native.items():
            columns[name] = np.interp(timeline, timestamps, values, left=np.nan, right=np.nan)
        if warnings:
            queue.put(('warnings', warnings))
        queue.put(('can_samples', native))
        queue.put(('result', (x_col, columns)))
    except Exception as exc:
        queue.put(('error', str(exc)))
