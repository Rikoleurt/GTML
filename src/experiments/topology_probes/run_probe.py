#!/usr/bin/env python
"""repro/run_one.py, plus the probe data sets registered as synthetic data sets.

    python repro/probe/run_probe.py --model TopoGNN --dataset TOPO-16 ... --results_file X.json

topognn/ and run_one.py stay unmodified: the probe names are added to
topognn.data_utils.dataset_map_dict() before run_one parses its arguments.
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = os.path.dirname(HERE)
sys.path.insert(0, os.path.dirname(REPRO))
sys.path.insert(0, HERE)

import topognn.data_utils as td  # noqa: E402
from gen_data import FAMILIES  # noqa: E402


def _make(name):
    class _DS(td.SyntheticDataset):
        def __init__(self, **kwargs):
            super().__init__(name=name, **kwargs)
    _DS.__name__ = 'Probe_' + name.replace('-', '_')
    return _DS


_orig = td.dataset_map_dict


def dataset_map_dict():
    d = _orig()
    d.update({name: _make(name) for name in FAMILIES})
    return d


td.dataset_map_dict = dataset_map_dict

if __name__ == '__main__':
    sys.argv[0] = os.path.join(REPRO, 'run_one.py')
    runpy.run_path(sys.argv[0], run_name='__main__')
