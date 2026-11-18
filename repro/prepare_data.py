#!/usr/bin/env python
"""Download + preprocess the GPU-scale data sets once, before submitting the
job array (otherwise many array tasks race to download into the same folder).

    python repro/prepare_data.py [MNIST CIFAR10 PATTERN CLUSTER MOLHIV]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import topognn.data_utils as topo_data  # noqa: E402

names = sys.argv[1:] or ['MNIST', 'CIFAR10', 'PATTERN', 'CLUSTER', 'MOLHIV']
for name in names:
    cls = topo_data.dataset_map_dict()[name]
    print(f'== {name}', flush=True)
    dm = cls(batch_size=1, use_node_attributes=True, num_workers=0)
    dm.prepare_data()
    print(f'   ok: {dm.node_attributes} node features', flush=True)
