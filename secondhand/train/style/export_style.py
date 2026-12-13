"""Export the trained reader and pen decoder. Omit the writer classifier."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def export(ckpt, directory):
    ck = torch.load(ckpt, map_location='cpu', weights_only=True)
    sd = ck['model']
    param = ck['params'].copy()
    param.pop('writers')
    arrays = {}

    def add(key, value):
        arrays[key] = value.numpy().astype('<f2')

    def lstm(name, k, backwards=False):
        def get(s):
            return sd[f'{name}.{s}_l{k}' + ('_reverse' if backwards else '')]
        tag = f'{name}{k}' + ('r' if backwards else '')
        add(tag + '.bias', get('bias_ih') + get('bias_hh'))
        add(tag + '.weight', torch.cat((get('weight_ih'), get('weight_hh')), 1))

    for k in range(2):
        lstm('reader', k)
        lstm('reader', k, True)
    for k in range(param['nlayers']):
        lstm('pen', k)
    for k, v in sd.items():
        if not k.startswith(('reader.', 'pen.', 'identify.')):
            add(k, v)

    directory.mkdir(exist_ok=True, parents=True)
    out = bytearray()
    layout = {}
    for name, matrix in arrays.items():
        assert np.isfinite(matrix).all()
        layout[name] = {'offset': len(out) // 2, 'shape': list(matrix.shape)}
        out.extend(matrix.tobytes())
    meta = dict(**param, version=1, spacing=.2, layout=layout, step=ck['step'],
                sha256=hashlib.sha256(out).hexdigest())
    (directory / 'style.bin').write_bytes(out)
    (directory / 'style.json').write_text(json.dumps(meta, separators=(',', ':')) + '\n')
    print('step', meta['step'], len(out), 'bytes', meta['sha256'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('ckpt', type=Path)
    p.add_argument('directory', type=Path)
    a = p.parse_args()
    export(a.ckpt, a.directory)
