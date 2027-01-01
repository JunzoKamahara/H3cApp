#!/usr/bin/env python3
"""Offline validator for the paired SEE-Attn manifest and head map. No network."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import struct

REV = '558a00586f0ff1c800bf2176ccff7c61131b7570'
# WillWu111/See-Attn @ 6d1a309, see_attn/weights.py MANIFEST_SHA
PIN = '098e04c39d6cd78059415b3b7b7cc895f4fc476a58de4c453d1647ca422b325d'
NAME = 'h3_head_groups.json'
def digest(data):
    return hashlib.sha256(data).hexdigest()

def unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError('duplicate key ' + k)
        out[k] = v
    return out

def reject(value):
    raise ValueError('non-JSON number: ' + value)

def decode(raw):
    data = json.loads(raw.decode('utf-8'), object_pairs_hook=unique, parse_constant=reject)
    if type(data) is not dict or data.get('source_model') != 'original_dense_h3_no_adapter':
        raise ValueError('unexpected source_model')
    rows = data.get('layers')
    if type(rows) is not list or len(rows) != 50:
        raise ValueError('exactly 50 layers required')
    table = {}
    for r in rows:
        if type(r) is not dict:
            raise ValueError('expected layer object')
        i, t, s = (r.get(k) for k in ('layer', 'temporal_heads', 'spatial_heads'))
        if type(i) is not int or not 0 <= i < 50 or i in table:
            raise ValueError('invalid or repeated layer')
        if type(t) is not list or type(s) is not list or any(type(h) is not int for h in t+s):
            raise ValueError('expected two arrays of integer head IDs')
        if sorted(t+s) != list(range(56)):
            raise ValueError('invalid partition for layer %d' % i)
        table[i] = bytes(int(h in t) for h in range(56))
    result = b''.join(table[i] for i in range(50))
    if sum(result) != 1483:
        raise ValueError('count differs from paper, stop and review revision')
    return result

def verify(manifest, raw):
    if digest(manifest) != PIN:
        raise ValueError('incorrect SHA256SUMS revision or bytes')
    found = re.findall(r'^([0-9a-fA-F]{64})[ \t]+\*?(?:\./)?h3_head_groups\.json[ \t]*$',
                       manifest.decode('utf-8'), re.M)
    if len(found) != 1 or digest(raw) != found[0].lower():
        raise ValueError('missing, ambiguous or incorrect head map digest')
    return decode(raw)

def shuffle(table, seed):
    rng = random.Random(seed)
    out = bytearray()
    for i in range(0, 2800, 56):
        row = list(table[i:i+56])
        rng.shuffle(row)
        out.extend(row)
    return bytes(out)

def tau_table(table, temporal, spatial):
    if len(table)!=2800 or not set(table)<=set((0,1)):
        raise ValueError('expected validated u8[50,56]')
    values=[temporal if x else spatial for x in table]
    return struct.pack('<5600f',*(values*2))

def output_files(table):
    files = {'groups.u8': table}
    for seed in [1701,1702,1703]:
        files['shuffle_%d.u8' % seed] = shuffle(table,seed)
    for filename,groups in list(files.items()):
        for label,t,s in [('T05_S10',0.5,1.0),('T10_S05',1.0,0.5)]:
            files[filename[:-3]+'_'+label+'.f32le'] = tau_table(groups,t,s)
    for label,t in [('uniform05',0.5),('uniform075',0.75),('uniform10',1.0)]:
        files[label+'.f32le'] = tau_table(table,t,t)
    return files

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('snapshot', type=Path)
    p.add_argument('out', type=Path, help='new, private output directory')
    a = p.parse_args()
    raw = (a.snapshot/NAME).read_bytes()
    table = verify((a.snapshot/'SHA256SUMS').read_bytes(), raw)
    out = a.out
    out.mkdir(mode=0o700, exist_ok=False)
    files = output_files(table)
    meta = {'tau_layout':'little-endian f32[2,50,56], both steps identical, 0/1 blocks ignored',
            'intended_hf_revision':REV, 'source':'yunfengWu/See-Attn',
            'manifest_sha256':PIN, 'json_sha256':digest(raw),
            'layout':'u8[layer * 56 + head], spatial=0, temporal=1',
            'temporal_by_layer':[sum(table[i:i+56]) for i in range(0,2800,56)],
            'sha256':{k:digest(v) for k,v in files.items()}}
    for k,v in files.items():
        (out/k).write_bytes(v)
    (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    print('Validated 50 x 56, T=1483 S=1317. See',out/'meta.json')
if __name__ == '__main__':
    main()
