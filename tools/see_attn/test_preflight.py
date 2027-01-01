#!/usr/bin/env python3
"""Synthetic fixtures only. Tests do not request access or fetch any data."""
import json
import unittest
from unittest.mock import patch
import prepare_groups as pg
import tile_geometry as tg

def mockdata():
    # 50 * 29 + 33. Deliberately artificial labels, never exported.
    def row(i):
        k=29+int(i<33)
        return dict(layer=i, temporal_heads=list(range(k)), spatial_heads=list(range(k,56)))
    return dict(source_model='original_dense_h3_no_adapter',layers=[row(i) for i in reversed(range(50))])

def raw(data):
    return json.dumps(data).encode()

class Groups(unittest.TestCase):
    def test_shape_and_shuffles(self):
        t=pg.decode(raw(mockdata()))
        self.assertEqual((len(t),sum(t)),(2800,1483))
        self.assertEqual(t[29],1)
        self.assertEqual(t[49*56+29],0)
        z=pg.shuffle(t,1701)
        self.assertEqual(z,pg.shuffle(t,1701))
        self.assertNotEqual(z,t)
        for i in range(0,2800,56):
            self.assertEqual(sum(z[i:i+56]),sum(t[i:i+56]))
    def test_tau_layout(self):
        import struct
        t=pg.decode(raw(mockdata()))
        f=pg.output_files(t)
        self.assertEqual(len(f),15)
        for name,b in f.items():
            if name.endswith('.f32le'):
                self.assertEqual(len(b),22400)
                self.assertEqual(b[:11200],b[11200:])
        v=struct.unpack('<5600f',f['groups_T05_S10.f32le'])
        self.assertEqual((v[29],v[49*56+29]),(0.5,1.0))
        self.assertEqual(set(struct.unpack('<5600f',f['uniform075.f32le'])),{0.75})
    def test_invalid(self):
        for mode in ('source','duplicate_layer','layer_type','bad_head','missing','overlap','count'):
            d=mockdata()
            r=d['layers'][0]
            if mode=='source': d['source_model']='other'
            if mode=='duplicate_layer': r['layer']=3
            if mode=='layer_type': r['layer']=True
            if mode=='bad_head': r['temporal_heads'][0]=False
            if mode=='missing': r['temporal_heads'].pop()
            if mode=='overlap': r['spatial_heads'][0]=0
            if mode=='count': r['spatial_heads'].append(r['temporal_heads'].pop())
            with self.subTest(mode=mode),self.assertRaises(ValueError):
                pg.decode(raw(d))
        with self.assertRaises(ValueError):
            pg.decode(b'{"x":1,"x":2}')
    def test_checks(self):
        data=raw(mockdata())
        m=(pg.digest(data)+'  h3_head_groups.json\n').encode()
        with self.assertRaises(ValueError): pg.verify(m,data)
        with patch.object(pg,'PIN',pg.digest(m)):
            self.assertEqual(pg.verify(m,data),pg.decode(data))
            with self.assertRaises(ValueError): pg.verify(m,data+b' ')
        with patch.object(pg,'PIN',pg.digest(m+m)):
            with self.assertRaises(ValueError): pg.verify(m+m,data)

def brute(ids,p,group,b):
    n=p+len(ids)
    ranges=[range(i,min(n,i+b)) for i in range(0,n,b)]
    a=half=f=0
    for i,q in enumerate(ranges):
        for j,k in enumerate(ranges):
            if q.start<p or k.start<p or abs(i-j)<=1:
                f+=1; a+=1; half+=1
                continue
            hit=0
            for x in q:
                for y in k:
                    u,v=ids[x-p],ids[y-p]
                    hit+=u==v if group=='T' else -1 in (u,v) or abs(u-v)<=1
            a+=hit>0
            half+=2*hit>=len(q)*len(k)
    return len(ranges),f,a,half

class Geometry(unittest.TestCase):
    def test_roll_vs_source_direction(self):
        for l,(dy,dx) in [(0,(0,0)),(1,(4,7)),(2,(1,1)),(49,(4,3))]:
            ids=tg.labels(1,24,42,l,'T')
            for y in range(24):
                for x in range(42):
                    self.assertEqual(ids[(y+dy)%24*42+(x+dx)%42],(y//8)*3+x//14)
    def test_prefix_tail_and_count(self):
        for group in ('S','T'):
            ids=tg.labels(17,3,6,1,group)
            for p in (0,1,63,64,65):
                for b in (11,64):
                    self.assertEqual(tg.count(ids,p,group,b),brute(ids,p,group,b))
    def test_odd_grid(self):
        with self.assertRaises(ValueError): tg.labels(37,15,26,2,'T')
    def test_chunks(self):
        ids=tg.labels(37,1,1,2,'S')
        self.assertEqual(sum(tg.near(x,y,'S') for x in ids for y in ids),611)
        self.assertTrue(all(tg.near(ids[0],y,'S') and tg.near(ids[-1],y,'S') for y in ids))
if __name__=='__main__':
    unittest.main()
