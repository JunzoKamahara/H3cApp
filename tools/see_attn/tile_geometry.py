#!/usr/bin/env python3
"""Count B64/Q64 routes, including mandatory prefix and radius-one tiles.
Pure integer CPU geometry only. No model or logits. H, W are DiT token counts.
"""
from collections import Counter
import argparse
import csv
import sys

def shift(layer, size):
    return (layer//2 + layer%2 * (size//2)) % size

def labels(frames, height, width, layer, group):
    if group == 'T':
        if height % 3 or width % 3:
            raise ValueError('CWS requires a grid divisible by 3 on both axes')
        a, b = height//3, width//3
        dy, dx = shift(layer,a), shift(layer,b)
        pix = [3*(((y-dy)%height)//a)+((x-dx)%width)//b
               for y in range(height) for x in range(width)]
        return pix*frames
    if group != 'S':
        raise ValueError('unknown group')
    # An anchor token is compatible with every spatial chunk.
    return [(-1 if t in (0,frames-1) else t//5)
            for t in range(frames) for _ in range(height*width)]

def near(a,b,group):
    return (a == b) if group=='T' else (a==-1 or b==-1 or abs(a-b)<=1)

def hits(a,b,group):
    return sum(n*m for x,n in a for y,m in b if near(x,y,group))

def count(ids,prefix,group,block=64):
    # All tiles touching the prefix are protected even when mixed with video.
    length = prefix+len(ids)
    j = (length+block-1)//block
    tiles = [tuple(sorted(Counter(ids[s-prefix:s-prefix+block]).items()))
             for s in range(0,length,block) if s>=prefix]
    sizes = {a:sum(n for _,n in a) for a in set(tiles)}
    freq = Counter(tiles)
    # Count ordered Q/K pairs using histogram multiplicities. Remove the
    # diagonal and adjacent pairs from this pool, adding them back as protected.
    counts = Counter({(a,b):n*m for a,n in freq.items() for b,m in freq.items()})
    for i,a in enumerate(tiles):
        for b in tiles[max(i-1,0):i+2]:
            counts[a,b] -= 1
    forced = j*j-sum(counts.values())
    anyhit = half = forced
    for (a,b),n in counts.items():
        covered = hits(a,b,group)
        anyhit += n*(covered>0)
        half += n*(2*covered >= sizes[a]*sizes[b])
    return j,forced,anyhit,half

def run(frames,height,width,prefix):
    if min(frames,height,width)<1 or prefix<0:
        raise ValueError('invalid shape')
    if frames*height*width+prefix>200000:
        raise ValueError('diagnostic limit exceeded')
    base = dict(F=frames,H=height,W=width,prefix=prefix)
    for group,layers in [('T',range(2,50)),('S',[2])]:
        for layer in layers:
            ids=labels(frames,height,width,layer,group)
            j,p,a,b=count(ids,prefix,group)
            yield dict(**base,group=group,layer=layer if group=='T' else 'all',
                       J=j,pairs=j*j,protected=p,any_hit=a,half_hit=b,
                       protected_pct=100*p/(j*j),any_pct=100*a/(j*j),half_pct=100*b/(j*j))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shape',nargs=4,type=int,metavar=('F','H','W','PREFIX'),action='append')
    args=p.parse_args()
    writer=None
    for shape in args.shape or [(37,12,21,452),(37,15,27,452),(37,42,24,452),(37,24,42,452)]:
        for row in run(*shape):
            if writer is None:
                writer=csv.DictWriter(sys.stdout,fieldnames=list(row),lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
if __name__=='__main__':
    main()
