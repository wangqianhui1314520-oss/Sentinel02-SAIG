"""Multi-view box merging: same target group, at most one vote per source."""
from traffic_rules import _iou

def group(k):
    return 0 if k in (0,-1) else 1 if k==1 else 2

def merge(streams,overlap=.5):
    """Weight geometry by confidence, downweight evidence seen by only one source."""
    candidates=sorted(((b[4],src,k,b) for src,items in enumerate(streams) for k,b in items),
                      key=lambda v:-v[0])
    clusters=[]
    for score,src,k,b in candidates:
        ov,idx=max(((_iou(c['b'],b),j) for j,c in enumerate(clusters) if group(c['k'])==group(k)),default=(0,-1))
        if ov<overlap:
            clusters.append(dict(k=k,b=b[:4],weight=score,top=score,src={src}))
        else:
            c=clusters[idx]
            if src in c['src']:
                continue
            c['src'].add(src)
            total=c['weight']+score
            c['b']=[(x*c['weight']+y*score)/total for x,y in zip(c['b'],b[:4])]
            c['weight']=total
    return [(c['k'],c['b'],c['top'],c['weight']/len(streams)) for c in clusters]

def fuse(streams,conf,overlap=.5,peak=.5):
    result=[]
    for k,b,top,avg in merge(streams,overlap):
        score=peak*top+(1-peak)*avg
        if score>=conf:
            result.append((k,b+[score]))
    return result
