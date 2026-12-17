"""Numerical abdominal phantom for explanatory panels. No patient data or model inference."""
from functools import lru_cache
from io import BytesIO
from base64 import b64encode
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.interpolate import splprep, splev
from matplotlib.path import Path

PALETTE = ['#09172B', '#F37567', '#48C3AB', '#EFC44A', '#9395F1', '#37B7EA', '#ED8DBB']


def rgb(code):
    return [int(code[i:i+2], 16) for i in (1, 3, 5)]


@lru_cache(None)
def maps():
    n = 324
    y, x = np.mgrid[-1:1:n*1j, -1:1:n*1j]
    rng = np.random.default_rng(2026)
    def field(r):
        a = gaussian_filter(rng.standard_normal(x.shape), r)
        return a / a.std()
    drift = field(13)*.013
    def oval(a,b,w,h,theta=0,noise=0):
        c, s = np.cos(theta), np.sin(theta)
        return ((((x-a)*c+(y-b)*s)/w)**2 + (((y-b)*c-(x-a)*s)/h)**2 < 1 + noise*drift)
    def contour(coords):
        pts = np.array(coords + [coords[0]]).T
        curve, _ = splprep(pts, s=0, per=True)
        path = Path(np.array(splev(np.linspace(0,1,200), curve)).T)
        return path.contains_points(np.c_[x.ravel(), y.ravel()]).reshape(x.shape)
    a = np.zeros_like(x)
    seg = np.zeros_like(x, dtype=int)
    body = oval(0,.01,.965,.772,0,1.4)
    a[body] = 157
    a[oval(0,.01,.945,.75,0,1.4)] = 64
    a[oval(0,0,.868,.671,0,2)] = 145
    a[oval(0,-.02,.814,.595,0,2.4)] = 85
    for t in [-1,1]:
        for cx,cy,rx,ry,m in [(.20,.39,.123,.17,140),(.23,.536,.203,.102,121),(.068,-.592,.064,.034,170)]:
            a[oval(cx*t,cy,rx,ry,-.30*t,2)] = m
        for j in range(4):
            args=(t*(.88-j*j*.034),-.14+j*.195,.027,.065,.28*t*(j-1))
            a[oval(*args)] = 242
            a[oval(*args[:2],.014,.042,args[-1])] = 156
    for _ in range(50):
        cx,cy = rng.uniform([-.53,-.47],[.48,.12])
        r = rng.uniform(.036,.11)
        a[oval(cx,cy,r,r*.83,0,3)] = rng.uniform(95,173)
        if rng.random() < .5:
            a[oval(cx,cy,r*.58,r*.46,0,2)] = rng.uniform(5,65)
    shapes=[
        [(-.79,.09),(-.82,-.20),(-.56,-.43),(-.24,-.515),(.05,-.47),(-.20,-.26),(-.31,-.02),(-.52,.02),(-.67,.19)],
        [(.57,-.23),(.77,-.17),(.8,.075),(.616,.306),(.58,.14),(.51,-.01)],
        [(-.57,.145),(-.45,.084),(-.32,.15),(-.35,.218),(-.32,.32),(-.44,.38),(-.589,.29)],
        [(.32,.17),(.41,.072),(.55,.13),(.582,.246),(.456,.385),(.32,.34),(.365,.24)],
        [(.04,-.37),(.31,-.475),(.57,-.32),(.45,-.087),(.27,-.05),(.11,-.175)],
        [(-.304,.036),(-.171,-.047),(.026,-.002),(.314,.021),(.192,.095),(-.06,.064),(-.24,.15)]
    ]
    for i, coords in enumerate(shapes,1):
        reg = contour(coords)
        a[reg] = [0,165,153,185,183,124,141][i]
        seg[reg] = i
    a[oval(.325,-.326,.166,.102,-.18,4)] = 20
    for t in [-1,1]:
        a[oval(.405*t,.235,.059,.071,.28*t,7)] = 103
    for cx,cy,r in [(-.085,.175,.054),(.076,.171,.066)]:
        a[oval(cx,cy,r,r)] = 213
    for cx,cy,w,h,t in [(0,.354,.14,.102,0),(-.1,.462,.103,.029,-.44),(.1,.462,.103,.029,.44),(0,.543,.03,.096,0)]:
        a[oval(cx,cy,w,h,t)] = 251
        a[oval(cx,cy,w*.78,h*.75,t)] = 178
    a[oval(0,.464,.044,.037)] = 93
    a=gaussian_filter(a+body*(field(1)*8 + field(5)*5 + field(.35)*7),.92)
    ct=np.clip(np.dstack([a*.97,a,a*1.03])+[6,9,15],0,255)
    colors=np.array([rgb(p) for p in PALETTE])
    pred = np.roll(seg, (3,-4), axis=(0,1))
    distance = np.zeros_like(x)
    for k in range(len(colors)):
        distance += distance_transform_edt(pred==k)
    q = np.clip(1 - .37*np.exp(-distance/7) + .027*field(6),.52,.998)
    # Add a small ambiguous island to illustrate regional variation.
    q[oval(-.52,-.259,.089,.073)] = .813
    out={'ct':ct,'strong':np.clip(ct*1.24-18+field(.9)[...,None]*13,0,255),
         'gt':np.where((seg>0)[...,None], ct*.22+colors[seg]*.78,ct),
         'mask':colors[seg],'pseudo':colors[pred]}
    for key,arr in [('confidence',q),('hard',(q>=.95).astype(float)),('soft',np.clip((q-.75)/.20,0,1))]:
        if key=='confidence':
            vals=[.5,.7,.82,.91,1]
            cols=['#402672','#4558B5','#04A6B4','#87D278','#FFE178']
        else:
            vals=[0,.5,1]
            cols=['#12203B','#2D87AC','#7AE1CC']
        out[key]=np.stack([np.interp(arr,vals,v) for v in np.array([rgb(t) for t in cols]).T],axis=-1)
    return out


@lru_cache(None)
def bitmap(kind, width=180):
    image=Image.fromarray(maps()[kind].astype('uint8')).resize((width,width),Image.Resampling.LANCZOS)
    stream=BytesIO()
    image.save(stream,format='PNG',optimize=True)
    return b64encode(stream.getvalue()).decode('ascii')
