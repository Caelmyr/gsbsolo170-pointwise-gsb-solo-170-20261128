"""Procedural monochrome negative strip with contact proofs and a density wedge."""

from datetime import datetime, timedelta, timezone

import numpy as np

from .frame import Frame, Scene

WIDTH, HEIGHT = 466, 288
TRAINING_SOURCE = "silverstrip-contact-n6-v1"
TRAINING_LABEL = "N-6 · Synthetic negative strip"


def film(index):
    y,x=np.indices((HEIGHT,WIDTH))
    base=np.zeros((HEIGHT,WIDTH,3))+[183.,171.,148.]
    film=(x>=24)&(x<=441)&(y>=26)&(y<=260)
    core=(x>=40)&(x<=426)&(y>=58)&(y<=231)
    base[film]=[52,49,44]
    base[core]=[189,184,170]
    for i,left in enumerate((46,175,303)):
        interior=(x>=left)&(x<left+111)&(y>=73)&(y<=218)
        density=22*np.cos((x[interior]-left)*.056)+34*np.sin(y[interior]*.037+i*.75)
        base[interior]=np.array([149,153,149])+density[:,None]
        ridge=(x>=left+6)&(x<left+102)&(abs(y-(123+(x-left)*(.32-i*.17)))<=5)
        base[ridge]=[58+9*i,67+8*i,72+10*i]
        circle=((x-left-65)**2+(y-142+i*9)**2)<=21**2
        base[circle]=[220-i*17,216-i*14,204-i*19]
        lower=(x>=left+11)&(x<left+101)&(y>=195)&(y<207)&((x-left)%7<2)
        base[lower]=[101,108,105]
    holes = ((y>=37)&(y<=49) | (y>=239)&(y<=251)) & (((x-31)%28)<13) & (x>=36)&(x<=430)
    base[holes]=[231,228,215]
    for i,step in enumerate((37,65,93,124,160,198,234)):
        sample=(y>=267)&(y<=281)&(x>=58+i*47)&(x<101+i*47)
        base[sample]=[step,step+3,step-1]
    for cx, colour in ((68,[58,96,158]),(397,[176,97,62]),(365,[112,157,139])):
        chip=(abs(x-cx)<=10)&(y>=12)&(y<=24)
        base[chip]=colour
    rng=np.random.default_rng(1180)
    base+=rng.normal(0,.59,size=y.shape)[...,None]
    raw=np.uint8(np.rint(np.clip(base,0,255)))
    if index==1:
        return 255-raw
    if index==2:
        out=raw.copy()
        out[177:188,266:276]=np.minimum(out[177:188,266:276].astype(int)+17,255)
        return out
    return raw


def survey_frames():
    stamp=datetime(2026,11,28,7,57,tzinfo=timezone.utc)
    names=("N-6 · Original strip","N-6 · Contact proof","N-6 · Reference rescan","N-6 · Density wedge")
    kinds=("film-negative","contact-positive","film-negative","density-reference")
    captures=[]
    for i,(name,kind) in enumerate(zip(names,kinds,strict=True)):
        support=np.ones((HEIGHT,WIDTH),dtype=bool)
        if i==3:
            support[273:279,162:170]=False
        metadata=Scene.read({"name":name,"captured_at":(stamp+timedelta(minutes=i*5)).isoformat(),
          "orientation":"upright","light_mode":"transmitted","instrument":"Synthetic film scanner",
          "specimen_kind":kind,"specimen_part":"contact-strip" if i<3 else "density-wedge","mm_per_pixel":.02,
          "notes":"Procedural film and neutral wedge; not a historical archive."},synthetic=True)
        captures.append(Frame(film(i),support,metadata))
    return captures
