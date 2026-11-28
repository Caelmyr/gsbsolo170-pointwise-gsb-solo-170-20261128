"""Relative transmission density and native tonal intervals for film scans."""
import numpy as np

from .colour import luminance_from_frame, rgb_lab
from .contact import match_native
from .cover import share
from .spatial import read_polygon, rectangle
from .values import InputError, integer, rounded, sequence, value_range


def transmission_box(frame,params):
    h,w=frame.shape
    ys,xs=rectangle(params.get("points") or [[w*.24,h*.29],[w*.76,h*.68]],frame.shape)
    return [int(xs.start),int(ys.start),int(xs.stop)-1,int(ys.stop)-1]


def crop(shape,bounds):
    left,top,right,bottom=bounds
    selection=np.zeros(shape,dtype=bool)
    selection[top:bottom+1,left:right+1]=True
    return selection,[[left,top],[right,top],[right,bottom],[left,bottom]]


def density_plane(frame,clear_light):
    light,valid=luminance_from_frame(frame)
    usable=valid & (light>0)
    safe=np.where(usable,light,clear_light)
    return np.where(usable,-np.log10(safe/clear_light),np.nan),usable


def reference_controls(options):
    clear=value_range(options.get("clear_light",.8),"Recorded clear film light",.001,1.)
    floor=value_range(options.get("density_minimum",.35),"Dense film limit",0,4)
    return clear,floor


def summary(plane,scope,usable,floor):
    sample=plane[scope & usable]
    count=int(scope.sum())
    return {
        "expected_density_pixels":count,"positive_native_pixels":len(sample),
        "density_coverage":share(len(sample),count),
        "dense_native_pixels":int(np.count_nonzero(sample>=floor)),
        "mean_density":rounded(sample.mean(),6) if len(sample) else None,
        "median_density":rounded(np.median(sample),6) if len(sample) else None,
    }


def density_report(frame,options,box,title,save_geometry=False):
    clear,floor=reference_controls(options)
    region,outline=crop(frame.shape,box)
    plane,usable=density_plane(frame,clear)
    measured=region & usable
    report={"title":title,"annotation":outline,"statistics":summary(plane,region,usable,floor),
            "legend":"Reports relative density only where the original detector measured nonzero light."}
    if save_geometry:
        report["guidance"]={"grid":list(frame.shape),"scale_mm":frame.metadata.mm_per_pixel,
                           "orientation":frame.metadata.orientation,"bounds_xyxy":box,
                           "clear_light":clear,"density_minimum":floor}
    return report,{"main":np.where(measured,plane,np.nan),"support":measured,
                   "selection":measured & (plane>=floor),"uncertain":region & ~usable}


def density_ledger(frame,params):
    return density_report(frame,params,transmission_box(frame,params),"Film transmission density ledger",True)


def density_repeat(frame,params):
    saved=params.get("density_finding")
    if saved is None:
        box=transmission_box(frame,params)
        return density_report(frame,params,box,"Film transmission density repeat")
    match_native(frame,saved)
    h,w=frame.shape
    a,b,c,d=sequence(saved.get("bounds_xyxy"),"Saved density crop",4,4)
    x0,y0=integer(a,"Left",0,w-1),integer(b,"Top",0,h-1)
    box=[x0,y0,integer(c,"Right",x0,w-1),integer(d,"Bottom",y0,h-1)]
    return density_report(frame,saved,box,"Film transmission density repeat")


def lanes(frame,params):
    box=transmission_box(frame,params)
    region,outline=crop(frame.shape,box)
    clear,floor=reference_controls(params)
    plane,usable=density_plane(frame,clear)
    step=integer(params.get("lane_height_px",8),"Original strip lane height",1,80)
    left,top,right,bottom=box
    rows=[]
    for y in range(top,bottom+1,step):
        last=min(y+step,bottom+1)
        band=np.s_[y:last,left:right+1]
        rows.append({"original_first_row":y,"original_last_row":last-1,
                     **summary(plane[band],region[band],usable[band],floor)})
    measured=region&usable
    return {
        "title":"Film density lanes","annotation":outline,
        "statistics":{"lane_count":len(rows),"positive_native_pixels":int(measured.sum())},
        "lanes":rows,"legend":"Reads relative transmission in source row strips, leaving unmeasured values blank.",
    },{"main":np.where(measured,plane,np.nan),"support":measured,"selection":measured&(plane>=floor)}


def lab_film_tiles(frame,params):
    outline,region=read_polygon(params.get("points"),frame.shape)
    native=region & frame.valid
    grid=rgb_lab(frame.rgb)
    width=integer(params.get("cell_px",12),"Film tile size",3,100)
    tracked=np.full(frame.shape,np.nan)
    tiles=[]
    for y in range(0,frame.shape[0],width):
        for x in range(0,frame.shape[1],width):
            tile=np.s_[y:y+width,x:x+width]
            keep=native[tile]
            count=int(keep.sum())
            if count:
                centre=np.median(grid[tile][keep],axis=0)
                tracked[tile][keep]=centre[0]
                tiles.append({"left":x,"top":y,"supported":count,"L":rounded(centre[0],6),
                              "a":rounded(centre[1],6),"b":rounded(centre[2],6)})
    return {
        "title":"Native film colour tiles","annotation":outline.tolist(),
        "statistics":{"tile_count":len(tiles),"native_film_pixels":int(native.sum())},
        "cells":tiles,"legend":"Organises the recorded original film colour on the native raster.",
    },{"main":tracked,"support":native,"selection":native}


def paired_density(first,second,params):
    if first.shape!=second.shape or first.metadata.orientation!=second.metadata.orientation:
        raise InputError("Use two already aligned negatives with matching orientation.")
    if abs(first.metadata.mm_per_pixel/second.metadata.mm_per_pixel-1)>.005:
        raise InputError("Both film scans need the same detector spacing.")
    outline,region=read_polygon(params.get("points"),first.shape)
    clear,floor=reference_controls(params)
    before,a=density_plane(first,clear)
    after,b=density_plane(second,clear)
    actual=region & a & b
    change=np.where(actual,after-before,np.nan)
    return {
        "title":"Paired film density difference","annotation":outline.tolist(),
        "statistics":{"positive_native_pairs":int(actual.sum()),"original_coverage":share(actual.sum(),region.sum()),
                      "mean_signed_change":rounded(change[actual].mean(),6) if actual.any() else None,
                      "changed_pairs":int(np.count_nonzero(actual & (np.abs(change)>=floor)))},
        "legend":"Reads the measured relative density change at the same original pixel positions.",
    },{"main":change,"support":actual,"selection":actual & (np.abs(change)>=floor),"uncertain":region&~actual}
