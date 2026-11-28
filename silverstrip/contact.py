"""Fixed film-strip references and contact-proof measurements on the native raster."""

import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points, read_polygon
from .values import InputError, integer, member, rounded, sequence, value_range


PURPOSES = ("detector-codes", "contact-proof")
RELATION_POLARITY = {"same": "film-negative", "inverted": "contact-positive"}


def match_native(frame, guide):
    grid = sequence(guide.get("grid"), "Saved source image shape", 2, 2)
    if grid != list(frame.shape) or abs(guide.get("scale_mm",0)/frame.metadata.mm_per_pixel-1) > .005:
        raise InputError("Use an aligned contact sample on the saved detector grid and millimetres per pixel.")
    if frame.metadata.orientation != guide.get("orientation"):
        raise InputError("The contact sample uses another orientation.")


def anchors(frame, options):
    height,width=frame.shape
    defaults=[[width*.33,height*.47],[width*.65,height*.47]]
    found=image_points(options.get("points") or defaults,frame.shape,"Film toe and shoulder marks",2,2)
    points=np.rint(found).astype(int).tolist()
    if points[0]==points[1]:
        raise InputError("Mark two different reference positions on the original strip.")
    return points


def support_windows(frame, points, radius):
    height,width=frame.shape
    result=np.zeros(frame.shape,dtype=bool)
    for x,y in points:
        result[max(0,y-radius):min(height,y+radius+1),max(0,x-radius):min(width,x+radius+1)]=True
    return result


def excursions(values):
    return np.abs(2*values.astype(np.int16)-255)


def native_marks(frame, points, include_codes):
    rows=[]
    for tag,(x,y) in zip(("toe","shoulder"),points,strict=True):
        measured=bool(frame.valid[y,x])
        sample=frame.rgb[y,x]
        row={"reference":tag,"x":x,"y":y,"native":measured,
             "tone_excursion":excursions(sample).tolist() if measured else None}
        if include_codes:
            row["original_rgb"]=sample.tolist() if measured else None
        rows.append(row)
    return rows


def mark_geometry(frame, settings):
    points=anchors(frame,settings)
    radius=integer(settings.get("radius_px",3),"Reference sample window radius",1,30)
    scope=support_windows(frame,points,radius)
    return points, radius, scope


def repeat_report(frame, points, scope, include_codes):
    light,valid=luminance_from_frame(frame)
    texture=frame.rgb.max(axis=2).astype(np.int16)-frame.rgb.min(axis=2).astype(np.int16)
    excursion=excursions(frame.rgb).mean(axis=2)
    measured=scope&valid
    tags=native_marks(frame,points,include_codes)
    result={
        "annotation":points,"reference_marks":tags,
        "statistics":{
            "original_reference_points":sum(row["native"] for row in tags),
            "native_reference_window_pixels":int(measured.sum()),
            "expected_reference_window_pixels":int(scope.sum()),
            "original_coverage":share(measured.sum(),scope.sum()),
            "mean_tone_excursion":rounded(excursion[measured].mean(),6) if measured.any() else None,
            "mean_channel_separation":rounded(texture[measured].mean(),6) if measured.any() else None,
        },
        "legend":"Shows polarity-independent tone excursions in the two original reference windows.",
    }
    return result,{"main":np.where(measured,light,np.nan),"support":measured,
                   "selection":measured,"uncertain":scope&~valid}


def reference_ledger(frame, options):
    points,radius,scope=mark_geometry(frame,options)
    purpose=member(options.get("purpose","detector-codes"),PURPOSES,"Reference purpose")
    report,arrays=repeat_report(frame,points,scope,True)
    report["title"]="Negative reference ledger"
    report["purpose"]=purpose
    report["guidance"]={
        "grid":list(frame.shape),"scale_mm":frame.metadata.mm_per_pixel,
        "orientation":frame.metadata.orientation,"points":points,"radius_px":radius,
        "purpose":purpose,
        "reference_rgb":[row["original_rgb"] for row in report["reference_marks"]],
    }
    report["legend"]="Stores two fixed negative reference marks and their measured detector values."
    return report,arrays


def saved_witness_codes(saved):
    rows=sequence(saved.get("reference_rgb"),"Saved original witness codes",2,2)
    result=[]
    for row in rows:
        if row is None:
            result.append(None)
            continue
        channels=sequence(row,"Saved original witness code",3,3)
        result.append([integer(channel,"Saved original witness code",0,255) for channel in channels])
    return result


def witness_relation(original,current):
    if original is None or current is None:
        return "unmeasured"
    if all(a==b for a,b in zip(original,current,strict=True)):
        return "same"
    if all(a==255-b for a,b in zip(original,current,strict=True)):
        return "inverted"
    return "different"


def witness_decision(purpose,kind,relations):
    if "unmeasured" in relations:
        return {"usable":False,
                "reason":"One of the two saved witness positions is unmeasured in the original photo or in this repeat, so the pair cannot be confirmed."}
    if purpose=="detector-codes":
        if all(relation=="same" for relation in relations):
            return {"usable":True,
                    "reason":"Both saved witness positions repeat the original detector codes on every RGB channel."}
        return {"usable":False,
                "reason":"The current detector codes at the two saved witness positions do not all equal the saved original codes."}
    if len(set(relations))!=1 or relations[0] not in RELATION_POLARITY:
        return {"usable":False,
                "reason":"The two witness positions must share one relation: either both keep the original codes or both use the 255-complement."}
    expected=RELATION_POLARITY[relations[0]]
    if kind!=expected:
        return {"usable":False,
                "reason":f"The measured {relations[0]} witness relation requires a {expected} capture, but this repeat is recorded as {kind}."}
    return {"usable":True,
            "reason":f"Both saved witness positions keep one {relations[0]} code relation, matching the recorded {kind} polarity."}


def contact_repeat(frame, options):
    saved=options.get("negative_finding")
    if saved is not None:
        match_native(frame,saved)
    points,_,scope=mark_geometry(frame,saved if saved is not None else options)
    report,arrays=repeat_report(frame,points,scope,False)
    report["title"]="Contact proof repeat"
    if saved is None:
        return report,arrays
    purpose=member(saved.get("purpose","detector-codes"),PURPOSES,"Saved reference purpose")
    originals=saved_witness_codes(saved)
    checks=[]
    relations=[]
    for tag,(x,y),original in zip(("toe","shoulder"),points,originals,strict=True):
        current=frame.rgb[y,x].tolist() if bool(frame.valid[y,x]) else None
        relation=witness_relation(original,current)
        relations.append(relation)
        checks.append({"reference":tag,"x":x,"y":y,"original_rgb":original,
                       "repeat_rgb":current,"relation":relation})
    report["purpose"]=purpose
    report["witness_check"]=checks
    report["decision"]=witness_decision(purpose,frame.metadata.specimen_kind,relations)
    report["legend"]="Checks the two saved witness positions on the aligned repeat and keeps the original window statistics."
    return report,arrays


def original_row(frame,params):
    points=anchors(frame,params)
    if points[0][1]!=points[1][1]:
        raise InputError("Mark the ends of one original strip row.")
    left,right=sorted([points[0][0],points[1][0]])
    y=points[0][1]
    light,valid=luminance_from_frame(frame)
    scope=np.zeros(frame.shape,dtype=bool)
    scope[y,left:right+1]=True
    originals=scope&valid
    count=int(originals.sum())
    return {
        "title":"Negative strip original row", "annotation":[[left,y],[right,y]],
        "statistics":{"original_raw_samples":count,"requested_samples":right-left+1,
                      "original_coverage":share(count,right-left+1)},
        "profile":{"original_column":list(range(left,right+1)),
                   "luminance":[rounded(value,6) if keep else None
                                for value,keep in zip(light[y,left:right+1],valid[y,left:right+1],strict=True)]},
        "legend":"The original detector samples remain on their recorded scale.",
    },{"main":np.where(originals,light,np.nan),"support":originals,"path":originals}


def frame_border(frame,params):
    outline,selected=read_polygon(params.get("points"),frame.shape)
    light,valid=luminance_from_frame(frame)
    radius=integer(params.get("edge_px",4),"Film edge width in pixels",1,50)
    threshold=value_range(params.get("dark_limit",.25),"Film border luminance limit",.005,.95)
    y,x=np.nonzero(selected)
    if not len(x):
        raise InputError("Mark a film aperture with at least one detector pixel.")
    rows,cols=np.indices(frame.shape)
    rim=selected & ((rows-y.min()<radius) | (y.max()-rows<radius) | (cols-x.min()<radius) | (x.max()-cols<radius))
    observed=rim&valid
    dark=observed & (light<threshold)
    spans = []
    for side,plane in (("left",cols-x.min()<radius),("right",x.max()-cols<radius),
                       ("top",rows-y.min()<radius),("bottom",y.max()-rows<radius)):
        area=plane&rim
        spans.append({"side":side,"read":int(np.count_nonzero(area&observed)),
                      "dark":int(np.count_nonzero(area&dark)),"expected":int(area.sum())})
    return {
        "title":"Negative aperture border","annotation":outline.tolist(),
        "statistics":{"rim_pixels":int(rim.sum()),"native_measured_rim":int(observed.sum()),
                      "dark_native_pixels":int(dark.sum())},
        "borders":spans,"legend":"Indicates original border support and dark film edges in the marked aperture.",
    },{"main":np.where(observed,light,np.nan),"support":observed,"selection":dark,"uncertain":rim&~valid}
