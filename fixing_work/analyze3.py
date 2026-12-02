import math, numpy as np
def bands(c): return (max(1.0,c-0.5), min(254.0,c+0.5))
def vb(U,S):
    ulo,uhi=bands(U); slo,shi=bands(S); return math.log(ulo/shi), math.log(uhi/slo)
V0b=(math.log(220.5/98.5), math.log(220.5/98.5))  # same as H band for 220/99
kJ=(0.3327629614808303,0.3570378016148469)
def tV_range(Vb):
    ts=[]
    for V0c in np.linspace(V0b[0],V0b[1],300):
        for Vn in np.linspace(Vb[0],Vb[1],300):
            for kk in np.linspace(*kJ,40):
                t=2*math.log(V0c/Vn)/kk
                if .5<=t<=5: ts.append(t)
    return min(ts),max(ts)
print("correct141 t_V range", tV_range(vb(215,141)))
print("decoy148  t_V range", tV_range(vb(215,148)))
# Final joint check at recorded actual 3.7 with nominal generator triple
H0=V0=math.log(220/99); k=.345; t=3.7
for label,U,C,S in [("correct141",215,172,141),("decoy148",215,172,148)]:
    Ht=H0*math.exp(-k*t); Vt=V0*math.exp(-k*t/2)
    Cp=U*math.exp(-Ht); Sp=U*math.exp(-Vt)
    print(f"{label}: predicted C={Cp:.2f} (obs {C}, d={C-Cp:+.2f})  S={Sp:.2f} (obs {S}, d={S-Sp:+.2f})  half-code tol .5")
# What order windows contain 3.7?
for To in [3.5,4.0,4.2]:
    print("order",To,"window",max(.5,To-.5),min(5,To+.5),"contains 3.7:",max(.5,To-.5)<=3.7<=min(5,To+.5))
# margin summary at To=4.0 nominal
H_worst_nom = H0*math.exp(-k*3.5)
V_at_37 = V0*math.exp(-k*3.7/2)
H_at_37 = H0*math.exp(-k*3.7)
print(f"nominal: H worst@3.5={H_worst_nom:.4f} (<=.25 margin {.25-H_worst_nom:.4f}); H@3.7={H_at_37:.4f}; V@3.7={V_at_37:.4f} (>=.64? {V_at_37>=.64})")
# display route at To=0.6 nominal worst V at 1.1
print("display route To=.6 worst V@1.1 nominal:", V0*math.exp(-k*1.1/2))
