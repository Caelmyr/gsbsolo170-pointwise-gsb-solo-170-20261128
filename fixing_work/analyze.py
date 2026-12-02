import math

def H(U,C): return math.log(U/C)
def V(U,S): return math.log(U/S)

# Zero time
U0,C0,S0 = 220,99,99
# 2-min test
Ut,Ct,St = 206,138,117
# New return A (S=141) and B (S=148)
Un,Cn,SnA = 215,172,141
SnB = 148

print("== raw densities (exact codes) ==")
H0=H(U0,C0); V0=V(U0,S0)
Ht=H(Ut,Ct); Vt=V(Ut,St)
print(f"H0={H0:.6f} V0={V0:.6f}")
print(f"Ht(2)={Ht:.6f}  Vt(2)={Vt:.6f}")

# implied k under each branch at t=2
k_H = math.log(H0/Ht)/2
k_V = math.log(V0/Vt)/2
print(f"k from H branch = {k_H:.6f}")
print(f"k from V branch = {k_V:.6f}")

# Joint least-squares fit of H0,V0,k to four density observations with model
# H_i = H0 exp(-k t_i); V_i = V0 exp(-k t_i/2), t=0,2
import numpy as np
from scipy.optimize import least_squares
obs = [("H",0,H0),("V",0,V0),("H",2,Ht),("V",2,Vt)]
def resid(p):
    h0,v0,k = p
    r=[]
    for kind,t,y in obs:
        pred = h0*math.exp(-k*t) if kind=="H" else v0*math.exp(-k*t/2)
        r.append(pred-y)
    return r
for guess in [(0.8,0.8,0.345),(0.8,0.8,0.3)]:
    sol = least_squares(resid, guess, bounds=([0.01,0.01,0.20],[5,5,0.55]))
    h0f,v0f,kf = sol.x
    print("LS fit:", h0f, v0f, kf, "cost", sol.cost)
    for kind,t,y in obs:
        pred = h0f*math.exp(-kf*t) if kind=="H" else v0f*math.exp(-kf*t/2)
        print(f"  {kind} t={t}: obs={y:.6f} pred={pred:.6f} resid={pred-y:+.6f}")

# Half-code tolerance: each code true in [c-0.5,c+0.5] clipped to [1,254]
# density extrema over code boxes (monotonic: H=ln U - ln C; max when U max,C min)
def dens_range(U,C,S=None):
    def box(c): return (max(1,c-0.5), min(254,c+0.5))
    ulo,uhi=box(U); clo,chi=box(C)
    Hlo=math.log(ulo/chi); Hhi=math.log(uhi/clo)
    out={"H":[Hlo,Hhi]}
    if S is not None:
        slo,shi=box(S)
        out["V"]=[math.log(ulo/shi), math.log(uhi/slo)]
    return out
print("\n== tolerance ranges ==")
r0=dens_range(U0,C0,S0); print("t0", {k:[round(x,5) for x in v] for k,v in r0.items()})
rt=dens_range(Ut,Ct,St); print("t2", {k:[round(x,5) for x in v] for k,v in rt.items()})

# Is there a single (H0,V0,k) whose model at t=0 and t=2 lies within tolerance
# of every observed density interval? t=0 model equals H0,V0 exactly -> choose
# H0 in H0 interval, V0 in V0 interval. At t=2 need H0 e^-2k in Ht interval and
# V0 e^-k in Vt interval (since t/2=1).
H0lo,H0hi=r0["H"]; V0lo,V0hi=r0["V"]
Htlo,Hthi=rt["H"]; Vtlo,Vthi=rt["V"]
# k interval from H: Ht/H0 = e^-2k -> k = 0.5 ln(H0/Ht)
# feasibility scan over H0 in [H0lo,H0hi], V0 in [V0lo,V0hi]
ks=set()
for H0c in np.linspace(H0lo,H0hi,2001):
    for Htc in np.linspace(Htlo,Hthi,2001):
        k=0.5*math.log(H0c/Htc)
        if 0.20<=k<=0.55: ks.add(round(k,6))
# V branch: Vt/V0 = e^-k -> k=ln(V0/Vt)
kv=[]
for V0c in np.linspace(V0lo,V0hi,2001):
    for Vtc in np.linspace(Vtlo,Vthi,2001):
        k=math.log(V0c/Vtc)
        if 0.20<=k<=0.55: kv.append(k)
kh=[]
for H0c in np.linspace(H0lo,H0hi,4001):
    for Htc in np.linspace(Htlo,Hthi,4001):
        k=0.5*math.log(H0c/Htc)
        if 0.20<=k<=0.55: kh.append(k)
print("k support from H branch:", min(kh), max(kh))
print("k support from V branch:", min(kv), max(kv))
# overlap?
lo=max(min(kh),min(kv)); hi=min(max(kh),max(kv))
print("joint k overlap:", lo, hi, "feasible:", lo<=hi)

# Use central joint k ~ LS
k=kf; H0=h0f; V0=v0f
print("\n== requirement thresholds with central fit ==")
tV = math.log(V0/0.64)/(k/2)   # V(t)=V0 exp(-kt/2) >= .64 -> t <= ...
tH = math.log(H0/0.25)/k      # H(t) <= .25 -> t >= ...
print(f"V>=0.64 requires t <= {tV:.4f} min")
print(f"H<=0.25 requires t >= {tH:.4f} min")
print("overlap:", tH <= tV)

# Guarantee under uncertainty: worst case over k in joint feasible range and
# parameter uncertainty. For a chosen ORDER time To, actual t in [To-.5, To+.5]
# clipped to [0.5,5]. Guarantee V>=.64 for ALL allowed actual times and ALL
# supported params: V decreases with t and with... V0 uncertain.
# Conservative: smallest V at largest t, smallest V0 (V0lo), largest k (khi).
# Guarantee H<=.25: H decreases with t; worst (largest H) at smallest t,
# largest H0 (H0hi), smallest k (klo).
print("\n== conservative guarantee envelopes ==")
klo, khi = lo, hi
print("using joint k envelope", klo, khi)
# For order To, actual t range
def actual_range(To):
    return (max(0.5, To-0.5), min(5.0, To+0.5))
for To in [0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.28,1.3,1.5,2.0,3.0,3.37,3.5,4.0,4.5,5.0]:
    ta_lo,ta_hi = actual_range(To)
    V_worst = V0lo*math.exp(-khi*ta_hi/2)   # min V
    H_worst = H0hi*math.exp(-klo*ta_lo)    # max H
    print(f"order {To:4.2f} actual [{ta_lo:.2f},{ta_hi:.2f}]  V_min={V_worst:.4f} ({'OK' if V_worst>=0.64 else 'no'})  H_max={H_worst:.4f} ({'OK' if H_worst<=0.25 else 'no'})")
