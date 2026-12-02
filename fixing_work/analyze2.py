import math
import numpy as np

def bands(c): return (max(1.0,c-0.5), min(254.0,c+0.5))
def dband(U,C):
    ulo,uhi=bands(U); clo,chi=bands(C)
    return math.log(ulo/chi), math.log(uhi/clo)
def vband(U,S):
    ulo,uhi=bands(U); slo,shi=bands(S)
    return math.log(ulo/shi), math.log(uhi/slo)

# basis bands
H0b=dband(220,99); V0b=vband(220,99)
H2b=dband(206,138); V2b=vband(206,117)
print("H0 band",H0b,"V0 band",V0b)
print("H2 band",H2b,"V2 band",V2b)

# Fine grid over feasible (H0,k): H2 = H0 exp(-2k) in H2b
def h_feasible(H0lo,H0hi,H2lo,H2hi,klo=.20,khi=.55,n=200001):
    H0s=np.linspace(H0lo,H0hi,n)
    # for each H0, k such that H2 in band -> k in [0.5 ln(H0/H2hi), 0.5 ln(H0/H2lo)]
    out=[]
    for h0 in H0s[::200]:
        k_lo=0.5*math.log(h0/H2hi); k_hi=0.5*math.log(h0/H2lo)
        k_lo=max(k_lo,klo); k_hi=min(k_hi,khi)
        if k_lo<=k_hi: out.append((h0,k_lo,k_hi))
    return out
hf=h_feasible(*H0b,*H2b)
kH_lo=min(klo for _,klo,_ in hf); kH_hi=max(khi for _,_,khi in hf)
print("H-feasible k band",kH_lo,kH_hi,"pairs",len(hf))

# V branch: V2 = V0 exp(-k) at t=2 (since kt/2 = k)
def v_feasible(V0lo,V0hi,V2lo,V2hi,klo=.20,khi=.55,step=200):
    out=[]
    for v0 in np.linspace(V0lo,V0hi,200001)[::step]:
        k_lo=math.log(v0/V2hi); k_hi=math.log(v0/V2lo)
        k_lo=max(k_lo,klo); k_hi=min(k_hi,khi)
        if k_lo<=k_hi: out.append((v0,k_lo,k_hi))
    return out
vf=v_feasible(*V0b,*V2b)
kV_lo=min(klo for _,klo,_ in vf); kV_hi=max(khi for _,_,khi in vf)
print("V-feasible k band",kV_lo,kV_hi)
kJ_lo=max(kH_lo,kV_lo); kJ_hi=min(kH_hi,kV_hi)
print("joint k band",kJ_lo,kJ_hi)

# Worst-case H(t) over H-feasible pairs at fixed t: maximize h0 exp(-k t)
def worst_H(t):
    best=-1; bestpair=None
    for h0,kl,kh in hf:
        for k in np.linspace(kl,kh,25):
            if k<kJ_lo or k>kJ_hi: continue
            val=h0*math.exp(-k*t)
            if val>best: best=val; bestpair=(h0,k)
    return best,bestpair
def worst_V(t):  # minimize V0 exp(-k t/2) over V-feasible joint pairs
    worst=9; pair=None
    for v0,kl,kh in vf:
        for k in np.linspace(kl,kh,25):
            if k<kJ_lo or k>kJ_hi: continue
            val=v0*math.exp(-k*t/2)
            if val<worst: worst=val; pair=(v0,k)
    return worst,pair

print("\nOrder evaluation with CORRELATED envelopes:")
for To in [0.5,0.6,0.7,0.8,1.0,1.28,3.5,3.87,4.0,4.1,4.2,4.5]:
    tlo=max(0.5,To-0.5); thi=min(5.0,To+0.5)
    Hmax,hp=worst_H(tlo)
    Vmin,vp=worst_V(thi)
    print(f"To={To:4.2f} win[{tlo:.2f},{thi:.2f}] Hmax@early={Hmax:.4f} {hp} <=.25:{Hmax<=.25} | Vmin@late={Vmin:.4f} {vp} >=.64:{Vmin>=.64}")

# Generator check k=0.345, H0=V0=ln(220/99)
k=0.345; H0=V0=math.log(220/99)
print("\nGenerator model k=.345 H0=V0=ln(220/99):")
for name,(U,C,S,t) in {
  "t0":(220,99,99,0),"t2":(206,138,117,2),
  "ret141":(215,172,141,None),"ret148":(215,172,148,None)}.items():
    if t is not None:
        Cp=U*math.exp(-H0*math.exp(-k*t)/H0) # H(t)=H0 e^-kt -> C=U e^{-H(t)}
        Ht=H0*math.exp(-k*t); Vt=V0*math.exp(-k*t/2)
        Cpred=U*math.exp(-Ht); Spred=U*math.exp(-Vt)
        print(f"{name}: t={t} Cpred={Cpred:.3f}(obs {C}) Spred={Spred:.3f}(obs {S})")
# infer t for return cards per branch with nominal triple
for S in (141,148):
    Hn=math.log(215/172); Vn=math.log(215/S)
    tH=math.log(H0/Hn)/k
    tV=2*math.log(V0/Vn)/k
    print(f"return S={S}: H={Hn:.5f} t_H={tH:.4f} | V={Vn:.5f} t_V={tV:.4f}")
# t interval for correct card under code bands + joint k
Hn_lo,Hn_hi=dband(215,172)
def tH_range():
    ts=[]
    for H0c in np.linspace(H0b[0],H0b[1],400):
        for Hn in np.linspace(Hn_lo,Hn_hi,400):
            for kk in np.linspace(kJ_lo,kJ_hi,50):
                t=math.log(H0c/Hn)/kk
                if 0.5<=t<=5: ts.append(t)
    return min(ts),max(ts)
Vn_lo141,Vn_hi141=vband(215,141)
def tV_range(Vb):
    ts=[]
    for V0c in np.linspace(V0b[0],V0b[1],400):
        for Vn in np.linspace(*Vb,400):
            for kk in np.linspace(kJ_lo,kJ_hi,50):
                t=2*math.log(V0c/Vn)/kk
                if 0.5<=t<=5: ts.append(t)
    return min(ts),max(ts)
print("correct card t_H range",tH_range())
print("correct card t_V range",tV_range(Vn_lo141,Vn_hi141))
Vn_lo148,Vn_hi148=vband(215,148)
print("decoy148 t_V range",tV_range(Vn_lo148,Vn_hi148))
# measured H/V at return with tolerance vs thresholds
print("return141 H band",dband(215,172),"V band",vband(215,141))
print("return148 V band",vband(215,148))
# At recorded actual 3.7, code-space residuals with LS-ish triple
from scipy.optimize import least_squares
obs=[(0,H0),(0,V0),(2,math.log(206/138)),(2,math.log(206/117))]
def resid(p):
    h0,v0,kk=p; r=[]
    for t,y in [(0,H0),(0,V0),(2,math.log(206/138)),(2,math.log(206/117))]:
        pass
    return [h0-H0, v0-V0, h0*math.exp(-kk*2)-math.log(206/138), v0*math.exp(-kk)-math.log(206/117)]
sol=least_squares(resid,[H0,V0,.345],bounds=([.01,.01,.2],[5,5,.55]))
h0f,v0f,kf=sol.x
print("LS triple",h0f,v0f,kf)
for label,U,C,S,t in [("ret141@3.7",215,172,141,3.7),("ret148@3.7",215,172,148,3.7)]:
    Ht=h0f*math.exp(-kf*t); Vt=v0f*math.exp(-kf*t/2)
    Cp=U*math.exp(-Ht); Sp=U*math.exp(-Vt)
    print(label,"Cpred",round(Cp,3),"resid",round(C-Cp,3)," Spred",round(Sp,3),"resid",round(S-Sp,3))

def tV_range2(Vb):
    ts=[]
    for V0c in np.linspace(V0b[0],V0b[1],400):
        for Vn in np.linspace(Vb[0],Vb[1],400):
            for kk in np.linspace(kJ_lo,kJ_hi,50):
                t=2*math.log(V0c/Vn)/kk
                if 0.5<=t<=5: ts.append(t)
    return min(ts),max(ts)
print("correct141 t_V range",tV_range2(vband(215,141)))
print("decoy148 t_V range",tV_range2(vband(215,148)))
