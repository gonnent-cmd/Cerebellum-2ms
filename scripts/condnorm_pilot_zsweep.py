"""z-threshold sweep for condnorm pilot (offline, cached trials).
Reads data/condnorm_pilot_trials_2026-12-29.npz + pilot json calibration
stats; sweeps z_thr for arms B (cross-fit), D (clean cal) and C
(motion+initial-tilt, cross-fit). Question: is there any z where healthy
false-collapse is rescued without missing/late fall detection?
"""
import json, math
import numpy as np
DT=0.002; CAP=0.3
SEG=[(0,2,0),(2,4,.15),(4,6,0),(6,8,-.15),(8,10,0)]
def sim_alpha(mask):
    a,good,traj=CAP,0,np.empty(len(mask))
    for i,d in enumerate(mask):
        if d: a*=math.exp(-2/30); good=0
        else:
            good+=1
            if good>=25: a=min(CAP,a+2/30)
        traj[i]=a
    return traj
def consec3(bad):
    m=np.zeros_like(bad);r=0
    for i,b in enumerate(bad):
        r=r+1 if b else 0; m[i]=r>=3
    return m
def hidx(n,fallen):
    idx=[]
    for t0,t1,vx in SEG:
        if vx==0: continue
        lo,hi=int(t0/DT),min(int(t1/DT),n)
        if fallen: hi=min(hi,n-int(1/DT))
        idx.extend(range(lo,max(lo,hi)))
    return np.array(idx,dtype=int)
z=np.load('data/condnorm_pilot_trials_2026-12-29.npz')
trials={s:(z[f'errs_{s}'],z[f'vx_{s}'],bool(z[f'fallen_{s}'])) for s in range(600,612)}
d=json.load(open('data/condnorm_pilot_consumed_2026-12-29.json'))
def parse_bins(cal):
    return {eval(k)[0]:(v['mu'],v['sigma']) for k,v in cal['bins'].items()}
halves=[(d['arms']['B']['calibration'][0],[s for s in range(600,612) if s%2==1]),
        (d['arms']['B']['calibration'][1],[s for s in range(600,612) if s%2==0])]
def eval_z(get_stats, zthr, cap=None):
    rows=[]
    for s,(errs,vx,fallen) in trials.items():
        stats=get_stats(s)
        thr=np.array([stats[int(v)][0]+zthr*stats[int(v)][1] for v in vx])
        if cap: thr=np.minimum(thr,cap)
        bad=np.isfinite(errs)&(errs>thr)
        traj=sim_alpha(consec3(bad)); h=hidx(len(errs),fallen); a=traj[h]
        below=np.flatnonzero(traj<0.15)
        lead=int((len(errs)-1-below[0])*2) if fallen and len(below) else None
        rows.append((s,fallen,len(h),float((a<0.15).mean()) if len(a) else None,
                     float(np.maximum(CAP-a,0).sum()*DT) if len(a) else None,lead))
    fracs=[r[3] for r in rows if r[3] is not None]
    pooled=sum((r[3] or 0)*r[2] for r in rows)/sum(r[2] for r in rows)
    leads=[r[5] for r in rows if r[5] is not None]
    r607=[r for r in rows if r[0]==607][0]
    return dict(worst=round(max(fracs),4),pooled=round(pooled,4),
      worst_def=round(max(r[4] for r in rows if r[4] is not None),4),
      frac607=round(r607[3],4),leads=leads,
      lt20=sum(1 for x in leads if x<20),gt1200=sum(1 for x in leads if x>1200),
      missed=9-len(leads))
out={}
print("B cross-fit sweep:")
for zt in [2,3,4,5,6,7,8,10,12]:
    r=eval_z(lambda s: parse_bins(halves[0][0] if s in halves[0][1] else halves[1][0]), zt)
    out[f'B_z{zt}']=r; print(zt,r)
print("B cap1.0:")
for zt in [6,8,10,12]:
    r=eval_z(lambda s: parse_bins(halves[0][0] if s in halves[0][1] else halves[1][0]), zt, cap=1.0)
    out[f'Bcap_z{zt}']=r; print(zt,r)
print("D clean sweep:")
dstats=parse_bins(d['arms']['D_clean_cal_608_610']['calibration'][0])
for zt in [4,5,6,7,8,10]:
    r=eval_z(lambda s: dstats, zt); out[f'D_z{zt}']=r; print(zt,r)
json.dump(out,open('data/condnorm_pilot_zsweep_2026-12-29.json','w'),indent=2)

# Arm C sweep (motion + segment-start tilt stratum, cross-fit)
def init_tilt(tilt, n):
    out = np.zeros(n)
    for t0, t1, vx in SEG:
        lo, hi = int(t0/DT), min(int(t1/DT), n)
        if lo < n:
            out[lo:hi] = tilt[lo]
    return out
trialsC = {s: (z[f'errs_{s}'], z[f'vx_{s}'], bool(z[f'fallen_{s}']),
               init_tilt(z[f'tilt_{s}'], len(z[f'errs_{s}'])))
           for s in range(600, 612)}
calC = [d['arms']['C']['calibration'][0], d['arms']['C']['calibration'][1]]
splits = [{eval(k)[0]: v for k, v in c['tilt_splits'].items()} for c in calC]
binsC = [{eval(k): (v['mu'], v['sigma']) for k, v in c['bins'].items()}
         for c in calC]
def evalC(zt, cap=None):
    rows = []
    for s, (errs, vx, fallen, it) in trialsC.items():
        half = 0 if s % 2 == 1 else 1
        thr = np.array([binsC[half][(int(v), int(it[i] > splits[half][int(v)]))][0]
                        + zt * binsC[half][(int(v), int(it[i] > splits[half][int(v)]))][1]
                        for i, v in enumerate(vx)])
        if cap:
            thr = np.minimum(thr, cap)
        bad = np.isfinite(errs) & (errs > thr)
        traj = sim_alpha(consec3(bad))
        h = hidx(len(errs), fallen); a = traj[h]
        below = np.flatnonzero(traj < 0.15)
        lead = int((len(errs)-1-below[0])*2) if fallen and len(below) else None
        rows.append((s, len(h), float((a < 0.15).mean()) if len(a) else None, lead))
    fracs = [r[2] for r in rows if r[2] is not None]
    leads = [r[3] for r in rows if r[3] is not None]
    return dict(worst=round(max(fracs), 4),
                pooled=round(sum((r[2] or 0)*r[1] for r in rows)
                             / sum(r[1] for r in rows), 4),
                frac607=round([r[2] for r in rows if r[0] == 607][0], 4),
                leads=leads, lt20=sum(1 for x in leads if x < 20),
                gt1200=sum(1 for x in leads if x > 1200), missed=9-len(leads))
for zt in [2, 3, 4, 5, 6, 8]:
    r = evalC(zt); out[f'C_z{zt}'] = r; print('C z', zt, r)
json.dump(out, open('data/condnorm_pilot_zsweep_2026-12-29.json', 'w'), indent=2)
