"""
P0-2 Part B: eICU external validation of calibrated LightGBM models
Loads frozen calibrated models, builds eICU windows, evaluates
"""
import sys, os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR) if os.path.basename(_SCRIPT_DIR) in ("scripts", "support") else _SCRIPT_DIR
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from paths import DATA_DIR, EICU_DB, MODEL_DIR, PHASE4_P1_RESULTS_NPZ
import duckdb, pandas as pd, numpy as np, time, os, warnings, pickle
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')

EICU_DB = EICU_DB
MODEL_DIR = DATA_DIR
LOG_PATH = f"{MODEL_DIR}/phase4_p0_2_eicu_log.txt"
T0 = time.time()

def log(msg):
    try: print(msg, flush=True)
    except: pass
    with open(LOG_PATH, 'a', encoding='utf-8') as f: f.write(msg + '\n')

log("=" * 70)
log("P0-2B: eICU validation of calibrated LGB")
log("=" * 70)

# Load frozen calibrated models
with open(f"{MODEL_DIR}/lgb_cal_model1.pkl", 'rb') as f:
    d1 = pickle.load(f); m1_l = d1['model']; cal1 = d1['cal']; nm_features = d1['features']
with open(f"{MODEL_DIR}/lgb_cal_model2.pkl", 'rb') as f:
    d2 = pickle.load(f); m2_l = d2['model']; cal2 = d2['cal']; all_features = d2['features']

M_names = ['n_cr_m','hrs_last','cr_span','cr_intvl','meas_dens','long_gap','one_cr',
           'hour_lm','night','wknd','biz_hr']

# Load eICU data
con = duckdb.connect(EICU_DB)
eligible = con.execute("""
    SELECT e.patientunitstayid, e.gender, e.age, e.hospitalid, b.baseline_cr
    FROM eicu_eligible e JOIN eicu_bl b ON e.patientunitstayid = b.patientunitstayid
""").df()
cr_all = con.execute("""
    SELECT patientunitstayid, cr_offset_minutes, valuenum
    FROM cr_eicu WHERE cr_offset_minutes >= 0 AND valuenum > 0 AND valuenum < 100
    ORDER BY patientunitstayid, cr_offset_minutes
""").df()
con.close()

stays_ok = set(cr_all[cr_all['cr_offset_minutes'] <= 1440]['patientunitstayid'])
eligible = eligible[eligible['patientunitstayid'].isin(stays_ok)]
log(f"  Eligible stays: {len(eligible):,}")

pids = cr_all['patientunitstayid'].values
off = cr_all['cr_offset_minutes'].values
val = cr_all['valuenum'].values
uniq_ids, st, cnt = np.unique(pids, return_index=True, return_counts=True)
cd = {}
for i, pid in enumerate(uniq_ids):
    cd[pid] = (off[st[i]:st[i]+cnt[i]], val[st[i]:st[i]+cnt[i]])

# Build windows in chunks to reduce memory
STEP = 360; MAX_LM = 7*24*60
CHUNK = 10000
all_chunks = []
valid_c = 0; skip_kd = 0

log(f"  Building sliding windows (chunks of {CHUNK} stays)...")
for chunk_start in range(0, len(eligible), CHUNK):
    chunk_end = min(chunk_start+CHUNK, len(eligible))
    chunk_wins = []
    for i in range(chunk_start, chunk_end):
        row = eligible.iloc[i]; pid = row.patientunitstayid; bl_cr = row.baseline_cr
        if pid not in cd: continue
        t = 1440; o, v = cd[pid]
        while t <= MAX_LM:
            wm = (o >= t-1440) & (o < t); ciw = v[wm]
            if len(ciw) == 0: t += STEP; continue
            cr_c = v[o<t][-1] if (o<t).any() else ciw[-1]
            cr_rat = cr_c/max(bl_cr,0.1)
            kd = 0
            if cr_rat>=3.0 or cr_c>=4.0: kd=3
            elif cr_rat>=2.0: kd=2
            elif cr_rat>=1.5 or (cr_rat>=1.0 and cr_c-bl_cr>=0.3): kd=1
            fwd_o = o[(o>=t)&(o<t+1440)]; outcome=0
            if len(fwd_o)>0:
                fwd_v = v[(o>=t)&(o<t+1440)]
                outcome = int(((fwd_v/max(bl_cr,0.1)>=2.0)|(fwd_v>=4.0)).any())
            if kd>=2: t+=STEP; skip_kd+=1; continue
            no = len(ciw); c_min=ciw.min(); c_max=ciw.max(); c_mean=ciw.mean()
            if no>=2:
                c_std=ciw.std(); c_first=ciw[0]; c_last=ciw[-1]; o_win=o[wm]
                h_last=max(0,(t-o_win[-1])/60.); span=(o_win[-1]-o_win[0])/60.
                ival=span/(no-1) if no>1 else 24.; dens=no/max(span,1.)
                slope=c_last-c_first
            else:
                c_min=c_max=c_mean=cr_c; c_std=0.; c_first=c_last=cr_c
                h_last=24.; span=0.; ival=24.; dens=0.; slope=0.
            chunk_wins.append([pid,row.gender,row.age,row.hospitalid,bl_cr,cr_c,cr_rat,
                cr_c-bl_cr,kd,outcome,no,h_last,span,ival,c_min,c_max,c_mean,c_std,
                c_first,c_last,0.,slope,dens,0.,t,t/60.])
            valid_c+=1; t+=STEP
    
    cols_w = ['patientunitstayid','gender','age','hospitalid','baseline_cr','cr_current',
              'cr_ratio','cr_delta','kdigo_stage','outcome_kdigo23','n_cr_m','hrs_last',
              'cr_span','cr_intvl','cr_min_obs','cr_max_obs','cr_mean_obs','cr_std_obs',
              'cr_first_obs','cr_last_obs','cr_cluster_ratio','cr_slope','meas_dens','cr_cv',
              'landmark_minutes','landmark_hours']
    df_chunk = pd.DataFrame(chunk_wins, columns=cols_w)
    all_chunks.append(df_chunk)
    log(f"    {chunk_end:,}/{len(eligible):,} ({chunk_end/len(eligible)*100:.0f}%), {valid_c:,} wins, {time.time()-T0:.0f}s")

df_w = pd.concat(all_chunks, ignore_index=True)
del all_chunks
log(f"  Total: {len(df_w):,} windows from {df_w['patientunitstayid'].nunique():,} stays")

# Feature matrix
log("  Building features...")
X_e = pd.DataFrame(index=df_w.index, dtype=np.float32)
for c in all_features:
    if c in df_w.columns:
        X_e[c] = df_w[c].fillna(0).astype(np.float32)
    elif c == 'gender':
        X_e[c] = (df_w['gender'].str.upper()=='FEMALE').astype(np.float32)
    elif c == 'long_gap':
        X_e[c] = (df_w['cr_intvl'].fillna(24)>12).astype(np.float32)
    elif c == 'one_cr':
        X_e[c] = (df_w['n_cr_m'].fillna(0)<=1).astype(np.float32)
    elif c in ['hour_lm','night','biz_hr','wknd']:
        lmh = df_w['landmark_hours']
        if c == 'hour_lm': X_e[c] = (lmh%24).astype(np.float32)
        elif c == 'night': X_e[c] = ((lmh%24>=20)|(lmh%24<8)).astype(np.float32)
        elif c == 'biz_hr': X_e[c] = ((lmh%24>=8)&(lmh%24<18)).astype(np.float32)
        elif c == 'wknd': X_e[c] = 0.0
    elif c == 'kdigo':
        X_e[c] = df_w['kdigo_stage'].fillna(0).astype(np.float32)
    else:
        X_e[c] = 0.0

# Enforce exact column order from frozen model
X_e = X_e[all_features].fillna(0)
y_e_all = df_w['outcome_kdigo23'].values.astype(int)

# 80/20 split
ustays = df_w[['patientunitstayid','hospitalid']].drop_duplicates().sort_values('hospitalid')
ord_s = ustays['patientunitstayid'].values; n_all = len(ord_s)
test_pids = set(ord_s[int(n_all*0.8):])
is_e_te = df_w['patientunitstayid'].isin(test_pids).values
ow = df_w.groupby('patientunitstayid').size().to_dict()
pw_e = 1.0 / df_w['patientunitstayid'].map(ow).values

Xet = X_e.loc[is_e_te]; y_et = y_e_all[is_e_te]; w_et = pw_e[is_e_te]
log(f"  Test: {len(y_et):,} windows  rate={y_et.mean()*100:.2f}%")

# Apply frozen calibrated LGB
Xe1 = Xet[nm_features].values
Xe2 = Xet[all_features].values

# M1
p1_raw = m1_l.predict_proba(Xe1)[:,1]
p1_cal = cal1.predict_proba(p1_raw.reshape(-1,1))[:,1]
bs1 = np.average((y_et-p1_cal)**2, weights=w_et)
auc1 = roc_auc_score(y_et, p1_cal, sample_weight=w_et)

# M2
p2_raw = m2_l.predict_proba(Xe2)[:,1]
p2_cal = cal2.predict_proba(p2_raw.reshape(-1,1))[:,1]
bs2 = np.average((y_et-p2_cal)**2, weights=w_et)
auc2 = roc_auc_score(y_et, p2_cal, sample_weight=w_et)

delta_cal = bs2 - bs1

log(f"\n  eICU dynamic (calibrated LGB):")
log(f"  M1: AUROC={auc1:.4f} BS(w)={bs1:.6f}")
log(f"  M2: AUROC={auc2:.4f} BS(w)={bs2:.6f}")
log(f"  Delta: {delta_cal:+.6f}")

# Bootstrap
t_pids = df_w.loc[is_e_te, 'patientunitstayid'].unique(); n_ps = len(t_pids)
BD_e = np.zeros(1000)
for b in range(1000):
    bs_p = np.random.choice(t_pids, n_ps, replace=True)
    bm = df_w.loc[is_e_te, 'patientunitstayid'].isin(bs_p).values
    yb = y_et[bm]; p1b = p1_cal[bm]; p2b = p2_cal[bm]; wb = w_et[bm]
    BD_e[b] = np.average((yb-p2b)**2, weights=wb) - np.average((yb-p1b)**2, weights=wb)

ci_lo, ci_hi = np.percentile(BD_e, [2.5, 97.5])
pv = 2 * min((BD_e <= 0).mean(), (BD_e >= 0).mean())
log(f"  Bootstrap: mean={BD_e.mean():+.6f} 95%CI=[{ci_lo:+.6f},{ci_hi:+.6f}] P={pv:.4f}")

# Summary
log(f"\n  {'Model':25s} {'BS M1':>10s} {'BS M2':>10s} {'Delta':>10s}")
log(f"  {'-'*55}")
log(f"  {'eICU LGB calibrated':25s} {bs1:10.6f} {bs2:10.6f} {delta_cal:+10.6f}")
log(f"\n  Total time: {(time.time()-T0)/60:.1f}min")
