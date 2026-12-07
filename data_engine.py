"""Total Rewards Intelligence - shared data & metrics engine.
All headline numbers are computed here ONCE and reused by every page,
so Overview, Pay Equity, CFO and Board views always agree.
All data is synthetic/fictional. No protected attribute is ever a model input.
"""
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

SEED = 42
FAMILIES = {
 "Operations":1.00,"Sales & Business Development":1.08,"Customer Service":0.88,
 "Clinical / Healthcare":1.12,"Manufacturing":0.92,"Finance & Accounting":1.10,
 "Human Resources":0.98,"Engineering & Tech":1.25,"Marketing":1.02,"Admin / Support":0.82}
LOCATIONS = {"New York":1.25,"San Francisco":1.30,"Austin":1.05,"Chicago":1.08,"Denver":1.02,"London":1.15,"Remote US":1.00}
LEVEL_MID_BASE = 42000.0
LEVEL_GROWTH = 1.27
TITLES = {1:"Associate",2:"Coordinator / Specialist",3:"Senior Specialist",4:"Lead / Supervisor",
          5:"Manager",6:"Senior Manager",7:"Director",8:"VP / Executive"}
SKILLS = ["Job know-how","Problem solving","Communication","Working well with everyone the work affects",
          "Leading people","Thinking ahead and planning","Understanding money and budgets","Coaching and growing others"]
RESP = {1:"Own assigned tasks accurately and on time; escalate problems early.",
 2:"Own a defined process end to end; solve known problems independently.",
 3:"Own complex work; improve processes; coach junior colleagues.",
 4:"Own a stream of work or a small team; decide what comes first; present to leaders.",
 5:"Own a team and its results; hire, coach and manage performance.",
 6:"Own multiple teams / a function area; set plans and budgets.",
 7:"Own a function; set strategy; partner with senior executives.",
 8:"Own a business area; set direction; answerable for results that affect the whole business's money in and money out."}
DECISIONS = {1:"Day-to-day task choices; escalates exceptions.",
 2:"Process steps within guidelines; escalates risks.",
 3:"Approach and tools for own work; recommends changes.",
 4:"What the workstream does first, and how people and money are shared out.",
 5:"Team goals, hiring and performance decisions.",
 6:"Functional plans, budgets and vendor choices.",
 7:"Function strategy, structure and major investments.",
 8:"Business strategy, major budgets and executive trade-offs."}

def band_for(family, level, location="Remote US"):
    mid = LEVEL_MID_BASE * (LEVEL_GROWTH ** (level-1)) * FAMILIES[family] * LOCATIONS[location]
    return round(mid*0.85), round(mid), round(mid*1.15)

def build_architecture():
    rows=[]
    for fam in FAMILIES:
        for lvl in range(1,9):
            mn,mid,mx = band_for(fam,lvl)  # Remote US reference bands
            bonus = {1:0,2:5,3:8,4:10,5:15,6:20,7:30,8:45}[lvl]
            eq_lo = 0 if lvl<4 else int(mid*{4:0.10,5:0.20,6:0.35,7:0.60,8:1.0}[lvl])
            eq_hi = 0 if lvl<4 else int(mid*{4:0.20,5:0.40,6:0.65,7:1.10,8:1.80}[lvl])
            nxt = lvl+1 if lvl<8 else None
            rows.append(dict(family=fam, level=lvl, level_label=f"L{lvl}",
                title_example=f"{TITLES[lvl]} — {fam}", band_min=mn, band_mid=mid, band_max=mx,
                bonus_target_pct=bonus, equity_guideline_low=eq_lo, equity_guideline_high=eq_hi,
                jd_summary=f"{TITLES[lvl]} in {fam} at Northbridge Group. {RESP[lvl]}",
                responsibilities=RESP[lvl], decisions_owned=DECISIONS[lvl],
                skills="; ".join(f"{s}: {'Learning' if lvl<=2 else 'Proficient' if lvl<=4 else 'Expert' if lvl<=6 else 'Teaches others'}"
                                 for s in SKILLS[: 3+lvl if lvl<5 else 8]),
                success_looks_like=f"Does work at the full size of Level {lvl} in {fam}, to a high standard, every time; coaches others where the level calls for it; and shows clear signs of being ready for {'Level '+str(nxt) if nxt else 'a bigger executive role'}.",
                next_level_change=(f"At Level {nxt}: {RESP[nxt]} Decisions: {DECISIONS[nxt]}" if nxt else "Top of this ladder — growth from here means a bigger part of the business, not a new level."),
                readiness_checklist="Has done next-level-sized work, well, over 2 or more review rounds; Real examples and results that can be pointed to, at next-level size; Manager and other leaders agree the person is ready (a fairness check across managers, called calibration); A real business need and an open job at the next level",
                development_actions="A stretch project at next-level size; A mentor and a senior supporter at the next level; Training aimed at the biggest skill gap; Chances to present work to senior leaders so the work is seen"))
    return pd.DataFrame(rows)

def generate_employees(n=2500):
    rng = np.random.default_rng(SEED)
    fams=list(FAMILIES); locs=list(LOCATIONS)
    fam_w=np.array([.14,.11,.12,.13,.12,.08,.06,.10,.06,.08]); fam_w/=fam_w.sum()
    loc_w=np.array([.22,.08,.18,.16,.12,.09,.15])
    gender = rng.choice(["Female","Male","Non-binary"], n, p=[.48,.49,.03])
    # Promotion gap: women / non-binary get lower level distribution
    base_levels = rng.choice(range(1,9), n, p=[.16,.20,.20,.15,.13,.08,.05,.03])
    shift = np.where(gender=="Female", rng.choice([0,-1], n, p=[.78,.22]),
             np.where(gender=="Non-binary", rng.choice([0,-1], n, p=[.80,.20]), rng.choice([0,1,0], n, p=[.45,.10,.45])))
    # the above choice for men is messy; recompute cleanly:
    shift = np.array([ (rng.choice([0,-1],p=[.78,.22]) if g=="Female" else rng.choice([0,-1],p=[.80,.20]) if g=="Non-binary" else rng.choice([0,1],p=[.92,.08])) for g in gender])
    level = np.clip(base_levels+shift,1,8)
    family = rng.choice(fams,n,p=fam_w); location=rng.choice(locs,n,p=loc_w)
    race = rng.choice(["White","Black","Hispanic/Latino","Asian","Other / Multiracial"],n,p=[.55,.13,.16,.12,.04])
    age_band = rng.choice(["20-29","30-39","40-49","50-59","60+"],n,p=[.22,.34,.25,.14,.05])
    tenure = np.round(np.clip(rng.gamma(2.0,2.2,n),0.2,25),1)
    perf = np.clip(np.round(rng.normal(3.4,0.8,n)),1,5).astype(int)
    rows=[]
    for i in range(n):
        fam,lv,loc = family[i], int(level[i]), location[i]
        mn,mid,mx = band_for(fam,lv,loc)
        # pay position: tenure/perf push up within band; gender bias -3%; senior equity etc handled below
        pos = 0.98 + 0.008*tenure[i] + 0.03*(perf[i]-3) + rng.normal(0,0.078)
        if gender[i]=="Female": pos -= 0.030
        if gender[i]=="Non-binary": pos -= 0.020
        base = float(np.clip(mid*pos, mid*0.70, mid*1.30))
        bonus_pct = {1:0,2:5,3:8,4:10,5:15,6:20,7:30,8:45}[lv]/100
        bonus = base*bonus_pct*rng.uniform(0.7,1.15)
        overtime = 0.0
        if lv<=4:  # hourly-heavy lower levels: overtime gap (men get more OT)
            overtime = base*rng.uniform(0.01,0.10)*(1.35 if gender[i]=="Male" else 0.75 if gender[i]=="Female" else 0.9)
        eq = 0.0
        if lv>=4:
            guideline_mid = mid*{4:0.15,5:0.30,6:0.50,7:0.85,8:1.40}[lv]
            eq = guideline_mid*rng.uniform(0.5,1.3)*(0.82 if gender[i]=="Female" and lv>=6 else 1.0)
        benefits_score = int(np.clip(rng.normal(72,12),30,100))
        rows.append(dict(employee_id=f"NB-{1000+i}", family=fam, level=lv, level_label=f"L{lv}",
            location=loc, gender=gender[i], race_ethnicity=race[i], age_band=age_band[i],
            tenure_years=float(tenure[i]), performance=int(perf[i]), base_salary=round(base),
            bonus=round(bonus), equity_grant_value=round(eq), overtime=round(overtime),
            benefits_score=benefits_score, band_min=mn, band_mid=mid, band_max=mx,
            department=f"{fam} — {loc}", cost_center=f"CC-{abs(hash(fam))%9+1}00"))
    df=pd.DataFrame(rows)
    df["compa_ratio"]=df.base_salary/df.band_mid
    df["in_band"]=(df.base_salary>=df.band_min)&(df.base_salary<=df.band_max)
    df["below_min"]=df.base_salary<df.band_min; df["above_max"]=df.base_salary>df.band_max
    df["total_cash"]=df.base_salary+df.bonus+df.overtime
    df["total_rewards"]=df.total_cash+df.equity_grant_value/4  # 1yr vest slice
    df["fully_loaded"]=df.total_rewards*1.32  # demo load: benefits, payroll taxes, etc.
    return df

def _design(df, cols, extra=None):
    X = pd.get_dummies(df[cols].astype(str), drop_first=True, dtype=float)
    if extra is not None:
        for c in extra: X[c]=df[c].astype(float)
    return X

def compute_metrics(df):
    m={}
    m["headcount"]=len(df); m["total_base"]=float(df.base_salary.sum())
    m["total_labor_cost"]=float(df.fully_loaded.sum()); m["pct_in_band"]=float(df.in_band.mean()*100)
    m["below_min_n"]=int(df.below_min.sum()); m["above_max_n"]=int(df.above_max.sum())
    m["raw_gap_pct"]=float((1-df[df.gender=="Female"].base_salary.median()/df[df.gender=="Male"].base_salary.median())*100)
    # Middle (median) base pay by gender — the exact numbers the raw gap above is built from
    m["median_base_male"]=float(df[df.gender=="Male"].base_salary.median())
    m["median_base_female"]=float(df[df.gender=="Female"].base_salary.median())
    # Adjusted gap: OLS log pay, controls family/level/location/tenure/performance; gender audit-only here
    X=_design(df,["family","level_label","location"],extra=["tenure_years","performance"])
    X["is_female"]=(df.gender=="Female").astype(float).values
    X["is_nonbinary"]=(df.gender=="Non-binary").astype(float).values
    y=np.log(df.base_salary.values)
    ols=LinearRegression().fit(X,y); m["adjusted_gap_pct"]=float(-ols.coef_[list(X.columns).index("is_female")]*100)
    m["adjusted_gap_nb_pct"]=float(-ols.coef_[list(X.columns).index("is_nonbinary")]*100)
    # Oaxaca-style: raw minus adjusted = explained share
    m["explained_pct"]=float(m["raw_gap_pct"]-m["adjusted_gap_pct"])
    # Triage by family+level
    tri=[]
    for (fam,lv),g in df.groupby(["family","level"]):
        f=g[g.gender=="Female"]; ml=g[g.gender=="Male"]
        if len(f)>=8 and len(ml)>=8:
            gap=(1-f.base_salary.median()/ml.base_salary.median())*100
            tenure_diff = ml.tenure_years.median()-f.tenure_years.median()
            if gap>=5:
                action="Explained" if tenure_diff>=2.5 else "Justify" if gap<8 and tenure_diff>=1 else "Adjust"
                tri.append(dict(family=fam,level=int(lv),n_female=len(f),n_male=len(ml),gap_pct=round(float(gap),1),tenure_diff=round(float(tenure_diff),1),action=action))
    m["triage"]=pd.DataFrame(tri) if tri else pd.DataFrame(columns=["family","level","n_female","n_male","gap_pct","tenure_diff","action"])
    # Cost to fix: below-min to min + women in Adjust groups raised by group gap (capped at band max)
    cost_below=float((df.loc[df.below_min,"band_min"]-df.loc[df.below_min,"base_salary"]).sum())
    cost_adj=0.0; adj_keys=set()
    if len(m["triage"]):
        for _,r in m["triage"][m["triage"].action=="Adjust"].iterrows():
            adj_keys.add((r.family,r.level))
            sub=df[(df.family==r.family)&(df.level==r.level)&(df.gender=="Female")]
            lift=np.minimum(sub.base_salary*(r.gap_pct/100), sub.band_max-sub.base_salary).clip(lower=0)
            cost_adj+=float(lift.sum())
    m["cost_below_min"]=cost_below; m["cost_adjust_groups"]=cost_adj; m["cost_to_fix"]=cost_below+cost_adj
    m["cost_pct_payroll"]=float(m["cost_to_fix"]/m["total_base"]*100) if m["total_base"] else 0
    # Promotion gap: share at L6+ by gender, and odds ratio approx
    for gname,key in [("Female","promo_female"),("Male","promo_male")]:
        s=df[df.gender==gname]; m[key]=float((s.level>=6).mean()*100)
    # Overtime gap (share of base, lower levels)
    low=df[df.level<=4]
    m["overtime_pct_male"]=float((low[low.gender=="Male"].overtime/low[low.gender=="Male"].base_salary).mean()*100)
    m["overtime_pct_female"]=float((low[low.gender=="Female"].overtime/low[low.gender=="Female"].base_salary).mean()*100)
    # Equity grant gap at senior levels
    sen=df[df.level>=6]
    m["equity_median_male"]=float(sen[sen.gender=="Male"].equity_grant_value.median())
    m["equity_median_female"]=float(sen[sen.gender=="Female"].equity_grant_value.median())
    m["equity_gap_pct"]=float((1-m["equity_median_female"]/m["equity_median_male"])*100) if m["equity_median_male"] else 0
    # Compression risk: tenure>=5 but compa < new-ish tenure<1 median in same family/level
    comp=0
    for _,g in df.groupby(["family","level"]):
        new=g[g.tenure_years<1]; old=g[g.tenure_years>=5]
        if len(new)>=3 and len(old): comp+=int((old.compa_ratio < new.compa_ratio.median()).sum())
    m["compression_risk_n"]=comp
    # Ridge model (NO protected attributes)
    feats=["family","level_label","location"]; num=["tenure_years","performance"]
    Xall=df[feats+num]; yv=df.base_salary.values
    pre=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),feats)],remainder="passthrough")
    pipe=Pipeline([("pre",pre),("model",Ridge(alpha=10.0))])
    Xtr,Xte,ytr,yte=train_test_split(Xall,yv,test_size=0.2,random_state=SEED)
    pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
    m["model_mae"]=float(mean_absolute_error(yte,pred)); m["model_r2"]=float(r2_score(yte,pred))
    # baseline: peer median by family+level
    med=df.groupby(["family","level_label"]).base_salary.median()
    base_pred=Xte.apply(lambda r: med.get((r.family,r.level_label), df.base_salary.median()),axis=1)
    m["baseline_mae"]=float(mean_absolute_error(yte,base_pred))
    resid = ytr - pipe.predict(Xtr); m["model_resid_std"]=float(np.std(resid)); m["ridge_model"]=pipe
    # permutation importance (simple): shuffle level numeric proxy via tenure? use grouped: report coefficients magnitude for levels
    m["top_drivers"]="In plain words, what drives pay most: the level of the job, the kind of job, and where the person works. Time in the job and how well someone works add smaller, fair increases on top. Gender and race are never given to the tool to set pay — they are used only to check outcomes for fairness."
    return m

def leveler_suggest(text):
    t=text.lower(); score=1; reasons=[]
    signals=[("team of|manage a team|hiring|performance of others",5,"it talks about managing a team"),
             ("strategy|director|function-wide|executive",7,"it talks about setting direction for a whole department or the top team"),
             ("senior|complex|coach|mentor",3,"it talks about senior, hard work and coaching others"),
             ("own a process|independently",2,"it talks about owning a whole process and working on your own"),
             ("vp|vice president|business-wide|p&l",8,"it talks about a vice-president-level job covering the whole business")]
    import re
    best=1
    for pat,lvl,why in signals:
        if re.search(pat,t): best=max(best,lvl); reasons.append(why)
    if not reasons: reasons=["only entry-level task words — nothing that points to a bigger job"]
    return best, reasons
