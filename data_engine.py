"""Pay Equity & Compensation Intelligence - shared data & metrics engine.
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
# Fictional employee names: a broad, mixed set of first and last names.
# Combined and sampled WITHOUT replacement (see generate_employees) so all
# 2,500 employees get a unique name. Names are drawn from a separate random
# stream, so adding them cannot change any pay number.
FIRST_NAMES = ["James","Mary","John","Patricia","Robert","Jennifer","Michael","Linda","William","Elizabeth",
 "David","Barbara","Richard","Susan","Joseph","Jessica","Thomas","Sarah","Charles","Karen","Daniel","Nancy",
 "Matthew","Lisa","Anthony","Betty","Mark","Margaret","Donald","Sandra","Steven","Ashley","Paul","Kimberly",
 "Andrew","Emily","Kevin","Michelle","Brian","Dorothy","George","Amanda","Timothy","Deborah","Ronald","Stephanie",
 "Kenneth","Rebecca","Jason","Laura","Jeffrey","Sharon","Ryan","Cynthia","Jacob","Kathleen","Gary","Amy",
 "Nicholas","Angela","Eric","Shirley","Jonathan","Anna","Stephen","Brenda","Larry","Pamela","Justin","Emma",
 "Scott","Nicole","Brandon","Helen","Benjamin","Samantha","Samuel","Katherine","Raymond","Christine","Gregory","Debra",
 "Frank","Rachel","Alexander","Carolyn","Patrick","Janet","Jack","Maria","Dennis","Olivia","Jerry","Heather",
 "Priya","Arjun","Ananya","Vikram","Deepa","Rohan","Kavita","Aditya","Wei","Fang","Jing","Mei","Lei","Hiroshi",
 "Yuki","Kenji","Aiko","Haruto","Sakura","Ren","Min-jun","Seo-yeon","Ji-woo","Hyun","Fatima","Ahmed","Layla",
 "Omar","Yasmin","Zara","Hassan","Amira","Kofi","Kwame","Abena","Chidi","Ngozi","Amara","Ife","Tunde","Mateo",
 "Lucia","Sofia","Diego","Carmen","Valentina","Santiago","Alejandro","Fernanda","Ivan","Olga","Dmitri","Natasha",
 "Alexei","Katya","Lars","Ingrid","Sven","Astrid","Anders","Freya","Nils","Elin","Pierre","Camille","Jean",
 "Claire","Louis","Chloe","Hans","Greta","Lukas","Jonas","Mia","Finn","Lena"]
LAST_NAMES = ["Smith","Johnson","Williams","Brown","Jones","Garcia","Miller","Davis","Rodriguez","Martinez",
 "Hernandez","Lopez","Gonzalez","Wilson","Anderson","Thomas","Taylor","Moore","Jackson","Martin","Lee","Perez",
 "Thompson","White","Harris","Sanchez","Clark","Ramirez","Lewis","Robinson","Walker","Young","Allen","King",
 "Wright","Scott","Torres","Nguyen","Hill","Flores","Green","Adams","Nelson","Baker","Hall","Rivera","Campbell",
 "Mitchell","Carter","Roberts","Gomez","Phillips","Evans","Turner","Diaz","Parker","Cruz","Edwards","Collins",
 "Reyes","Stewart","Morris","Morales","Murphy","Cook","Rogers","Gutierrez","Ortiz","Morgan","Cooper","Peterson",
 "Bailey","Reed","Kelly","Howard","Ramos","Kim","Cox","Ward","Richardson","Watson","Brooks","Chavez","Wood",
 "Bennett","Gray","Mendoza","Ruiz","Hughes","Price","Alvarez","Castillo","Sanders","Patel","Myers","Long",
 "Ross","Foster","Jimenez","Powell","Jenkins","Perry","Russell","Sullivan","Bell","Coleman","Butler","Henderson",
 "Barnes","Fisher","Vasquez","Simmons","Romero","Jordan","Patterson","Alexander","Reynolds","Hamilton","Graham",
 "Chen","Wang","Liu","Zhang","Yang","Huang","Wu","Zhou","Park","Choi","Kang","Cho","Yoon","Shin","Jang",
 "Tanaka","Suzuki","Takahashi","Watanabe","Yamamoto","Nakamura","Kobayashi","Ito","Kato","Yoshida","Kumar",
 "Singh","Sharma","Verma","Khan","Ali","Ahmed","Hassan","Ibrahim","Mohammed","Okafor","Adeyemi","Nwosu","Osei",
 "Mensah","Boateng","Santos","Silva","Costa","Ferreira","Oliveira","Souza","Lima","Pereira","Fernandez","Herrera",
 "Medina","Castro","Rojas","Delgado","Aguilar","Novak","Kovacs","Horvat","Nagy","Szabo","Toth","Varga","Larsen",
 "Hansen","Pedersen","Lindqvist","Andersson","Karlsson","Nilsson","Johansson","Eriksson","Larsson","Dubois",
 "Moreau","Laurent","Leroy","Simon","Michel","Fischer","Weber","Schneider","Wagner","Becker","Hoffmann","Schmidt",
 "Muller","Rossi","Russo","Greco","Marino","Bianchi","Ferrari","Conti","O'Brien","Walsh","O'Connor","Byrne","Doyle"]
LOAD_FACTOR = 1.32  # fully-loaded cost: pay x 1.32 (about another 32 cents per $1 for benefits, payroll taxes and other employer costs) — the one load used by the CFO page and the Page 2 job-cost line
FAMILIES = {
 "Operations":1.00,"Sales & Business Development":1.08,"Customer Service":0.88,
 "Clinical / Healthcare":1.12,"Manufacturing":0.92,"Finance & Accounting":1.10,
 "Human Resources":0.98,"Engineering & Tech":1.25,"Marketing":1.02,"Admin / Support":0.82}
LOCATIONS = {"New York":1.25,"San Francisco":1.30,"Austin":1.05,"Chicago":1.08,"Denver":1.02,"London":1.15,"Remote US":1.00}

def _cost_center_for(family):
    """Stable budget code per kind of job (CC-100 to CC-900, by the
    family's place in FAMILIES). Deliberately NOT Python's hash():
    that is salted per process, so the codes — and which team reads
    furthest over its planned budget — changed on every restart."""
    try:
        return f"CC-{list(FAMILIES).index(family) % 9 + 1}00"
    except ValueError:
        return "CC-100"
LEVEL_EXPERIENCE = {1:"about 0\u20132 years",2:"about 2\u20134 years",3:"about 4\u20136 years",4:"about 6\u20139 years",
 5:"about 9\u201312 years",6:"about 12\u201315 years",7:"about 15\u201318 years",8:"about 18 or more years"}
LEVEL_MID_BASE = 42000.0
LEVEL_GROWTH = 1.27
# Real job titles, one set of nine steps per kind of job — the titles as
# they would appear in a real company, at the seniority the ladder means:
# Level 4 leads or supervises (never owns a whole team), directors sit
# at 5A/5B, and VP / SVP / EVP at 6 / 7 / 8.
FAMILY_TITLES = {
 "Operations": {"1":"Operations Associate","2":"Operations Coordinator","3":"Senior Operations Specialist",
   "4":"Operations Supervisor","5A":"Director of Operations","5B":"Senior Director of Operations",
   "6":"Vice President of Operations","7":"Senior Vice President of Operations","8":"Executive Vice President of Operations"},
 "Sales & Business Development": {"1":"Sales Associate","2":"Account Coordinator","3":"Senior Account Executive",
   "4":"Sales Supervisor","5A":"Director of Sales","5B":"Senior Director of Sales",
   "6":"Vice President of Sales","7":"Senior Vice President of Sales","8":"Executive Vice President of Sales"},
 "Customer Service": {"1":"Customer Service Representative","2":"Customer Service Specialist","3":"Senior Customer Service Representative",
   "4":"Customer Service Supervisor","5A":"Director of Customer Service","5B":"Senior Director of Customer Service",
   "6":"Vice President of Customer Service","7":"Senior Vice President of Customer Service","8":"Executive Vice President of Customer Service"},
 "Clinical / Healthcare": {"1":"Clinical Associate","2":"Clinical Coordinator","3":"Senior Clinical Specialist",
   "4":"Clinical Supervisor","5A":"Director of Clinical Services","5B":"Senior Director of Clinical Services",
   "6":"Vice President of Clinical Services","7":"Senior Vice President of Clinical Services","8":"Executive Vice President of Clinical Services"},
 "Manufacturing": {"1":"Production Associate","2":"Production Coordinator","3":"Senior Production Specialist",
   "4":"Shift Supervisor","5A":"Director of Manufacturing","5B":"Senior Director of Manufacturing",
   "6":"Vice President of Manufacturing","7":"Senior Vice President of Manufacturing","8":"Executive Vice President of Manufacturing"},
 "Finance & Accounting": {"1":"Accounting Associate","2":"Staff Accountant","3":"Senior Accountant",
   "4":"Accounting Supervisor","5A":"Director of Finance","5B":"Senior Director of Finance",
   "6":"Vice President of Finance","7":"Senior Vice President of Finance","8":"Executive Vice President of Finance"},
 "Human Resources": {"1":"HR Associate","2":"HR Coordinator","3":"Senior HR Generalist",
   "4":"HR Supervisor","5A":"Director of Human Resources","5B":"Senior Director of Human Resources",
   "6":"Vice President of Human Resources","7":"Senior Vice President of Human Resources","8":"Executive Vice President of Human Resources"},
 "Engineering & Tech": {"1":"Associate Software Engineer","2":"Software Engineer","3":"Senior Software Engineer",
   "4":"Lead Software Engineer","5A":"Director of Engineering","5B":"Senior Director of Engineering",
   "6":"Vice President of Engineering","7":"Senior Vice President of Engineering","8":"Executive Vice President of Engineering"},
 "Marketing": {"1":"Marketing Associate","2":"Marketing Coordinator","3":"Senior Marketing Specialist",
   "4":"Marketing Supervisor","5A":"Director of Marketing","5B":"Senior Director of Marketing",
   "6":"Vice President of Marketing","7":"Senior Vice President of Marketing","8":"Executive Vice President of Marketing"},
 "Admin / Support": {"1":"Administrative Assistant","2":"Administrative Coordinator","3":"Senior Administrative Specialist",
   "4":"Administrative Supervisor","5A":"Director of Administration","5B":"Senior Director of Administration",
   "6":"Vice President of Administration","7":"Senior Vice President of Administration","8":"Executive Vice President of Administration"},
}
SKILLS = ["Job know-how","Problem solving","Communication","Working well with everyone the work affects",
          "Leading people","Thinking ahead and planning","Understanding money and budgets","Coaching and growing others"]
RESP = {1:"Works on set tasks with close guidance; escalates problems early.",
 2:"Owns their own tasks and a defined process end to end; works mostly alone day to day; solves known problems independently.",
 3:"Owns complex work; improves processes; coaches junior colleagues; no direct reports as a rule.",
 4:"Leads projects and the work of a few people; may manage 1\u20133 people, or be a senior expert with no direct reports; the first level that leads people \u2014 does not own a whole team.",
 5:"Manages a team and its results; hires, coaches and manages performance \u2014 this is where owning a team starts.",
 6:"Manages managers and a whole function area; sets plans and budgets.",
 7:"Leads a department; sets strategy; partners with senior executives.",
 8:"Executive level: leads across the whole company; sets direction; answerable for results that affect the whole business."}
DECISIONS = {1:"Day-to-day task choices; escalates exceptions.",
 2:"Process steps within guidelines; escalates risks.",
 3:"Approach and tools for own work; puts forward changes.",
 4:"What the project or workstream does first; day-to-day guidance for the few people whose work they lead, and for anyone they manage.",
 5:"Team goals, hiring and performance decisions.",
 6:"Functional plans, budgets and vendor choices.",
 7:"Function strategy, structure and major investments.",
 8:"Business strategy, major budgets and executive trade-offs."}

def band_for(family, level, location="Remote US"):
    mid = LEVEL_MID_BASE * (LEVEL_GROWTH ** (level-1)) * FAMILIES[family] * LOCATIONS[location]
    return round(mid*0.85), round(mid), round(mid*1.15)

RESP_5A = "Manages a team and one function area; hires, coaches and manages performance \u2014 this is where owning a team starts."
RESP_5B = "Manages a larger team, or more than one team or area; looks after a bigger budget; works across departments."
DECISIONS_5B = "Goals, hiring and performance across more than one team or area; a bigger budget; choices that affect other departments."
STEPS = ["1","2","3","4","5A","5B","6","7","8"]
EXP_5B = "about 12\u201315 years"

def _resp_for_step(step):
    if step == "5A": return RESP_5A
    if step == "5B": return RESP_5B
    return RESP[int(step)]

def _decisions_for_step(step):
    if step == "5B": return DECISIONS_5B
    if step == "5A": return DECISIONS[5]
    return DECISIONS[int(step)]

def build_architecture():
    rows=[]
    for fam in FAMILIES:
        for lvl in range(1,9):
            mn,mid,mx = band_for(fam,lvl)  # Remote US reference bands
            bonus = {1:0,2:0,3:0,4:0,5:15,6:20,7:30,8:45}[lvl]  # no bonus before Level 5
            eq_lo = 0 if lvl<6 else int(mid*{6:0.35,7:0.60,8:1.0}[lvl])  # stock starts at Level 6
            eq_hi = 0 if lvl<6 else int(mid*{6:0.65,7:1.10,8:1.80}[lvl])
            variants = ["A","B"] if lvl==5 else [""]
            for var in variants:
                step = f"5{var}" if lvl==5 else str(lvl)
                if lvl==5:
                    resp = RESP_5A if var=="A" else RESP_5B
                    decisions = DECISIONS[5] if var=="A" else DECISIONS_5B
                    exp = LEVEL_EXPERIENCE[5] if var=="A" else EXP_5B
                else:
                    resp = RESP[lvl]
                    decisions = DECISIONS[lvl]
                    exp = LEVEL_EXPERIENCE[lvl]
                title_core = FAMILY_TITLES[fam][step]
                nxt_step = STEPS[STEPS.index(step)+1] if step != "8" else None
                rows.append(dict(family=fam, level=lvl, level_label=f"L{lvl}", step=step, variant=var,
                    title_example=title_core, experience_guide=exp, band_min=mn, band_mid=mid, band_max=mx,
                    bonus_target_pct=bonus, equity_guideline_low=eq_lo, equity_guideline_high=eq_hi,
                    jd_summary=f"{title_core}. {resp}",
                    responsibilities=resp, decisions_owned=decisions,
                    skills="; ".join(f"{s}: {'Learning' if lvl<=2 else 'Proficient' if lvl<=4 else 'Expert' if lvl<=6 else 'Teaches others'}"
                                     for s in SKILLS[: 3+lvl if lvl<5 else 8]),
                    success_looks_like=f"Does work at the full size of Level {step} in {fam}, to a high standard, every time; coaches others where the level calls for it; and shows clear signs of being ready for {'Level '+nxt_step if nxt_step else 'a bigger executive role'}.",
                    next_level_change=(f"At Level {nxt_step}: {_resp_for_step(nxt_step)} Decisions: {_decisions_for_step(nxt_step)}" if nxt_step else "Top of this ladder \u2014 growth from here means a bigger part of the business, not a new level."),
                    readiness_checklist="Has done next-level-sized work, well, over 2 or more review rounds; Real results that can be pointed to, at next-level size; Manager and other leaders agree the person is ready (a fairness check across managers, called calibration); A real business need and an open job at the next level",
                    development_actions="A stretch project at next-level size; A mentor and a senior supporter at the next level; Training aimed at the biggest skill gap; Chances to present work to senior leaders so the work is seen"))
    return pd.DataFrame(rows)

def generate_employees(n=2500, seed=SEED, female_bias=0.030, nonbinary_bias=0.020, load_factor=LOAD_FACTOR):
    rng = np.random.default_rng(seed)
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
        if gender[i]=="Female": pos -= female_bias
        if gender[i]=="Non-binary": pos -= nonbinary_bias
        base = float(np.clip(mid*pos, mid*0.70, mid*1.30))
        bonus_pct = {1:0,2:0,3:0,4:0,5:15,6:20,7:30,8:45}[lv]/100  # bonuses start at Level 5
        bonus = base*bonus_pct*rng.uniform(0.7,1.15)
        overtime = 0.0
        if lv<=4:  # hourly-heavy lower levels: overtime gap (men get more OT)
            overtime = base*rng.uniform(0.01,0.10)*(1.35 if gender[i]=="Male" else 0.75 if gender[i]=="Female" else 0.9)
        eq = 0.0
        if lv>=4:
            guideline_mid = mid*{4:0.15,5:0.30,6:0.50,7:0.85,8:1.40}[lv]
            eq_draw = rng.uniform(0.5,1.3)  # draw kept for every level 4+ so the data stream is unchanged
            # Stock awards start at Level 6 and are not guaranteed: at Level 6+,
            # about 3 in 4 people (draw up to 1.1 of the 0.5-1.3 range) get one.
            if lv>=6 and eq_draw<=1.1:
                eq = guideline_mid*eq_draw*(0.82 if gender[i]=="Female" else 1.0)
        benefits_score = int(np.clip(rng.normal(72,12),30,100))
        rows.append(dict(employee_id=f"NB-{1000+i}", family=fam, level=lv, level_label=f"L{lv}",
            location=loc, gender=gender[i], race_ethnicity=race[i], age_band=age_band[i],
            tenure_years=float(tenure[i]), performance=int(perf[i]), base_salary=round(base),
            bonus=round(bonus), equity_grant_value=round(eq), overtime=round(overtime),
            benefits_score=benefits_score, band_min=mn, band_mid=mid, band_max=mx,
            department=f"{fam} — {loc}", cost_center=_cost_center_for(fam)))
    df=pd.DataFrame(rows)
    # Fictional names, drawn from a SEPARATE random stream (its own seed), so
    # every pay figure above stays bit-identical to the data before names
    # were added. Sampled without replacement: every name is unique.
    name_rng = np.random.default_rng(seed + 1000)
    combos = list(dict.fromkeys(f"{f} {l}" for f in FIRST_NAMES for l in LAST_NAMES))
    picks = name_rng.permutation(len(combos))[:len(df)]
    df.insert(1, "name", [combos[i] for i in picks])
    df["compa_ratio"]=df.base_salary/df.band_mid
    df["in_band"]=(df.base_salary>=df.band_min)&(df.base_salary<=df.band_max)
    df["below_min"]=df.base_salary<df.band_min; df["above_max"]=df.base_salary>df.band_max
    df["total_cash"]=df.base_salary+df.bonus+df.overtime
    df["total_rewards"]=df.total_cash+df.equity_grant_value/4  # 1yr vest slice
    df["fully_loaded"]=df.total_rewards*load_factor  # the load: benefits, payroll taxes, etc.
    return df

def _design(df, cols, extra=None):
    X = pd.get_dummies(df[cols].astype(str), drop_first=True, dtype=float)
    if extra is not None:
        for c in extra: X[c]=df[c].astype(float)
    return X

def _med(s):
    """Median of a possibly-empty series — 0.0 when there is nobody in it,
    so a tiny uploaded file can never turn a metric into NaN."""
    return float(s.median()) if len(s) else 0.0

def _mean(s):
    """Mean of a possibly-empty series — 0.0 when there is nobody in it."""
    return float(s.mean()) if len(s) else 0.0

def _fair_controls(df):
    """The numeric fair reasons held equal in every check: time in the
    job always; performance only when the file actually carries
    performance figures that vary. A company may run a separate merit
    cycle and have new ratings, old ones, or none in the file at all
    (Dec 10 review): with no Performance column the check still runs
    and performance is simply not held equal; with the column, the
    ratings in the file are what's held equal — old ratings are never
    needed and never compared with new ones."""
    extra = ["tenure_years"]
    if "performance" in df.columns:
        _perf = pd.to_numeric(df["performance"], errors="coerce")
        if _perf.notna().any() and _perf.nunique() > 1:
            extra.append("performance")
    return extra

def compute_metrics(df):
    m={}
    m["headcount"]=len(df); m["total_base"]=float(df.base_salary.sum())
    m["total_labor_cost"]=float(df.fully_loaded.sum()); m["pct_in_band"]=float(df.in_band.mean()*100)
    m["below_min_n"]=int(df.below_min.sum()); m["above_max_n"]=int(df.above_max.sum())
    m["median_base_male"]=_med(df[df.gender=="Male"].base_salary)
    m["median_base_female"]=_med(df[df.gender=="Female"].base_salary)
    m["raw_gap_pct"]=float((1-m["median_base_female"]/m["median_base_male"])*100) if m["median_base_male"] and m["median_base_female"] else 0.0
    # Adjusted gap: OLS log pay, controls family/level/location/tenure/performance; gender audit-only here
    X=_design(df,["family","level_label","location"],extra=_fair_controls(df))
    X["is_female"]=(df.gender=="Female").astype(float).values
    X["is_nonbinary"]=(df.gender=="Non-binary").astype(float).values
    y=np.log(df.base_salary.values)
    if len(df)>=2:
        ols=LinearRegression().fit(X,y); m["adjusted_gap_pct"]=float(-ols.coef_[list(X.columns).index("is_female")]*100)
        m["adjusted_gap_nb_pct"]=float(-ols.coef_[list(X.columns).index("is_nonbinary")]*100)
    else:
        # One person cannot show a gap — report none rather than fail.
        m["adjusted_gap_pct"]=0.0; m["adjusted_gap_nb_pct"]=0.0
    # Oaxaca-style: raw minus adjusted = explained share
    m["explained_pct"]=float(m["raw_gap_pct"]-m["adjusted_gap_pct"])
    # Triage by family+level
    tri=[]
    # One grouped pass for every cell's counts and medians — the same
    # figures the per-cell filters produced, without re-scanning the
    # whole frame for each kind of job and level (quarter switches
    # recompute this, so it has to be quick).
    _cell = df.groupby(["family","level","gender"]).agg(
        n=("base_salary","size"), med_pay=("base_salary","median"),
        med_tenure=("tenure_years","median"))
    _cell = {(fam,lv,g): (int(r.n), float(r.med_pay), float(r.med_tenure))
             for (fam,lv,g),r in _cell.iterrows()}
    for fam,lv in sorted({(fam,lv) for fam,lv,_g in _cell}):
        f = _cell.get((fam,lv,"Female")); ml = _cell.get((fam,lv,"Male"))
        if f and ml and f[0]>=8 and ml[0]>=8:
            gap=(1-f[1]/ml[1])*100
            tenure_diff = ml[2]-f[2]
            if gap>=5:
                action="Explained" if tenure_diff>=2.5 else "Justify" if gap<8 and tenure_diff>=1 else "Adjust"
                tri.append(dict(family=fam,level=int(lv),n_female=f[0],n_male=ml[0],gap_pct=round(float(gap),1),tenure_diff=round(float(tenure_diff),1),action=action))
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
        s=df[df.gender==gname]; m[key]=float((s.level>=6).mean()*100) if len(s) else 0.0
    # Overtime gap (share of base, lower levels)
    low=df[df.level<=4]
    m["overtime_pct_male"]=_mean(low[low.gender=="Male"].overtime/low[low.gender=="Male"].base_salary)*100 if (low.gender=="Male").any() else 0.0
    m["overtime_pct_female"]=_mean(low[low.gender=="Female"].overtime/low[low.gender=="Female"].base_salary)*100 if (low.gender=="Female").any() else 0.0
    # Equity grant gap at senior levels
    sen=df[df.level>=6]
    m["equity_median_male"]=_med(sen[sen.gender=="Male"].equity_grant_value)
    m["equity_median_female"]=_med(sen[sen.gender=="Female"].equity_grant_value)
    m["equity_gap_pct"]=float((1-m["equity_median_female"]/m["equity_median_male"])*100) if m["equity_median_male"] else 0
    # Compression risk: tenure>=5 but compa < new-ish tenure<1 median in same family/level
    comp_df = compression_group(df)
    m["compression_risk_n"]=len(comp_df)
    m["compression_median_base"]=float(comp_df.base_salary.median()) if len(comp_df) else 0.0
    m["compression_mean_base"]=float(comp_df.base_salary.mean()) if len(comp_df) else 0.0
    # Level 6+ share of the fully loaded cost, and average loaded cost per
    # person below Level 6 — used by the Leader What-If freeze, so the
    # freeze touches only Level 6+ money, exactly as its label says.
    m["l6plus_cost_share"]=float(df[df.level>=6].fully_loaded.sum()/df.fully_loaded.sum()) if len(df) and df.fully_loaded.sum() else 0.0
    m["avg_loaded_below6"]=float(df[df.level<6].fully_loaded.mean()) if (df.level<6).any() else 0.0
    m["avg_loaded_l6plus"]=float(df[df.level>=6].fully_loaded.mean()) if (df.level>=6).any() else 0.0
    # Stock pool burn, derived from the actual grant data: one year's worth
    # of vesting across all current grants (each grant is counted over the
    # 4 years it is earned).
    m["stock_yearly_dollars"]=float(df.equity_grant_value.sum()/4)
    # Ridge model (NO protected attributes)
    feats=["family","level_label","location"]; num=_fair_controls(df)
    Xall=df[feats+num]; yv=df.base_salary.values
    pre=ColumnTransformer([("cat",OneHotEncoder(handle_unknown="ignore"),feats)],remainder="passthrough")
    pipe=Pipeline([("pre",pre),("model",Ridge(alpha=10.0))])
    if len(df)>=10:
        Xtr,Xte,ytr,yte=train_test_split(Xall,yv,test_size=0.2,random_state=SEED)
    else:
        # Too few people to hold any back: teach and test on everyone, so a
        # tiny file still gets a working pay-guessing tool instead of a crash.
        Xtr,Xte,ytr,yte=Xall,Xall,yv,yv
    pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
    m["model_mae"]=float(mean_absolute_error(yte,pred))
    _r2=float(r2_score(yte,pred)) if len(yte)>=2 else 0.0
    m["model_r2"]=0.0 if np.isnan(_r2) else _r2
    # baseline: peer median by family+level
    med=df.groupby(["family","level_label"]).base_salary.median()
    _med_map = med.to_dict(); _med_all = df.base_salary.median()
    base_pred=np.array([_med_map.get((fam,lv), _med_all)
                        for fam,lv in zip(Xte.family, Xte.level_label)])
    m["baseline_mae"]=float(mean_absolute_error(yte,base_pred))
    resid = ytr - pipe.predict(Xtr); m["model_resid_std"]=float(np.std(resid)); m["ridge_model"]=pipe
    # permutation importance (simple): shuffle level numeric proxy via tenure? use grouped: report coefficients magnitude for levels
    m["top_drivers"]="In plain words, what drives pay most: the level of the job, the kind of job, and where the person works. Time in the job and how well someone works add smaller, fair increases on top. Gender and race are never given to the tool to set pay — they are used only to check outcomes for fairness."
    return m

def leveler_suggest(text):
    t=text.lower(); score=1; reasons=[]
    signals=[("team of|manage a team|hiring|performance of others",5,"it talks about managing a team"),
             ("director",5,"it talks about a director-level job \u2014 leading a team and one function area"),
             ("strategy|function-wide|executive",7,"it talks about setting direction for a whole department or the top team"),
             ("senior|complex|coach|mentor",3,"it talks about senior, hard work and coaching others"),
             ("own a process|independently",2,"it talks about owning a whole process and working on your own"),
             ("vp|vice president",6,"it talks about a vice-president job"),
             ("business-wide|p&l|whole company",8,"it talks about a top executive job covering the whole business")]
    import re
    best=1
    for pat,lvl,why in signals:
        if re.search(pat,t): best=max(best,lvl); reasons.append(why)
    if not reasons: reasons=["only entry-level task words — nothing that points to a bigger job"]
    return best, reasons

# --- Title cleaning: turn a messy title as typed in a company file into a
# clean title, its kind of job (family) and its level. Used by the Page 2 demo.
_ABBR = {"sr":"senior","snr":"senior","spec":"specialist","specialst":"specialist","ops":"operations",
         "mgr":"manager","asst":"assistant","rep":"representative","tech":"technician","admin":"administrative"}
_ROMAN = {"i":1,"ii":2,"iii":3,"iv":4,"v":5}
_FAMILY_WORDS = [("operations","Operations"),("data","Engineering & Tech"),("engineer","Engineering & Tech"),
                 ("software","Engineering & Tech"),("finance","Finance & Accounting"),("fp&a","Finance & Accounting"),
                 ("accounting","Finance & Accounting"),("people","Human Resources"),("human resources","Human Resources"),
                 ("hr","Human Resources"),("sales","Sales & Business Development"),("marketing","Marketing"),
                 ("customer","Customer Service"),("manufacturing","Manufacturing"),("clinical","Clinical / Healthcare"),
                 ("nurse","Clinical / Healthcare"),("administrative","Admin / Support")]

def clean_title(raw):
    """Return (clean job title, kind of job, level number) for a messy title."""
    import re as _re
    t = " " + _re.sub(r"[^a-z0-9& ]", " ", str(raw).lower()).strip() + " "
    t = " " + " ".join(_ABBR.get(w, w) for w in t.split()) + " "
    family = "Operations"
    for word, fam in _FAMILY_WORDS:
        if f" {word} " in t or t.strip().startswith(word):
            family = fam; break
    words = t.split()
    roman = [ _ROMAN[w] for w in words if w in _ROMAN and len(words) > 1 ]
    if "executive vice president" in t or " evp " in t: level = 8
    elif "senior vice president" in t or " svp " in t: level = 7
    elif "vice president" in t or " vp " in t: level = 6
    elif "director" in t: level = 5
    elif "manager" in t: level = 4
    elif "lead" in t or "supervisor" in t: level = 4
    elif "senior" in t: level = 3
    elif roman: level = roman[0]
    elif "associate" in t or "assistant" in t: level = 1
    else: level = 2
    # The clean title is the family's real title for the step the messy
    # title points at — the same titles the ladder and the pickers use.
    if "senior" in t and "director" in t: step = "5B"
    elif "director" in t: step = "5A"
    else: step = str(level)
    return FAMILY_TITLES[family][step], family, level



# ---------------------------------------------------------------------------
# Added for the executive-audit build. Everything below is computed from the
# same employee table and the same fair-reasons controls as the rest of the
# app. Race and gender are used ONLY as lenses to check outcomes — never as
# inputs that set anyone's pay.
# ---------------------------------------------------------------------------

def compression_group(df):
    """The people at risk of pay compression: in the job 5+ years but paid
    below the middle pay position of new starters in the same kind of job at
    the same level. Same rule the headline count has always used."""
    new = df[df.tenure_years<1].groupby(["family","level"]).compa_ratio.agg(["median","size"])
    if not len(new):
        return df.iloc[0:0].copy()
    _keys = pd.MultiIndex.from_frame(df[["family","level"]])
    _med = new["median"].reindex(_keys).to_numpy()
    _n = new["size"].reindex(_keys).fillna(0).to_numpy()
    out = df[(df.tenure_years>=5).to_numpy() & (_n>=3)
             & (df.compa_ratio.to_numpy() < _med)]
    # Same order the grouped build produced: by kind of job and level,
    # original order within each group.
    return out.sort_values(["family","level"], kind="stable")

def gap_summary(df):
    """Just the two headline gaps (starting gap and leftover gap), worked out
    exactly the way compute_metrics does it. Used for the prior-cycle data."""
    med_m=_med(df[df.gender=="Male"].base_salary); med_f=_med(df[df.gender=="Female"].base_salary)
    raw=float((1-med_f/med_m)*100) if med_m and med_f else 0.0
    if len(df)>=2:
        X=_design(df,["family","level_label","location"],extra=_fair_controls(df))
        X["is_female"]=(df.gender=="Female").astype(float).values
        y=np.log(df.base_salary.values)
        ols=LinearRegression().fit(X,y)
        adj=float(-ols.coef_[list(X.columns).index("is_female")]*100)
    else:
        adj=0.0
    return {"raw_gap_pct":raw, "adjusted_gap_pct":adj, "headcount":int(len(df))}

def generate_prior_employees():
    """Last cycle's staff list for the demo: a second made-up dataset (its own
    seed) built the same way as today's, except the unexplained pay bias
    against women was bigger then (5.5% built in, vs 3.0% today). It exists
    only so the app can show whether the gap is getting better or worse."""
    return generate_employees(seed=7, female_bias=0.055, nonbinary_bias=0.040)

RACE_MIN_CELL = 8    # smallest group size for a family+level flag (same as the gender check)
RACE_MIN_GROUP = 30  # smallest group size for a company-wide leftover gap to be shown

RACE_GROUPS = ["White", "Black", "Hispanic/Latino", "Asian", "Other / Multiracial"]

def _race_groups_present(df):
    return [r for r in RACE_GROUPS if r in set(df.race_ethnicity)]

def _race_leftover_vs_whole(df):
    """Leftover gap for every race group in df, measured against the
    WHOLE of df (all staff, or all women / all men when df is that
    population) — White included as one of the groups, never the
    yardstick. The fair-reasons check (kind of job, level, location,
    time in the job, performance held equal) gives each group an
    effect; the whole is the people-weighted average of those
    effects, and a group's figure is how far it sits from that
    average: positive means paid less than the whole, negative means
    paid more, zero means level with the whole. Returns
    {group: leftover_gap_pct} unrounded."""
    groups = _race_groups_present(df)
    if len(df) < 2 or len(groups) < 2:
        return {r: 0.0 for r in groups}
    X = _design(df, ["family", "level_label", "location"],
                extra=_fair_controls(df))
    for r in groups[1:]:
        X[f"race::{r}"] = (df.race_ethnicity == r).astype(float).values
    y = np.log(df.base_salary.values)
    ols = LinearRegression().fit(X, y); cols = list(X.columns)
    effects = {groups[0]: 0.0}
    for r in groups[1:]:
        effects[r] = float(ols.coef_[cols.index(f"race::{r}")])
    _counts = df.race_ethnicity.value_counts().to_dict()
    whole = sum(effects[r] * int(_counts.get(r, 0))
                for r in groups) / len(df)
    return {r: float(-(effects[r] - whole) * 100) for r in groups}

def race_audit(df):
    """The same fairness check as the gender audit, with race/ethnicity as the
    lens instead. Fair reasons held equal: kind of job, level, location,
    time in the job, performance. Every group's figure — White included —
    is measured against the company as a whole (all staff), never against
    one group picked as the yardstick. Returns a dict of DataFrames and
    figures for Page 3."""
    out = {}
    groups = _race_groups_present(df)
    leftover = _race_leftover_vs_whole(df)
    all_med = _med(df.base_salary)
    rows = []
    for r in groups:
        g = df[df.race_ethnicity == r]; med = _med(g.base_salary)
        raw = (1 - med / all_med) * 100 if all_med else 0.0
        rows.append(dict(group=r, n=int(len(g)), median_base=med,
                         raw_gap_pct=round(float(raw), 1),
                         leftover_gap_pct=round(float(leftover.get(r, 0.0)), 1),
                         shown=bool(len(g) >= RACE_MIN_GROUP)))
    out["by_group"] = pd.DataFrame(rows, columns=[
        "group", "n", "median_base", "raw_gap_pct", "leftover_gap_pct", "shown"])
    # Group-by-group flags: same kind of job at the same level, middle pay
    # of the group compared with the middle pay of EVERYONE in that same
    # job and level (the whole cell, White included as one of its groups),
    # flagged where that gap, as shown (one decimal), is 5% or bigger —
    # so the flagged list, the picture and the export always count the
    # same groups — only where the group and the rest of the cell each
    # have at least 8 people.
    flags = []
    _cells = df.groupby(["family", "level"]).base_salary.agg(["median", "size"])
    _subs = df.groupby(["family", "level", "race_ethnicity"]).base_salary.agg(["median", "size"])
    _sub_map = {(fam, lv, r): (float(row["median"]), int(row["size"]))
                for (fam, lv, r), row in _subs.iterrows()}
    for (fam, lv), cell in _cells.iterrows():
        cell_med = float(cell["median"]); cell_n = int(cell["size"])
        for r in groups:
            sub = _sub_map.get((fam, lv, r))
            if sub and sub[1] >= RACE_MIN_CELL and cell_n - sub[1] >= RACE_MIN_CELL:
                gap = (1 - sub[0] / cell_med) * 100
                if round(float(gap), 1) >= 5:
                    flags.append(dict(family=fam, level=int(lv), group=r,
                                      n_group=sub[1], n_everyone=cell_n,
                                      gap_pct=round(float(gap), 1)))
    out["flagged"] = pd.DataFrame(flags) if flags else pd.DataFrame(
        columns=["family", "level", "group", "n_group", "n_everyone", "gap_pct"])
    # Women split by race: each group of women measured against women as
    # a whole, White women included as one of the groups.
    women = df[df.gender == "Female"]
    w_left = _race_leftover_vs_whole(women)
    wrows = []
    for r in _race_groups_present(women):
        n = int((women.race_ethnicity == r).sum())
        wrows.append(dict(group=f"Women — {r}", n=n,
                          leftover_gap_pct=round(float(w_left.get(r, 0.0)), 1),
                          shown=bool(n >= RACE_MIN_GROUP)))
    out["women_by_race"] = pd.DataFrame(wrows, columns=[
        "group", "n", "leftover_gap_pct", "shown"])
    out["min_cell"] = RACE_MIN_CELL; out["min_group"] = RACE_MIN_GROUP
    return out

def build_fix_list(df, M):
    """The person-by-person fix list behind the headline cost to fix: one row
    per person who gets a raise, built with exactly the same rules (and so
    adding up to exactly the same total) as the cost worked out in
    compute_metrics: people below the low end of their range are raised to
    that low end; women in 'Fix the pay' groups are raised by their group's
    gap, never above the top of their range."""
    below_s, adjust_s = fix_components(df, M)
    raises={}
    for eid in set(below_s.index)|set(adjust_s.index):
        amt=float(below_s.get(eid,0.0)+adjust_s.get(eid,0.0))
        if amt>0: raises[eid]=amt
    _who = {}
    for eid, nm, fam, lv, pay in zip(df.employee_id, df.name, df.family,
                                     df.level, df.base_salary):
        _who.setdefault(eid, (nm, fam, lv, pay))
    rows=[]
    for eid,amt in raises.items():
        nm, fam, lv, pay = _who[eid]
        rows.append(dict(name=nm, employee_id=eid, family=fam, level=int(lv),
                         current_pay=float(pay), target_pay=float(pay+amt),
                         raise_needed=round(amt,2)))
    out=pd.DataFrame(rows, columns=["name","employee_id","family","level",
                                    "current_pay","target_pay","raise_needed"])
    if len(out): out=out.sort_values("raise_needed",ascending=False).reset_index(drop=True)
    return out

def fix_components(df, M):
    """The two parts of the fix, per person, as two Series indexed by
    employee_id: (a) the raise to the low end of the range for people below
    it, and (b) the raise for women in 'Fix the pay' groups. Used by the fix
    list and by the merit page, so both always agree."""
    _b = df[df.below_min]
    below={eid: float(bmin-pay) for eid, bmin, pay
           in zip(_b.employee_id, _b.band_min, _b.base_salary)}
    adjust={}
    if len(M["triage"]):
        for _,t in M["triage"][M["triage"].action=="Adjust"].iterrows():
            sub=df[(df.family==t.family)&(df.level==t.level)&(df.gender=="Female")]
            for eid, pay, bmax in zip(sub.employee_id, sub.base_salary, sub.band_max):
                lift=float(min(pay*(t.gap_pct/100), bmax-pay))
                if lift>0: adjust[eid]=adjust.get(eid,0.0)+lift
    return pd.Series(below, dtype=float), pd.Series(adjust, dtype=float)

def race_audit_by_population(df):
    """Leftover pay gap by race group within three populations — all staff,
    women only, and men only — for the Fair Pay page's combined race chart.
    One consistent method for all three views: the identical fair-reasons
    check as race_audit (kind of job, level, location, time in the job,
    performance held equal), run inside the selected population, with every
    group — White included — measured against that population as a whole
    (all staff / women as a whole / men as a whole). The 'All staff' view
    therefore matches race_audit's by_group figures. A group with fewer
    than RACE_MIN_GROUP people in the population is marked shown=False:
    too few people to judge, so no number is quoted."""
    views = [("All staff", df),
             ("Women", df[df.gender == "Female"]),
             ("Men", df[df.gender == "Male"])]
    rows = []
    for view, sub in views:
        leftover = _race_leftover_vs_whole(sub)
        for r in _race_groups_present(sub):
            n = int((sub.race_ethnicity == r).sum())
            rows.append(dict(view=view, group=r, n=n,
                             leftover_gap_pct=round(float(leftover.get(r, 0.0)), 1),
                             shown=bool(n >= RACE_MIN_GROUP)))
    return pd.DataFrame(rows, columns=["view", "group", "n",
                                       "leftover_gap_pct", "shown"])

# Made-up market figures for the demo (Page 5). Real survey data is not free,
# so these are invented factors per kind of job, applied to Northbridge's own
# range middle. They are labeled as made-up wherever they are shown.
MARKET_FACTORS = {"Operations":1.03,"Sales & Business Development":1.06,"Customer Service":0.97,
 "Clinical / Healthcare":1.08,"Manufacturing":1.01,"Finance & Accounting":1.05,
 "Human Resources":0.99,"Engineering & Tech":1.10,"Marketing":1.02,"Admin / Support":0.96}

def market_mid(family, level, location="Remote US"):
    """The demo market middle pay for a job: Northbridge's own range middle
    for that job and place, moved by the made-up market factor for the kind
    of job."""
    _, mid, _ = band_for(family, level, location)
    return mid * MARKET_FACTORS[family]

def keep_up_cost(df, drift_pct):
    """If pay ranges rise by drift_pct to keep up with the market, the base-pay
    cost of bringing everyone back up to at least the new low end of their
    range. Worked out person by person from the real staff list."""
    if drift_pct<=0: return 0.0
    new_min=df.band_min*(1+drift_pct/100)
    return float((new_min-df.base_salary).clip(lower=0).sum())

# ---------------------------------------------------------------------------
# Staff-list input: THE way numbers get into the app. One file in — a staff
# list, one row per person — and everything else is worked out from it.
# The built-in example company is itself just a staff list: the file the
# Overview page offers for download is generated from the example frame by
# example_staff_list() below, and dropping it back in through
# prepare_staff_list() reproduces the example's headline figures exactly,
# because the file carries full precision and its own pay-range columns.
# ---------------------------------------------------------------------------

# The columns of a staff list, in file order. The pay-range columns
# (band_min / band_mid / band_max) and the name / team columns are carried
# by the example file; a real file may leave the range columns out, in
# which case prepare_staff_list builds the ranges itself (see its notes).
STAFF_LIST_COLUMNS = ["employee_id", "name", "family", "level", "location",
                      "base_salary", "bonus", "equity_grant_value", "overtime",
                      "gender", "race_ethnicity", "tenure_years", "performance",
                      "band_min", "band_mid", "band_max",
                      "department", "cost_center"]

# The columns the check cannot run without. Everything else has a stated
# fallback inside prepare_staff_list.
# Performance is NOT required (Dec 10 review): a file with no
# Performance column still runs, with performance simply not held
# equal (see _fair_controls); the frame is marked
# attrs['performance_in_file'] so the page can say so in plain words.
STAFF_LIST_REQUIRED = ["employee_id", "family", "level", "location",
                       "base_salary", "gender", "race_ethnicity",
                       "tenure_years"]

# Friendly header spellings a real file might use, folded onto the engine's
# column names (compared lower-cased, spaces and underscores ignored).
_STAFF_HEADER_ALIASES = {
    "personid": "employee_id", "id": "employee_id", "employeeid": "employee_id",
    "jobfamily": "family", "kindofjob": "family",
    "placeofwork": "location", "place": "location", "worklocation": "location",
    "basepay": "base_salary", "basesalary": "base_salary", "salary": "base_salary",
    "stock": "equity_grant_value", "stockaward": "equity_grant_value",
    "equity": "equity_grant_value",
    "race": "race_ethnicity", "ethnicity": "race_ethnicity",
    "timeinjob": "tenure_years", "tenure": "tenure_years", "years in job": "tenure_years",
    "performancerating": "performance",
    "lowendofrange": "band_min", "rangemin": "band_min",
    "middleofrange": "band_mid", "rangemid": "band_mid",
    "topofrange": "band_max", "rangemax": "band_max",
    "teambudgetcode": "cost_center", "quarter": "quarter",
}
_GENDER_WORDS = {"female": "Female", "f": "Female", "woman": "Female", "women": "Female",
                 "male": "Male", "m": "Male", "man": "Male", "men": "Male",
                 "non-binary": "Non-binary", "nonbinary": "Non-binary", "nb": "Non-binary"}

def example_staff_list(df):
    """The downloadable example staff list: the example frame itself, one
    row per person, in STAFF_LIST_COLUMNS order, at full precision — so
    uploading it back reproduces the example's figures exactly."""
    return df.reindex(columns=STAFF_LIST_COLUMNS).copy()

def with_load_factor(df, load_factor):
    """A copy of a staff frame whose fully-loaded cost column is worked
    out at the given load factor (1 + the employer-cost percentage / 100)
    from the frame's own total-rewards column. The load is ONE company
    setting — the same rate for every person — so re-costing a dataset
    at a different setting is just this column reworked; every loaded
    figure in the app reads from it through compute_metrics."""
    out = df.copy()
    out["fully_loaded"] = out.total_rewards * load_factor
    for k, v in df.attrs.items():
        out.attrs[k] = v
    return out

def prepare_staff_list(raw, load_factor=LOAD_FACTOR):
    """Turn an uploaded staff list (a raw DataFrame, as read from the CSV)
    into a full engine-ready staff frame — the same shape generate_employees
    returns — or explain, in plain words, why the check cannot run on it.

    Returns (frame, None) on success, or (None, message) where the message
    names what is missing or unusable. Nothing here is typed in by hand:
    every derived column is worked out from the file's own rows.

    Pay ranges: if the file carries band_min / band_mid / band_max, those
    are used as they stand. If it does not, the ranges are built by the
    app's own formula, anchored on the file itself: each kind of job's
    Level 1 middle is the middle pay of that kind of job's Level 1 people
    IN THE FILE, the middle grows x1.27 per level, is adjusted by the
    app's place factor for the location (1.00 for a place the app
    does not know), and the range runs from 15% under the middle to 15%
    over it. The returned frame is marked (frame.attrs['bands_from_file'])
    so the page can state plainly which happened."""
    import re as _re
    def _key(c):
        return _re.sub(r"[\s_]+", "", str(c).strip().lower())
    rename = {}
    for c in raw.columns:
        k = _key(c)
        target = _STAFF_HEADER_ALIASES.get(k)
        if target is None and k in {_key(x) for x in STAFF_LIST_COLUMNS}:
            target = next(x for x in STAFF_LIST_COLUMNS if _key(x) == k)
        if target is not None and target not in rename.values():
            rename[c] = target
    d = raw.rename(columns=rename).copy()
    missing = [c for c in STAFF_LIST_REQUIRED if c not in d.columns]
    if missing:
        return None, ("This file is missing columns the check needs: "
                      + ", ".join(missing)
                      + ". The staff list needs one row per person with these columns: "
                      + ", ".join(STAFF_LIST_REQUIRED)
                      + " (the column list on the first page shows the shape). Nothing was loaded.")
    for c in ["bonus", "equity_grant_value", "overtime"]:
        if c not in d.columns:
            d[c] = 0.0
    num_cols = ["level", "base_salary", "bonus", "equity_grant_value", "overtime",
                "tenure_years"]
    for c in num_cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # Performance: optional. Present with usable numbers -> those
    # ratings (the new ones, from the company's own merit cycle) are
    # held equal; a blank rating takes the middle rating in the file
    # so the person stays in the check. Absent, or no usable numbers
    # at all -> performance is not held equal, and the frame says so.
    performance_in_file = False
    if "performance" in d.columns:
        d["performance"] = pd.to_numeric(d["performance"], errors="coerce")
        if d["performance"].notna().any():
            performance_in_file = True
            d["performance"] = d["performance"].fillna(d["performance"].median())
    if not performance_in_file:
        d["performance"] = float("nan")
    # Quarter: optional, deciphered from the file itself (Dec 11 2026:
    # "the app needs to be able to decipher quarters"). Values 1-4 or
    # Q1-Q4, any case, spaces tolerated, normalize to 1-4; blanks and
    # anything else stay blank and the person simply belongs to no
    # quarter. The column never enters any calculation — it only says
    # which quarter's rows a quarterly view reads.
    if "quarter" in d.columns:
        def _quarter_value(v):
            m = _re.match(r"^Q?([1-4])(\.0)?$", str(v).strip().upper())
            return int(m.group(1)) if m else None
        d["quarter"] = pd.Series([_quarter_value(v) for v in d["quarter"]],
                                 index=d.index, dtype=object)
    else:
        d["quarter"] = pd.Series([None] * len(d), index=d.index, dtype=object)
    d = d.dropna(subset=["level", "base_salary", "tenure_years"])
    if not len(d):
        return None, ("That file has the right columns, but no rows the check can use — "
                      "the pay, level and time-in-job columns need to be numbers. Nothing was loaded.")
    d["level"] = d["level"].astype(int).clip(1, 8)
    if performance_in_file:
        d["performance"] = d["performance"].astype(int).clip(1, 5)
    d["level_label"] = "L" + d["level"].astype(str)
    d["gender"] = d["gender"].astype(str).str.strip().map(
        lambda g: _GENDER_WORDS.get(g.lower(), g))
    if "name" not in d.columns:
        d["name"] = d["employee_id"].astype(str)
    bands_from_file = all(c in d.columns for c in ["band_min", "band_mid", "band_max"])
    if bands_from_file:
        for c in ["band_min", "band_mid", "band_max"]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d.dropna(subset=["band_min", "band_mid", "band_max"])
        if not len(d):
            return None, ("That file's pay-range columns (band_min, band_mid, band_max) have no usable numbers in them. "
                          "Either fill them in, or take those three columns out and the app will build the ranges itself. Nothing was loaded.")
    else:
        anchors = {}
        for fam, g in d.groupby("family"):
            l1 = g[g.level == 1]
            anchors[fam] = float((l1 if len(l1) else g).base_salary.median())
        def _band(row):
            mid = anchors[row.family] * (LEVEL_GROWTH ** (int(row.level) - 1)) * LOCATIONS.get(row.location, 1.0)
            return round(mid * 0.85), round(mid), round(mid * 1.15)
        bands = d.apply(_band, axis=1, result_type="expand")
        d["band_min"], d["band_mid"], d["band_max"] = bands[0], bands[1], bands[2]
    if "department" not in d.columns:
        d["department"] = d.family.astype(str) + " \u2014 " + d.location.astype(str)
    if "cost_center" not in d.columns:
        d["cost_center"] = d.family.map(_cost_center_for)
    if "age_band" not in d.columns:
        d["age_band"] = "30-39"
    if "benefits_score" not in d.columns:
        d["benefits_score"] = 72
    d["compa_ratio"] = d.base_salary / d.band_mid
    d["in_band"] = (d.base_salary >= d.band_min) & (d.base_salary <= d.band_max)
    d["below_min"] = d.base_salary < d.band_min
    d["above_max"] = d.base_salary > d.band_max
    d["total_cash"] = d.base_salary + d.bonus + d.overtime
    d["total_rewards"] = d.total_cash + d.equity_grant_value / 4
    d["fully_loaded"] = d.total_rewards * load_factor
    out = d.reset_index(drop=True)
    out.attrs["bands_from_file"] = bands_from_file
    out.attrs["performance_in_file"] = performance_in_file
    out.attrs["quarter_in_file"] = bool(out["quarter"].notna().any())
    return out, None

# Plain readiness lines for the places Northbridge employs people (Page 10).
# A general summary only — not legal advice.
LOCATION_LAWS = [
 ("New York","Yes — state and city rules require the pay range in most job adverts.","Yes — larger employers report pay data to the state.","Ranges in every advert; keep the data ready for reporting."),
 ("San Francisco (California)","Yes — California requires the pay scale in job adverts.","Yes — employers with 100+ staff file a yearly pay data report.","Ranges in every advert; yearly report filed on time."),
 ("Austin (Texas)","No state rule today.","No state rule today.","Follow the rule of the place where the person will work, not where the office is."),
 ("Chicago (Illinois)","Yes — Illinois requires the pay scale and benefits summary in adverts.","Yes — larger employers file pay data with the state.","Ranges and benefits in every advert; keep filings current."),
 ("Denver (Colorado)","Yes — Colorado requires pay and benefits information in adverts.","No separate state report today.","Pay and benefits information in every advert."),
 ("London (United Kingdom)","No general rule requiring ranges in adverts.","Yes — employers with 250+ staff publish a gender pay gap report each year.","Yearly gender pay gap report published on time."),
 ("Remote US","It depends on the state the person lives and works in.","It depends on that state too.","Check the rule for each person's home state before advertising."),
]
