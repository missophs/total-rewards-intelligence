"""Total Rewards Intelligence — Northbridge Group (fictional demo).
Built for Melissa Weiss's demo portfolio. All data is synthetic.
AI runs locally/deterministically (sklearn/numpy/pandas) — no paid APIs, no LLM keys.
AI recommends; a human always approves. AI never changes anyone's pay.
"""
import numpy as np, pandas as pd, streamlit as st
from data_engine import (build_architecture, generate_employees, compute_metrics,
                         band_for, leveler_suggest, FAMILIES, LOCATIONS)

st.set_page_config(page_title="Total Rewards Intelligence — Northbridge Group", layout="wide")

@st.cache_data
def load():
    df = generate_employees()
    return df, build_architecture(), compute_metrics(df)
df, arch, M = load()
fmt = lambda x: f"${x:,.0f}"

st.title("Total Rewards Intelligence")
st.markdown("**Start here:** Northbridge Group is a made-up company with "
 f"**{M['headcount']:,} employees** in many kinds of work — Operations, Clinical, Manufacturing, Sales, Customer Service and more, not just tech. "
 "This app does in minutes what used to take a pay team weeks: it sets job levels and pay ranges, checks pay for fairness, "
 "checks job offers before they go out, looks ahead to how market pay is moving, and turns it all into a plan that company leaders and the finance chief can act on. "
 "**How the computer help (the AI) helps:** it tidies up and levels jobs, flags problems, makes a best guess at fair pay, splits a limited budget in the smartest order, and writes the first draft of the words — "
 "always from numbers it actually worked out. A person approves every pay decision; the computer never changes anyone's pay on its own.")
with st.expander("Words we use — in plain English (open this any time)"):
    st.markdown(
 "- **Pay band / pay range:** the lowest to the highest pay for a job at a given level. Every job has one, and everyone can see it.\n"
 "- **Pay position (called a compa-ratio):** where someone's pay sits compared with the middle of their pay range. 1.00 means exactly at the middle, 0.90 means 10% below the middle, 1.10 means 10% above it.\n"
 "- **Adjusted pay gap:** the pay gap that is left after we account for job, level, place of work, time in the job, and work performance. It is the gap we cannot explain with those fair reasons.\n"
 "- **Equity (two meanings):** (1) fairness — people paid fairly for the same work; (2) a stock or ownership award — a piece of the company given to an employee on top of salary.\n"
 "- **Vesting:** stock awards are earned a piece at a time over a set number of years. You only keep the pieces you have earned if you leave.\n"
 "- **Fully-loaded cost:** the true total cost of employing people — pay, plus benefits, plus the taxes and other costs the company must pay on top.\n"
 "- **Market drift:** how fast pay in the outside job market is rising. If market pay rises and ours does not, our pay falls behind.\n"
 "- **Regression:** a standard math check that compares like with like — people in the same job, at the same level, in the same place — so a pay gap is not just a mix of different jobs.")

tabs = st.tabs(["1. Overview for Leaders","2. Jobs, Levels & Career Paths","3. Fair Pay & Open Pay Ranges",
 "4. Check a Job Offer","5. Compare Pay & Look Ahead","6. Yearly Pay Raises & the Budget",
 "7. Leader What-If Planner","8. Money View for Finance","9. Ask the Numbers / Manager Helper","10. How the Computer Help Works & the Rules"])

with tabs[0]:
    st.subheader("The headline for leaders: a small pay gap we can fix — and a bigger problem underneath it: who gets promoted")
    c=st.columns(5)
    c[0].metric("People who work here", f"{M['headcount']:,}")
    c[1].metric("Total cost of all pay and benefits", fmt(M["total_labor_cost"]))
    c[2].metric("Pay gap left after accounting for job differences", f"{M['adjusted_gap_pct']:.1f}%")
    c[3].metric("Cost to fix the pay problems", fmt(M["cost_to_fix"]), f"{M['cost_pct_payroll']:.2f}% of all base pay")
    c[4].metric("People paid inside their pay range", f"{M['pct_in_band']:.1f}%")
    st.caption("“Total cost” means the fully-loaded cost — pay plus benefits plus the taxes and other costs the company pays on top of pay.")
    st.write(f"**What we found:** If you just compare the middle man's pay with the middle woman's pay (the raw gap, with nothing accounted for), the gap is {M['raw_gap_pct']:.1f}%. "
             f"Once we account for the kind of job, the level, the place of work, time in the job, and performance, {M['explained_pct']:.1f} points of that gap are explained by people doing different jobs at different levels — "
             f"leaving a gap of **{M['adjusted_gap_pct']:.1f}%** that those fair reasons do not explain. "
             f"Women hold senior jobs (level 6 and above) at {M['promo_female']:.1f}% vs {M['promo_male']:.1f}% for men — so who gets promoted, not just what people are paid, needs a close look. "
             f"{M['below_min_n']} people are paid below the low end of their pay range, and {M['compression_risk_n']} long-serving staff are at risk of being caught up or passed by newer hires paid almost the same (called pay compression).")
    st.markdown("#### Board memo written by the computer from the numbers above (read and edit it before you use it)")
    st.info(f"Recommendation: approve {fmt(M['cost_to_fix'])} ({M['cost_pct_payroll']:.2f}% of all base pay) this cycle to (1) bring {M['below_min_n']} employees up to the low end of their pay range and "
            f"(2) fix the groups marked 'Fix the pay' on the Fair Pay page. For groups marked 'Write down the reason,' write down the fair business reason for the gap. Also look again at who gets overtime "
            f"(men in levels 1–4 earn overtime worth {M['overtime_pct_male']:.1f}% of their base pay vs {M['overtime_pct_female']:.1f}% for women) and at stock awards for senior staff "
            f"(the middle woman's award is {M['equity_gap_pct']:.1f}% below the middle man's), and check the rules for promotion into level 6 and above. Time saved by the computer help: the fairness check, the costing, and this first draft all come straight from the live numbers, not put together by hand.")

with tabs[1]:
    st.subheader("Every job has a level, a pay range, and a written path to the next level")
    fam=st.selectbox("Kind of job (job family)", list(FAMILIES)); lvl=st.slider("Level (1 = entry level, 8 = top executive level)",1,8,3)
    row=arch[(arch.family==fam)&(arch.level==lvl)].iloc[0]
    st.write(f"**{row.title_example} (Level {lvl})** — {row.jd_summary}")
    cc=st.columns(4); cc[0].metric("Low end of the pay range",fmt(row.band_min)); cc[1].metric("Middle of the pay range",fmt(row.band_mid)); cc[2].metric("Top end of the pay range",fmt(row.band_max)); cc[3].metric("Yearly bonus aim (% of base pay)",f"{row.bonus_target_pct}%")
    st.write(f"**Typical stock / ownership award for this level:** {fmt(row.equity_guideline_low)} – {fmt(row.equity_guideline_high)}  |  **The work:** {row.responsibilities}  |  **Decisions this person makes on their own:** {row.decisions_owned}")
    st.write(f"**Skills needed:** {row.skills}"); st.write(f"**Doing this job well looks like:** {row.success_looks_like}")
    if lvl<8:
        nxt=arch[(arch.family==fam)&(arch.level==lvl+1)].iloc[0]
        st.markdown("#### What changes at the next level")
        st.write(f"**Level {lvl}:** {row.responsibilities} **Level {lvl+1}:** {nxt.responsibilities}")
        st.write(f"**To be ready for Level {lvl+1}, a person must show:**"); [st.checkbox(x, key=f"r{i}") for i,x in enumerate(row.readiness_checklist.split("; "))]
        st.write(f"**Ways to build those skills and close the gap:** {row.development_actions}")
    st.markdown("#### Job Leveler — paste in a job description or job title, and get a suggested level with the reasons why")
    st.caption("Time saved: a fast first pass at leveling messy job titles and descriptions. How it works, in plain words: it looks for words that point to the size of the job (like 'manages a team' or 'sets strategy') and shows you which words drove the answer. A person always confirms the level.")
    sample=st.text_area("Job description or title", "Senior specialist who owns a process independently, solves complex problems and coaches junior team members.")
    if st.button("Suggest a level for this job"):
        lv,reasons=leveler_suggest(sample); st.success(f"Suggested level: Level {lv} — because: {'; '.join(reasons)}.")
    st.markdown("#### Cleaning up messy job titles — a demo")
    st.caption("Real company files are full of the same job written many different ways. The computer tidies them into one clean list so pay can be compared fairly.")
    messy=pd.DataFrame({"Job title as written in the file":["Sr. Data Scientist","JR. PRODUCT OWNER ","Director, FP&A","mgr ops","VP People"]})
    messy["Best guess at the kind of job"]=messy["Job title as written in the file"].str.lower().apply(lambda t: "Engineering & Tech" if "data" in t else "Finance & Accounting" if "fp&a" in t else "Human Resources" if "people" in t else "Operations")
    st.dataframe(messy, use_container_width=True)

with tabs[2]:
    st.subheader(f"The pay gap left after accounting for job differences is {M['adjusted_gap_pct']:.1f}% — the problems are in specific kinds of jobs at specific levels, not everywhere")
    st.write(f"Raw gap (nothing accounted for) {M['raw_gap_pct']:.1f}% → the part explained by kind of job, level, place, time in the job, and performance: {M['explained_pct']:.1f} points → **the gap left over, which those fair reasons do not explain: {M['adjusted_gap_pct']:.1f}%** (for women; for non-binary staff: {M['adjusted_gap_nb_pct']:.1f}% — that group is small, so this number is less certain). How we worked it out: a standard math check (called regression) that compares people in the same kind of job, at the same level, in the same place. Gender is used only to check for fairness here — never to set anyone's pay.")
    st.write(f"**Are people paid inside their published pay range?** {M['below_min_n']} people are below the low end, {M['above_max_n']} are above the top end, and {M['pct_in_band']:.1f}% are inside their range.")
    st.write(f"**Pay is more than base salary:** in levels 1–4, overtime adds {M['overtime_pct_male']:.1f}% of base pay for men vs {M['overtime_pct_female']:.1f}% for women. For senior staff (level 6 and above), the middle stock / ownership award is {fmt(M['equity_median_male'])} for men vs {fmt(M['equity_median_female'])} for women — a {M['equity_gap_pct']:.1f}% gap in stock awards.")
    st.markdown("#### Groups that need action — every group where the gap is 5% or more")
    st.caption("What to do — the three labels mean: **Fix the pay** = raise pay to close the gap. **Write down the reason** = there may be a fair reason, but it must be written down and checked. **Explained** = the gap is explained by a fair reason we can already see, such as a big difference in time in the job. The 5% line follows the new European pay-openness rules, which treat a gap of 5% or more in a group as the point where action is needed.")
    tri_show=M["triage"].rename(columns={"family":"Kind of job","level":"Level","n_female":"Women in the group","n_male":"Men in the group","gap_pct":"Pay gap (%)","tenure_diff":"Difference in years in the job (men minus women)","action":"What to do"})
    st.dataframe(tri_show, use_container_width=True)
    st.write(f"Groups needing a look: **{len(M['triage'])}** · Groups where the action is 'Fix the pay': **{int((M['triage'].action=='Adjust').sum()) if len(M['triage']) else 0}**")
    budget=st.slider("Money set aside to fix pay (the fix-pay budget)",0,int(M["cost_to_fix"]*1.5)+1000,int(M["cost_to_fix"]),step=5000)
    st.write(f"Fixing everything costs **{fmt(M['cost_to_fix'])}** ({fmt(M['cost_below_min'])} to bring people up to the low end of their range + {fmt(M['cost_adjust_groups'])} to fix the 'Fix the pay' groups). Your budget of {fmt(budget)} covers **{min(100, budget/M['cost_to_fix']*100 if M['cost_to_fix'] else 100):.0f}%** of the full fix. The order we spend in: people below the low end of their range first (that is the biggest legal and fairness risk), then the 'Fix the pay' groups.")
    st.markdown("#### What we can honestly tell employees (written from the numbers above)")
    st.info(f"Northbridge Group publishes the pay range for every kind of job at every level. Our latest fairness check found a pay gap of {M['adjusted_gap_pct']:.1f}% for like-for-like work (same job, same level, same place) after accounting for fair reasons, {M['pct_in_band']:.0f}% of employees paid inside their published range, and a costed plan ({fmt(M['cost_to_fix'])}) to close the gaps we flagged this cycle. The pay ranges, the level descriptions, and what each promotion takes are open to every employee.")

with tabs[3]:
    st.subheader("Compare the whole pay package, not just salary — and check an offer before it goes out")
    st.caption("The whole pay package (called total rewards) means everything together: base salary, yearly bonus, stock / ownership awards, and benefits such as health cover and retirement saving.")
    def offer(prefix, base_default):
        st.markdown(f"**{prefix}**")
        b=st.number_input(f"{prefix} base salary (per year)", value=base_default, step=1000, key=prefix+"b")
        bo=st.number_input(f"{prefix} yearly bonus aim (% of base salary)", value=10, key=prefix+"bo")
        eq=st.number_input(f"{prefix} stock / ownership award — total over 4 years", value=40000, step=5000, key=prefix+"e")
        ben=st.number_input(f"{prefix} value of benefits per year", value=14000, step=1000, key=prefix+"ben")
        tot=b + b*bo/100 + eq/4 + ben
        return b, tot, eq
    col1,col2=st.columns(2)
    with col1: b1,t1,e1=offer("Offer A",110000)
    with col2: b2,t2,e2=offer("Offer B",100000)
    st.write(f"**Total pay package in year 1 — A: {fmt(t1)} vs B: {fmt(t2)}.** Stock awards are earned a piece at a time over 4 years (called vesting — here, 25% a year, and nothing in the first year, called a 1-year cliff): A pays {fmt(e1/4)} a year once earning starts, B pays {fmt(e2/4)} a year.")
    scen=pd.DataFrame({"What happens to the stock value":["Falls by half (bad case)","Stays as expected (middle case)","Doubles (good case)"],
                       "Offer A — stock award over 4 years":[e1*.5,e1,e1*2],"Offer B — stock award over 4 years":[e2*.5,e2,e2*2]})
    st.dataframe(scen, use_container_width=True); st.caption("These are simple 'what if the stock is worth less or more' examples for this demo — including the effect of the company selling new shares, which makes each existing share worth a smaller slice of the company (called dilution). They are not predictions. Taxes differ from person to person and place to place, so get personal tax advice; this tool shows totals before tax only.")
    st.markdown("#### Offer Checker — the computer checks a planned offer before it goes out")
    of=st.selectbox("Kind of job for the offer", list(FAMILIES), key="of"); ol=st.slider("Level for the offer",1,8,4,key="ol"); oloc=st.selectbox("Place of work for the offer", list(LOCATIONS), key="oloc")
    amt=st.number_input("Planned base salary", value=100000, step=1000)
    mn,mid,mx=band_for(of,ol,oloc); peers=df[(df.family==of)&(df.level==ol)]
    pct=float((peers.base_salary<amt).mean()*100) if len(peers) else 0
    verdict="INSIDE THE PAY RANGE" if mn<=amt<=mx else "BELOW THE PAY RANGE — a fairness and legal risk" if amt<mn else "ABOVE THE PAY RANGE — needs a senior sign-off and could create a fairness problem"
    st.warning(f"**{verdict}.** The pay range for {of} at Level {ol} in {oloc} is {fmt(mn)}–{fmt(mx)} (middle {fmt(mid)}). This offer is higher than {pct:.0f}% of the people who already do that job at that level — in other words, {pct:.0f} out of every 100 of them are paid less than this. Why the computer flagged it: where the offer sits in the range, and how it compares with current staff, are what drive this check. An offer outside the range, or near the very top, can create a brand-new fairness problem, so a person must approve it.")

with tabs[4]:
    st.subheader(f"A simple, honest pay-guessing tool beats the usual rough guess — and it gives a range, not one made-up-exact number")
    st.caption("Comparing our pay with the outside market is called benchmarking. Here a computer program learns the pattern in our own pay (machine learning — it finds what drives pay in our data) and uses it to guess a fair salary for a job.")
    st.write(f"**Our pay-guessing tool (its technical name is a Ridge model — a simple, steady kind of pattern-finder), taught on our own data just now, and never given gender, race, or age to learn from:** on jobs it had not seen before (a held-back test set), its guess was off by about {fmt(M['model_mae'])} on average (technical name for that average miss: MAE). It explains the pattern in pay well — a goodness score of {M['model_r2']:.3f} out of 1.000 (technical name: R-squared; 1.000 would be perfect) — compared with the usual rough guess (just using the middle pay of people in the same job and level), which was off by about {fmt(M['baseline_mae'])} on average. {M['top_drivers']}")
    pf=st.selectbox("Kind of job to price", list(FAMILIES), key="pf"); pl=st.slider("Level to price",1,8,4,key="pl"); ploc=st.selectbox("Place of work", list(LOCATIONS), key="ploc")
    xin=pd.DataFrame([{"family":pf,"level_label":f"L{pl}","location":ploc,"tenure_years":5,"performance":3}])
    pred=float(M["ridge_model"].predict(xin)[0]); lo,hi=pred-1.28*M["model_resid_std"], pred+1.28*M["model_resid_std"]
    st.metric("Best guess at fair pay — and the likely range around it", fmt(pred), f"{fmt(lo)} – {fmt(hi)}")
    st.caption("The range is set so that about 80 out of 100 people in jobs like this are paid inside it. One exact number would pretend we know more than we do.")
    st.markdown("Where people's pay sits compared with the middle of their pay range (pay position — 1.0 = exactly at the middle)")
    st.bar_chart(df.compa_ratio.round(1).value_counts().sort_index())
    drift=st.select_slider("How much outside market pay rises", ["+3%","+5%","+8%"])
    dmult=float(drift.strip("+%"))/100
    fall=int(((df.band_min*(1+dmult))>df.base_salary).sum())
    st.write(f"If pay ranges rise by **{drift}** to keep up with the market and people's pay does not move, **{fall} employees** would drop below the low end of their new range. At risk of being caught up by new hires today: **{M['compression_risk_n']}** long-serving employees are paid below the middle pay position of new starters in the same kind of job at the same level (called pay compression — it is unfair and it pushes good people to leave). How the computer worked this out: it moved every pay range up by the market rise, then checked every single employee again — everyone counted, not a sample.")

with tabs[5]:
    st.subheader("The budget splitter: a limited pot of raise money goes first to the problems that carry the most risk")
    st.caption("The yearly round of pay raises is called the merit cycle ('merit' means raises linked to how well someone works). The order the money is spent in is written down and approved by a person: 1) people paid below the low end of their range, 2) the 'Fix the pay' fairness groups, 3) raises for strong work, with whatever is left.")
    pct=st.slider("Raise budget (% of all base pay)",0.0,6.0,3.0,0.25)
    pool=M["total_base"]*pct/100; need1=M["cost_below_min"]; need2=M["cost_adjust_groups"]
    used1=min(pool,need1); used2=min(max(pool-used1,0),need2); left=max(pool-used1-used2,0)
    st.write(f"Money in the pot: **{fmt(pool)}**. Bringing everyone up to the low end of their range gets {fmt(used1)} of the {fmt(need1)} it needs; the 'Fix the pay' groups get {fmt(used2)} of the {fmt(need2)} they need; **{fmt(left)}** is left for raises for strong work. Fix-it money still missing after this pot: {fmt(max(need1-used1,0)+max(need2-used2,0))}.")
    st.bar_chart(pd.DataFrame({"Money spent":[used1,used2,left]}, index=["People below the low end of their range","Fair-pay fixes","Raises for strong work"]))

with tabs[6]:
    st.subheader("Leader what-if: see what a decision does to people costs and profit before you make it")
    st.caption("Profit here is shown through one simple measure: people costs as a share of the money the company takes in (revenue). If that share rises, less is left over.")
    rev=450_000_000  # stated demo assumption
    merit=st.slider("Average pay raise %",0.0,8.0,3.0,0.5,key="sm"); hires=st.slider("Net new people (hires minus leavers)",-100,300,50,10); freeze=st.checkbox("Freeze pay and hiring at level 6 and above"); drift2=st.slider("How much outside market pay rises %",0.0,8.0,3.0,0.5,key="sd")
    fixnow=st.checkbox("Fix the fair-pay problems now", value=True)
    avg_loaded=M["total_labor_cost"]/M["headcount"]
    new_cost=M["total_labor_cost"]*(1+ (0 if freeze else merit/100)) + hires*avg_loaded + (M["cost_to_fix"] if fixnow else 0)
    st.write(f"Money the company takes in (revenue — a made-up figure for this demo): {fmt(rev)}. New number of people: **{M['headcount']+hires:,}**. New total people cost (pay plus benefits plus employer taxes): **{fmt(new_cost)}** = **{new_cost/rev*100:.1f}% of the money taken in**. Change from today: **{fmt(new_cost-M['total_labor_cost'])}**. If outside market pay rises by {drift2}% and our pay does not keep up, more people drop below their pay range and more are likely to leave (see the Compare Pay page).")

with tabs[7]:
    st.subheader("Money view for finance: the true total cost, cash now vs. stock later, and the stock pool")
    st.caption("This is the view a chief financial officer (CFO) uses. P&L means the company's profit-and-loss account — the official record of money in and money out.")
    st.write(f"On top of every $1 of pay and benefits, this demo assumes the company pays another 32 cents in benefits, payroll taxes, and other employer costs (that extra-cost rate is called the load factor, and 1.32 is a made-up demo figure). True total cost: **{fmt(M['total_labor_cost'])}**, on base pay of {fmt(M['total_base'])}. "
             f"Pay handed over in cash (base pay + bonuses + overtime): {fmt(float(df.total_cash.sum()))}. Pay that is not cash today: the stock awards, worth {fmt(float(df.equity_grant_value.sum()/4))} for each year of the 4 years they are earned over. "
             f"Costs that cannot easily come down: base pay is {float(df.base_salary.sum()/df.total_cash.sum()*100):.0f}% of all cash pay — the rest (bonuses and overtime) can go up or down with the year.")
    bud=df.groupby("cost_center").fully_loaded.sum().reset_index().rename(columns={"fully_loaded":"forecast"})
    bud["budget"]=bud.forecast*np.linspace(0.94,1.06,len(bud)); bud["variance_pct"]=((bud.forecast-bud.budget)/bud.budget*100).round(1)
    bud_show=bud.assign(forecast=bud.forecast.map(fmt), budget=bud.budget.map(fmt)).rename(columns={"cost_center":"Team budget code (cost center)","forecast":"Expected true total cost","budget":"Planned budget","variance_pct":"Difference from plan (%)"})
    st.dataframe(bud_show, use_container_width=True)
    st.caption("A cost center is the budget code a team's costs are charged to. 'Difference from plan' (called a variance) shows how far expected cost sits above or below the planned budget, as a percentage.")
    pool_shares=2_000_000; annual_grant_shares=310_000  # demo assumptions, stated
    st.write(f"**Stock pool (made-up figures for this demo, stated openly):** 2,000,000 shares are set aside for employee stock awards; awards use up about 310,000 shares a year (how fast the pool is used up is called the burn rate) → **about {pool_shares/annual_grant_shares:.1f} years ({pool_shares/annual_grant_shares*12:.0f} months)** of stock left at the current speed. How the computer helps finance: it flags unusual pay and the budget differences in the table above straight from the numbers, instead of someone hunting for them by hand. Run-rate — what a cost works out to over a full year at the current pace — is the basis for the yearly figures on this page.")

with tabs[8]:
    st.subheader("Ask questions and get answers taken only from this app's numbers — every answer shows the numbers it used")
    q=st.selectbox("Question", ["Is our pay fair?","What does it cost to fix?","Where is the biggest risk?","Who falls below band?"])
    answers={"Is our pay fair?":f"Mostly yes, with problems in a few places. The pay gap left after accounting for fair reasons is {M['adjusted_gap_pct']:.1f}%, and {M['pct_in_band']:.1f}% of people are paid inside their pay range. Numbers used: the adjusted pay gap and the share of people inside their range.",
     "What does it cost to fix?":f"{fmt(M['cost_to_fix'])} ({M['cost_pct_payroll']:.2f}% of all base pay): {fmt(M['cost_below_min'])} to bring people up to the low end of their range + {fmt(M['cost_adjust_groups'])} to fix the 'Fix the pay' groups. Numbers used: the worked-out cost of the fixes.",
     "Where is the biggest risk?":f"In who gets promoted into level 6 and above (women {M['promo_female']:.1f}% vs men {M['promo_male']:.1f}%), in who gets overtime, and in stock awards for senior staff ({M['equity_gap_pct']:.1f}% gap between the middle woman's and the middle man's award). Numbers used: promotion, overtime, and stock-award figures.",
     "Who falls below band?":f"{M['below_min_n']} employees are paid below the low end of their pay range today. Numbers used: the count of people outside their range."}
    st.info(answers[q])
    st.markdown("#### Words a manager can use (written for you — a talk track)")
    st.write("“I want to walk you through your pay, your pay range, and what the next level looks like. Your pay range is published, where you sit in it is based on your level, your experience, and how well you are doing, and here is the written path — and the plan to build the skills — for the next level. If anything looks wrong, we will look at it together.”")
    emp=st.selectbox("Pick an employee to see their one-page pay-and-benefits summary", df.employee_id.head(50))
    e=df[df.employee_id==emp].iloc[0]
    st.info(f"{e.employee_id} — {e.family}, {e.level_label}, {e.location}: base pay {fmt(e.base_salary)} (pay range {fmt(e.band_min)}–{fmt(e.band_max)}; pay position {e.compa_ratio:.2f} — that means their pay is {e.compa_ratio:.2f} times the middle of the range, so 1.00 would be exactly at the middle), bonus {fmt(e.bonus)}, overtime {fmt(e.overtime)}, stock / ownership award {fmt(e.equity_grant_value)} (earned a piece at a time over 4 years — called vesting), benefits score {e.benefits_score} out of 100. Whole pay package, one-year view: {fmt(e.total_rewards)}.")

with tabs[9]:
    st.subheader("Computer help you can defend: what it uses, what it never uses, and a person in charge at every step")
    st.write("**Fact sheet about the pay-guessing tool (called a model card):** the facts it is allowed to use are the kind of job, the level, the place of work, time in the job, and work performance. **Never used to set pay:** gender, race or background, and age — those are used only to *check* whether outcomes are fair. Fairness checks run on this data: the like-for-like pay-gap check (a regression — a math check that compares people in the same job, level, and place), sorting groups with a gap of 5% or more into 'Fix the pay / Write down the reason / Explained,' comparing who gets promoted, and comparing overtime and stock awards. The results are the worked-out numbers on the Fair Pay page.")
    st.write("**A person is always in charge (called human-in-the-loop):** the computer suggests, flags problems, and writes first drafts. A person approves every job offer, every pay fix, and every promotion. The computer never changes anyone's pay, never sends a pay summary on its own, and every suggestion it makes is written down in the list below.")
    st.markdown("**Words used on this page — in plain English:** a *model card* is a short fact sheet about a computer tool: what it uses, what it never uses, and how it was checked. *Regression* is a math check that compares like with like. An *audit trail* is a written record of who suggested what, and what was decided, so it can be checked later.")
    st.markdown("**Pay-openness laws — general information only, not legal advice:** New York, California, Colorado, Washington, and Illinois require pay ranges in many job adverts. The European Union's Pay Transparency Directive brings in reporting of gender pay gaps, and a joint, detailed pay review where a gap of 5% or more cannot be explained by fair reasons (starting in stages from 2027). Ask a lawyer to check the current law for every place you employ people.")
    trail=pd.DataFrame([{"What the computer suggests":"Approve the money to fix pay","Numbers behind it":f"Cost to fix {fmt(M['cost_to_fix'])}","Where it stands":"Waiting for a person to approve"},
                        {"What the computer suggests":"Look again at the 'Fix the pay' groups","Numbers behind it":f"{len(M['triage'])} groups with a gap of 5% or more","Where it stands":"Waiting for a person to approve"},
                        {"What the computer suggests":"Check the rules for promotion into level 6 and above","Numbers behind it":f"Women {M['promo_female']:.1f}% vs men {M['promo_male']:.1f}% in level 6+ jobs","Where it stands":"Waiting for a person to approve"}])
    st.dataframe(trail, use_container_width=True)
    st.caption("Where the ideas came from (methods only, rebuilt in our own words, except for the projects marked MIT, which allow re-use): Comp Decoder, Comparator (MIT), Tanzil-Ali-Rizvi pay-equity-audit, jeremyboyd pay_equity, JoeAbad salary-benchmarking (MIT). Every Northbridge number is made up for this demo.")
