"""Pay Equity & Compensation Intelligence — Northbridge Group (fictional demo).
Built for Melissa Weiss's demo portfolio. All data is synthetic.
AI runs locally/deterministically (sklearn/numpy/pandas) — no paid APIs, no LLM keys.
AI recommends; a human always approves. AI never changes anyone's pay.
"""
import numpy as np, pandas as pd, streamlit as st
from data_engine import (build_architecture, generate_employees, compute_metrics,
                         band_for, leveler_suggest, clean_title, FAMILIES, LOCATIONS, LOAD_FACTOR)

st.set_page_config(page_title="Pay Equity & Compensation Intelligence — Northbridge Group", layout="wide")

@st.cache_data
def load():
    df = generate_employees()
    return df, build_architecture(), compute_metrics(df)
df, arch, M = load()
fmt = lambda x: f"${x:,.0f}"

def stat_card(col, label, value, sub=""):
    """A headline number card: every number sits whole on one line — it is
    never cut off with '...' the way st.metric does, and never broken in the
    middle of a number. A range value (e.g. '$57,581 – $77,903') may wrap
    only between the two amounts, never inside either amount."""
    # Keep each amount unbreakable; allow a break only at the ' – ' between amounts.
    value_html = " – ".join(
        f'<span style="white-space:nowrap;">{part}</span>' for part in str(value).split(" – "))
    sub_html = f'<div style="font-size:0.9rem; line-height:1.3;">{sub}</div>' if sub else ""
    col.markdown(
        f'''<div style="border:1px solid #d9d9d9; border-radius:8px; padding:10px; margin-bottom:8px;">
        <div style="font-size:0.95rem; line-height:1.3; overflow-wrap:break-word;">{label}</div>
        <div style="font-size:clamp(1.1rem, 4.5vw, 1.35rem); font-weight:600; line-height:1.25; white-space:normal;">{value_html}</div>
        {sub_html}</div>''', unsafe_allow_html=True)

st.title("Pay Equity & Compensation Intelligence")
st.markdown("**Start here:** Northbridge Group is a made-up company with "
 f"**{M['headcount']:,} employees** in many kinds of work — Operations, Clinical, Manufacturing, Sales, Customer Service and more, not just tech. "
 "This app does in minutes what used to take a pay team weeks: it sets job levels and pay ranges, checks pay for fairness, "
 "checks job offers before they go out, looks ahead to how market pay is moving, and turns it all into a plan that company leaders and the finance chief can act on. "
 "**How this system helps (the AI):** it tidies up and levels jobs, flags problems, makes a best guess at fair pay, splits a limited budget in the smartest order, and writes the first draft of the words — "
 "always from numbers it actually worked out. A person approves every pay decision; the system never changes anyone's pay on its own.")
with st.expander("Words we use — in plain English (open this any time)"):
    st.markdown(
 "- **Pay band / pay range:** the lowest to the highest pay for a job at a given level. Every job has one, and everyone can see it.\n"
 "- **Pay position (called a compa-ratio):** where someone's pay sits compared with the middle of their pay range. 1.00 means exactly at the middle, 0.90 means 10% below the middle, 1.10 means 10% above it.\n"
 "- **Adjusted pay gap:** the pay gap that is left after we account for job, level, place of work, time in the job, and work performance. It is the gap we cannot explain with those fair reasons.\n"
 "- **Middle pay (called the median):** line up all the pay in a group from lowest to highest — middle pay is the pay in the exact middle of that list. So men's middle pay is the middle amount when all men's pay is lined up that way, and women's middle pay is the same for women. We use the middle, not the average, because a few very high earners pull an average up.\n"
 "- **Equity (two meanings):** (1) fairness — people paid fairly for the same work; (2) a stock or ownership award — a piece of the company given to an employee on top of salary.\n"
 "- **Vesting:** stock awards are earned a piece at a time over a set number of years. You only keep the pieces you have earned if you leave.\n"
 "- **Fully-loaded cost:** the true total cost of employing people — pay, plus benefits, plus the taxes and other costs the company must pay on top.\n"
 "- **Market drift:** how fast pay in the outside job market is rising. If market pay rises and ours does not, our pay falls behind.\n"
 "- **Regression:** a standard math check that compares like with like — people in the same job, at the same level, in the same place — so a pay gap is not just a mix of different jobs.")

tabs = st.tabs(["1. Overview","2. Jobs, Levels & Career Paths","3. Fair Pay & Open Pay Ranges",
 "4. Check a Job Offer","5. Compare Pay & Look Ahead","6. Yearly Pay Raises & the Budget",
 "7. Leader What-If Planner","8. Money View for Finance","9. Ask the Numbers / Manager Helper","10. How This System Works & the Rules"])

with tabs[0]:
    st.subheader("The headline: a small pay gap we can fix — and a bigger problem underneath it: who gets promoted")
    # Two rows (3 cards, then 2) so each card is wide enough for its full
    # number to sit on one line without breaking in the middle.
    c=st.columns(3)
    stat_card(c[0], "People who work here:", f"{M['headcount']:,}")
    stat_card(c[1], "Total cost of all pay and benefits:", fmt(M["total_labor_cost"]))
    stat_card(c[2], "Pay gap left after accounting for job differences:", f"{M['adjusted_gap_pct']:.1f}%")
    c2=st.columns(2)
    stat_card(c2[0], "Cost to fix the pay gap:", fmt(M["cost_to_fix"]), f"({M['cost_pct_payroll']:.2f}% of all pay)")
    stat_card(c2[1], "People paid inside their pay range:", f"{M['pct_in_band']:.1f}%")
    st.write(f"**The five headline numbers are:** {M['headcount']:,} people work here. "
             f"The total cost of all pay and benefits is {fmt(M['total_labor_cost'])}. "
             f"The pay gap left after accounting for job differences is {M['adjusted_gap_pct']:.1f}%. "
             f"The cost to fix the pay gap is {fmt(M['cost_to_fix'])} ({M['cost_pct_payroll']:.2f}% of all pay). "
             f"{M['pct_in_band']:.1f}% of people are paid inside their pay range.")
    st.caption("“Total cost” means the fully-loaded cost — pay plus benefits plus the taxes and other costs the company pays on top of pay.")
    st.write(f"**What we found:** If you just compare men's middle pay with women's middle pay (the starting gap, with nothing accounted for), the gap is {M['raw_gap_pct']:.1f}%. "
             f"'Middle pay' means: line up all the men's pay from lowest to highest — the pay in the exact middle for men is {fmt(M['median_base_male'])}. Line up all the women's pay the same way — the pay in the exact middle for women is {fmt(M['median_base_female'])}. We use the middle, not the average, because a few very high earners pull an average up. "
             f"Once we account for the kind of job, the level, the place of work, time in the job, and performance, {M['explained_pct']:.1f} points of that gap are explained by people doing different jobs at different levels — "
             f"leaving a gap of **{M['adjusted_gap_pct']:.1f}%** that those fair reasons do not explain. "
             f"Women hold senior jobs (level 6 and above) at {M['promo_female']:.1f}% vs {M['promo_male']:.1f}% for men — so who gets promoted, not just what people are paid, needs a close look. "
             f"{M['below_min_n']} people are paid below the low end of their pay range, and {M['compression_risk_n']} long-serving staff are at risk of being caught up or passed by newer hires paid almost the same (called pay compression).")
    st.markdown("#### How we got here — step by step")
    st.markdown(f"Northbridge Group and its {M['headcount']:,} staff are invented — the jobs, levels, places of work, and pay were made up to look like a real company, so no real person's pay is shown.")
    st.markdown(
     f"**Step 1 — First, the simple comparison**\n"
     f"- This compares everybody to everybody.\n"
     f"- It takes nothing else into account.\n"
     f"- Line up all men's base pay from lowest to highest.\n"
     f"- The pay in the exact middle for men is {fmt(M['median_base_male'])}.\n"
     f"- Line up all women's base pay the same way.\n"
     f"- The pay in the exact middle for women is {fmt(M['median_base_female'])}.\n"
     f"- The difference between those two middle amounts is {M['raw_gap_pct']:.1f}%.\n"
     f"- We use the middle, not the average, because a few very high earners pull an average up.")
    st.markdown(
     f"**Step 2 — Then we accounted for fair reasons**\n"
     f"- The system then compares like with like.\n"
     f"- That means the same kind of job and the same level.\n"
     f"- It also means the same place of work.\n"
     f"- It also allows for similar time in the job and similar performance.\n"
     f"- {M['explained_pct']:.1f} of the {M['raw_gap_pct']:.1f} points are explained by those mix differences.\n"
     f"- For example, more men are in higher-paying kinds of jobs, levels, and places.")
    st.markdown(
     f"**Step 3 — What is left is the gap that matters most**\n"
     f"- A gap of {M['adjusted_gap_pct']:.1f}% is left.\n"
     f"- No fair reason we checked explains that {M['adjusted_gap_pct']:.1f}%.\n"
     f"- People in the same job, at the same level, in the same place, with similar time and performance are still paid less.\n"
     f"- This is the gap that matters.\n"
     f"- The fix is priced on this gap.")
    st.markdown(
     f"**Step 4 — Then we checked group by group**\n"
     f"- We measured the gap for every group in the same kind of job at the same level.\n"
     f"- We flagged every group where the gap is 5% or more.\n"
     f"- That flagged {len(M['triage'])} groups.")
    st.markdown(
     "**Step 5 — Each flagged group gets a clear label**\n"
     "- The flagged groups are listed on the Fair Pay page.\n"
     "- Each one is marked 'Fix the pay', 'Write down the reason', or 'Explained'.")
    st.markdown(
     "**Step 6 — We checked the rest of pay the same way**\n"
     "- Who holds the senior jobs (level 6 and above) — the promotion check.\n"
     "- Who gets overtime.\n"
     "- Who gets bonuses.\n"
     "- Who gets stock awards.\n"
     "- Each one was compared like with like.")
    st.markdown("**Reference each page:** every page of this app shows how its own numbers were calculated. Look for the 'How the numbers on this page were worked out' box on each page.")
    st.markdown("#### Board memo — a draft written from the numbers above. Read it and change anything you want before you use it.")
    st.info(f"Recommendation: approve {fmt(M['cost_to_fix'])} ({M['cost_pct_payroll']:.2f}% of all base pay) this cycle to (1) bring {M['below_min_n']} employees up to the low end of their pay range and "
            f"(2) fix the groups marked 'Fix the pay' on the Fair Pay page. For groups marked 'Write down the reason,' write down the fair business reason for the gap. Also look again at who gets overtime "
            f"(men in levels 1–4 earn overtime worth {M['overtime_pct_male']:.1f}% of their base pay vs {M['overtime_pct_female']:.1f}% for women) and at stock awards for senior staff "
            f"(women's middle stock award is {M['equity_gap_pct']:.1f}% below men's middle stock award), and check the rules for promotion into level 6 and above. Time saved by this system: the fairness check, the costing, and this first draft all come straight from the live numbers, not put together by hand.")

with tabs[1]:
    st.subheader("Every job has a level, a pay range, and a written path to the next level")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Start with the middle pay for a level.** Level 1 starts from a set amount, and the middle pay grows by the same step (times 1.27) for each level up to Level 8.\n"
         "2. **Adjust for the kind of job and the place.** Some kinds of work pay more in the outside market, and some places cost more to live in, so the middle pay is raised or lowered by a set percentage for the kind of job and for the place of work. The ranges on this page use one standard place (Remote US) so levels can be compared fairly; a real person's own range uses the place where they work.\n"
         "3. **Build the range around the middle.** The low end is 85% of the middle and the top end is 115% of the middle — the same rule for every job, so no range is made up on its own.\n"
         "4. **Add the level's bonus and stock, where the level is eligible.** Bonuses start at Level 5 — levels 1–4 are not eligible for a bonus. Stock awards start at Level 6, and they are not guaranteed: some people at Level 6 and above get one and some do not. The bonus aim (as a % of base pay) and the stock award range are set by level in one table — higher levels get a bigger share of their pay from bonus and stock.\n"
         "5. **Write the job down.** The description, the decisions the person owns, the skills needed, and what a person must show to be ready for the next level is written for each level, so what a promotion takes is the same standard for everyone.\n"
        )
    fam=st.selectbox("Kind of job (job family)", list(FAMILIES))
    _steps=["1","2","3","4","5A","5B","6","7","8"]
    step=st.select_slider("Level (1 = entry level, 8 = top executive level; Level 5 has two steps: 5A Director, then 5B Senior Director)", options=_steps, value="3")
    st.write("Only Level 5 has two steps: 5A Director and 5B Senior Director. Every other level has one step.")
    row=arch[(arch.family==fam)&(arch["step"]==step)].iloc[0]
    st.write(f"**{row.title_example} (Level {step})** — {row.jd_summary}")
    if step in ("5A","5B"):
        st.write("**Director and Senior Director sit in the same pay range.** Senior Directors usually sit in the top half of the range.")
    st.write(f"**Years of experience (a guide, not a rule):** {row.experience_guide}")
    cc=st.columns(3); stat_card(cc[0], "Low end of the pay range:",fmt(row.band_min)); stat_card(cc[1], "Middle of the pay range:",fmt(row.band_mid)); stat_card(cc[2], "Top end of the pay range:",fmt(row.band_max))
    cc2=st.columns(2)
    stat_card(cc2[0], "Yearly bonus aim (% of base pay):",f"{row.bonus_target_pct}%" if row.bonus_target_pct else "None — starts at Level 5")
    if row.level>=6:
        stat_card(cc2[1], "Typical stock / ownership award for this level:",f"{fmt(row.equity_guideline_low)} – {fmt(row.equity_guideline_high)}","Stock awards are not guaranteed — some people at this level get one and some do not.")
    else:
        stat_card(cc2[1], "Typical stock / ownership award for this level:","None — starts at Level 6")
    if not row.bonus_target_pct or row.level<6:
        st.caption("Bonuses start at Level 5. Stock awards start at Level 6, and are not guaranteed.")
    st.write(f"**The work:** {row.responsibilities}  |  **Decisions this person makes on their own:** {row.decisions_owned}")
    st.markdown("#### What this job really costs the company")
    _bonus_amt = row.band_mid*row.bonus_target_pct/100 if row.bonus_target_pct else 0
    _pay_total = row.band_mid + _bonus_amt
    _load_amt = _pay_total*(LOAD_FACTOR-1)
    _total_cost = _pay_total*LOAD_FACTOR
    st.write(f"**Pay at the middle of the range:** {fmt(row.band_mid)}")
    if row.bonus_target_pct:
        st.write(f"**Bonus aim ({row.bonus_target_pct}% of pay):** {fmt(_bonus_amt)}")
    st.write(f"**Benefits, payroll taxes and other employer costs:** about another 32 cents for every $1 of pay — {fmt(_load_amt)} on this job.")
    st.write(f"**Total cost for this job: {fmt(_total_cost)} a year.** This is an estimate, worked out the same way as the Money View for Finance page: pay (plus the bonus aim, where this level can get one) with about another 32 cents per $1 added for benefits, payroll taxes and other employer costs.")
    st.write(f"**Skills needed:** {row.skills}"); st.write(f"**Doing this job well looks like:** {row.success_looks_like}")
    if step!="8":
        nxt_step=_steps[_steps.index(step)+1]
        nxt=arch[(arch.family==fam)&(arch["step"]==nxt_step)].iloc[0]
        st.markdown("#### What changes at the next level")
        st.write(f"**Level {step}:** {row.responsibilities} **Level {nxt_step}:** {nxt.responsibilities}")
        st.write(f"**Years of experience (a guide, not a rule):** Level {step} is {row.experience_guide}; Level {nxt_step} is {nxt.experience_guide}.")
        st.write(f"**To move up to Level {nxt_step}, a person must show:**")
        for _crit in row.readiness_checklist.split("; "):
            st.markdown(f"- {_crit}")
        st.write(f"**Ways to build those skills and close the gap:** {row.development_actions}")
    st.markdown(f"#### Job titles in {fam}")
    st.write("Every step in this department, with the years of experience that usually go with it and the pay range for the step. These ranges use one standard place (Remote US) so the steps can be compared fairly; a real person's own range uses the place where they work.")
    _step_order_tbl = {s: i for i, s in enumerate(_steps)}
    _fam_table = arch[arch.family==fam].sort_values("step", key=lambda col: col.map(_step_order_tbl))
    titles_table = pd.DataFrame({
        "Step": [f"Level {r.step}" for r in _fam_table.itertuples()],
        "Job title": [r.title_example for r in _fam_table.itertuples()],
        "Years of experience (a guide, not a rule)": [r.experience_guide for r in _fam_table.itertuples()],
        "Pay range (low \u2013 top)": [f"{fmt(r.band_min)} \u2013 {fmt(r.band_max)}" for r in _fam_table.itertuples()]})
    st.dataframe(titles_table, use_container_width=True, hide_index=True)
    st.markdown("#### Job Leveler — pick or type a job title, add the job description, and get a suggested level with the reasons why")
    st.caption("Time saved: a fast first pass at leveling job titles and descriptions. How it works, in plain words: it looks for words that point to the size of the job (like 'manages a team' or 'sets strategy') and shows you which words drove the answer. A person always confirms the level.")
    _step_order = {st_: i for i, st_ in enumerate(["1","2","3","4","5A","5B","6","7","8"])}
    _fam_rows = arch[arch.family==fam].sort_values("step", key=lambda col: col.map(_step_order))
    _title_options = [f"{r.title_example.split(' \u2014 ')[0]} \u2014 Level {r.step}" for r in _fam_rows.itertuples()]
    picked_title = st.selectbox("Job titles in this department", _title_options, key="lvl_title_pick")
    custom_title = st.text_input("Or add your own title", key="lvl_title_custom")
    st.caption("If you type your own title, we use yours.")
    used_title = custom_title.strip() if custom_title and custom_title.strip() else picked_title
    uploaded = st.file_uploader("Upload a job description instead of typing", type=["txt","md"], key="lvl_upload")
    st.caption("Works with plain text files (.txt or .md)")
    pasted = st.text_area("or paste it here", "Senior specialist who owns a process independently, solves complex problems and coaches junior team members.", key="lvl_paste")
    desc_text = pasted
    if uploaded is not None:
        desc_text = uploaded.getvalue().decode("utf-8", errors="ignore")
        st.write(f"**Job description loaded from your file** (the first part of it): {desc_text[:400]}")
    if st.button("Suggest a level for this job"):
        lv,reasons=leveler_suggest(f"{used_title}. {desc_text}"); st.success(f"Suggested level for \u201c{used_title}\u201d: Level {lv} — because: {'; '.join(reasons)}.")
    st.markdown("#### Same job, written many different ways")
    st.write("In a real company's files, one job gets typed in many ways. If the names do not match, the same job looks like different jobs and pay cannot be compared fairly. This system matches them up:")
    _samples = ["SR OPS SPECIALIST","Sr. Ops Spec.","OPERATIONS SPECIALST III","ops specialist (senior)","Snr Specialist - Operations"]
    _cleaned = [clean_title(x) for x in _samples]
    messy=pd.DataFrame({"How it was typed in the file":_samples,
                        "Clean job title":[c[0] for c in _cleaned],
                        "Level":[f"Level {c[2]}" for c in _cleaned]})
    st.dataframe(messy, use_container_width=True)

with tabs[2]:
    st.subheader(f"The pay gap left after accounting for job differences is {M['adjusted_gap_pct']:.1f}% — the problems are in specific kinds of jobs at specific levels, not everywhere")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Compare like with like.** A statistical check (called regression) compares people in the same kind of job, at the same level, in the same place, and accounts for time in the job and work performance. Gender is used only for this fairness check — never to set pay.\n"
         "2. **Split the starting gap.** The starting (raw) gap minus the gap left over after step 1 is the part explained by fair reasons; what is left is the part those reasons do not explain.\n"
         "3. **Check group by group.** Every group with at least 8 women and 8 men in the same kind of job at the same level is measured. A gap of 5% or more is flagged. It is marked 'Explained' if the men in the group have been in the job much longer (2.5 years or more), 'Write down the reason' for a smaller gap with some time difference, and 'Fix the pay' otherwise.\n"
         "4. **Price the fix person by person.** People below the low end of their range are costed up to that low end. Women in 'Fix the pay' groups are costed a raise equal to their group's gap, never above the top of their range. The two costs are added together.\n"
         "5. **Check the rest of pay the same way.** Overtime (levels 1–4), bonuses (level 5 and above — the only levels that can get a bonus), and stock awards (level 6 and above) are each compared between men and women using the middle amount for each group.\n"
        )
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
    st.caption("The whole pay package means everything together: base salary, yearly bonus, stock / ownership awards, and benefits such as health cover and retirement saving.")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Add up the whole package.** For each offer: base salary, plus the yearly bonus aim (% of base salary), plus one quarter of the 4-year stock award, plus the yearly value of benefits. That one total is what the two offers are compared on.\n"
         "2. **Spread the stock over 4 years.** Stock is earned a piece at a time (called vesting): 25% a year, with nothing in the first year (a 1-year cliff). The table then shows the award at half value, at the expected value, and at double, so a bad, middle, and good case can be seen side by side.\n"
         "3. **Check a planned offer against the range.** The Offer Checker looks up the pay range for that kind of job, level, and place of work — built the same way as on the Jobs page.\n"
         "4. **Check it against the people already here.** It works out what share of current staff in the same kind of job at the same level are paid less than the planned offer, so an offer near the very top stands out.\n"
         "5. **Flag it in plain words.** Inside the range, below it (a fairness and legal risk), or above it (needs a senior sign-off). A person must approve any offer outside the range — the system only warns.\n"
        )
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
    st.write(f"**Total pay package in year 1 — A: {fmt(t1)} vs B: {fmt(t2)}.** Stock awards are earned a piece at a time over 4 years (called vesting — here, 25% a year, and nothing in the first year, called a 1-year cliff): A's {fmt(e1)} stock award is worth about {fmt(e1/4)} a year once it starts paying out (after the first-year wait); B's {fmt(e2)} stock award is worth about {fmt(e2/4)} a year once it starts paying out (after the first-year wait).")
    scen=pd.DataFrame({"What happens to the stock value":["Falls by half (bad case)","Stays as expected (middle case)","Doubles (good case)"],
                       "Offer A — stock award over 4 years":[e1*.5,e1,e1*2],"Offer B — stock award over 4 years":[e2*.5,e2,e2*2]})
    st.dataframe(scen, use_container_width=True); st.caption("These are simple 'what if the stock is worth less or more' examples for this demo — including the effect of the company selling new shares, which makes each existing share worth a smaller slice of the company (called dilution). They are not predictions. Taxes differ from person to person and place to place, so get personal tax advice; this tool shows totals before tax only.")
    st.markdown("#### Offer Checker — this system checks a planned offer before it goes out")
    of=st.selectbox("Kind of job for the offer", list(FAMILIES), key="of"); ol=st.slider("Level for the offer",1,8,4,key="ol"); oloc=st.selectbox("Place of work for the offer", list(LOCATIONS), key="oloc")
    amt=st.number_input("Planned base salary", value=100000, step=1000)
    mn,mid,mx=band_for(of,ol,oloc); peers=df[(df.family==of)&(df.level==ol)]
    pct=float((peers.base_salary<amt).mean()*100) if len(peers) else 0
    verdict="INSIDE THE PAY RANGE" if mn<=amt<=mx else "BELOW THE PAY RANGE — a fairness and legal risk" if amt<mn else "ABOVE THE PAY RANGE — needs a senior sign-off and could create a fairness problem"
    st.warning(f"**{verdict}.** The pay range for {of} at Level {ol} in {oloc} is {fmt(mn)}–{fmt(mx)} (middle {fmt(mid)}). This offer is higher than {pct:.0f}% of the people who already do that job at that level — in other words, {pct:.0f} out of every 100 of them are paid less than this. Why this system flagged it: where the offer sits in the range, and how it compares with current staff, are what drive this check. An offer outside the range, or near the very top, can create a brand-new fairness problem, so a person must approve it.")
    # Closing verdict: the check always ends with a clear answer, a safer
    # number when the planned offer is not simply safe, and the next step.
    # Thresholds follow the flag above: outside the range is the hard stop;
    # inside the range, sitting above 75% of current staff or in the top
    # quarter of the range (75% or more of the way from the low end to the
    # top end) is the "near the very top" the flag text warns about.
    range_position = (amt-mn)/(mx-mn) if mx>mn else 0
    if not (mn<=amt<=mx):
        closing_verdict = "Do not offer as it stands"
    elif pct>75 or range_position>=0.75:
        closing_verdict = "Offer with care — a person must approve this and write down why"
    else:
        closing_verdict = "Safe to offer"
    verdict_lines = [f"**Verdict: {closing_verdict}.**"]
    if closing_verdict != "Safe to offer":
        # A safer number from the real data for this job and place: the
        # middle pay of current staff in the same job, level AND place when
        # there are enough of them (5 or more) and that middle sits inside
        # the range; otherwise the middle of the pay range.
        local_peers = peers[peers.location==oloc]
        safer = None; safer_basis = ""
        if len(local_peers)>=5:
            local_mid = float(local_peers.base_salary.median())
            if mn<=local_mid<=mx and ((amt>mx and local_mid<amt) or (amt<mn and local_mid>amt) or (mn<=amt<=mx and local_mid<amt)):
                safer = local_mid; safer_basis = "what the middle current person in this job and place is paid"
        if safer is None:
            safer = float(mid); safer_basis = "the middle of the range"
        verdict_lines.append(f"**A safer offer: about {fmt(safer)}** ({safer_basis}).")
    verdict_lines.append("**Next step:** the hiring manager's leader approves it in writing before the offer goes out, with the reason saved to the decision record on Page 10.")
    _verdict_text = "\n\n".join(verdict_lines)
    if closing_verdict == "Safe to offer":
        st.success(_verdict_text)
    elif closing_verdict == "Do not offer as it stands":
        st.error(_verdict_text)
    else:
        st.warning(_verdict_text)

with tabs[4]:
    st.subheader(f"A simple, honest pay-guessing tool beats the usual rough guess — and it gives a range, not one made-up-exact number")
    st.caption("Comparing our pay with the outside market is called benchmarking. Here the system learns the pattern in our own pay (machine learning — it finds what drives pay in our data) and uses it to guess a fair salary for a job.")
    st.write(f"**Our pay-guessing tool (its technical name is a Ridge model — a simple, steady kind of pattern-finder), taught on our own data just now, and never given gender, race, or age to learn from:** on jobs it had not seen before (a held-back test set), its guess was off by about {fmt(M['model_mae'])} on average (technical name for that average miss: MAE). It explains the pattern in pay well — a goodness score of {M['model_r2']:.3f} out of 1.000 (technical name: R-squared; 1.000 would be perfect) — compared with the usual rough guess (just using the middle pay of people in the same job and level), which was off by about {fmt(M['baseline_mae'])} on average. {M['top_drivers']}")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Teach the pay-guessing tool on most of our own staff.** The tool (a Ridge model — a simple, steady pattern-finder) learns from 80 out of every 100 employees, then is tested on the 20 it has never seen, so the score is honest.\n"
         "2. **Only fair facts are used.** It may use the kind of job, the level, the place of work, time in the job, and work performance. It is never given gender, race, or age — those are used only to check outcomes for fairness.\n"
         "3. **Score the guesses.** We measure how far off the test guesses were, on average (about $7,493 — the average miss), and compare that with the usual rough guess: the middle pay of people in the same kind of job at the same level.\n"
         "4. **Give a range, not one exact number.** The range around a guess is set from how big the tool's past misses were, wide enough that about 80 out of 100 people in jobs like this fall inside it.\n"
         "5. **Look ahead (called market drift).** To look ahead, every pay range is raised by the chosen market rise (+3%, +5%, or +8%) and every employee is checked again — the count shown is everyone who would then fall below the low end of their new range.\n"
        )
    pf=st.selectbox("Kind of job to price", list(FAMILIES), key="pf"); pl=st.slider("Level to price",1,8,4,key="pl"); ploc=st.selectbox("Place of work", list(LOCATIONS), key="ploc")
    xin=pd.DataFrame([{"family":pf,"level_label":f"L{pl}","location":ploc,"tenure_years":5,"performance":3}])
    pred=float(M["ridge_model"].predict(xin)[0]); lo,hi=pred-1.28*M["model_resid_std"], pred+1.28*M["model_resid_std"]
    _pc=st.columns(1); stat_card(_pc[0], "Best guess at fair pay:", fmt(pred), f"The likely range around it is {fmt(lo)} – {fmt(hi)} (about 80 out of 100 people in jobs like this are paid inside a range like this).")
    st.caption("The range is set so that about 80 out of 100 people in jobs like this are paid inside it. One exact number would pretend we know more than we do.")
    st.markdown("Where people's pay sits compared with the middle of their pay range (pay position — 1.0 = exactly at the middle)")
    st.bar_chart(df.compa_ratio.round(1).value_counts().sort_index())
    drift=st.select_slider("How much outside market pay rises", ["+3%","+5%","+8%"])
    dmult=float(drift.strip("+%"))/100
    fall=int(((df.band_min*(1+dmult))>df.base_salary).sum())
    st.write(f"If pay ranges rise by **{drift}** to keep up with the market and people's pay does not move, **{fall} employees** would drop below the low end of their new range. At risk of being caught up by new hires today: **{M['compression_risk_n']}** long-serving employees are paid below the middle pay position of new starters in the same kind of job at the same level (called pay compression — it is unfair and it pushes good people to leave). How the system worked this out: it moved every pay range up by the market rise, then checked every single employee again — everyone counted, not a sample.")

with tabs[5]:
    st.subheader("The budget splitter: a limited pot of raise money goes first to the problems that carry the most risk")
    st.caption("The yearly round of pay raises is called the merit cycle ('merit' means raises linked to how well someone works). The order the money is spent in is written down and approved by a person: 1) people paid below the low end of their range, 2) the 'Fix the pay' fairness groups, 3) raises for strong work, with whatever is left.")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Work out the size of the pot.** The budget % you choose is multiplied by all base pay added together — that is the total money available for this year's raises and fixes.\n"
         "2. **Price the must-fix problems first.** Bringing everyone up to the low end of their range is priced person by person, then the 'Fix the pay' fairness groups are priced the same way (both from the Fair Pay page).\n"
         "3. **Share the money out in a set order.** First: people below the low end of their range. Second: the 'Fix the pay' groups. Third: whatever is left goes to raises for strong work. The order is written down and approved by a person — the system does not choose it.\n"
         "4. **Show what is still missing.** If the pot runs out, the page shows exactly how much of the fix is left unfunded, so leaders can see the choice they are making.\n"
        )
    pct=st.slider("Raise budget (% of all base pay)",0.0,6.0,3.0,0.25)
    pool=M["total_base"]*pct/100; need1=M["cost_below_min"]; need2=M["cost_adjust_groups"]
    used1=min(pool,need1); used2=min(max(pool-used1,0),need2); left=max(pool-used1-used2,0)
    st.write(f"Money in the pot: **{fmt(pool)}**. Bringing everyone up to the low end of their range gets {fmt(used1)} of the {fmt(need1)} it needs; the 'Fix the pay' groups get {fmt(used2)} of the {fmt(need2)} they need; **{fmt(left)}** is left for raises for strong work. Fix-it money still missing after this pot: {fmt(max(need1-used1,0)+max(need2-used2,0))}.")
    st.bar_chart(pd.DataFrame({"Money spent":[used1,used2,left]}, index=["People below the low end of their range","Fair-pay fixes","Raises for strong work"]))

with tabs[6]:
    st.subheader("Leader what-if: see what a decision does to people costs and profit before you make it")
    st.caption("Profit here is shown through one simple measure: people costs as a share of the money the company takes in (revenue). If that share rises, less is left over.")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Start from today's real totals.** The starting point is the whole staff list on this app: today's headcount and today's total cost of all pay and benefits.\n"
         "2. **Apply your choices.** The average raise % is added to the total cost (unless the freeze box is ticked), each net new person is added at today's average cost per person, and the cost of fixing the pay problems is added if that box is ticked.\n"
         "3. **Re-add the whole company.** Every slider change re-adds the whole company's cost from that same staff list — nothing is estimated from a sample.\n"
         "4. **Compare with the money coming in.** The new total is divided by the money the company takes in (revenue — a made-up $450,000,000 figure for this demo, stated openly) to show people costs as a share of money in, and the change from today is shown in dollars.\n"
        )
    rev=450_000_000  # stated demo assumption
    merit=st.slider("Average pay raise %",0.0,8.0,3.0,0.5,key="sm"); hires=st.slider("Net new people (hires minus leavers)",-100,300,50,10); freeze=st.checkbox("Freeze pay and hiring at level 6 and above"); drift2=st.slider("How much outside market pay rises %",0.0,8.0,3.0,0.5,key="sd")
    fixnow=st.checkbox("Fix the fair-pay problems now", value=True)
    avg_loaded=M["total_labor_cost"]/M["headcount"]
    new_cost=M["total_labor_cost"]*(1+ (0 if freeze else merit/100)) + hires*avg_loaded + (M["cost_to_fix"] if fixnow else 0)
    st.write(f"Money the company takes in (revenue — a made-up figure for this demo): {fmt(rev)}. New number of people: **{M['headcount']+hires:,}**. New total people cost (pay plus benefits plus employer taxes): **{fmt(new_cost)}** = **{new_cost/rev*100:.1f}% of the money taken in**. Change from today: **{fmt(new_cost-M['total_labor_cost'])}**. If outside market pay rises by {drift2}% and our pay does not keep up, more people drop below their pay range and more are likely to leave (see the Compare Pay page).")

with tabs[7]:
    st.subheader("Money view for finance: the true total cost, cash now vs. stock later, and the stock pool")
    st.caption("This is the view a chief financial officer (CFO) uses. P&L means the company's profit-and-loss account — the official record of money in and money out.")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Start with what each person is paid.** Base pay, plus bonus, plus overtime is the cash pay. Each person's stock award is counted at one quarter of its 4-year value — one year's worth.\n"
         "2. **Add the employer's extra costs.** That pay total is multiplied by 1.32 — an extra 32 cents per dollar for benefits, payroll taxes, and other employer costs (called the load factor). The 1.32 is a made-up demo figure, stated openly, and it is the same rate for everyone.\n"
         "3. **Split cash from stock.** Cash is what is paid out now; stock is not cash today — it is earned over 4 years. The page also shows how much of cash pay is base salary, which cannot easily come down, versus bonus and overtime, which can move with the year.\n"
         "4. **Compare with the plan, team by team.** Each team's expected true cost is added up from its own people's pay, set against that team's planned budget, and the difference is shown as a % (called a variance).\n"
         "5. **Work out the stock pool.** The shares set aside (2,000,000, a made-up demo figure) are divided by the shares awarded each year (about 310,000) to show how many years of awards are left at the current speed.\n"
        )
    st.write(f"On top of every $1 of pay and benefits, this demo assumes the company pays another 32 cents in benefits, payroll taxes, and other employer costs (that extra-cost rate is called the load factor, and 1.32 is a made-up demo figure). True total cost: **{fmt(M['total_labor_cost'])}**, on base pay of {fmt(M['total_base'])}. "
             f"Pay handed over in cash (base pay + bonuses + overtime): {fmt(float(df.total_cash.sum()))}. Pay that is not cash today: the stock awards, worth {fmt(float(df.equity_grant_value.sum()/4))} for each year of the 4 years they are earned over. "
             f"Costs that cannot easily come down: base pay is {float(df.base_salary.sum()/df.total_cash.sum()*100):.0f}% of all cash pay — the rest (bonuses and overtime) can go up or down with the year.")
    bud=df.groupby("cost_center").fully_loaded.sum().reset_index().rename(columns={"fully_loaded":"forecast"})
    bud["budget"]=bud.forecast*np.linspace(0.94,1.06,len(bud)); bud["variance_pct"]=((bud.forecast-bud.budget)/bud.budget*100).round(1)
    bud_show=bud.assign(forecast=bud.forecast.map(fmt), budget=bud.budget.map(fmt)).rename(columns={"cost_center":"Team budget code (cost center)","forecast":"Expected true total cost","budget":"Planned budget","variance_pct":"Difference from plan (%)"})
    st.dataframe(bud_show, use_container_width=True)
    st.caption("A cost center is the budget code a team's costs are charged to. 'Difference from plan' (called a variance) shows how far expected cost sits above or below the planned budget, as a percentage.")
    pool_shares=2_000_000; annual_grant_shares=310_000  # demo assumptions, stated
    st.write(f"**Stock pool (made-up figures for this demo, stated openly):** 2,000,000 shares are set aside for employee stock awards; awards use up about 310,000 shares a year (how fast the pool is used up is called the burn rate) → **about {pool_shares/annual_grant_shares:.1f} years ({pool_shares/annual_grant_shares*12:.0f} months)** of stock left at the current speed. How this system helps finance: it flags unusual pay and the budget differences in the table above straight from the numbers, instead of someone hunting for them by hand. Run-rate — what a cost works out to over a full year at the current pace — is the basis for the yearly figures on this page.")

with tabs[8]:
    st.subheader("Ask questions and get answers taken only from this app's numbers — every answer shows the numbers it used")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Pick from fixed questions.** There is no free-typing box and no outside information — each question on the list has a ready-made answer shape.\n"
         "2. **Fill the answer only with numbers already worked out.** Every figure in an answer comes from the same shared workings used by the other nine pages, so an answer here can never disagree with the Fair Pay or Overview pages.\n"
         "3. **Show the numbers used.** Each answer ends by naming the numbers it used, so anyone can check it against the page it came from.\n"
         "4. **The manager words and the employee summary work the same way.** The words a manager can use are a fixed script, and the one-page summary reads only that one employee's own row — their pay, their range, their bonus, overtime, and stock. Nothing is made up.\n"
        )
    q=st.selectbox("Question", ["Is our pay fair?","What does it cost to fix?","Where is the biggest risk?","Who falls below band?"])
    answers={"Is our pay fair?":f"Mostly yes, with problems in a few places. The pay gap left after accounting for fair reasons is {M['adjusted_gap_pct']:.1f}%, and {M['pct_in_band']:.1f}% of people are paid inside their pay range. Numbers used: the adjusted pay gap and the share of people inside their range.",
     "What does it cost to fix?":f"{fmt(M['cost_to_fix'])} ({M['cost_pct_payroll']:.2f}% of all base pay): {fmt(M['cost_below_min'])} to bring people up to the low end of their range + {fmt(M['cost_adjust_groups'])} to fix the 'Fix the pay' groups. Numbers used: the worked-out cost of the fixes.",
     "Where is the biggest risk?":f"In who gets promoted into level 6 and above (women {M['promo_female']:.1f}% vs men {M['promo_male']:.1f}%), in who gets overtime, and in stock awards for senior staff ({M['equity_gap_pct']:.1f}% gap between women's middle stock award and men's middle stock award). Numbers used: promotion, overtime, and stock-award figures.",
     "Who falls below band?":f"{M['below_min_n']} employees are paid below the low end of their pay range today. Numbers used: the count of people outside their range."}
    st.info(answers[q])
    st.markdown("#### Words a manager can use (written for you — a talk track)")
    st.write("“I want to walk you through your pay, your pay range, and what the next level looks like. Your pay range is published, where you sit in it is based on your level, your experience, and how well you are doing, and here is the written path — and the plan to build the skills — for the next level. If anything looks wrong, we will look at it together.”")
    st.caption("Names are made up for this demo, like everything else about Northbridge.")
    def _emp_label(eid):
        r=df[df.employee_id==eid].iloc[0]
        _core=arch[(arch.family==r.family)&(arch.level==int(r.level))].iloc[0].title_example.split(" — ")[0]
        return f"{r['name']} — {_core}, {r.family}, Level {int(r.level)} ({r.employee_id})"
    emp=st.selectbox("Pick an employee to see their one-page pay-and-benefits summary", df.employee_id.head(50), format_func=_emp_label)
    e=df[df.employee_id==emp].iloc[0]
    st.markdown(f"#### {e['name']} ({e.employee_id})")
    _stmt=[f"{e['name']} — {e.family}, {e.level_label}, {e.location}: base pay {fmt(e.base_salary)} (pay range {fmt(e.band_min)}–{fmt(e.band_max)}; pay position {e.compa_ratio:.2f} — that means their pay is {e.compa_ratio:.2f} times the middle of the range, so 1.00 would be exactly at the middle)"]
    if e.level>=5: _stmt.append(f"bonus {fmt(e.bonus)}")
    _stmt.append(f"overtime {fmt(e.overtime)}")
    if e.level>=6 and e.equity_grant_value>0: _stmt.append(f"stock / ownership award {fmt(e.equity_grant_value)} (earned a piece at a time over 4 years — called vesting)")
    elif e.level>=6: _stmt.append("no stock / ownership award this time (stock awards start at Level 6 and are not guaranteed)")
    _stmt.append(f"benefits score {e.benefits_score} out of 100. Whole pay package, one-year view: {fmt(e.total_rewards)}.")
    st.info(", ".join(_stmt))

with tabs[9]:
    st.subheader("Help from this system that you can defend: what it uses, what it never uses, and a person in charge at every step")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **No new numbers are worked out on this page.** The fact sheet below lists what the pay-guessing tool may use and what it must never use.\n"
         "2. **The fairness results are the shared results.** They come from the same workings as the Fair Pay page — this page does not work them out a second time.\n"
         "3. **The list at the bottom uses shared numbers.** Each suggestion in the decision record uses the cost to fix, the count of flagged groups, or the promotion shares already worked out in the shared engine.\n"
         "4. **Nothing here is approved.** Every item starts as 'Waiting for a person to approve', because a person must decide before anything changes.\n"
        )
    st.write("**Fact sheet about the pay-guessing tool (called a model card):** the facts it is allowed to use are the kind of job, the level, the place of work, time in the job, and work performance. **Never used to set pay:** gender, race or background, and age — those are used only to *check* whether outcomes are fair. Fairness checks run on this data: the like-for-like pay-gap check (a regression — a math check that compares people in the same job, level, and place), sorting groups with a gap of 5% or more into 'Fix the pay / Write down the reason / Explained,' comparing who gets promoted, and comparing overtime and stock awards. The results are the worked-out numbers on the Fair Pay page.")
    st.write("**A person is always in charge (called human-in-the-loop):** the system suggests, flags problems, and writes first drafts. A person approves every job offer, every pay fix, and every promotion. The system never changes anyone's pay, never sends a pay summary on its own, and every suggestion it makes is written down in the list below.")
    st.markdown("**How we check the checker — step by step:**")
    st.markdown(
     "1. **Check what the tool is allowed to see.** Before any results are trusted, we confirm the pay-guessing tool was never given gender, race, or age to set pay — those are used only to check outcomes for fairness.\n"
     "2. **Test its guesses on people it has never seen.** The tool is scored on a held-back group of staff, and we publish how far off it was on average, next to the usual rough guess, so a worse tool could not hide.\n"
     "3. **Run the fairness checks and compare.** The like-for-like pay gap, the group-by-group flags at 5% or more, and the promotion, overtime, and stock-award checks must all tell the same story as the Fair Pay page — they use the same shared workings.\n"
     "4. **A person reviews every flag.** No pay changes on the system's say-so: a person looks at each flagged group, each offer warning, and each fix before anything is approved.\n"
     "5. **Write it all down.** Every suggestion the system makes in this session is listed in the table below (called an audit trail), with the numbers behind it and where it stands, so it can be checked later.")
    st.markdown("**Words used on this page — in plain English:** a *model card* is a short fact sheet about a tool in this system: what it uses, what it never uses, and how it was checked. *Regression* is a math check that compares like with like. An *audit trail* is a written record of who suggested what, and what was decided, so it can be checked later.")
    st.markdown("**Pay-openness laws — general information only, not legal advice:** New York, California, Colorado, Washington, and Illinois require pay ranges in many job adverts. The European Union's Pay Transparency Directive brings in reporting of gender pay gaps, and a joint, detailed pay review where a gap of 5% or more cannot be explained by fair reasons (starting in stages from 2027). Ask a lawyer to check the current law for every place you employ people.")
    trail=pd.DataFrame([{"What the system suggests":"Approve the money to fix pay","Numbers behind it":f"Cost to fix {fmt(M['cost_to_fix'])}","Where it stands":"Waiting for a person to approve"},
                        {"What the system suggests":"Look again at the 'Fix the pay' groups","Numbers behind it":f"{len(M['triage'])} groups with a gap of 5% or more","Where it stands":"Waiting for a person to approve"},
                        {"What the system suggests":"Check the rules for promotion into level 6 and above","Numbers behind it":f"Women {M['promo_female']:.1f}% vs men {M['promo_male']:.1f}% in level 6+ jobs","Where it stands":"Waiting for a person to approve"}])
    st.dataframe(trail, use_container_width=True)
    st.caption("Where the ideas came from (methods only, rebuilt in our own words, except for the projects marked MIT, which allow re-use): Comp Decoder, Comparator (MIT), Tanzil-Ali-Rizvi pay-equity-audit, jeremyboyd pay_equity, JoeAbad salary-benchmarking (MIT). Every Northbridge number is made up for this demo.")
