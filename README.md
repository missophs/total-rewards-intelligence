# Pay Equity & Compensation Intelligence — Northbridge Group (a made-up company)

A demo built for **Melissa Weiss's portfolio**. It brings the whole pay system
into one place, with this system (AI) doing the heavy lifting so people save
time:

- checking pay for fairness — by gender and by race — and saying the pay
  ranges out loud (open pay), with the person-by-person fix list ready to
  download for payroll
- job levels, pay ranges, and a written path to the next level for every job
- checking a job offer — salary, bonus, stock awards, and benefits together —
  before it goes out, with every check written into a decision record
- guessing a fair salary for a job from past pay, comparing it with (made-up,
  clearly labeled) market figures, and looking ahead to how market pay moves
- splitting a limited pot of yearly raise money in the fairest order, with
  the start month costed honestly and an "after" picture of the pay gap
- what-if planning for the chief executive — two scenarios side by side, the
  cost broken into its pieces, a freeze that really only touches Level 6 and
  above — and a true-cost money view for the finance chief, with your own
  budget file if you load one and a stock burn rate worked out from the
  grants people actually hold
- a question-and-answer helper that only uses this app's own numbers, plus
  a one-page pay-and-benefits summary for any employee
- a clear page on how this system works, what it never uses, the rules a
  person must follow, and a place-by-place readiness table for the
  pay-openness laws — plus last cycle's result next to this cycle's, so
  leaders can see whether the gap is closing, and what doing nothing costs

## How the app is laid out

The app moves **page by page**: a page selector at the top shows one page at
a time, and every page ends with a "Next" button. The order is: 1 Overview ·
2 How This System Works & the Rules · 3 Jobs, Levels & Career Paths ·
4 Fair Pay & Open Pay Ranges · 5 Check a Job Offer · 6 Compare Pay & Look
Ahead · 7 Yearly Pay Raises & the Budget · 8 Leader What-If Planner ·
9 Money View for Finance · 10 Ask the Numbers. Pages refer to each other by
name, never by number.

- A short box near the start — **"How the pay bands were built — and where
  they came from"** — explains the band formula in plain words (a starting
  middle pay per kind of job, ×1.27 per level up, × a place factor, range =
  middle ±15%) and states honestly that the bands were built by formula for
  this demo, not bought from a salary survey. It appears in Start Here and
  again at the top of the Jobs page.
- Every page carries a **"What the system noticed"** box: two or three short
  bullets computed from that page's own numbers (for example, groups sitting
  just under the 5% flag line, or the band with the most people below its
  low end) — real calculations on the page's data, not canned text.
- The Overview gap picture is a **waterfall** (D3): starting gap 12.4%, the
  9.3 points explained by fair reasons stepping down, and the 3.0% left over
  carrying the label "Fixing this part costs $2,285,333".
- On the Fair Pay page the **colour key sits above** the flagged-groups
  chart, and every bar also carries its word in words ("Fix the pay",
  "Write down the reason", "Explained") — meaning never rides on colour
  alone. The three colours (and the chart blues) were darkened until they
  pass WCAG contrast checks against white (flag colours now 4.5:1 or
  better; chart colours 3.1:1 or better).
- The race check is **one combined chart** (D3) with a three-way switch —
  All staff / Women / Men — and the bars animate between views. All three
  views run the identical check inside that group of staff, against White
  staff in the same view; a group under 30 people in a view is hatched and
  worded "too few people to judge" instead of given a number.
- The Money View cost picture is a **doughnut** (D3) with the labels
  outside the circle on leader lines (name + dollars for each of the five
  parts), the total in the centre, and the ring turning slowly while the
  labels stay upright (the turning stops for visitors who prefer reduced
  motion).
- The raise-budget charts use **horizontal bars with full names** — no
  vertical or cut-off category labels anywhere.
- The offer checker **remembers this session**: if an earlier check for the
  same kind of job at the same level did not come back "Safe to offer", the
  new check says so under its verdict and points to the decision record on
  the How This System Works & the Rules page.
- Ask the Numbers has a **chat box**: type a question in your own words and
  the system answers from this app's numbers only, using a local,
  deterministic question-matcher (about 25 topics — the fix and its share
  of payroll, the gap, race gaps, flagged groups, the stock pool, budgets,
  the trend, and more). Every answer names the figures it used. A question
  the numbers cannot answer gets an honest "I can't answer that from these
  numbers yet" plus a list of what it can answer — it never invents a
  figure. The conversation is kept only for the visit; the preset questions
  remain above the box as quick-tap suggestions.

**Every number is made up.** Northbridge Group is an invented company with
about 2,500 made-up employees, created the same way every time from a fixed
starting point (a "seed"), so the results do not change between runs. No real
person or company is described. All of this system's work runs on the same
machine as the app, using free, well-known tools (scikit-learn, numpy,
pandas) — no paid services and no secret keys — so it works free on
Streamlit Community Cloud. The system suggests and writes first drafts;
a person approves every pay decision.

## How the headline numbers are worked out (the method, in plain English)
1. The 2,500 Northbridge staff are made up for this demo — jobs, levels,
   places, and pay invented to look like a real company.
2. The starting pay gap (12.4%) is men's middle pay compared with women's
   middle pay, with nothing else accounted for. "Middle pay" (called the
   median) means: line up all the pay in a group from lowest to highest —
   the pay in the exact middle of that list.
3. A statistical check (called regression) then holds the kind of job, the
   level, the place of work, time in the job, and performance equal. 9.3
   points of the gap are explained by those fair reasons; 3.0% is left.
4. Groups in the same kind of job at the same level with a gap of 5% or more
   are flagged (20 groups) and marked "Fix the pay", "Write down the
   reason", or "Explained".
5. The fix is priced person by person: raises for the "Fix the pay" groups,
   never above the top of a pay range, plus bringing everyone below the low
   end of their range up to it — $2,285,333 in total (0.97% of all pay).
   Promotions, overtime, bonuses, and stock awards are checked the same way.
   Bonuses start at Level 5 (levels 1–4 are not eligible); stock awards
   start at Level 6 and are not guaranteed.
6. Every page of the app also carries its own short "How the numbers on
   this page were worked out" box, specific to that page's method.
7. The same fairness check is run with race as the lens: starting gaps by
   group, the gap left after the same fair reasons, job-by-job flags at 5%
   or more (only where each side has at least 8 people), and women split by
   race (only shown for groups of at least 30 people). The combined race
   chart's Women and Men views run the identical check inside each of those
   groups of staff, against White staff in the same view — the only new
   figures in the page-by-page rebuild, produced by the same method.
8. "Last cycle" is a second made-up dataset, built the same way with a
   bigger built-in gap (5.6% left after fair reasons, vs 3.0% now), so the
   app can show the direction honestly. The market figures on the Compare
   Pay page are made up for the demo and labeled as such wherever they
   appear — real survey data is not free.

## How to run it
```
pip install -r requirements.txt
streamlit run app.py
```

## Where the ideas came from (rebuilt in our own words, not copied)
- Comp Decoder — https://github.com/SamirSaad786/comp-decoder
- Comparator (MIT licence — free to re-use) — https://github.com/DevonPeroutky/comparator
- Pay Equity Audit — https://github.com/Tanzil-Ali-Rizvi/pay-equity-audit
- pay_equity — https://github.com/jeremyboyd/pay_equity
- salary-benchmarking (MIT licence — free to re-use) — https://github.com/JoeAbad-hue/salary-benchmarking

The made-up data is built so the app can *find and show* real-looking
problems — and every figure in the app is worked out from the data, never
typed in by hand: a small pay gap for women that fair reasons do not explain,
a bigger gap in who gets promoted, a gap in who gets overtime, a gap in stock
awards for senior staff, people paid below their pay range, and long-serving
staff at risk of being caught up by new hires paid almost the same.
