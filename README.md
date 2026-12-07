# Total Rewards Intelligence — Northbridge Group (a made-up company)

A demo built for **Melissa Weiss's portfolio**. It brings the whole pay system
into one place, with computer help (AI) doing the heavy lifting so people save
time:

- checking pay for fairness, and saying the pay ranges out loud (open pay)
- job levels, pay ranges, and a written path to the next level for every job
- checking a job offer — salary, bonus, stock awards, and benefits together —
  before it goes out
- guessing a fair salary for a job from past pay, and looking ahead to how
  market pay is moving
- splitting a limited pot of yearly raise money in the fairest order
- what-if planning for the chief executive, and a true-cost money view for
  the finance chief
- a question-and-answer helper that only uses this app's own numbers, plus
  words a manager can use in a pay conversation
- a clear page on how the computer help works, what it never uses, and the
  rules a person must follow

**Every number is made up.** Northbridge Group is an invented company with
about 2,500 made-up employees, created the same way every time from a fixed
starting point (a "seed"), so the results do not change between runs. No real
person or company is described. All of the computer help runs on the same
machine as the app, using free, well-known tools (scikit-learn, numpy,
pandas) — no paid services and no secret keys — so it works free on
Streamlit Community Cloud. The computer suggests and writes first drafts;
a person approves every pay decision.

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
