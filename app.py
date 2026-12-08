"""Pay Equity & Compensation Intelligence — Northbridge Group (fictional demo).
Built for Melissa Weiss's demo portfolio. All data is synthetic.
AI runs locally/deterministically (sklearn/numpy/pandas) — no paid APIs, no LLM keys.
AI recommends; a human always approves. AI never changes anyone's pay.
"""
import json
import numpy as np, pandas as pd, streamlit as st
import streamlit.components.v1 as components
from datetime import datetime
from data_engine import (build_architecture, generate_employees, compute_metrics,
                         band_for, leveler_suggest, clean_title, FAMILIES, LOCATIONS, LOAD_FACTOR,
                         gap_summary, generate_prior_employees, race_audit, build_fix_list,
                         market_mid, keep_up_cost, LOCATION_LAWS, fix_components)

st.set_page_config(page_title="Pay Equity & Compensation Intelligence — Northbridge Group", layout="wide")

@st.cache_data
def load():
    df = generate_employees()
    M = compute_metrics(df)
    prior = gap_summary(generate_prior_employees())
    race = race_audit(df)
    fixlist = build_fix_list(df, M)
    return df, build_architecture(), M, prior, race, fixlist
df, arch, M, PRIOR, RACE, FIXLIST = load()
fmt = lambda x: f"${x:,.0f}"

# Stated demo assumptions, shown openly wherever they are used:
SHARE_PRICE = 25.0        # made-up share price, used only to turn stock dollars into shares (Page 8)
POOL_SHARES = 2_000_000   # shares set aside for employee stock awards (Page 8)
LEAVE_SHARE = 0.20        # assumed share of compression-risk staff who would leave within a year (Page 1)
REPLACE_SHARE = 0.50      # assumed cost of replacing someone who leaves: 50% of their yearly pay (Page 1)
DO_NOTHING_COST = M["compression_risk_n"] * LEAVE_SHARE * M["compression_mean_base"] * REPLACE_SHARE

def back_to_top():
    """A working 'Back to the top' link at the bottom of every page: it jumps
    to the #top anchor placed above the page tabs at the very top of the app."""
    st.markdown('<p style="text-align:right; margin-top:1.5rem;"><a href="#top" target="_self" '
                'style="font-weight:600;">&#11014; Back to the top</a></p>', unsafe_allow_html=True)

def chartjs_chart(frame_id, config, height=360, js_replacements=None):
    """Render one Chart.js chart in a self-contained component frame.

    The chart is always an added picture: the same figures are already in a
    table or in the words beside it. If Chart.js cannot load, a watchdog hides
    this frame so the page never shows a broken blank chart. The shared
    defaults keep every chart in the app's layered-blue palette, with readable
    type and restrained ticks. Animation is switched off for readers who ask
    their device to reduce motion.
    """
    config_json = json.dumps(config)
    for token, js in (js_replacements or {}).items():
        config_json = config_json.replace(json.dumps(token), js)
    html = r"""
<div id="__ID__-wrap" style="position:relative;width:100%;height:__HEIGHT__px;">
  <canvas id="__ID__" aria-label="Chart"></canvas>
</div>
<script>
  window['__ID__Watchdog'] = setTimeout(function () {
    if (!window['__ID__OK']) {
      var wrap = document.getElementById('__ID__-wrap');
      if (wrap) wrap.style.display = 'none';
    }
  }, 7000);
</script>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<script>
(function () {
  try {
    if (!window.Chart) throw new Error('Chart.js did not load');
    Chart.defaults.font.family = 'Arial, sans-serif';
    Chart.defaults.font.size = 13;
    Chart.defaults.color = '#33475e';
    Chart.defaults.borderColor = 'rgba(51, 71, 94, 0.16)';
    var reduced = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    var config = __CONFIG__;
    config.options = config.options || {};
    config.options.responsive = true;
    config.options.maintainAspectRatio = false;
    config.options.animation = reduced ? false : (config.options.animation || {duration: 700});
    new Chart(document.getElementById('__ID__'), config);
    window['__ID__OK'] = true;
  } catch (e) {
    var wrap = document.getElementById('__ID__-wrap');
    if (wrap) wrap.style.display = 'none';
  }
})();
</script>
"""
    components.html(html.replace("__ID__", frame_id).replace("__HEIGHT__", str(height)).replace("__CONFIG__", config_json),
                    height=height + 10)

def career_ladder_3d(fam):
    """Page 2's 3D career ladder: one rising step per level for the selected
    job family, each step's height proportional to that step's band middle pay
    read from the same architecture table the page displays (arch.band_mid,
    Remote US reference bands). Level 5's two steps, 5A and 5B, stand side by
    side at the same height in an accent colour because they share one band.
    three.js runs in a self-contained component; if WebGL or the CDN is
    unavailable the reader gets a plain-words fallback, never a black box."""
    _order = ["1", "2", "3", "4", "5A", "5B", "6", "7", "8"]
    _rows = arch[arch.family == fam].set_index("step")
    steps = [{"label": f"L{s}", "pay": fmt(_rows.loc[s, "band_mid"]),
              "mid": float(_rows.loc[s, "band_mid"])} for s in _order]
    html = r"""
<div id="ladder3d" style="width:100%;height:450px;position:relative;"></div>
<div id="ladder3d-fallback" style="display:none;padding:14px 6px;font-family:sans-serif;color:#333;line-height:1.5;">
  The 3D picture of the career ladder could not load on this device. In words: the levels rise
  step by step from Level 1 to Level 8, and the height of each step is the middle pay for that
  level. Level 5 has two steps — 5A Director and 5B Senior Director — and they stand at the same
  height because they share one pay range. The table just below shows every step's pay range in numbers.
</div>
<script>
  window.__ladder3dTimer = setTimeout(function () {
    if (!window.__ladder3dOK) {
      var f = document.getElementById('ladder3d-fallback'); if (f) f.style.display = 'block';
      var c = document.getElementById('ladder3d'); if (c) c.style.display = 'none';
    }
  }, 7000);
</script>
<script type="importmap">
{"imports": {"three": "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"}}
</script>
<script type="module">
import * as THREE from 'three';

function showFallback() {
  var f = document.getElementById('ladder3d-fallback'); if (f) f.style.display = 'block';
  var c = document.getElementById('ladder3d'); if (c) c.style.display = 'none';
}

try { init(); } catch (e) { showFallback(); }

function makeLabel(step) {
  var cv = document.createElement('canvas'); cv.width = 768; cv.height = 384;
  var g = cv.getContext('2d');
  g.fillStyle = 'rgba(255,255,255,0.94)';
  g.strokeStyle = '#9db8d2'; g.lineWidth = 9;
  g.beginPath(); g.roundRect(60, 58, 648, 268, 40); g.fill(); g.stroke();
  g.fillStyle = '#12395e'; g.textAlign = 'center';
  g.font = 'bold 118px Arial, sans-serif';
  g.fillText(step.label, 384, 180);
  g.font = '80px Arial, sans-serif';
  g.fillText(step.pay, 384, 282);
  var tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  var mat = new THREE.SpriteMaterial({ map: tex, transparent: true, opacity: 0 });
  var spr = new THREE.Sprite(mat);
  spr.scale.set(2.5, 1.25, 1);
  return spr;
}

function init() {
  var steps = __DATA__;
  var container = document.getElementById('ladder3d');
  var reduced = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  var renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(container.clientWidth, 450);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);

  var scene = new THREE.Scene();
  var camera = new THREE.PerspectiveCamera(40, container.clientWidth / 450, 0.1, 100);
  // The camera sits on the centre axis (no sideways offset of its own), so the
  // group's sway angle below is the whole story: the staircase's long axis
  // stays between 51 and 90 degrees away from pointing at the camera.
  var CAM_TARGET = new THREE.Vector3(0, 2.4, 0);
  var CAM_DIR = new THREE.Vector3(0, 5.2, 14.6).normalize();
  var CAM_DIST = 15.5;
  function placeCamera() {
    // On narrow frames, pull back so the full width of the ladder stays in view.
    var pull = Math.max(1, 1.62 / Math.max(camera.aspect, 0.8));
    camera.position.copy(CAM_TARGET).addScaledVector(CAM_DIR, CAM_DIST * pull);
    camera.lookAt(CAM_TARGET);
  }
  placeCamera();

  scene.add(new THREE.HemisphereLight(0xffffff, 0x33475e, 0.95));
  var key = new THREE.DirectionalLight(0xffffff, 1.6); key.position.set(5, 10, 6); scene.add(key);
  var fill = new THREE.DirectionalLight(0xbfd9ff, 0.5); fill.position.set(-6, 4, -4); scene.add(fill);

  // Gentle sway, never a full turn: the group rocks around a frontal
  // three-quarter angle (FRONT_ANGLE) by at most SWAY_AMPLITUDE radians, so
  // the steps and labels stay readable at every point of the cycle.
  var FRONT_ANGLE = -0.30;
  var SWAY_AMPLITUDE = 0.38;
  var SWAY_SPEED = 0.25;
  var group = new THREE.Group();
  group.rotation.y = FRONT_ANGLE;
  scene.add(group);

  var ground = new THREE.Mesh(
    new THREE.PlaneGeometry(20, 9),
    new THREE.MeshStandardMaterial({ color: 0xdfe9f4, roughness: 1 }));
  ground.rotation.x = -Math.PI / 2;
  group.add(ground);

  var maxMid = Math.max.apply(null, steps.map(function (s) { return s.mid; }));
  var TOP = 4.3, SPACING = 1.75, W = 1.2, D = 1.5;
  var light = new THREE.Color(0x8fc1ee), dark = new THREE.Color(0x14497e), pair = new THREE.Color(0x14b8a6);
  var geo = new THREE.BoxGeometry(W, 1, D);
  geo.translate(0, 0.5, 0);
  var boxes = [];
  steps.forEach(function (step, i) {
    var isPair = (step.label === 'L5A' || step.label === 'L5B');
    var col = isPair ? pair : light.clone().lerp(dark, steps.length > 1 ? i / (steps.length - 1) : 0);
    var mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: col, roughness: 0.55, metalness: 0.05 }));
    var x = (i - (steps.length - 1) / 2) * SPACING;
    mesh.position.set(x, 0, 0);
    mesh.scale.y = 0.001;
    group.add(mesh);
    var spr = makeLabel(step);
    // 5B's label rides a little higher than 5A's: the pair share one step
    // height, so the stagger keeps their two labels from sitting as one block.
    var lift = (step.label === 'L5B') ? 0.45 : 0;
    spr.position.set(x, (step.mid / maxMid) * TOP + 1.05 + lift, 0);
    group.add(spr);
    boxes.push({ mesh: mesh, spr: spr, target: (step.mid / maxMid) * TOP, delay: i * 0.13 });
  });

  function setGrow(t) {
    boxes.forEach(function (b) {
      var p = Math.min(Math.max((t - b.delay) / 0.9, 0), 1);
      var e = 1 - Math.pow(1 - p, 3);
      b.mesh.scale.y = Math.max(b.target * e, 0.001);
      b.spr.material.opacity = e;
    });
  }

  function onResize() {
    var w = container.clientWidth;
    if (!w) return;
    camera.aspect = w / 450;
    camera.updateProjectionMatrix();
    placeCamera();
    renderer.setSize(w, 450);
    if (reduced) renderer.render(scene, camera);
  }
  window.addEventListener('resize', onResize);

  if (reduced) {
    setGrow(99);
    group.rotation.y = FRONT_ANGLE;
    renderer.render(scene, camera);
    window.__ladder3dOK = true;
    return;
  }
  var startTime = performance.now();
  var lastTime = startTime;
  var growTime = 0;
  function tick() {
    var now = performance.now();
    var elapsedSeconds = (now - startTime) / 1000;
    // Clamp the frame delta so a backgrounded tab cannot make the rise-in jump.
    var dt = Math.min((now - lastTime) / 1000, 0.05);
    lastTime = now;
    growTime += dt;
    setGrow(growTime);
    // The angle comes from wall-clock time, so throttling can slow the frame
    // rate but never stall the sway; and the sway is bounded — it rocks
    // around FRONT_ANGLE and never turns edge-on.
    group.rotation.y = FRONT_ANGLE + Math.sin(elapsedSeconds * SWAY_SPEED) * SWAY_AMPLITUDE;
    renderer.render(scene, camera);
    window.__ladder3dOK = true;
    requestAnimationFrame(tick);
  }
  tick();
}
</script>
"""
    components.html(html.replace("__DATA__", json.dumps(steps)), height=460)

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

st.markdown('<div id="top"></div>', unsafe_allow_html=True)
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
 "7. Leader What-If Planner","8. Money View for Finance","9. Ask the Numbers","10. How This System Works & the Rules"])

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
    st.markdown("#### The gap in one picture")
    _gap_start = float(f"{M['raw_gap_pct']:.1f}")
    _gap_explained = float(f"{M['explained_pct']:.1f}")
    _gap_left = float(f"{M['adjusted_gap_pct']:.1f}")
    _gap_chart_config = {
        "type": "bar",
        "data": {
            "labels": ["Starting gap", "After fair reasons"],
            "datasets": [
                {"label": "Starting gap", "data": [_gap_start, None],
                 "backgroundColor": "#2563eb", "borderColor": "#14497e", "borderWidth": 1},
                {"label": "Explained by fair reasons", "data": [None, _gap_explained],
                 "backgroundColor": "#7fb0e6", "borderColor": "#2563eb", "borderWidth": 1},
                {"label": "Left over", "data": [None, _gap_left],
                 "backgroundColor": "#e67e22", "borderColor": "#b95f0e", "borderWidth": 1},
            ],
        },
        "options": {
            "plugins": {
                "legend": {"position": "bottom"},
                "tooltip": {"callbacks": {"label": "__GAP_TOOLTIP__"}},
            },
            "scales": {
                "x": {"stacked": True, "ticks": {"maxTicksLimit": 2}},
                "y": {"stacked": True, "beginAtZero": True, "max": 14,
                      "ticks": {"maxTicksLimit": 5, "callback": "__PERCENT_TICK__"}},
            },
        },
    }
    chartjs_chart("gapChart", _gap_chart_config, height=320, js_replacements={
        "__GAP_TOOLTIP__": """function(context) {
          var value = context.parsed.y.toFixed(1) + '%';
          if (context.dataset.label === 'Starting gap') return 'The starting gap is ' + value + ' before fair reasons are taken into account.';
          if (context.dataset.label === 'Explained by fair reasons') return 'Fair reasons explain ' + value + ' of the starting gap.';
          return 'A gap of ' + value + ' is left over after fair reasons, so this is the part that needs action.';
        }""",
        "__PERCENT_TICK__": "function(value) { return value + '%'; }",
    })
    st.caption("The orange part is the gap left after fair reasons — the part that needs action. The same figures are in the words below.")
    st.caption("“Total cost” means the fully-loaded cost — pay plus benefits plus the taxes and other costs the company pays on top of pay.")
    st.write(f"**What we found:** If you just compare men's middle pay with women's middle pay (the starting gap, with nothing accounted for), the gap is {M['raw_gap_pct']:.1f}%. "
             f"'Middle pay' means: line up all the men's pay from lowest to highest — the pay in the exact middle for men is {fmt(M['median_base_male'])}. Line up all the women's pay the same way — the pay in the exact middle for women is {fmt(M['median_base_female'])}. We use the middle, not the average, because a few very high earners pull an average up. "
             f"Once we account for the kind of job, the level, the place of work, time in the job, and performance, {M['explained_pct']:.1f} points of that gap are explained by people doing different jobs at different levels — "
             f"leaving a gap of **{M['adjusted_gap_pct']:.1f}%** that those fair reasons do not explain. "
             f"Women hold senior jobs (level 6 and above) at {M['promo_female']:.1f}% vs {M['promo_male']:.1f}% for men — so who gets promoted, not just what people are paid, needs a close look. "
             f"{M['below_min_n']} people are paid below the low end of their pay range, and {M['compression_risk_n']} long-serving staff are at risk of being caught up or passed by newer hires paid almost the same (called pay compression).")
    st.markdown("#### Is it getting better?")
    st.write(f"**Yes — slowly.** In last cycle's check (the previous round of this same fairness check, in this demo's made-up data), the starting gap was {PRIOR['raw_gap_pct']:.1f}% and the gap left after fair reasons was **{PRIOR['adjusted_gap_pct']:.1f}%**. This cycle the starting gap is {M['raw_gap_pct']:.1f}% and the gap left is **{M['adjusted_gap_pct']:.1f}%** — so the leftover gap has narrowed by {PRIOR['adjusted_gap_pct']-M['adjusted_gap_pct']:.1f} points, but it has not closed. The direction is right; the work is not finished.")
    st.caption("The system keeps each cycle's result and lines the cycles up side by side in seconds — by hand, rebuilding last cycle's check from old files takes days.")
    st.write(f"**If we do nothing, money walks out of the door.** {M['compression_risk_n']} long-serving people are at risk of pay compression. If about 1 in 5 of them ({LEAVE_SHARE:.0%}) leaves within a year over pay, and replacing each person costs about half a year's pay ({REPLACE_SHARE:.0%} of their average pay of {fmt(M['compression_mean_base'])}), then **about {fmt(DO_NOTHING_COST)} is at risk from people leaving over pay**. Those two shares (1 in 5 leaving; half a year's pay to replace) are stated assumptions, shown so you can judge them — the headcount and the pay are this app's real worked-out numbers.")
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
    _memo_text = (f"Recommendation: approve {fmt(M['cost_to_fix'])} ({M['cost_pct_payroll']:.2f}% of all base pay) this cycle to (1) bring {M['below_min_n']} employees up to the low end of their pay range and "
            f"(2) fix the groups marked 'Fix the pay' on the Fair Pay page. For groups marked 'Write down the reason,' write down the fair business reason for the gap. Also look again at who gets overtime "
            f"(men in levels 1–4 earn overtime worth {M['overtime_pct_male']:.1f}% of their base pay vs {M['overtime_pct_female']:.1f}% for women) and at stock awards for senior staff "
            f"(women's middle stock award is {M['equity_gap_pct']:.1f}% below men's middle stock award), and check the rules for promotion into level 6 and above. Time saved by this system: the fairness check, the costing, and this first draft all come straight from the live numbers, not put together by hand.")
    st.info(_memo_text)
    st.download_button("Download the board memo as a file", _memo_text, file_name="northbridge-board-memo.md", mime="text/markdown")
    st.caption("The system writes the first draft of the memo from the live numbers in seconds — a person reads it, changes anything, and sends it.")
    back_to_top()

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
    st.markdown("#### The career ladder in 3D")
    career_ladder_3d(fam)
    st.caption("Each step is one level, and the height of a step is the middle pay for that level in this kind of job. "
               "Level 5 has two steps next to each other — 5A Director and 5B Senior Director — and they stand at the same height, "
               "because they share one pay range. The steps rise into place, then the ladder turns slowly so you can see it from every side.")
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
    back_to_top()

with tabs[2]:
    st.subheader(f"The pay gap left after accounting for job differences is {M['adjusted_gap_pct']:.1f}% — the problems are in specific kinds of jobs at specific levels, not everywhere")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Compare like with like.** A statistical check (called regression) compares people in the same kind of job, at the same level, in the same place, and accounts for time in the job and work performance. Gender is used only for this fairness check — never to set pay.\n"
         "2. **Split the starting gap.** The starting (raw) gap minus the gap left over after step 1 is the part explained by fair reasons; what is left is the part those reasons do not explain.\n"
         "3. **Check group by group.** Every group with at least 8 women and 8 men in the same kind of job at the same level is measured. A gap of 5% or more is flagged. It is marked 'Explained' if the men in the group have been in the job much longer (2.5 years or more), 'Write down the reason' for a smaller gap with some time difference, and 'Fix the pay' otherwise.\n"
         "4. **Price the fix person by person.** People below the low end of their range are costed up to that low end. Women in 'Fix the pay' groups are costed a raise equal to their group's gap, never above the top of their range. The two costs are added together.\n"
         "5. **Check the rest of pay the same way.** Overtime (levels 1–4), bonuses (level 5 and above — the only levels that can get a bonus), and stock awards (level 6 and above) are each compared between men and women using the middle amount for each group.\n"
         "6. **Run the same check with race as the lens.** The race check below uses the identical steps and the identical fair reasons, with White staff (the largest group) as the comparison. A company-wide leftover gap is only shown for a group with at least 30 people in it, and a job-and-level group is only flagged where the group and the White staff in that same job and level each have at least 8 people — smaller than that, one person's pay can swing the number, so we do not show a shaky figure.\n"
        )
    st.write(f"Raw gap (nothing accounted for) {M['raw_gap_pct']:.1f}% → the part explained by kind of job, level, place, time in the job, and performance: {M['explained_pct']:.1f} points → **the gap left over, which those fair reasons do not explain: {M['adjusted_gap_pct']:.1f}%** (for women; for non-binary staff: {M['adjusted_gap_nb_pct']:.1f}% — that group is small, so this number is less certain). How we worked it out: a standard math check (called regression) that compares people in the same kind of job, at the same level, in the same place. Gender is used only to check for fairness here — never to set anyone's pay.")
    st.write(f"**Are people paid inside their published pay range?** {M['below_min_n']} people are below the low end, {M['above_max_n']} are above the top end, and {M['pct_in_band']:.1f}% are inside their range.")
    st.write(f"**Pay is more than base salary:** in levels 1–4, overtime adds {M['overtime_pct_male']:.1f}% of base pay for men vs {M['overtime_pct_female']:.1f}% for women. For senior staff (level 6 and above), the middle stock / ownership award is {fmt(M['equity_median_male'])} for men vs {fmt(M['equity_median_female'])} for women — a {M['equity_gap_pct']:.1f}% gap in stock awards.")
    st.markdown("#### Groups that need action — every group where the gap is 5% or more")
    st.caption("What to do — the three labels mean: **Fix the pay** = raise pay to close the gap. **Write down the reason** = there may be a fair reason, but it must be written down and checked. **Explained** = the gap is explained by a fair reason we can already see, such as a big difference in time in the job. The 5% line follows the new European pay-openness rules, which treat a gap of 5% or more in a group as the point where action is needed.")
    tri_show=M["triage"].rename(columns={"family":"Kind of job","level":"Level","n_female":"Women in the group","n_male":"Men in the group","gap_pct":"Pay gap (%)","tenure_diff":"Difference in years in the job (men minus women)","action":"What to do"})
    st.dataframe(tri_show, use_container_width=True)
    st.write(f"Groups needing a look: **{len(M['triage'])}** · Groups where the action is 'Fix the pay': **{int((M['triage'].action=='Adjust').sum()) if len(M['triage']) else 0}**")
    _flag_chart = M["triage"].copy()
    _flag_chart["display_action"] = _flag_chart.action.map(
        {"Adjust": "Fix the pay", "Justify": "Write down the reason", "Explained": "Explained"})
    _flag_chart = _flag_chart.sort_values("gap_pct", ascending=False)
    _flag_colors = {"Fix the pay": "#e67e22", "Write down the reason": "#f2b544", "Explained": "#7d93ad"}
    _flag_config = {
        "type": "bar",
        "data": {
            "labels": [f"{r.family} — Level {int(r.level)}" for r in _flag_chart.itertuples()],
            "datasets": [{
                "label": "Pay gap (%)",
                "data": [float(x) for x in _flag_chart.gap_pct],
                "actionLabels": list(_flag_chart.display_action),
                "backgroundColor": [_flag_colors[x] for x in _flag_chart.display_action],
                "borderColor": "#33475e", "borderWidth": 0.5,
            }],
        },
        "options": {
            "indexAxis": "y",
            "plugins": {
                "legend": {"display": False},
                "tooltip": {"callbacks": {"label": "__FLAG_TOOLTIP__"}},
            },
            "scales": {
                "x": {"beginAtZero": True, "ticks": {"maxTicksLimit": 6, "callback": "__PERCENT_TICK__"}},
                "y": {"ticks": {"maxTicksLimit": 20}},
            },
        },
    }
    st.markdown("#### The flagged groups in one picture")
    chartjs_chart("genderFlagChart", _flag_config, height=620, js_replacements={
        "__FLAG_TOOLTIP__": """function(context) {
          var action = context.dataset.actionLabels[context.dataIndex];
          var meaning = action === 'Fix the pay' ? 'The pay should be raised to close this gap.' :
            action === 'Write down the reason' ? 'A fair reason may exist, but it must be written down and checked.' :
            'A fair reason we can already see explains this gap.';
          return context.label + ': the pay gap is ' + context.parsed.x.toFixed(1) + '%. Label: ' + action + '. ' + meaning;
        }""",
        "__PERCENT_TICK__": "function(value) { return value + '%'; }",
    })
    st.caption("Orange means fix the pay, amber means write down the reason, and blue-grey means explained. The table above has the same groups and figures.")
    budget=st.slider("Money set aside to fix pay (the fix-pay budget)",0,int(M["cost_to_fix"]*1.5)+1000,int(M["cost_to_fix"]),step=5000)
    st.write(f"Fixing everything costs **{fmt(M['cost_to_fix'])}** ({fmt(M['cost_below_min'])} to bring people up to the low end of their range + {fmt(M['cost_adjust_groups'])} to fix the 'Fix the pay' groups). Your budget of {fmt(budget)} covers **{min(100, budget/M['cost_to_fix']*100 if M['cost_to_fix'] else 100):.0f}%** of the full fix. The order we spend in: people below the low end of their range first (that is the biggest legal and fairness risk), then the 'Fix the pay' groups.")
    _fix_csv = FIXLIST.rename(columns={"name":"Name","employee_id":"Employee ID","family":"Kind of job","level":"Level",
                                       "current_pay":"Current pay","target_pay":"Target pay","raise_needed":"Raise needed"})
    st.download_button("Download the person-by-person fix list (a file your payroll system can read)",
                       _fix_csv.to_csv(index=False), file_name="pay-fix-list.csv", mime="text/csv")
    st.caption(f"The system builds the fix list person by person — all {len(FIXLIST):,} people who get a raise, with the exact amount for each — in seconds. Putting that list together by hand from the tables above would take days. The groups flagged on this page are the same groups the fix list is priced from.")
    st.markdown("#### What we can honestly tell employees (written from the numbers above)")
    st.info(f"Northbridge Group publishes the pay range for every kind of job at every level. Our latest fairness check found a pay gap of {M['adjusted_gap_pct']:.1f}% for like-for-like work (same job, same level, same place) after accounting for fair reasons, {M['pct_in_band']:.0f}% of employees paid inside their published range, and a costed plan ({fmt(M['cost_to_fix'])}) to close the gaps we flagged this cycle. The pay ranges, the level descriptions, and what each promotion takes are open to every employee.")
    st.write("Under the European pay-openness rules, a flagged group like the ones above can trigger a joint, detailed pay review with employee representatives. **Which of Northbridge's flagged groups would trigger that review is listed on Page 10**, next to the readiness table for each place we employ people.")
    st.markdown("#### The same check, with race and background as the lens")
    st.caption("The system runs this second full check — every group, every job, every level — in seconds. Doing it by hand, on top of the gender check, would take days more.")
    st.write("Race and background are a **lens**, never a fair reason and never an input that sets pay — the check is identical to the gender check above, with the same fair reasons held equal (kind of job, level, place of work, time in the job, performance). White staff are the comparison group because they are the largest group. A gap is only shown for a group with at least 30 people in it.")
    _rg = RACE["by_group"][RACE["by_group"].shown]
    _rg_show = pd.DataFrame({
        "Group": _rg.group,
        "People": _rg.n,
        "Middle pay": _rg.median_base.map(fmt),
        "Starting gap vs White staff (%)": _rg.raw_gap_pct,
        "Gap left after fair reasons (%)": _rg.leftover_gap_pct})
    st.dataframe(_rg_show, use_container_width=True, hide_index=True)
    _worst = RACE["by_group"][RACE["by_group"].group!="White"].leftover_gap_pct.abs().max()
    st.write(f"**What this shows:** once the fair reasons are held equal, the gap left for every racial group is small — the largest leftover gap in the table is {_worst:.1f} points either way, against {M['adjusted_gap_pct']:.1f}% for gender. Where a starting gap exists (for example the starting gap for Other / Multiracial staff), it is explained by the mix of jobs, levels, and places — which is why who gets hired and promoted into which jobs still matters, even when like-for-like pay is fair.")
    if len(RACE["flagged"]):
        st.write(f"**Groups that need a look — the same 5% flag, job by job:** in {len(RACE['flagged'])} kinds of job at a single level, a group's middle pay sits 5% or more below White staff in that same job and level. These groups are small (the rule used: at least {RACE['min_cell']} people on each side), so treat each one as a prompt to look at the people in it — not as proof on its own.")
        _rf_show = RACE["flagged"].rename(columns={"family":"Kind of job","level":"Level","group":"Group","n_group":"People in the group","n_white":"White staff in the same job and level","gap_pct":"Pay gap (%)"})
        st.dataframe(_rf_show, use_container_width=True, hide_index=True)
        _race_flag_chart = RACE["flagged"].sort_values("gap_pct", ascending=False)
        _race_flag_config = {
            "type": "bar",
            "data": {
                "labels": [f"{r.family} — Level {int(r.level)} — {r.group}" for r in _race_flag_chart.itertuples()],
                "datasets": [{
                    "label": "Pay gap (%)",
                    "data": [float(x) for x in _race_flag_chart.gap_pct],
                    "actionLabels": ["Needs a look"] * len(_race_flag_chart),
                    "backgroundColor": "#e67e22",
                    "borderColor": "#b95f0e", "borderWidth": 0.5,
                }],
            },
            "options": {
                "indexAxis": "y",
                "plugins": {
                    "legend": {"display": False},
                    "tooltip": {"callbacks": {"label": "__RACE_FLAG_TOOLTIP__"}},
                },
                "scales": {
                    "x": {"beginAtZero": True, "ticks": {"maxTicksLimit": 6, "callback": "__PERCENT_TICK__"}},
                    "y": {"ticks": {"maxTicksLimit": 7}},
                },
            },
        }
        st.markdown("#### The flagged race groups in one picture")
        chartjs_chart("raceFlagChart", _race_flag_config, height=300, js_replacements={
            "__RACE_FLAG_TOOLTIP__": """function(context) {
              return context.label + ': the pay gap is ' + context.parsed.x.toFixed(1) +
                '%. Label: needs a look. Look at the people in this small group before drawing a conclusion.';
            }""",
            "__PERCENT_TICK__": "function(value) { return value + '%'; }",
        })
        st.caption("The table above has the same groups and figures; this picture only makes the order easier to see.")
    else:
        st.write("**Groups that need a look:** no kind of job at any level has a group whose middle pay sits 5% or more below White staff in that same job and level, where both sides have at least 8 people.")
    st.write("**One closer look — women, split by race.** The leftover gap for each group of women, compared with White men, after the same fair reasons are held equal:")
    _wr = RACE["women_by_race"][RACE["women_by_race"].shown]
    _wr_show = pd.DataFrame({"Group": _wr.group, "People": _wr.n, "Gap left after fair reasons (%)": _wr.leftover_gap_pct})
    st.dataframe(_wr_show, use_container_width=True, hide_index=True)
    st.write("The leftover gap is about the same for women of every background — around 3% — which points the problem at gender and promotion, not at one racial group of women. Any group with fewer than 30 people in it is left out of this table rather than shown with a shaky number.")
    back_to_top()

with tabs[3]:
    st.subheader("Compare the whole pay package, not just salary — and check an offer before it goes out")
    st.caption("The whole pay package means everything together: base salary, yearly bonus, stock / ownership awards, and benefits such as health cover and retirement saving.")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Add up the whole package.** For each offer: base salary, plus the yearly bonus aim (% of base salary), plus one quarter of the 4-year stock award, plus the yearly value of benefits. That one total is what the two offers are compared on.\n"
         "2. **Spread the stock over 4 years.** Stock is earned a piece at a time (called vesting): 25% a year, with nothing in the first year (a 1-year cliff). The table then shows the award at half value, at the expected value, and at double, so a bad, middle, and good case can be seen side by side.\n"
         "3. **Check a planned offer against the range.** The Offer Checker looks up the pay range for that kind of job, level, and place of work — built the same way as on the Jobs page.\n"
         "4. **Check it against the people already here.** It works out what share of current staff in the same kind of job, at the same level, **in the same place of work** are paid less than the planned offer, so an offer near the very top stands out. If fewer than 5 people do that job at that level in that place, there are too few to compare fairly, so it says so and compares across all places instead.\n"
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
    st.caption("The system checks a planned offer against the range and against the people already doing the job in seconds — and writes the check into the decision record on Page 10, so nothing has to be typed up afterwards.")
    of=st.selectbox("Kind of job for the offer", list(FAMILIES), key="of"); ol=st.slider("Level for the offer",1,8,4,key="ol"); oloc=st.selectbox("Place of work for the offer", list(LOCATIONS), key="oloc")
    amt=st.number_input("Planned base salary", value=100000, step=1000)
    mn,mid,mx=band_for(of,ol,oloc)
    # Peers are the people in the same kind of job, at the same level, IN THE
    # SAME PLACE — the same place the range above is for. Too few people in
    # that place (fewer than 5) and the comparison falls back to all places,
    # and says so.
    local_peers=df[(df.family==of)&(df.level==ol)&(df.location==oloc)]
    if len(local_peers)>=5:
        peers=local_peers; peer_place_note=f"in {oloc}"
    else:
        peers=df[(df.family==of)&(df.level==ol)]; peer_place_note="across all places (too few people in this place to compare — comparing across all places instead)"
    pct=float((peers.base_salary<amt).mean()*100) if len(peers) else 0
    verdict="INSIDE THE PAY RANGE" if mn<=amt<=mx else "BELOW THE PAY RANGE — a fairness and legal risk" if amt<mn else "ABOVE THE PAY RANGE — needs a senior sign-off and could create a fairness problem"
    st.warning(f"**{verdict}.** The pay range for {of} at Level {ol} in {oloc} is {fmt(mn)}–{fmt(mx)} (middle {fmt(mid)}). This offer is higher than {pct:.0f}% of the people who already do that job at that level {peer_place_note} — in other words, {pct:.0f} out of every 100 of them are paid less than this. Why this system flagged it: where the offer sits in the range, and how it compares with current staff, are what drive this check. An offer outside the range, or near the very top, can create a brand-new fairness problem, so a person must approve it.")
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
    # H1: the decision record is real. Every check run here is written into
    # this session's record, which Page 10 shows. A check is only added when
    # its details change, so re-running the page does not pile up copies.
    if "offer_checks" not in st.session_state:
        st.session_state["offer_checks"] = []
    _rec_key = (of, ol, oloc, amt, closing_verdict)
    if not st.session_state["offer_checks"] or st.session_state["offer_checks"][-1]["_key"] != _rec_key:
        st.session_state["offer_checks"].append({
            "_key": _rec_key,
            "When": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "Kind of job": of, "Level": ol, "Place of work": oloc,
            "Planned offer": fmt(amt), "Pay range": f"{fmt(mn)}–{fmt(mx)}",
            "Verdict": closing_verdict,
            "Safer offer": (fmt(safer) if closing_verdict != "Safe to offer" else "—")})
    st.caption("This check has been written into the decision record on Page 10 — open that page to see this session's record.")
    back_to_top()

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
         "6. **Compare with the market (demo figures).** The market comparison below uses made-up market figures for this demo: Northbridge's own range middle for the job, moved by a set percentage for that kind of job. Real market figures come from paid salary surveys, which this free demo does not have — so the market numbers here show how the comparison works, not what the real market pays.\n"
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
    st.markdown("#### How our pay compares with the market (demo market figures)")
    st.caption("The system lines our middle up against the market middle for any job in seconds — with real survey data loaded, this is the check that used to take a pay team days of spreadsheet work.")
    st.write("**The market figures here are made up for this demo.** Real market pay comes from paid salary surveys, and this free demo does not have them — so use this section to see how the comparison works, not as real market pay.")
    mf=st.selectbox("Kind of job to compare with the market", list(FAMILIES), key="mf")
    ml=st.slider("Level to compare",1,8,4,key="ml"); mloc=st.selectbox("Place of work for the comparison", list(LOCATIONS), key="mloc")
    _our_mid = band_for(mf, ml, mloc)[1]; _mkt_mid = market_mid(mf, ml, mloc)
    _diff = (_our_mid-_mkt_mid)/_mkt_mid*100
    _mc=st.columns(2)
    stat_card(_mc[0], "Our middle pay for this job:", fmt(_our_mid))
    stat_card(_mc[1], "Market middle pay for this job (made-up demo figure):", fmt(_mkt_mid))
    if abs(_diff) < 1:
        st.write(f"**Verdict: we pay about the same as the market for this job** — our middle is within 1% of the market middle.")
    elif _diff < 0:
        st.write(f"**Verdict: we pay about {abs(_diff):.1f}% below the market for this job** — our middle of {fmt(_our_mid)} sits under the market middle of {fmt(_mkt_mid)}. Pay below the market is where good people start looking elsewhere.")
    else:
        st.write(f"**Verdict: we pay about {_diff:.1f}% above the market for this job** — our middle of {fmt(_our_mid)} sits over the market middle of {fmt(_mkt_mid)}.")
    st.write("If a job shows below the market here, the Leader What-If Planner (Page 7) shows what keeping up would cost — the two pages use the same market-rise idea.")
    back_to_top()

with tabs[5]:
    st.subheader("The budget splitter: a limited pot of raise money goes first to the problems that carry the most risk")
    st.caption("The yearly round of pay raises is called the merit cycle ('merit' means raises linked to how well someone works). The order the money is spent in is written down and approved by a person: 1) people paid below the low end of their range, 2) the 'Fix the pay' fairness groups, 3) raises for strong work, with whatever is left.")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Work out the size of the pot.** The budget % you choose is multiplied by all base pay added together — that is the total money available for this year's raises and fixes.\n"
         "2. **Price the must-fix problems first.** Bringing everyone up to the low end of their range is priced person by person, then the 'Fix the pay' fairness groups are priced the same way (both from the Fair Pay page).\n"
         "3. **Share the money out in a set order.** First: people below the low end of their range. Second: the 'Fix the pay' groups. Third: whatever is left goes to raises for strong work. The order is written down and approved by a person — the system does not choose it.\n"
         "4. **Show what is still missing.** If the pot runs out, the page shows exactly how much of the fix is left unfunded, so leaders can see the choice they are making.\n"
         "5. **Cost the first year honestly.** Raises only cost money from the month they start. If raises start in April, the first year pays 9 of the 12 months, so the year-1 cost is 9/12 of the full-year cost. Both figures are shown.\n"
         "6. **Show the 'after' picture.** The planned raises are added to everyone's pay on paper and the whole fairness check is run again, so the page can say what the leftover pay gap becomes if this budget is approved.\n"
        )
    pct=st.slider("Raise budget (% of all base pay)",0.0,6.0,3.0,0.25)
    pool=M["total_base"]*pct/100; need1=M["cost_below_min"]; need2=M["cost_adjust_groups"]
    used1=min(pool,need1); used2=min(max(pool-used1,0),need2); left=max(pool-used1-used2,0)
    st.write(f"Money in the pot: **{fmt(pool)}**. Bringing everyone up to the low end of their range gets {fmt(used1)} of the {fmt(need1)} it needs; the 'Fix the pay' groups get {fmt(used2)} of the {fmt(need2)} they need; **{fmt(left)}** is left for raises for strong work. Fix-it money still missing after this pot: {fmt(max(need1-used1,0)+max(need2-used2,0))}.")
    st.bar_chart(pd.DataFrame({"Money spent":[used1,used2,left]}, index=["People below the low end of their range","Fair-pay fixes","Raises for strong work"]))
    _months = ["January","February","March","April","May","June","July","August","September","October","November","December"]
    start_month = st.selectbox("Month the raises start", _months, index=0, key="merit_start_month")
    _months_paid = 12 - _months.index(start_month)
    st.write(f"**Year-1 cost vs full-year cost:** raises starting in {start_month} are paid for {_months_paid} of the 12 months in the first year, so this pot costs **{fmt(pool*_months_paid/12)} in year 1** and **{fmt(pool)} in a full year**. The split above is the full-year picture.")
    st.caption("The system re-prices the whole pot for the start month in seconds — by hand, every line of the budget would have to be reworked.")
    # Person-by-person planned raises, in the same order the pot is spent:
    # below-range fixes scaled by the share of that need the pot covers, then
    # 'Fix the pay' group raises scaled the same way. The leftover for strong
    # work is not assigned to named people here — that is a person's choice.
    _below_s, _adjust_s = fix_components(df, M)
    _scale1 = (used1/need1) if need1 else 0.0
    _scale2 = (used2/need2) if need2 else 0.0
    _planned = (_below_s.reindex(df.employee_id).fillna(0).values*_scale1
                + _adjust_s.reindex(df.employee_id).fillna(0).values*_scale2)
    _df_after = df.assign(base_salary=df.base_salary.values + _planned)
    _gap_after = gap_summary(_df_after)["adjusted_gap_pct"]
    st.markdown("#### The 'after' picture — what this budget does to the pay gap")
    st.write(f"If this budget is approved and the raises above are paid, the fairness check run again on the new pay gives: **the leftover pay gap moves from {M['adjusted_gap_pct']:.1f}% to about {_gap_after:.1f}%**. (Only the fix money is assigned person by person here; the {fmt(left)} left for raises for strong work is not assigned, so the real after-picture also depends on who gets those raises.)")
    st.caption("The system re-runs the full fairness check on the planned pay in seconds — the 'after' picture used to wait until the next cycle's check, months later.")
    _alloc = pd.DataFrame({"name":df.name.values, "employee_id":df.employee_id.values, "family":df.family.values,
                           "level":df.level.values, "current_pay":df.base_salary.values, "planned_raise":np.round(_planned,2)})
    _alloc = _alloc[_alloc.planned_raise>0].sort_values("planned_raise", ascending=False)
    _fam_alloc = _alloc.groupby("family").planned_raise.sum().reset_index()
    _fam_alloc = _fam_alloc[_fam_alloc.planned_raise>0].sort_values("planned_raise", ascending=False)
    st.write("**Where the fix money goes, by kind of job:**")
    st.dataframe(pd.DataFrame({"Kind of job":_fam_alloc.family, "Fix money":_fam_alloc.planned_raise.map(fmt)}),
                 use_container_width=True, hide_index=True)
    _family_palette = ["#14497e", "#2563eb", "#3f83c8", "#14b8a6", "#7fb0e6", "#8fc1ee",
                       "#5b7ea6", "#2f6f9f", "#6fa8dc", "#9db8d2"]
    _family_money = [round(float(x), 2) for x in _fam_alloc.planned_raise]
    _family_config = {
        "type": "bar",
        "data": {
            "labels": list(_fam_alloc.family),
            "datasets": [{
                "label": "Fix money",
                "data": _family_money,
                "backgroundColor": [_family_palette[i % len(_family_palette)] for i in range(len(_family_money))],
                "borderColor": "#14497e", "borderWidth": 0.5,
            }],
        },
        "options": {
            "plugins": {
                "legend": {"display": False},
                "tooltip": {"callbacks": {"label": "__FAMILY_TOOLTIP__"}},
            },
            "scales": {
                "x": {"ticks": {"maxTicksLimit": 10}},
                "y": {"beginAtZero": True, "ticks": {"maxTicksLimit": 6, "callback": "__MONEY_TICK__"}},
            },
        },
    }
    st.markdown("#### The fix money by kind of job, in one picture")
    chartjs_chart("familyMoneyChart", _family_config, height=360, js_replacements={
        "__FAMILY_TOOLTIP__": """function(context) {
          return context.label + ' gets $' + Number(context.parsed.y).toLocaleString('en-US') +
            ' of planned fix money from this budget.';
        }""",
        "__MONEY_TICK__": "function(value) { return '$' + Number(value).toLocaleString('en-US'); }",
    })
    st.caption("The table above has the same money by kind of job; this picture only makes the split easier to compare.")
    _alloc_csv = _alloc.rename(columns={"name":"Name","employee_id":"Employee ID","family":"Kind of job","level":"Level",
                                        "current_pay":"Current pay","planned_raise":"Planned raise"})
    _alloc_csv["New pay"] = _alloc_csv["Current pay"] + _alloc_csv["Planned raise"]
    st.download_button("Download the raise list from this budget (a file your payroll system can read)",
                       _alloc_csv.to_csv(index=False), file_name="merit-raise-list.csv", mime="text/csv")
    st.caption("The system writes the raise list for the whole company from the chosen budget in seconds — name by name, ready for payroll, instead of a spreadsheet built by hand.")
    back_to_top()

with tabs[6]:
    st.subheader("Leader what-if: see what a decision does to people costs and profit before you make it")
    st.caption("Profit here is shown through one simple measure: people costs as a share of the money the company takes in (revenue). If that share rises, less is left over.")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Start from today's real totals.** The starting point is the whole staff list on this app: today's headcount and today's total cost of all pay and benefits.\n"
         "2. **Apply your choices, piece by piece.** The average raise % is added to people costs; if the freeze box is ticked, the raise is skipped on the Level 6 and above share of people costs only (that share is worked out from the staff list — about 36% of people costs sit at Level 6 and above), and new people are costed at the below-Level-6 average cost per person, because the freeze means no new hires at Level 6 and above. The market-rise % adds the cost of keeping up: every pay range is moved up by that rise and everyone who would fall below the new low end is costed a catch-up raise, person by person. The cost of fixing the pay problems is added if that box is ticked.\n"
         "3. **Re-add the whole company.** Every change re-adds the whole company's cost from that same staff list — nothing is estimated from a sample — and the pieces are shown separately in the cost breakdown under the result, so the move from today's cost to the new cost can be followed dollar by dollar.\n"
         "4. **Compare with the money coming in.** The new total is divided by the money the company takes in (revenue — a made-up $450,000,000 figure for this demo, stated openly) to show people costs as a share of money in, and the change from today is shown in dollars.\n"
        )
    rev=450_000_000  # stated demo assumption
    merit=st.slider("Average pay raise %",0.0,8.0,3.0,0.5,key="sm"); hires=st.slider("Net new people (hires minus leavers)",-100,300,50,10); freeze=st.checkbox("Freeze pay and hiring at level 6 and above"); drift2=st.slider("How much outside market pay rises %",0.0,8.0,3.0,0.5,key="sd")
    fixnow=st.checkbox("Fix the fair-pay problems now", value=True)
    avg_loaded=M["total_labor_cost"]/M["headcount"]
    def scenario(merit_, hires_, freeze_, drift_, fixnow_):
        """One scenario, costed piece by piece from the real staff list.
        The freeze does exactly what its label says: the raise is skipped
        only on the Level 6+ share of people costs, and new people are
        costed at the below-Level-6 average, because hiring above Level 5
        is frozen too. The market rise adds the person-by-person cost of
        keeping up — bringing everyone back to the low end of ranges that
        have moved up."""
        raises = M["total_labor_cost"]*(merit_/100)*(1-M["l6plus_cost_share"]) if freeze_ else M["total_labor_cost"]*(merit_/100)
        hire_cost = hires_*(M["avg_loaded_below6"] if freeze_ else avg_loaded)
        drift_cost = keep_up_cost(df, drift_)
        fix_cost = M["cost_to_fix"] if fixnow_ else 0.0
        total = M["total_labor_cost"] + raises + hire_cost + drift_cost + fix_cost
        return {"raises":raises, "hires":hire_cost, "drift":drift_cost, "fix":fix_cost, "total":total}
    sc = scenario(merit, hires, freeze, drift2, fixnow)
    new_cost = sc["total"]
    _fall = int(((df.band_min*(1+drift2/100))>df.base_salary).sum()) if drift2>0 else 0
    st.write(f"Money the company takes in (revenue — a made-up figure for this demo): {fmt(rev)}. New number of people: **{M['headcount']+hires:,}**. New total people cost (pay plus benefits plus employer taxes): **{fmt(new_cost)}** = **{new_cost/rev*100:.1f}% of the money taken in**. Change from today: **{fmt(new_cost-M['total_labor_cost'])}**.")
    if freeze:
        st.write(f"**The freeze, exactly as labelled:** raises are skipped on the Level 6 and above share of people costs — {M['l6plus_cost_share']*100:.1f}% of the total, worked out from the staff list — and the {hires} net new people are costed at the below-Level-6 average cost per person ({fmt(M['avg_loaded_below6'])}), because hiring at Level 6 and above is frozen.")
    if drift2>0:
        st.write(f"**Keeping up with the market:** if outside market pay rises by {drift2}% and our ranges move up with it, bringing everyone back to at least the low end of their new range costs **{fmt(sc['drift'])}** — that money is in the total above. Without it, **{_fall} people** would fall below the low end of their range (see the Compare Pay page).")
    st.caption("The system re-costs the whole company — every person, every piece — the moment a slider moves. A costing like this by hand takes days and is out of date before it is finished.")
    st.markdown("#### How the cost moves — today's cost to this scenario, piece by piece")
    _bridge = pd.DataFrame({
        "Piece of the cost": ["Today's total people cost","Pay raises","Net new people","Keeping up with market pay rises","Fixing the fair-pay problems","New total people cost"],
        "Money": [fmt(M["total_labor_cost"]), fmt(sc["raises"]), fmt(sc["hires"]), fmt(sc["drift"]), fmt(sc["fix"]), fmt(new_cost)]})
    st.dataframe(_bridge, use_container_width=True, hide_index=True)
    st.write("The Money View for Finance (Page 8) starts from the same today's-cost figure, so the two pages always agree.")
    st.markdown("#### Two scenarios side by side")
    _presets = {
        "Do nothing at all": dict(merit_=0.0, hires_=0, freeze_=False, drift_=0.0, fixnow_=False),
        "3% raise for everyone, no new people": dict(merit_=3.0, hires_=0, freeze_=False, drift_=0.0, fixnow_=False),
        "Freeze at Level 6 and above, 3% raise below it": dict(merit_=3.0, hires_=0, freeze_=True, drift_=0.0, fixnow_=False),
        "Fix the fair-pay problems only": dict(merit_=0.0, hires_=0, freeze_=False, drift_=0.0, fixnow_=True),
        "Grow: 4% raise and 150 net new people": dict(merit_=4.0, hires_=150, freeze_=False, drift_=0.0, fixnow_=False)}
    other = st.selectbox("Compare your settings above with:", list(_presets), key="scen_compare")
    sc_b = scenario(**_presets[other])
    _side = pd.DataFrame({
        "Scenario": ["Your settings above", other],
        "New total people cost": [fmt(new_cost), fmt(sc_b["total"])],
        "Share of money taken in": [f"{new_cost/rev*100:.1f}%", f"{sc_b['total']/rev*100:.1f}%"],
        "Change from today": [fmt(new_cost-M["total_labor_cost"]), fmt(sc_b["total"]-M["total_labor_cost"])]})
    st.dataframe(_side, use_container_width=True, hide_index=True)
    st.write(f"**Context from last cycle:** the leftover pay gap was {PRIOR['adjusted_gap_pct']:.1f}% last cycle and is {M['adjusted_gap_pct']:.1f}% now — and if the fair-pay problems are left alone, about {fmt(DO_NOTHING_COST)} is at risk from people leaving over pay (worked out on Page 1).")
    back_to_top()

with tabs[7]:
    st.subheader("Money view for finance: the true total cost, cash now vs. stock later, and the stock pool")
    st.caption("This is the view a chief financial officer (CFO) uses. P&L means the company's profit-and-loss account — the official record of money in and money out.")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Start with what each person is paid.** Base pay, plus bonus, plus overtime is the cash pay. Each person's stock award is counted at one quarter of its 4-year value — one year's worth.\n"
         "2. **Add the employer's extra costs.** That pay total is multiplied by 1.32 — an extra 32 cents per dollar for benefits, payroll taxes, and other employer costs (called the load factor). The 1.32 is a made-up demo figure, stated openly, and it is the same rate for everyone.\n"
         "3. **Split cash from stock.** Cash is what is paid out now; stock is not cash today — it is earned over 4 years. The page also shows how much of cash pay is base salary, which cannot easily come down, versus bonus and overtime, which can move with the year.\n"
         "4. **Compare with the plan, team by team.** Each team's expected true cost is added up from its own people's pay, set against that team's planned budget, and the difference is shown as a % (called a variance).\n"
         "5. **Split the year into quarters.** The yearly total is split evenly over the four quarters of the year — a simple, stated split.\n"
         "6. **Work out the stock pool from the real grants.** One year's worth of stock is added up from every current grant in the staff list (each grant is earned over 4 years, so a quarter of each grant counts for one year). That dollar figure is turned into shares at a made-up share price of $25 a share, stated openly. The shares set aside (2,000,000, a made-up demo figure) are divided by the shares used in a year to show how many years of awards are left at the current speed. If you load your own budget file, its figures replace the demo budgets in the table — and the table says which it is showing.\n"
        )
    st.write(f"On top of every $1 of pay and benefits, this demo assumes the company pays another 32 cents in benefits, payroll taxes, and other employer costs (that extra-cost rate is called the load factor, and 1.32 is a made-up demo figure). True total cost: **{fmt(M['total_labor_cost'])}**, on base pay of {fmt(M['total_base'])}. "
             f"Pay handed over in cash (base pay + bonuses + overtime): {fmt(float(df.total_cash.sum()))}. Pay that is not cash today: the stock awards, worth {fmt(float(df.equity_grant_value.sum()/4))} for each year of the 4 years they are earned over. "
             f"Costs that cannot easily come down: base pay is {float(df.base_salary.sum()/df.total_cash.sum()*100):.0f}% of all cash pay — the rest (bonuses and overtime) can go up or down with the year.")
    _cost_parts = [
        ("Base pay", float(df.base_salary.sum())),
        ("Bonuses", float(df.bonus.sum())),
        ("Overtime", float(df.overtime.sum())),
        ("Stock awards — one year's worth", float(round(df.equity_grant_value.sum() / 4))),
    ]
    _cost_parts.append((
        "Benefits, payroll taxes and other employer costs",
        float(round(M["total_labor_cost"]) - sum(value for _, value in _cost_parts)),
    ))
    _cost_config = {
        "type": "doughnut",
        "data": {
            "labels": [label for label, _ in _cost_parts],
            "datasets": [{
                "label": "People cost",
                "data": [int(value) for _, value in _cost_parts],
                "backgroundColor": ["#14497e", "#2563eb", "#7fb0e6", "#14b8a6", "#8a9cae"],
                "borderColor": "#ffffff", "borderWidth": 2,
            }],
        },
        "options": {
            "cutout": "58%",
            "plugins": {
                "legend": {"position": "bottom", "labels": {"boxWidth": 14}},
                "tooltip": {"callbacks": {"label": "__COST_TOOLTIP__"}},
            },
        },
    }
    st.markdown("#### Where the money goes, in one picture")
    chartjs_chart("costSplitChart", _cost_config, height=380, js_replacements={
        "__COST_TOOLTIP__": """function(context) {
          return context.label + ' is $' + Number(context.parsed).toLocaleString('en-US') +
            ' of the $363,075,173 true total cost.';
        }""",
    })
    st.caption("The five parts add up to the true total cost in the words above: base pay, bonuses, overtime, one year's worth of stock awards, and the employer costs added on top.")
    bud=df.groupby("cost_center").fully_loaded.sum().reset_index().rename(columns={"fully_loaded":"forecast"})
    bud["budget"]=bud.forecast*np.linspace(0.94,1.06,len(bud))
    _budget_file = st.file_uploader("Load your real budget file (a CSV with two columns: cost center, budget)", type=["csv"], key="budget_upload")
    _using_real_budget = False
    if _budget_file is not None:
        try:
            _ub = pd.read_csv(_budget_file)
            _cc_col = _ub.columns[0]; _bud_col = _ub.columns[1]
            _ub = _ub.rename(columns={_cc_col:"cost_center", _bud_col:"budget"})
            _ub["budget"] = pd.to_numeric(_ub["budget"], errors="coerce")
            _merged = bud.drop(columns=["budget"]).merge(_ub[["cost_center","budget"]], on="cost_center", how="inner")
            if len(_merged):
                bud = _merged; _using_real_budget = True
        except Exception:
            st.write("That budget file could not be read — the demo budgets below are still being used. The file needs two columns: cost center, then budget.")
    bud["variance_pct"]=((bud.forecast-bud.budget)/bud.budget*100).round(1)
    bud_show=bud.assign(forecast=bud.forecast.map(fmt), budget=bud.budget.map(fmt)).rename(columns={"cost_center":"Team budget code (cost center)","forecast":"Expected true total cost","budget":"Planned budget","variance_pct":"Difference from plan (%)"})
    st.dataframe(bud_show, use_container_width=True)
    if _using_real_budget:
        st.caption("**Showing the budget from the file you loaded.** A cost center is the budget code a team's costs are charged to. 'Difference from plan' (called a variance) shows how far expected cost sits above or below the planned budget, as a percentage.")
    else:
        st.caption("**Demo budgets — made from the forecast for this demo; load your real budget file above to use your own numbers.** A cost center is the budget code a team's costs are charged to. 'Difference from plan' (called a variance) shows how far expected cost sits above or below the planned budget, as a percentage.")
    st.caption("The system checks every team's expected cost against its budget the moment the file loads — hunting for the differences by hand across every team takes hours.")
    st.markdown("#### The year in quarters")
    _q = M["total_labor_cost"]/4
    st.dataframe(pd.DataFrame({"Quarter":["Quarter 1","Quarter 2","Quarter 3","Quarter 4"],
                               "People cost (even split of the year)":[fmt(_q)]*4}), use_container_width=True, hide_index=True)
    st.write("A simple, stated split: the yearly total divided evenly by four. Raises that start part-way through the year change the quarters they land in — the Yearly Pay Raises page (Page 6) shows the year-1 effect of the start month you choose there.")
    annual_grant_shares = M["stock_yearly_dollars"]/SHARE_PRICE  # derived from the real grant data, at the stated demo share price
    st.write(f"**Stock pool:** {POOL_SHARES:,} shares are set aside for employee stock awards (a made-up demo figure, stated openly). The burn rate is worked out from the grants people actually hold in this data: one year's worth of vesting across all current grants is {fmt(M['stock_yearly_dollars'])}, which at a made-up share price of {fmt(SHARE_PRICE)} a share is about **{annual_grant_shares:,.0f} shares a year** → **about {POOL_SHARES/annual_grant_shares:.1f} years ({POOL_SHARES/annual_grant_shares*12:.0f} months)** of stock left at the current speed. How this system helps finance: it adds up every grant in the company to get the burn rate, and flags the budget differences in the table above, straight from the numbers — instead of someone hunting for them by hand. Run-rate — what a cost works out to over a full year at the current pace — is the basis for the yearly figures on this page.")
    back_to_top()

with tabs[8]:
    st.subheader("Ask questions and get answers taken only from this app's numbers — every answer shows the numbers it used")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **Pick from fixed questions.** There is no free-typing box and no outside information — each question on the list has a ready-made answer shape.\n"
         "2. **Fill the answer only with numbers already worked out.** Every figure in an answer comes from the same shared workings used by the other nine pages, so an answer here can never disagree with the Fair Pay or Overview pages.\n"
         "3. **Show the numbers used.** Each answer ends by naming the numbers it used, so anyone can check it against the page it came from.\n"
         "4. **The employee summary works the same way.** The one-page summary reads only that one employee's own row — their pay, their range, their bonus, overtime, and stock. Nothing is made up.\n"
        )
    q=st.selectbox("Question", ["Is our pay fair?","What does it cost to fix?","Where is the biggest risk?","Who falls below band?"])
    answers={"Is our pay fair?":f"Mostly yes, with problems in a few places. The pay gap left after accounting for fair reasons is {M['adjusted_gap_pct']:.1f}%, and {M['pct_in_band']:.1f}% of people are paid inside their pay range. Numbers used: the adjusted pay gap and the share of people inside their range.",
     "What does it cost to fix?":f"{fmt(M['cost_to_fix'])} ({M['cost_pct_payroll']:.2f}% of all base pay): {fmt(M['cost_below_min'])} to bring people up to the low end of their range + {fmt(M['cost_adjust_groups'])} to fix the 'Fix the pay' groups. Numbers used: the worked-out cost of the fixes.",
     "Where is the biggest risk?":f"In who gets promoted into level 6 and above (women {M['promo_female']:.1f}% vs men {M['promo_male']:.1f}%), in who gets overtime, and in stock awards for senior staff ({M['equity_gap_pct']:.1f}% gap between women's middle stock award and men's middle stock award). Numbers used: promotion, overtime, and stock-award figures.",
     "Who falls below band?":f"{M['below_min_n']} employees are paid below the low end of their pay range today. Numbers used: the count of people outside their range."}
    st.info(answers[q])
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
    back_to_top()

with tabs[9]:
    st.subheader("Help from this system that you can defend: what it uses, what it never uses, and a person in charge at every step")
    with st.expander("How the numbers on this page were worked out"):
        st.markdown(
         "1. **No new numbers are worked out on this page.** The fact sheet below lists what the pay-guessing tool may use and what it must never use.\n"
         "2. **The fairness results are the shared results.** They come from the same workings as the Fair Pay page — this page does not work them out a second time.\n"
         "3. **The suggestions list uses shared numbers.** Each suggestion in the list uses the cost to fix, the count of flagged groups, or the promotion shares already worked out in the shared engine.\n"
         "4. **Nothing here is approved.** Every suggestion starts as 'Waiting for a person to approve', because a person must decide before anything changes.\n"
         "5. **The decision record is this session's real record.** Every offer checked on Page 4 during this visit is written into it at the moment it is checked — the job, the place, the offer, the verdict, and the safer figure where there was one. It starts empty each visit and holds only this visit's checks.\n"
         "6. **The readiness table is a plain summary.** Each place Northbridge employs people is matched to the pay-openness rules that apply there, in plain words. It is general information, not legal advice.\n"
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
    st.markdown("#### Decision record — offers checked this session")
    st.caption("The system writes every offer check into this record the moment it happens — nobody has to type up a record after the fact.")
    _checks = st.session_state.get("offer_checks", [])
    if not _checks:
        st.write("**Nothing checked yet this session.** Run a check on the Check a Job Offer page (Page 4) and it will appear here — the job, the place, the planned offer, the verdict, and the safer figure where there was one. The record starts empty on each visit and holds only this visit's checks.")
    else:
        _rec_show = pd.DataFrame([{k: v for k, v in r.items() if k != "_key"} for r in _checks])
        st.dataframe(_rec_show, use_container_width=True, hide_index=True)
        st.write(f"{len(_checks)} offer check(s) recorded this session. Each one still needs a person to approve it in writing before the offer goes out — the record shows what the system said, not what was decided.")
    st.markdown("#### Ready for the pay-openness rules, place by place")
    st.caption("The system matches every place we employ people to the rules that apply there in seconds — working that out place by place by hand is a research project.")
    _law_show = pd.DataFrame(LOCATION_LAWS, columns=["Place","Pay range in job adverts?","Pay data reporting?","What it means for us"])
    st.dataframe(_law_show, use_container_width=True, hide_index=True)
    st.write("This is a general summary, not legal advice — ask a lawyer to check the current law for every place you employ people.")
    _trigger = M["triage"][M["triage"].action.isin(["Adjust","Justify"])] if len(M["triage"]) else M["triage"]
    st.markdown("#### Groups that would trigger a joint pay review under the European rule")
    st.write("The European rule says: where a group's pay gap is 5% or more and cannot be explained by fair reasons, the company must carry out a joint, detailed pay review with employee representatives. Northbridge is not under that rule in this demo — but if it applied, these flagged groups from the Fair Pay page (Page 3) would trigger it: the 'Fix the pay' groups and the 'Write down the reason' groups. The 'Explained' groups would not, because a fair reason is already on record for them.")
    if len(_trigger):
        _trig_show = _trigger.assign(action=_trigger.action.map({"Adjust":"Fix the pay","Justify":"Write down the reason"})).rename(columns={"family":"Kind of job","level":"Level","gap_pct":"Pay gap (%)","action":"What to do"})
        st.dataframe(_trig_show[["Kind of job","Level","Pay gap (%)","What to do"]], use_container_width=True, hide_index=True)
        st.write(f"**{len(_trigger)} groups would trigger a joint pay review** if the European rule applied.")
    else:
        st.write("No flagged groups would trigger a joint pay review if the European rule applied.")
    st.caption("Where the ideas came from (methods only, rebuilt in our own words, except for the projects marked MIT, which allow re-use): Comp Decoder, Comparator (MIT), Tanzil-Ali-Rizvi pay-equity-audit, jeremyboyd pay_equity, JoeAbad salary-benchmarking (MIT). Every Northbridge number is made up for this demo.")
    back_to_top()
