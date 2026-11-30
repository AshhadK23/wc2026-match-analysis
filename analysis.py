"""
FIFA World Cup 2026 - match-statistics analysis (Python replication of FWC_2026_analysis.do)
Produces: figures/*.png, output/results.json, output/tables.json, output/team_summary.csv,
          output/dashboard_data.json
Run:  python3 analysis.py
"""
import json, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
rng = np.random.default_rng(2026)
R, T = {}, {}            # scalar results, html tables

# ---------------------------------------------------------------- style
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
GRAY, INK, INK2 = "#8a8985", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#c9c8c3",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#ecebe7", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight"})

def save(fig, name):
    fig.savefig(f"figures/{name}.png", dpi=220); plt.close(fig)

def stars(p): return "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""
def f(x, d=3): return f"{x:.{d}f}"

def reg_table(models, names, rows, labels, extra):
    """Stata-esttab-style HTML table: coef (se) + stars."""
    h = "<table class='reg'><thead><tr><th></th>" + "".join(f"<th>{n}</th>" for n in names) + "</tr></thead><tbody>"
    for r, lab in zip(rows, labels):
        h += f"<tr><td>{lab}</td>"
        for m in models:
            if r in m.params.index:
                h += f"<td>{f(m.params[r])}{stars(m.pvalues[r])}<br><span class='se'>({f(m.bse[r])})</span></td>"
            else: h += "<td></td>"
        h += "</tr>"
    for lab, fn in extra:
        h += f"<tr class='stat'><td>{lab}</td>" + "".join(f"<td>{fn(m)}</td>" for m in models) + "</tr>"
    return h + "</tbody></table>"

# ---------------------------------------------------------------- 1. load & clean
d = pd.read_csv("fotmob_match_stats.csv")
R["n_matches"] = len(d)
R["n_teams"] = len(set(d.homeTeamName) | set(d.awayTeamName))
# data-quality audit
R["dq_fouls_dup"] = bool((d.fouls_home == d.accurate_passes_home).all())
R["dq_bigch_dup"] = bool((d.big_chances_home == d.touches_opp_box_home).all())
R["dq_corners_missing"] = int(d.corners_home.isna().sum() + d.corners_away.isna().sum())
d = d.drop(columns=["fouls_home", "fouls_away", "big_chances_home", "big_chances_away",
                    "corners_home", "corners_away"])
for v in ["accurate_passes", "accurate_long_passes", "accurate_crosses",
          "ground_duels_won", "aerial_won", "dribbles_succeeded"]:
    for s in ["home", "away"]:
        c = f"{v}_{s}"
        ext = d[c].astype(str).str.extract(r"(\d+)\s*\((\d+)%\)")
        d[c], d[f"{v}_pct_{s}"] = ext[0].astype(float), ext[1].astype(float)

stage_map = {"1": 0, "2": 0, "3": 0, "1/16": 1, "1/8": 2, "1/4": 3, "1/2": 4, "bronze": 4, "final": 5}
stage_lab = {0: "Group", 1: "R32", 2: "R16", 3: "QF", 4: "SF / 3rd", 5: "Final"}
d["stage_order"] = d.matchRound.astype(str).map(stage_map)
d["group_stage"] = (d.stage_order == 0).astype(int)
d["knockout"] = 1 - d.group_stage
d["chron"] = d.matchRound.astype(str).map({"1": 0, "2": 1, "3": 2, "1/16": 3, "1/8": 4, "1/4": 5,
                                            "1/2": 6, "bronze": 7, "final": 8})
d = d.sort_values(["chron", "matchId"]).reset_index(drop=True)
d["match_seq"] = np.arange(1, len(d) + 1)
d["goal_diff"] = d.home_goals - d.away_goals
d["result_ord"] = np.sign(d.goal_diff).astype(int) + 1      # 0 away win, 1 draw, 2 home win
d["home_win"] = (d.result_ord == 2).astype(int)
d["poss_diff"] = d.ball_possession_home - d.ball_possession_away
d["passes_diff"] = d.passes_home - d.passes_away
d["shots_ot_diff"] = d.shots_on_target_home - d.shots_on_target_away
d["xg_diff"] = d.xG_home - d.xG_away
d["cards_diff"] = (d.yellow_cards_home + d.red_cards_home) - (d.yellow_cards_away + d.red_cards_away)
d["match_goals"] = d.home_goals + d.away_goals
d["match_xG"] = d.xG_home + d.xG_away
d["match_shots"] = d.total_shots_home + d.total_shots_away
d["match_sot"] = d.shots_on_target_home + d.shots_on_target_away
d["match_cards"] = d.yellow_cards_home + d.yellow_cards_away + d.red_cards_home + d.red_cards_away
d["match_tackles"] = d.tackles_won_home + d.tackles_won_away
d["match_interceptions"] = d.interceptions_home + d.interceptions_away
d["poss_imbalance"] = (d.ball_possession_home - 50).abs()
HOSTS = ["USA", "Mexico", "Canada"]
d["host_match"] = (d.homeTeamName.isin(HOSTS) | d.awayTeamName.isin(HOSTS)).astype(int)
R["n_group"], R["n_ko"] = int(d.group_stage.sum()), int(d.knockout.sum())

# ---- stacked team-match panel (2 rows per match) - the reshape the do-file avoided
base = ["matchId", "matchRound", "stage_order", "group_stage", "knockout", "match_seq"]
def side(s, o):
    m = {f"{k}_{s}": k for k in ["xG", "xGOT", "total_shots", "shots_on_target", "shots_inside_box",
         "shots_outside_box", "hit_woodwork", "ball_possession", "passes", "accurate_passes",
         "accurate_passes_pct", "touches_opp_box", "yellow_cards", "red_cards", "tackles_won",
         "interceptions", "keeper_saves", "big_chances_missed", "duel_won", "xG_open_play", "xG_set_play"]}
    t = d[base + list(m)].rename(columns=m)
    t["team"], t["opp"] = d[f"{s}TeamName"], d[f"{o}TeamName"]
    t["goals"], t["ga"] = d[f"{s}_goals"], d[f"{o}_goals"]
    t["xga"] = d[f"xG_{o}"]
    t["listed_first"] = int(s == "home")
    return t
P = pd.concat([side("home", "away"), side("away", "home")], ignore_index=True)
P["host"] = P.team.isin(HOSTS).astype(int)
P["opp_host"] = P.opp.isin(HOSTS).astype(int)
P["points"] = np.select([P.goals > P.ga, P.goals == P.ga], [3, 1], 0)
P["log_xG"] = np.log(P.xG.clip(lower=0.01))

# ---- knockout progression
prog = {t: 0 for t in P.team.unique()}
for _, r in P.iterrows():
    prog[r.team] = max(prog[r.team], r.stage_order)
champion = d.loc[d.matchRound == "final"].pipe(lambda x: x.homeTeamName.iloc[0] if x.home_goals.iloc[0] > x.away_goals.iloc[0] else x.awayTeamName.iloc[0])
R["champion"] = champion
fin = d.loc[d.matchRound == "final"].iloc[0]
R["final_score"] = f"{fin.homeTeamName} {fin.home_goals}–{fin.away_goals} {fin.awayTeamName}"
br = d.loc[d.matchRound == "bronze"].iloc[0]
R["bronze_score"] = f"{br.homeTeamName} {br.home_goals}–{br.away_goals} {br.awayTeamName}"
# knockout winners (penalty shoot-outs inferred from next-round appearance)
def ko_winner(r):
    if r.home_goals != r.away_goals: return r.homeTeamName if r.home_goals > r.away_goals else r.awayTeamName
    later = P[(P.match_seq > r.match_seq)]
    return r.homeTeamName if r.homeTeamName in set(later.team) else r.awayTeamName
ko = d[d.knockout == 1].copy()
ko["winner"] = ko.apply(ko_winner, axis=1)
R["ko_draws"] = int((ko.home_goals == ko.away_goals).sum())

# ================================================================ 2. DESCRIPTIVES
desc_vars = [("goals", "Goals"), ("xG", "Expected goals (xG)"), ("xGOT", "xG on target (xGOT)"),
             ("total_shots", "Total shots"), ("shots_on_target", "Shots on target"),
             ("ball_possession", "Possession (%)"), ("passes", "Passes"),
             ("accurate_passes_pct", "Pass accuracy (%)"), ("touches_opp_box", "Touches in opp. box"),
             ("tackles_won", "Tackles won"), ("interceptions", "Interceptions"),
             ("yellow_cards", "Yellow cards")]
h = "<table class='desc'><thead><tr><th>Variable (per team, per match)</th><th>Mean</th><th>SD</th><th>Min</th><th>Max</th><th>Listed 1st</th><th>Listed 2nd</th><th>Diff. (p)</th></tr></thead><tbody>"
for v, lab in desc_vars:
    a, b = P.loc[P.listed_first == 1, v], P.loc[P.listed_first == 0, v]
    ok = a.notna().values & b.notna().values
    tt = stats.ttest_rel(a.values[ok], b.values[ok])
    h += (f"<tr><td>{lab}</td><td>{P[v].mean():.2f}</td><td>{P[v].std():.2f}</td><td>{P[v].min():.0f}</td>"
          f"<td>{P[v].max():.0f}</td><td>{a.mean():.2f}</td><td>{b.mean():.2f}</td>"
          f"<td>{a.mean()-b.mean():+.2f}{stars(tt.pvalue)} ({tt.pvalue:.3f})</td></tr>")
T["desc"] = h + "</tbody></table>"
R["goals_pm"] = d.match_goals.mean(); R["xg_pm"] = d.match_xG.mean()
R["home_goals_m"], R["away_goals_m"] = d.home_goals.mean(), d.away_goals.mean()
R["home_xg_m"], R["away_xg_m"] = d.xG_home.mean(), d.xG_away.mean()
R["res_home"], R["res_draw"], R["res_away"] = [(d.result_ord == k).mean() for k in (2, 1, 0)]
R["tt_goals_p"] = stats.ttest_rel(d.home_goals, d.away_goals).pvalue
R["tt_xg_p"] = stats.ttest_rel(d.xG_home, d.xG_away).pvalue

# correlation matrix (team-match level)
cv = [("goals", "Goals"), ("xG", "xG"), ("xGOT", "xGOT"), ("total_shots", "Shots"),
      ("shots_on_target", "On target"), ("touches_opp_box", "Box touches"), ("ball_possession", "Possession")]
CM = P[[c for c, _ in cv]].corr()
h = "<table class='corr'><thead><tr><th></th>" + "".join(f"<th>{l}</th>" for _, l in cv) + "</tr></thead><tbody>"
for i, (ci, li) in enumerate(cv):
    h += f"<tr><td>{li}</td>"
    for j, (cj, _) in enumerate(cv):
        if j > i: h += "<td></td>"; continue
        if j == i: h += "<td>1.00</td>"; continue
        x = P[[ci, cj]].dropna(); r_, p_ = stats.pearsonr(x[ci], x[cj])
        h += f"<td>{r_:.2f}{'*' if p_ < .05 and i != j else ''}</td>"
    h += "</tr>"
T["corr"] = h + "</tbody></table>"
R["r_goals_xg"] = CM.loc["goals", "xG"]; R["r_goals_xgot"] = CM.loc["goals", "xGOT"]
R["r_goals_poss"] = CM.loc["goals", "ball_possession"]

# Figure 1: goals vs xG
fig, ax = plt.subplots(figsize=(5.6, 3.8))
jit = rng.uniform(-0.12, 0.12, len(P))
ax.scatter(P.xG, P.goals + jit, s=18, color=BLUE, alpha=.65, edgecolor="white", linewidth=.6)
xx = np.linspace(0, P.xG.max(), 50)
ax.plot(xx, xx, color=GRAY, lw=1.2, ls="--"); ax.text(4.65, 4.2, "goals = xG", color=INK2, fontsize=8, ha="left", va="center")
b = np.polyfit(P.xG, P.goals, 1); ax.plot(xx, b[0]*xx + b[1], color=ORANGE, lw=2)
ax.text(4.65, b[0]*4.6+b[1]+0.1, f"OLS: {b[1]:.2f} + {b[0]:.2f}·xG", color=INK2, fontsize=8, ha="left", va="center"); ax.set_xlim(-0.1, 5.9)
ax.set_xlabel("Expected goals (FotMob xG)"); ax.set_ylabel("Goals scored (jittered)")
ax.set_title("Goals scored against expected goals, team-match level (n = 208)", loc="left")
save(fig, "fig1_goals_xg")

# ================================================================ 3. GOALS ~ SHOTS / xG (models A-C)
cl = {"cov_type": "cluster", "cov_kwds": {"groups": P.matchId}}
mA = smf.ols("goals ~ total_shots + shots_on_target", P).fit(**cl)
mB = smf.ols("goals ~ xG", P).fit(**cl)
mC = smf.ols("goals ~ xG + total_shots + shots_on_target", P).fit(**cl)
mD = smf.ols("goals ~ xGOT", P.dropna(subset=["xGOT"])).fit(cov_type="cluster", cov_kwds={"groups": P.dropna(subset=["xGOT"]).matchId})
mE = smf.poisson("goals ~ xG + total_shots + shots_on_target", P).fit(disp=0, **cl)
T["goals_models"] = reg_table([mA, mB, mC, mD, mE], ["(A) OLS", "(B) OLS", "(C) OLS", "(D) OLS", "(E) Poisson"],
    ["Intercept", "total_shots", "shots_on_target", "xG", "xGOT"],
    ["Constant", "Total shots", "Shots on target", "xG", "xGOT"],
    [("R² / pseudo-R²", lambda m: f(m.rsquared if hasattr(m, "rsquared") else m.prsquared, 3)),
     ("AIC", lambda m: f"{m.aic:.1f}"), ("Observations", lambda m: f"{int(m.nobs)}")])
R.update(A_r2=mA.rsquared, B_r2=mB.rsquared, C_r2=mC.rsquared, D_r2=mD.rsquared,
         B_xg=mB.params.xG, B_xg_se=mB.bse.xG, C_xg=mC.params.xG, C_xg_p=mC.pvalues.xG,
         C_sot=mC.params.shots_on_target, C_sot_p=mC.pvalues.shots_on_target,
         C_shots=mC.params.total_shots, C_shots_p=mC.pvalues.total_shots,
         D_xgot=mD.params.xGOT, wald_b1_p=float(mB.t_test("xG = 1").pvalue))

# ================================================================ 4. LISTING ORDER & HOST NATIONS
h1 = smf.ols("goal_diff ~ poss_diff + passes_diff", d).fit(cov_type="HC1")
h2 = smf.ols("goal_diff ~ poss_diff + passes_diff + host_match + poss_diff:host_match", d).fit(cov_type="HC1")
h3 = smf.ols("goal_diff ~ xg_diff", d).fit(cov_type="HC1")
cl2 = lambda df: {"cov_type": "cluster", "cov_kwds": {"groups": df.matchId}}
h4 = smf.ols("I(goals - xG) ~ host + opp_host + listed_first", P).fit(**cl2(P))
h5 = smf.ols("I(goals - ga) ~ I(xG - xga) + host + opp_host - 1", P).fit(**cl2(P))
T["host"] = reg_table([h1, h2, h3, h4, h5],
    ["(1) Goal diff.", "(2) Goal diff.", "(3) Goal diff.", "(4) Goals − xG", "(5) Goal diff."],
    ["Intercept", "poss_diff", "passes_diff", "host_match", "poss_diff:host_match", "xg_diff",
     "I(xG - xga)", "host", "opp_host", "listed_first"],
    ["Constant", "Possession diff.", "Passes diff.", "Host-nation match", "Poss. diff. × host match", "xG diff. (match)",
     "xG diff. (team)", "Team is host nation", "Opponent is host nation", "Team listed first"],
    [("R²", lambda m: f(m.rsquared)), ("Unit", lambda m: "match" if m.nobs == 104 else "team-match"),
     ("Observations", lambda m: f"{int(m.nobs)}")])
R.update(h1_poss=h1.params.poss_diff, h1_poss_p=h1.pvalues.poss_diff, h1_pass_p=h1.pvalues.passes_diff,
         h1_r2=h1.rsquared, h3_const=h3.params.Intercept, h3_const_p=h3.pvalues.Intercept,
         h3_xg=h3.params.xg_diff, h3_r2=h3.rsquared, h4_host=h4.params.host, h4_host_p=h4.pvalues.host,
         h4_list=h4.params.listed_first, h4_list_p=h4.pvalues.listed_first,
         h5_host=h5.params.host, h5_host_p=h5.pvalues.host,
         r_poss_passes=d[["poss_diff", "passes_diff"]].corr().iloc[0, 1],
         n_host_matches=int(d.host_match.sum()))
hp = P[P.host == 1]
R["host_record"] = f"{(hp.points==3).sum()}W-{(hp.points==1).sum()}D-{(hp.points==0).sum()}L"
R["host_gpm"], R["host_xgpm"] = hp.goals.mean(), hp.xG.mean()

# ================================================================ 5. FINISHING EFFICIENCY
tm = P.groupby("team").agg(matches=("goals", "size"), goals=("goals", "sum"), xG=("xG", "sum"),
        xGOT=("xGOT", "sum"), ga=("ga", "sum"), xga=("xga", "sum"), shots=("total_shots", "sum"),
        sot=("shots_on_target", "sum"), poss=("ball_possession", "mean"), points=("points", "sum"),
        pass_acc=("accurate_passes_pct", "mean"), tackles=("tackles_won", "mean"),
        cards=("yellow_cards", "sum")).reset_index()
tm["overperf"] = tm.goals - tm.xG
tm["def_overperf"] = tm.xga - tm.ga
tm["finishing_skill"] = tm.xGOT - tm.xG
tm["deepest"] = tm.team.map(prog)
tm["deepest_lab"] = tm.deepest.map(stage_lab)
tm.loc[tm.team == champion, "deepest_lab"] = "Champion"
tm.to_csv("output/team_summary.csv", index=False)
# residual ranking as in do-file (goals on xG residuals)
P["resid"] = mB.resid
s_ = tm.sort_values("overperf")
fig, ax = plt.subplots(figsize=(6.2, 4.6))
sel = pd.concat([s_.head(8), s_.tail(8)])
cols = [ORANGE if v < 0 else BLUE for v in sel.overperf]
ax.barh(sel.team, sel.overperf, color=cols, height=.7)
ax.axvline(0, color=INK2, lw=.8)
for y, (v, g, x) in enumerate(zip(sel.overperf, sel.goals, sel.xG)):
    ax.text(v + (0.12 if v >= 0 else -0.12), y, f"{g:.0f} G / {x:.1f} xG", va="center",
            ha="left" if v >= 0 else "right", fontsize=7, color=INK2)
ax.set_xlim(sel.overperf.min() - 2.6, sel.overperf.max() + 2.6)
ax.set_xlabel("Goals minus xG, whole tournament"); ax.grid(axis="y", visible=False)
ax.set_title("Most clinical (blue) and most wasteful (orange) finishing sides", loc="left")
save(fig, "fig3_finishing")
R["top_over"] = s_.tail(3)[::-1][["team", "overperf", "goals", "xG"]].values.tolist()
R["bot_over"] = s_.head(3)[["team", "overperf", "goals", "xG"]].values.tolist()
R["tot_goals"], R["tot_xg"] = P.goals.sum(), P.xG.sum()
R["r_skill_overperf"] = tm[["finishing_skill", "overperf"]].corr().iloc[0, 1]

# ================================================================ 6. POSSESSION = WINNING?
tt = stats.ttest_ind(d.loc[d.home_win == 1, "ball_possession_home"], d.loc[d.home_win == 0, "ball_possession_home"], equal_var=False)
R.update(poss_win=d.loc[d.home_win == 1, "ball_possession_home"].mean(),
         poss_nowin=d.loc[d.home_win == 0, "ball_possession_home"].mean(), poss_tt_p=tt.pvalue)
# team-match level: possession by result
pr = P.groupby("points").ball_possession.agg(["mean", "std", "size"])
R["poss_by_res"] = pr["mean"].round(1).to_dict()
an = stats.f_oneway(*[g.ball_possession.values for _, g in P.groupby("points")])
R["poss_anova_p"] = an.pvalue
lg1 = smf.logit("home_win ~ poss_diff", d).fit(disp=0, cov_type="HC1")
lg2 = smf.logit("home_win ~ poss_diff + passes_diff", d).fit(disp=0, cov_type="HC1")
lg3 = smf.logit("home_win ~ poss_diff + shots_ot_diff", d).fit(disp=0, cov_type="HC1")
lg4 = smf.logit("home_win ~ poss_diff + xg_diff", d).fit(disp=0, cov_type="HC1")
T["logit"] = reg_table([lg1, lg2, lg3, lg4], ["(1)", "(2)", "(3)", "(4)"],
    ["Intercept", "poss_diff", "passes_diff", "shots_ot_diff", "xg_diff"],
    ["Constant", "Possession diff. (pp)", "Passes diff.", "Shots-on-target diff.", "xG diff."],
    [("Pseudo-R²", lambda m: f(m.prsquared)), ("AIC", lambda m: f"{m.aic:.1f}"), ("Observations", lambda m: f"{int(m.nobs)}")])
R.update(lg1_poss=lg1.params.poss_diff, lg1_poss_p=lg1.pvalues.poss_diff, lg1_or=np.exp(lg1.params.poss_diff),
         lg3_poss=lg3.params.poss_diff, lg3_poss_p=lg3.pvalues.poss_diff, lg3_sot_or=np.exp(lg3.params.shots_ot_diff),
         lg4_poss=lg4.params.poss_diff, lg4_poss_p=lg4.pvalues.poss_diff, lg4_xg_or=np.exp(lg4.params.xg_diff),
         lg2_pass_p=lg2.pvalues.passes_diff, lg1_r2=lg1.prsquared, lg4_r2=lg4.prsquared)
lg1m = lg1.get_margeff(); R["lg1_ame"] = lg1m.margeff[0]

# Figure 4: possession by result
fig, ax = plt.subplots(figsize=(5.6, 3.4))
labs = {0: "Lost", 1: "Drew", 3: "Won"}; colmap = {0: ORANGE, 1: GRAY, 3: BLUE}
for i, k in enumerate([0, 1, 3]):
    y = P.loc[P.points == k, "ball_possession"]
    ax.scatter(np.full(len(y), i) + rng.uniform(-.22, .22, len(y)), y, s=14, color=colmap[k], alpha=.55, edgecolor="white", lw=.5)
    ax.plot([i - .3, i + .3], [y.mean()] * 2, color=INK, lw=2)
    ax.text(i + .33, y.mean(), f"mean {y.mean():.1f}%", va="center", fontsize=8, color=INK2)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels([f"{labs[k]} (n={int((P.points==k).sum())})" for k in [0, 1, 3]])
ax.set_ylabel("Ball possession (%)"); ax.set_xlim(-.5, 2.9); ax.grid(axis="x", visible=False)
ax.set_title("Possession share by match result, team-match level", loc="left")
save(fig, "fig4_possession")

# ================================================================ 7. TEAM RATINGS (attack/defence Poisson)
glm = smf.glm("goals ~ C(team) + C(opp)", P, family=sm.families.Poisson()).fit_regularized(alpha=0.02, L1_wt=0.0)
teams = sorted(P.team.unique())
def coef(prefix, t):
    k = f"C({prefix})[T.{t}]"; return pd.Series(glm.params, index=glm.model.exog_names).get(k, 0.0)
rat = pd.DataFrame({"team": teams})
rat["attack"] = [coef("team", t) for t in teams]; rat["defence"] = [coef("opp", t) for t in teams]
rat["attack"] -= rat.attack.mean(); rat["defence"] -= rat.defence.mean()
rat["att_mult"], rat["def_mult"] = np.exp(rat.attack), np.exp(rat.defence)
rat = rat.merge(tm[["team", "deepest"]], on="team")
fig, ax = plt.subplots(figsize=(6.2, 4.6))
cmap = {0: "#cde2fb", 1: "#9ec5f4", 2: "#6da7ec", 3: "#3987e5", 4: "#256abf", 5: "#104281"}
for k in range(6):
    s = rat[rat.deepest == k]
    ax.scatter(s.att_mult, s.def_mult, s=34, color=cmap[k], edgecolor="white", lw=.8, label=stage_lab[k] if k < 5 else "Final", zorder=3)
for _, r in rat.iterrows():
    if r.deepest >= 3 or r.att_mult > 1.6 or r.def_mult > 1.8:
        ax.annotate(r.team, (r.att_mult, r.def_mult), xytext=(4, 2), textcoords="offset points", fontsize=7, color=INK2)
ax.axvline(1, color=GRAY, lw=.8, ls="--"); ax.axhline(1, color=GRAY, lw=.8, ls="--")
ax.set_xlabel("Attack rating (× average goals scored)"); ax.set_ylabel("Defence rating (× average goals conceded)\nlower = better")
ax.legend(title="Furthest stage reached", fontsize=7, title_fontsize=7, loc="upper right", ncol=2)
ax.set_title("Poisson attack and defence ratings (team & opponent fixed effects)", loc="left")
save(fig, "fig5_ratings")
rat.sort_values("attack", ascending=False).to_csv("output/team_ratings.csv", index=False)
R["best_att"] = rat.sort_values("attack", ascending=False).head(3)[["team", "att_mult"]].values.tolist()
R["best_def"] = rat.sort_values("defence").head(3)[["team", "def_mult"]].values.tolist()

# ================================================================ 8. BACK-TEST: group-stage models -> knockout winners
G, K = P[P.group_stage == 1], P[P.knockout == 1]
bt = smf.glm("goals ~ C(team) + C(opp)", G, family=sm.families.Poisson()).fit_regularized(alpha=0.02, L1_wt=0.0)
def pred(m, df):
    p = pd.Series(m.params, index=m.model.exog_names)
    return np.exp(p["Intercept"] + np.array([p.get(f"C(team)[T.{t}]", 0.0) + p.get(f"C(opp)[T.{o}]", 0.0)
                                            for t, o in zip(df.team, df.opp)]))
kh = K[K.listed_first == 1].reset_index(drop=True); ka = K[K.listed_first == 0].reset_index(drop=True)
ko_ = ko.reset_index(drop=True)
assert (kh.matchId.values == ko_.matchId.values).all()
lam_h, lam_a = pred(bt, kh), pred(bt, ka)
# xG-based team strength from group stage (shrunk to mean)
gs = G.groupby("team").agg(xgf=("xG", "mean"), xga=("xga", "mean"), gf=("goals", "mean"), gaa=("ga", "mean"), pts=("points", "sum"))
def score(t, o, a, b):  return gs.loc[t, a] + gs.loc[o, b]
xs_h = np.array([score(t, o, "xgf", "xga") for t, o in zip(kh.team, kh.opp)])
xs_a = np.array([score(t, o, "xgf", "xga") for t, o in zip(ka.team, ka.opp)])
pts_h = np.array([gs.loc[t, "pts"] + gs.loc[t, "gf"] - gs.loc[t, "gaa"] for t in kh.team])
pts_a = np.array([gs.loc[t, "pts"] + gs.loc[t, "gf"] - gs.loc[t, "gaa"] for t in ka.team])
actual_first = (ko_.winner == ko_.homeTeamName).values
acc = {"Poisson team model (goals)": np.mean((lam_h > lam_a) == actual_first),
       "Group-stage xG model": np.mean((xs_h > xs_a) == actual_first),
       "Group points + goal diff.": np.mean((pts_h > pts_a) == actual_first),
       "Always pick first-listed": np.mean(actual_first),
       "Coin flip": 0.5}
# in-sample group accuracy (3-way, as in do-file)
gh, ga_ = G[G.listed_first == 1].reset_index(drop=True), G[G.listed_first == 0].reset_index(drop=True)
lh, la = pred(bt, gh), pred(bt, ga_)
def outcome3(a, b, tol=0.0): return np.where(a - b > tol, 2, np.where(b - a > tol, 0, 1))
act_g = outcome3(gh.goals.values, ga_.goals.values)
R["bt_insample_3way"] = np.mean(outcome3(lh, la) == act_g)
# outcome via Skellam-style probability of draw: predict draw if |diff| < 0.25
R["bt_insample_3way_tol"] = np.mean(outcome3(lh, la, 0.25) == act_g)
R["bt_insample_2way"] = np.mean(((lh > la) == (gh.goals.values > ga_.goals.values))[act_g != 1])
R["bt_acc"] = acc; R["bt_n"] = len(ko_)
R["bt_binom_p"] = {k: stats.binomtest(int(round(v * len(ko_))), len(ko_), 0.5, alternative="greater").pvalue for k, v in acc.items() if k != "Coin flip"}
fig, ax = plt.subplots(figsize=(5.8, 2.8))
names = list(acc)[::-1]; vals = [acc[k] for k in names]
ax.barh(names, vals, color=[GRAY if k in ("Coin flip", "Always pick first-listed") else BLUE for k in names], height=.62)
for y, v in enumerate(vals): ax.text(v + .01, y, f"{v:.0%}  ({round(v*len(ko_))}/{len(ko_)})" if names[y] != "Coin flip" else "50%", va="center", fontsize=8, color=INK2)
ax.set_xlim(0, 1.05); ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.grid(axis="y", visible=False)
ax.set_xlabel("Share of 32 knockout ties called correctly (out-of-sample)")
ax.set_title("Back-test: models fitted on group stage, scored on knockouts", loc="left")
save(fig, "fig6_backtest")

# ================================================================ 9. TOURNAMENT ARC: does group-stage process predict depth?
tm2 = tm.drop(columns=["xga"]).merge(gs.reset_index(), on="team")
tm2["g_xgd"] = tm2.xgf - tm2.xga
gp = G.groupby("team").agg(g_poss=("ball_possession", "mean"), g_shots=("total_shots", "mean")).reset_index()
tm2 = tm2.merge(gp, on="team")
tm2["g_gd"] = tm2.gf - tm2.gaa
op1 = OrderedModel(tm2.deepest, tm2[["g_xgd"]], distr="probit").fit(method="bfgs", disp=0)
op2 = OrderedModel(tm2.deepest, tm2[["g_xgd", "g_poss", "g_shots"]], distr="probit").fit(method="bfgs", disp=0)
op3 = OrderedModel(tm2.deepest, tm2[["pts"]], distr="probit").fit(method="bfgs", disp=0)
op4 = OrderedModel(tm2.deepest, tm2[["pts", "g_xgd"]], distr="probit").fit(method="bfgs", disp=0)
ol_ = smf.ols("deepest ~ g_xgd + g_poss + g_shots", tm2).fit(cov_type="HC1")
class W:  # wrapper to reuse reg_table
    def __init__(s, m, k): s.params, s.bse, s.pvalues, s.nobs = m.params, m.bse, m.pvalues, m.nobs; s.llf = m.llf; s.k = k
    @property
    def aic(s): return -2 * s.llf + 2 * len(s.params)
ws = [W(op1, 1), W(op2, 3), W(op3, 1), W(op4, 2)]
h = reg_table(ws + [ol_], ["(1) Oprobit", "(2) Oprobit", "(3) Oprobit", "(4) Oprobit", "(5) OLS"],
    ["Intercept", "g_xgd", "g_poss", "g_shots", "pts"],
    ["Constant (OLS only)", "Group xG diff. per match", "Group possession (%)", "Group shots per match", "Group points"],
    [("Log-likelihood / R²", lambda m: f"{m.llf:.1f}" if isinstance(m, W) else f(m.rsquared)),
     ("AIC", lambda m: f"{m.aic:.1f}"), ("Observations (teams)", lambda m: f"{int(m.nobs)}")])
T["arc"] = h
R.update(op1_xgd=op1.params.g_xgd, op1_p=op1.pvalues.g_xgd, op2_xgd_p=op2.pvalues.g_xgd, op2_poss_p=op2.pvalues.g_poss,
         op2_shots_p=op2.pvalues.g_shots, op4_xgd=op4.params.g_xgd, op4_xgd_p=op4.pvalues.g_xgd, op4_pts_p=op4.pvalues.pts,
         op3_aic=ws[2].aic, op1_aic=ws[0].aic, op4_aic=ws[3].aic,
         rho_xgd=stats.spearmanr(tm2.g_xgd, tm2.deepest)[0], rho_pts=stats.spearmanr(tm2.pts, tm2.deepest)[0])
fig, ax = plt.subplots(figsize=(5.8, 3.6))
for k in range(6):
    s = tm2[tm2.deepest == k]
    ax.scatter(s.g_xgd, np.full(len(s), k) + rng.uniform(-.15, .15, len(s)), s=30, color=cmap[max(k, 1)], edgecolor=BLUE if k == 0 else "white", lw=.8, zorder=3)
lab_off = {"Spain": (6, 4), "Argentina": (-8, 6), "France": (6, 3), "England": (6, 3), "Turkiye": (6, 3), "Canada": (6, 3), "Belgium": (6, 3)}
for _, r in tm2[tm2.team.isin(lab_off)].iterrows():
    ox, oy = lab_off[r.team]
    ax.annotate(r.team, (r.g_xgd, r.deepest), xytext=(ox, oy), textcoords="offset points", fontsize=7, color=INK2, ha="right" if ox < 0 else "left")
ax.set_yticks(range(6)); ax.set_yticklabels([stage_lab[k] for k in range(5)] + ["Final"])
ax.axvline(0, color=GRAY, lw=.8, ls="--"); ax.grid(axis="y", visible=False)
ax.set_xlabel("Group-stage xG difference per match"); ax.set_ylabel("Furthest stage reached")
ax.set_title(f"Group-stage xG difference vs tournament depth (Spearman ρ = {R['rho_xgd']:.2f})", loc="left")
save(fig, "fig7_arc")

# ================================================================ 10. GROUP vs KNOCKOUT  + INTENSITY TREND
mets = [("match_goals", "Goals"), ("match_xG", "xG"), ("match_shots", "Shots"), ("match_sot", "Shots on target"),
        ("poss_imbalance", "Possession imbalance (pp)"), ("match_cards", "Cards"),
        ("match_tackles", "Tackles won"), ("match_interceptions", "Interceptions")]
h = "<table class='desc'><thead><tr><th>Per-match total</th><th>Group (n=72)</th><th>Knockout (n=32)</th><th>Diff.</th><th>Welch t (p)</th><th>ANOVA F, 6 stages (p)</th><th>Kendall τ<sub>b</sub> trend (p)</th></tr></thead><tbody>"
gk = {}
for v, lab in mets:
    a, b = d.loc[d.group_stage == 1, v], d.loc[d.group_stage == 0, v]
    t_ = stats.ttest_ind(a, b, equal_var=False)
    F = stats.f_oneway(*[g[v].values for _, g in d.groupby("stage_order")])
    kt = stats.kendalltau(d.stage_order, d[v])
    gk[v] = dict(group=a.mean(), ko=b.mean(), p=t_.pvalue, F_p=F.pvalue, tau=kt.statistic, tau_p=kt.pvalue)
    h += (f"<tr><td>{lab}</td><td>{a.mean():.2f} ({a.std():.2f})</td><td>{b.mean():.2f} ({b.std():.2f})</td>"
          f"<td>{b.mean()-a.mean():+.2f}</td><td>{t_.statistic:.2f} ({t_.pvalue:.3f}){stars(t_.pvalue)}</td>"
          f"<td>{F.statistic:.2f} ({F.pvalue:.3f}){stars(F.pvalue)}</td><td>{kt.statistic:+.3f} ({kt.pvalue:.3f}){stars(kt.pvalue)}</td></tr>")
T["stage"] = h + "</tbody></table>"
R["gk"] = gk
# knockout-only OLS trend
for v in ["match_cards", "match_tackles", "match_interceptions", "match_goals"]:
    m = smf.ols(f"{v} ~ stage_order", d[d.knockout == 1]).fit(cov_type="HC1")
    R[f"kotrend_{v}"] = [m.params.stage_order, m.pvalues.stage_order]
# early vs late
d["half"] = np.where(d.match_seq <= 52, "Early", "Late")
el = stats.ttest_ind(d.loc[d.half == "Early", "match_goals"], d.loc[d.half == "Late", "match_goals"], equal_var=False)
R.update(early_goals=d.loc[d.half == "Early", "match_goals"].mean(), late_goals=d.loc[d.half == "Late", "match_goals"].mean(), el_p=el.pvalue)
# group-round trend (rounds 1,2,3)
gr = d[d.group_stage == 1].groupby("matchRound").match_goals.mean(); R["goals_by_md"] = gr.round(2).to_dict()

fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
for ax, (v, lab) in zip(axs.flat, [mets[i] for i in [0, 1, 2, 5, 6, 7]]):
    g = d.groupby("stage_order")[v].agg(["mean", "std", "size"])
    se = g["std"] / np.sqrt(g["size"]); ci = 1.96 * se.fillna(0)
    ax.fill_between(g.index, g["mean"] - ci, g["mean"] + ci, color=BLUE, alpha=.12, lw=0)
    ax.plot(g.index, g["mean"], color=BLUE, lw=2, marker="o", ms=4.5, markeredgecolor="white")
    ax.set_title(lab, fontsize=9, loc="left"); ax.tick_params(labelsize=7)
    ax.set_xticks(range(6)); ax.set_xticklabels(["Grp", "R32", "R16", "QF", "SF/3rd", "F"], fontsize=7)
fig.suptitle("Per-match means by tournament stage (shaded band = 95% CI; final is a single match)", x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(); save(fig, "fig8_stages")

# ================================================================ 11. SIMPLIFIED xG MODEL
xm = smf.poisson("goals ~ np.log1p(shots_inside_box) + np.log1p(shots_outside_box) + np.log1p(shots_on_target) + hit_woodwork", P).fit(disp=0, **cl)
xm2 = smf.poisson("goals ~ np.log1p(shots_inside_box) + np.log1p(shots_outside_box)", P).fit(disp=0, **cl)
P["sxg"] = xm.predict(P); P["sxg_pre"] = xm2.predict(P)
# 10-fold cross-validated version
P["sxg_cv"] = np.nan
folds = rng.permutation(np.repeat(np.arange(10), int(np.ceil(len(d) / 10)))[:len(d)])
fmap = dict(zip(d.matchId, folds)); P["fold"] = P.matchId.map(fmap)
for k in range(10):
    m = smf.poisson("goals ~ np.log1p(shots_inside_box) + np.log1p(shots_outside_box) + np.log1p(shots_on_target) + hit_woodwork", P[P.fold != k]).fit(disp=0)
    P.loc[P.fold == k, "sxg_cv"] = m.predict(P[P.fold == k])
T["sxg"] = reg_table([xm2, xm], ["(1) Pre-shot", "(2) With shot outcome"],
    ["Intercept", "np.log1p(shots_inside_box)", "np.log1p(shots_outside_box)", "np.log1p(shots_on_target)", "hit_woodwork"],
    ["Constant", "ln(1 + shots inside box)", "ln(1 + shots outside box)", "ln(1 + shots on target)", "Hit woodwork (count)"],
    [("Pseudo-R²", lambda m: f(m.prsquared)), ("Observations", lambda m: f"{int(m.nobs)}")])
rr = smf.ols("xG ~ sxg_pre", P).fit()
R.update(sxg_in_el=xm2.params["np.log1p(shots_inside_box)"], sxg_out_el=xm2.params["np.log1p(shots_outside_box)"],
         sxg_sot_el=xm.params["np.log1p(shots_on_target)"], sxg_in_el_full=xm.params["np.log1p(shots_inside_box)"],
         r_sxgpre_xg=P[["sxg_pre", "xG"]].corr().iloc[0, 1], r2_sxgpre_xg=rr.rsquared,
         r_sxg_xgot=P[["sxg", "xGOT"]].corr().iloc[0, 1],
         rmse_xg=np.sqrt(((P.goals - P.xG) ** 2).mean()), rmse_sxg=np.sqrt(((P.goals - P.sxg) ** 2).mean()),
         rmse_sxgcv=np.sqrt(((P.goals - P.sxg_cv) ** 2).mean()), rmse_sxgpre=np.sqrt(((P.goals - P.sxg_pre) ** 2).mean()),
         rmse_mean=np.sqrt(((P.goals - P.goals.mean()) ** 2).mean()),
         rmse_xgot=np.sqrt(((P.dropna(subset=['xGOT']).goals - P.dropna(subset=['xGOT']).xGOT) ** 2).mean()))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
axs[0].scatter(P.xG, P.sxg_pre, s=14, color=BLUE, alpha=.6, edgecolor="white", lw=.5)
lim = [0, max(P.xG.max(), P.sxg_pre.max()) + .2]; axs[0].plot(lim, lim, color=GRAY, ls="--", lw=1)
axs[0].set_xlabel("FotMob xG"); axs[0].set_ylabel("Simplified xG (shot location only)")
axs[0].set_title(f"(a) Pre-shot model, r = {R['r_sxgpre_xg']:.2f}", loc="left", fontsize=9)
lab_ = ["Mean only", "Shot location", "+ shot outcome\n(10-fold CV)", "FotMob xG", "FotMob xGOT"]
vals = [R["rmse_mean"], R["rmse_sxgpre"], R["rmse_sxgcv"], R["rmse_xg"], R["rmse_xgot"]]
axs[1].barh(lab_[::-1], vals[::-1], color=[BLUE, BLUE, AQUA, AQUA, GRAY][::-1] if False else [GRAY, BLUE, BLUE, BLUE, BLUE][::-1], height=.6)
for y, v in enumerate(vals[::-1]): axs[1].text(v + .01, y, f"{v:.3f}", va="center", fontsize=8, color=INK2)
axs[1].set_xlim(0, max(vals) * 1.22); axs[1].grid(axis="y", visible=False)
axs[1].set_xlabel("RMSE vs actual goals (lower = better)"); axs[1].set_title("(b) Prediction error by model", loc="left", fontsize=9)
fig.suptitle("A shot-count 'simplified xG' benchmarked against FotMob's models", x=0.01, ha="left", fontsize=10, fontweight="bold")
fig.tight_layout(); save(fig, "fig9_sxg")

# ================================================================ 12. ORDERED LOGIT + MLOGIT
d["ge1"] = (d.result_ord >= 1).astype(int); d["ge2"] = (d.result_ord >= 2).astype(int)
X = d[["poss_diff", "shots_ot_diff", "cards_diff"]]
ol = OrderedModel(d.result_ord, X, distr="logit").fit(method="bfgs", disp=0, maxiter=500)
ol_or = np.exp(ol.params[:3])
# Brant-style check: two cumulative binary logits, bootstrap the coefficient gap
b1 = smf.logit("ge1 ~ poss_diff + shots_ot_diff + cards_diff", d).fit(disp=0)
b2 = smf.logit("ge2 ~ poss_diff + shots_ot_diff + cards_diff", d).fit(disp=0)
gaps = []
for _ in range(1000):
    s = d.sample(len(d), replace=True, random_state=int(rng.integers(1e9)))
    try:
        g1 = smf.logit("ge1 ~ poss_diff + shots_ot_diff + cards_diff", s).fit(disp=0).params[1:]
        g2 = smf.logit("ge2 ~ poss_diff + shots_ot_diff + cards_diff", s).fit(disp=0).params[1:]
        gaps.append((g1 - g2).values)
    except Exception: pass
gaps = np.array(gaps); obs_gap = (b1.params[1:] - b2.params[1:]).values
cov = np.cov(gaps.T); chi = float(obs_gap @ np.linalg.inv(cov) @ obs_gap)
R["brant_chi2"], R["brant_p"] = chi, 1 - stats.chi2.cdf(chi, 3)
R["brant_each"] = {k: float(2 * (1 - stats.norm.cdf(abs(g) / s))) for k, g, s in zip(X.columns, obs_gap, gaps.std(0))}
R["brant_boot_n"] = len(gaps)
# average marginal effects on P(home win) by finite difference
def probs(m, Xd): return m.model.predict(m.params, exog=Xd)
ame = {}
for c in X.columns:
    eps = 1e-3 * X[c].std(); Xp = X.copy(); Xp[c] += eps; Xm = X.copy(); Xm[c] -= eps
    ame[c] = ((probs(ol, Xp) - probs(ol, Xm)) / (2 * eps)).mean(0)
R["ame"] = {k: v.tolist() for k, v in ame.items()}
pp = probs(ol, X); pred_cls = pp.argmax(1)
R["ol_acc"] = float((pred_cls == d.result_ord).mean()); R["base_acc"] = float(d.result_ord.value_counts(normalize=True).max())
R["ol_pred_draws"] = int((pred_cls == 1).sum())
cm = pd.crosstab(pd.Series(d.result_ord, name="actual"), pd.Series(pred_cls, name="pred")).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0)
nll = OrderedModel(d.result_ord, d[["poss_diff"]] * 0 + rng.normal(0, 1e-6, (len(d), 1)), distr="logit").fit(method="bfgs", disp=0)
R["ol_pseudo_r2"] = 1 - ol.llf / nll.llf; R["ol_aic"] = ol.aic; R["ol_bic"] = ol.bic
mn = smf.mnlogit("result_ord ~ poss_diff + shots_ot_diff + cards_diff", d.assign(result_ord=d.result_ord.map({1: 0, 0: 1, 2: 2}))).fit(disp=0, method="bfgs", maxiter=500)
# base = draw (recoded to 0); equation 0 -> away win(1), 1 -> home win(2)
h = "<table class='reg'><thead><tr><th></th><th>(1) Ordered logit<br>odds ratio</th><th>AME on<br>P(home win)</th><th>(2) Mlogit RRR<br>Away win vs draw</th><th>(2) Mlogit RRR<br>Home win vs draw</th></tr></thead><tbody>"
for i, (c, lab) in enumerate(zip(X.columns, ["Possession diff. (pp)", "Shots-on-target diff.", "Cards diff."])):
    se_or = ol_or[c] * ol.bse[c]
    h += (f"<tr><td>{lab}</td><td>{ol_or[c]:.3f}{stars(ol.pvalues[c])}<br><span class='se'>({se_or:.3f})</span></td>"
          f"<td>{ame[c][2]*100:+.2f} pp</td>")
    for j in [0, 1]:
        b_, s_e, p_ = mn.params.iloc[i + 1, j], mn.bse.iloc[i + 1, j], mn.pvalues.iloc[i + 1, j]
        h += f"<td>{np.exp(b_):.3f}{stars(p_)}<br><span class='se'>({np.exp(b_)*s_e:.3f})</span></td>"
    h += "</tr>"
h += (f"<tr class='stat'><td>Cut-points (logit scale)</td><td colspan='2'>{ol.params.iloc[3]:.3f}; {ol.params.iloc[3]+np.exp(ol.params.iloc[4]):.3f}</td><td colspan='2'></td></tr>"
      f"<tr class='stat'><td>Pseudo-R² (McFadden)</td><td colspan='2'>{R['ol_pseudo_r2']:.3f}</td><td colspan='2'>{mn.prsquared:.3f}</td></tr>"
      f"<tr class='stat'><td>AIC / BIC</td><td colspan='2'>{ol.aic:.1f} / {ol.bic:.1f}</td><td colspan='2'>{mn.aic:.1f} / {mn.bic:.1f}</td></tr>"
      f"<tr class='stat'><td>Observations</td><td colspan='2'>104</td><td colspan='2'>104</td></tr></tbody></table>")
T["ologit"] = h
R.update(ol_or={k: float(v) for k, v in ol_or.items()}, ol_p={k: float(ol.pvalues[k]) for k in X.columns},
         mn_aic=mn.aic, mn_bic=mn.bic, mn_r2=mn.prsquared)
cmh = "<table class='desc small'><thead><tr><th>Actual \\ Predicted</th><th>Away win</th><th>Draw</th><th>Home win</th><th>Total</th></tr></thead><tbody>"
for i, lab in enumerate(["Away win", "Draw", "Home win"]):
    cmh += f"<tr><td>{lab}</td>" + "".join(f"<td>{cm.loc[i, j]}</td>" for j in range(3)) + f"<td>{cm.loc[i].sum()}</td></tr>"
T["confusion"] = cmh + "</tbody></table>"
# Figure 10: predicted probabilities across shots-on-target diff
grid = np.arange(-10, 11)
Xg = pd.DataFrame({"poss_diff": X.poss_diff.mean(), "shots_ot_diff": grid, "cards_diff": X.cards_diff.mean()})
pg = probs(ol, Xg)
fig, ax = plt.subplots(figsize=(5.8, 3.4))
for k, (lab, c) in enumerate([("P(away win)", ORANGE), ("P(draw)", GRAY), ("P(home win)", BLUE)]):
    ax.plot(grid, pg[:, k], color=c, lw=2); ax.text(grid[-1] + .3 if k != 0 else grid[0] - .3, pg[-1 if k != 0 else 0, k], lab, color=INK2, fontsize=8, va="center", ha="left" if k != 0 else "right")
ax.set_xlim(-14.5, 14.5); ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("Shots-on-target differential (first-listed minus second-listed)"); ax.set_ylabel("Predicted probability")
ax.set_title("Ordered-logit outcome probabilities (other covariates at means)", loc="left")
save(fig, "fig10_ologit")

# ================================================================ dashboard data
dash = {"matches": d[["matchId", "matchRound", "stage_order", "match_seq", "homeTeamName", "awayTeamName", "home_goals", "away_goals",
        "xG_home", "xG_away", "xGOT_home", "xGOT_away", "ball_possession_home", "total_shots_home", "total_shots_away",
        "shots_on_target_home", "shots_on_target_away", "passes_home", "passes_away", "match_cards", "match_tackles",
        "match_interceptions", "yellow_cards_home", "yellow_cards_away", "red_cards_home", "red_cards_away",
        "accurate_passes_pct_home", "accurate_passes_pct_away", "touches_opp_box_home", "touches_opp_box_away",
        "tackles_won_home", "tackles_won_away", "interceptions_home", "interceptions_away", "keeper_saves_home", "keeper_saves_away"]]
        .fillna(-1).round(3).to_dict("records"),
        "ko_winners": dict(zip(ko.matchId.astype(str), ko.winner)), "champion": champion,
        "ratings": rat[["team", "att_mult", "def_mult"]].round(3).to_dict("records"),
        "model": {"bt_acc": acc, "ol_or": R["ol_or"], "r_goals_xg": R["r_goals_xg"]}}
json.dump(dash, open("output/dashboard_data.json", "w"))

def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o
json.dump(clean(R), open("output/results.json", "w"), indent=1)
json.dump(T, open("output/tables.json", "w"))
print(json.dumps(clean(R), indent=1)[:9000])
