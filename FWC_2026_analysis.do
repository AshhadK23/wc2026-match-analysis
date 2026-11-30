/*==============================================================================
  FIFA World Cup 2026 – Process versus Outcome
  Corrected and extended version of FWC_2026_starting_analysis.do
  Author : Ashhad Khalid
  Stata  : 17 or later
  Data   : fotmob_match_stats.csv (104 matches, 48 teams)

  Sections mirror the research paper:
    0  Setup                        6  Possession and winning (RQ4)
    1  Cleaning + data-quality audit 7  Ordered / multinomial outcome model
    2  Stacked team-match panel      8  Team ratings + out-of-sample back-test (RQ5)
    3  Descriptives                  9  Group stage -> tournament depth
    4  Conversion models (RQ1)      10  Group vs knockout, intensity (RQ6)
    5  Listing order & hosts (RQ2), 11  Simplified xG model
       finishing efficiency (RQ3)

  Main corrections to the starting do-file
    - import delimited lower-cases names: xg_home (not xG_home), matchround, ...
    - matchround is a STRING ("1", "1/16", "final"): a numeric stage_order is built
    - stage / stage_order / fotmob_clean.dta are now actually created
    - fouls_* duplicates accurate_passes_*; big_chances_* duplicates touches_opp_box_*
    - no variable is generated twice; prose lines are commented out
    - nptrend is an official command (no ssc install needed)
==============================================================================*/

*---------------------------------------------------------------- 0. Setup
clear all
set more off
version 17
cd "/Users/Ashhad/Documents/Analysis (Projects)"     // <- adjust
capture mkdir "figures"
set scheme s1color

* one-time installs (community-contributed)
capture which esttab
if _rc ssc install estout, replace
capture which brant
if _rc net install spost13_ado, from("https://jslsoc.sitehost.iu.edu/stata") replace

*---------------------------------------------------------------- 1. Cleaning
import delimited "fotmob_match_stats.csv", clear varnames(1)

* --- Data-quality audit: flag duplicated columns before dropping them
count if fouls_home == accurate_passes_home
display "fouls_home identical to accurate_passes_home in " r(N) " of " _N " rows"
count if big_chances_home == touches_opp_box_home
display "big_chances_home identical to touches_opp_box_home in " r(N) " of " _N " rows"
misstable summarize corners_home corners_away xgot_home xgot_away

drop fouls_home fouls_away big_chances_home big_chances_away corners_home corners_away

* --- Split "N (P%)" strings into a count and a percentage
foreach v in accurate_passes accurate_long_passes accurate_crosses ///
             ground_duels_won aerial_won dribbles_succeeded {
    foreach s in home away {
        capture confirm string variable `v'_`s'
        if !_rc {
            gen double `v'_pct_`s' = real(regexs(1)) if regexm(`v'_`s', "\(([0-9]+)%\)")
            gen double tmp         = real(regexs(1)) if regexm(`v'_`s', "^([0-9]+)")
            drop `v'_`s'
            rename tmp `v'_`s'
        }
    }
}

* --- Stage variables (matchround is a string)
gen stage_order = .
replace stage_order = 0 if inlist(matchround, "1", "2", "3")
replace stage_order = 1 if matchround == "1/16"
replace stage_order = 2 if matchround == "1/8"
replace stage_order = 3 if matchround == "1/4"
replace stage_order = 4 if inlist(matchround, "1/2", "bronze")
replace stage_order = 5 if matchround == "final"
label define stagelbl 0 "Group" 1 "R32" 2 "R16" 3 "QF" 4 "SF/3rd" 5 "Final"
label values stage_order stagelbl
gen group_stage = stage_order == 0
gen knockout    = 1 - group_stage
gen str8 stage  = cond(group_stage, "Group", "Knockout")

* chronological order: match-day / round first, then match id
gen chron = .
local i = 0
foreach r in "1" "2" "3" "1/16" "1/8" "1/4" "1/2" "bronze" "final" {
    replace chron = `i' if matchround == "`r'"
    local ++i
}
sort chron matchid
gen match_seq = _n

* --- Match-level constructs (each created ONCE)
gen goal_diff     = home_goals - away_goals
gen xg_diff       = xg_home - xg_away
gen poss_diff     = ball_possession_home - ball_possession_away
gen passes_diff   = passes_home - passes_away
gen shots_ot_diff = shots_on_target_home - shots_on_target_away
gen cards_diff    = (yellow_cards_home + red_cards_home) - (yellow_cards_away + red_cards_away)

gen result_ord = 1 + sign(goal_diff)               // 0 away win, 1 draw, 2 home win
label define resultlbl 0 "Away win" 1 "Draw" 2 "Home win"
label values result_ord resultlbl
gen home_win = result_ord == 2

gen match_goals         = home_goals + away_goals
gen match_xg            = xg_home + xg_away
gen match_shots         = total_shots_home + total_shots_away
gen match_sot           = shots_on_target_home + shots_on_target_away
gen match_cards         = yellow_cards_home + yellow_cards_away + red_cards_home + red_cards_away
gen match_tackles       = tackles_won_home + tackles_won_away
gen match_interceptions = interceptions_home + interceptions_away
gen poss_imbalance      = abs(ball_possession_home - 50)
gen host_match = inlist(hometeamname, "USA", "Mexico", "Canada") | ///
                 inlist(awayteamname, "USA", "Mexico", "Canada")
gen half = cond(match_seq <= 52, "Early", "Late")

save "fotmob_clean.dta", replace

*---------------------------------------------------------------- 2. Stacked team-match panel
* Two rows per match, one from each team's perspective (n = 208).
local stats xg xgot total_shots shots_on_target shots_inside_box shots_outside_box ///
            hit_woodwork ball_possession passes accurate_passes_pct touches_opp_box ///
            yellow_cards red_cards tackles_won interceptions

foreach s in home away {
    local o = cond("`s'" == "home", "away", "home")
    use "fotmob_clean.dta", clear
    gen team    = `s'teamname
    gen opp     = `o'teamname
    gen goals   = `s'_goals
    gen ga      = `o'_goals
    gen xga     = xg_`o'
    gen listed_first = "`s'" == "home"
    foreach v of local stats {
        gen `v' = `v'_`s'
    }
    keep matchid matchround stage_order group_stage knockout match_seq team opp ///
         goals ga xga listed_first `stats'
    tempfile side_`s'
    save `side_`s''
}
use `side_home', clear
append using `side_away'
gen host     = inlist(team, "USA", "Mexico", "Canada")
gen opp_host = inlist(opp,  "USA", "Mexico", "Canada")
gen points   = cond(goals > ga, 3, cond(goals == ga, 1, 0))
encode team, gen(team_id)
encode opp,  gen(opp_id) label(team_id)
gen goals_minus_xg = goals - xg
gen gd_team = goals - ga
gen xgd_team = xg - xga
save "fotmob_panel.dta", replace

*---------------------------------------------------------------- 3. Descriptives
use "fotmob_panel.dta", clear
tabstat goals xg xgot total_shots shots_on_target ball_possession passes ///
        accurate_passes_pct touches_opp_box tackles_won interceptions yellow_cards, ///
        statistics(mean sd min max) columns(statistics)

* first-listed vs second-listed: paired t-tests at match level
use "fotmob_clean.dta", clear
ttest home_goals == away_goals
ttest xg_home == xg_away
tab result_ord

use "fotmob_panel.dta", clear
pwcorr goals xg xgot total_shots shots_on_target touches_opp_box ball_possession, star(.05)

twoway (scatter goals xg, jitter(3) msize(small) mcolor("42 120 214%60")) ///
       (function y = x, range(0 4.6) lpattern(dash) lcolor(gs8)) ///
       (lfit goals xg, lcolor("235 104 52") lwidth(medthick)), ///
       xtitle("Expected goals (FotMob xG)") ytitle("Goals scored") ///
       legend(order(2 "goals = xG" 3 "OLS fit") rows(1)) ///
       title("Goals vs expected goals, team-match level")
graph export "figures/fig1_goals_xg.png", replace width(2000)

*---------------------------------------------------------------- 4. Conversion models (RQ1)
eststo clear
eststo A: regress goals total_shots shots_on_target,      vce(cluster matchid)
eststo B: regress goals xg,                               vce(cluster matchid)
test xg = 1                                               // is xG unbiased?
eststo C: regress goals xg total_shots shots_on_target,   vce(cluster matchid)
eststo D: regress goals xgot,                             vce(cluster matchid)
eststo E: poisson goals xg total_shots shots_on_target,   vce(cluster matchid)
esttab A B C D E, b(3) se(3) star(* 0.10 ** 0.05 *** 0.01) r2 pr2 aic ///
       title("Determinants of goals scored") mtitles("OLS" "OLS" "OLS" "OLS" "Poisson")

*---------------------------------------------------------------- 5. Listing order, hosts, finishing (RQ2-3)
use "fotmob_clean.dta", clear
correlate poss_diff passes_diff                            // r ~ 0.99 -> collinear
eststo clear
eststo H1: regress goal_diff poss_diff passes_diff, vce(robust)
eststo H2: regress goal_diff c.poss_diff##i.host_match passes_diff, vce(robust)
eststo H3: regress goal_diff xg_diff, vce(robust)         // constant = listing advantage net of xG
use "fotmob_panel.dta", clear
eststo H4: regress goals_minus_xg host opp_host listed_first, vce(cluster matchid)
eststo H5: regress gd_team xgd_team host opp_host, noconstant vce(cluster matchid)
esttab H1 H2 H3 H4 H5, b(3) se(3) star(* 0.10 ** 0.05 *** 0.01) r2

* host-nation record
tab points if host

* Finishing efficiency: tournament goals minus xG by team
preserve
    collapse (sum) goals xg xgot ga xga (count) matches = goals (max) deepest = stage_order, by(team)
    gen overperf        = goals - xg
    gen finishing_skill = xgot - xg
    gsort -overperf
    list team goals xg overperf in 1/10, noobs
    gsort overperf
    list team goals xg overperf in 1/10, noobs
    correlate overperf finishing_skill
    save "team_tournament_summary.dta", replace
restore

*---------------------------------------------------------------- 6. Possession and winning (RQ4)
oneway ball_possession points, tabulate                    // team-match level
use "fotmob_clean.dta", clear
ttest ball_possession_home, by(home_win) unequal
eststo clear
eststo L1: logit home_win poss_diff,               vce(robust)
margins, dydx(poss_diff)
eststo L2: logit home_win poss_diff passes_diff,   vce(robust)
eststo L3: logit home_win poss_diff shots_ot_diff, vce(robust)
eststo L4: logit home_win poss_diff xg_diff,       vce(robust)
esttab L1 L2 L3 L4, b(3) se(3) star(* 0.10 ** 0.05 *** 0.01) pr2 aic

*---------------------------------------------------------------- 7. Ordered & multinomial outcome model
ologit result_ord poss_diff shots_ot_diff cards_diff, or
estat ic
brant, detail                                              // proportional-odds test
margins, dydx(poss_diff shots_ot_diff cards_diff) predict(outcome(2))

* predicted probabilities across shots-on-target differential
margins, at(shots_ot_diff = (-10(1)10)) atmeans
marginsplot, recast(line) noci title("Ordered-logit outcome probabilities")
graph export "figures/fig10_ologit.png", replace width(2000)

* classification accuracy
predict p_away p_draw p_home
gen pred_result = cond(p_home >= max(p_away, p_draw), 2, cond(p_away >= p_draw, 0, 1))
tab result_ord pred_result
gen ol_correct = pred_result == result_ord
summarize ol_correct

* multinomial logit: exponentiated coefficients are RELATIVE-RISK RATIOS, not odds ratios
mlogit result_ord poss_diff shots_ot_diff cards_diff, rrr baseoutcome(1)
estat ic

*---------------------------------------------------------------- 8. Team ratings + back-test (RQ5)
use "fotmob_panel.dta", clear
* attack (team) and defence (opponent) fixed effects, all matches
poisson goals i.team_id i.opp_id, vce(cluster matchid)
margins team_id, predict(n)                                // attack leaderboard

* Back-test: estimate on group stage only, predict the 32 knockout ties
poisson goals i.team_id i.opp_id if group_stage == 1
predict lambda, n
keep if knockout == 1
keep matchid match_seq team opp listed_first lambda goals ga
reshape wide team opp lambda goals ga, i(matchid) j(listed_first)
* winner of each tie (penalty shoot-outs inferred from next-round appearance)
gen winner = team1 if goals1 > ga1
replace winner = team0 if goals1 < ga1
tempfile ko
save `ko'
use "fotmob_panel.dta", clear
keep team match_seq
rename team nextteam
tempfile later
save `later'
use `ko', clear
* draws: the team that appears in a later match advanced
foreach k in 1 0 {
    gen adv`k' = 0
}
levelsof matchid if missing(winner), local(drawn)
foreach m of local drawn {
    quietly summarize match_seq if matchid == `m'
    local seq = r(mean)
    quietly levelsof team1 if matchid == `m', local(t1) clean
    preserve
        use `later', clear
        quietly count if nextteam == "`t1'" & match_seq > `seq'
        local adv = r(N) > 0
    restore
    replace winner = cond(`adv', team1, team0) if matchid == `m'
}
gen pick_poisson = cond(lambda1 > lambda0, team1, team0)
gen correct_poisson = pick_poisson == winner
gen correct_first   = team1 == winner
summarize correct_poisson correct_first
* one-sided binomial tests against a coin flip
quietly summarize correct_poisson
bitesti 32 `=r(sum)' 0.5
quietly summarize correct_first
bitesti 32 `=r(sum)' 0.5

*---------------------------------------------------------------- 9. Group stage -> tournament depth
use "fotmob_panel.dta", clear
keep if group_stage == 1
collapse (mean) g_xgf = xg g_xga = xga g_poss = ball_possession g_shots = total_shots ///
         (sum) g_pts = points, by(team)
gen g_xgd = g_xgf - g_xga
merge 1:1 team using "team_tournament_summary.dta", keepusing(deepest) nogen
spearman g_xgd deepest
spearman g_pts deepest
eststo clear
eststo O1: oprobit deepest g_xgd
eststo O2: oprobit deepest g_xgd g_poss g_shots
eststo O3: oprobit deepest g_pts
eststo O4: oprobit deepest g_pts g_xgd
eststo O5: regress deepest g_xgd g_poss g_shots, vce(robust)
esttab O1 O2 O3 O4 O5, b(3) se(3) star(* 0.10 ** 0.05 *** 0.01) aic

*---------------------------------------------------------------- 10. Group vs knockout, intensity (RQ6)
use "fotmob_clean.dta", clear
tabstat match_goals match_xg match_shots match_sot poss_imbalance match_cards ///
        match_tackles match_interceptions, by(stage_order) statistics(mean sd n)
foreach v in match_goals match_xg match_shots match_sot poss_imbalance ///
             match_cards match_tackles match_interceptions {
    display _n as result "==== `v' ===="
    ttest `v', by(group_stage) unequal
    oneway `v' stage_order
    ktau stage_order `v'                                   // Kendall tau-b trend
    nptrend `v', group(stage_order)                        // official command
}
* knockout-only linear trend
foreach v in match_cards match_tackles match_interceptions match_goals {
    regress `v' stage_order if knockout == 1, vce(robust)
}
* early vs late tournament
ttest match_goals, by(half) unequal

preserve
    collapse (mean) match_goals match_xg match_cards match_tackles match_interceptions, by(stage_order)
    twoway connected match_tackles stage_order, xlabel(0(1)5, valuelabel) ///
        title("Tackles won per match by stage")
    graph export "figures/fig8_tackles.png", replace width(2000)
restore

*---------------------------------------------------------------- 11. Simplified xG
use "fotmob_panel.dta", clear
foreach v in shots_inside_box shots_outside_box shots_on_target {
    gen ln_`v' = ln(1 + `v')        // logs avoid explosive extrapolation of the log link
}
poisson goals ln_shots_inside_box ln_shots_outside_box, vce(cluster matchid)
predict sxg_pre, n
poisson goals ln_shots_inside_box ln_shots_outside_box ln_shots_on_target hit_woodwork, ///
        vce(cluster matchid)
predict sxg, n
correlate sxg_pre xg
regress xg sxg_pre
correlate sxg xgot

* 10-fold cross-validation, folds assigned by match
set seed 2026
preserve
    keep matchid
    duplicates drop
    gen fold = mod(_n - 1, 10)
    gen u = runiform()
    sort u
    replace fold = mod(_n - 1, 10)
    keep matchid fold
    tempfile folds
    save `folds'
restore
merge m:1 matchid using `folds', nogen
gen sxg_cv = .
forvalues k = 0/9 {
    quietly poisson goals ln_shots_inside_box ln_shots_outside_box ln_shots_on_target ///
            hit_woodwork if fold != `k'
    quietly predict tmp if fold == `k', n
    quietly replace sxg_cv = tmp if fold == `k'
    drop tmp
}
* RMSE of each model against actual goals
quietly summarize goals
gen mean_only = r(mean)
foreach m in mean_only sxg_pre sxg_cv xg xgot {
    gen se_`m' = (goals - `m')^2
    quietly summarize se_`m'
    display "RMSE `m' = " %6.3f sqrt(r(mean))
}

twoway (scatter sxg_pre xg, msize(small)) (function y = x, range(0 4.6) lpattern(dash)), ///
       xtitle("FotMob xG") ytitle("Simplified xG") legend(off) ///
       title("Simplified xG vs FotMob xG")
graph export "figures/fig9_sxg.png", replace width(2000)

* end of file
