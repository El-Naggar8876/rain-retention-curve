# Analysis plan, frozen 21 Dec 2026 (written before the final runs and before any LSTM result)
Paper: rain kept in the root zone, tested on open soil moisture networks. Target journal: Journal of Hydrology.
1. Data: NOAA USCRN daily01 (snapshot 14 Dec 2026) and ISMN archive (16 Dec 2026), quality flag G only. Stations with at least 3 sensor depths reaching 80 % of the depth Z, and at least 100 usable rain events. Main run Z = 100 cm; second run Z = 50 cm.
2. Event: wet days of 1 mm or more, merged over one dry day; storage read on the day before the rain and two dry days after it; frozen days and gaps excluded.
3. Primary target: measured storage gain Rs = S_after - S_before, limited to 0..P. Secondary target: FAO-25 form (storage gain plus reference ET in the window, limited to 0..P).
4. Room D = station upper limit (95th percentile of storage two days after rain) minus storage before the rain.
5. Models, all scored on stations never used for fitting (5 station folds, GroupKFold):
   a. fixed share of rain; b. bucket min(P, D); c. RULE with no fitted number: Rs = P*D/(P+D);
   d. curve with fitted shape n; e. curve with n and an evaporation loss k;
   f. sensor-free rule: D from a daily water balance of rain and reference ET (capacity and ET factor from the training stations);
   g. gradient boosting (same inputs as e); h. LSTM (see 8).
6. Transfer tests: fit on USCRN, test on all other networks; leave one network out; score by network and by land cover.
7. Checks decided in advance:
   - shared-sensor check: D and Rs both use the storage before the rain; repeat with D taken one day earlier (independent reading), and shuffle D within station (what rain alone explains);
   - upper limit from the first half of each station record, scored on the second half;
   - shape n fitted per station (spread, and loss of skill when n is set to 1);
   - station bootstrap (1000 resamples) for confidence intervals of R2 and RMSE and of differences between models;
   - monthly totals against CROPWAT (USDA-SCS), USDA TR-21, FAO/AGLW and fixed 80 %.
8. LSTM benchmark (fair-test rules): same 5 station folds; inputs are daily rain, reference ET and air temperature for the days before and during the event (sensor-free variant), plus the measured room as a static input (sensor variant); 15 % of training stations held apart for early stopping; lookback and hidden size chosen on the validation stations of fold 1 only from a grid of 4 and then fixed; 3 seeds averaged; outputs limited to 0..P like every other model. Result is reported whichever way it goes.
9. Metrics: R2 (1 - SSE/SST), RMSE, bias on left-out stations; share of rain kept by depletion class for rains of 10 mm or more.
10. Added 21 Dec 2026 after the first run of the 0-50 cm data (before any LSTM run): rain gauge errors are removed with two rules applied to every station: events with more than 300 mm in one day, and station-years with more than 10 days above 100 mm (values up to 47 000 mm per year were found at six station-years).

## Deviations from this plan (written 21 Dec 2026, after the independent check)
Items 1 to 9 were written before the final runs; item 10 was added the same morning after the first 0-50 cm run and before any LSTM run (the file date changed with it).
- The comparison of 11 forms of the curve (step 13) was not planned. The two-parameter form was chosen on the same station folds on which it is reported. Stated in the paper (Sections 2.3 and 4.4).
- The monthly FAO-25 version of the curve (predicted storage gain plus reference ET of the window, limited to rainfall) was defined after the event analysis. The first version (curve applied to deficit plus ET with n = 1) gave a monthly RMSE of 20 mm, worse than CROPWAT (18 mm). Stated in the paper (Sections 2.7 and 4.4), and a reference without soil information was added to Table 4.
- Station bootstrap: 2,000 resamples for skill, 1,000 for the parameters (plan: 1,000).
- Gradient boosting uses 8 inputs (plan: "same inputs as e") and scikit-learn's default early stopping.
- After the independent check, the capacity W and the factor ke of the water balance were chosen again inside the same station folds as all other models (step 11c and step 12), and ke = 1.25 was added to the grid because 1.0 was at its edge. Before this, they came from an earlier script with a different fold split.
- Post hoc descriptions: where the LSTM gains (step 21) and the checks of Table 3 for the fitted curve (step 18).
- LSTM: configuration chosen with one seed on the validation stations of the first fold; these stations are test stations in other folds.
