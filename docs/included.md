# Index of Metrics, Statistical Techniques and Data Processing Tools Included in `scores`

This page lists all the metrics, statistical techniques and data processing tools included in `scores`.

It is divided into the following sections: [continuous](#continuous), [probability](#probability), [categorical](#categorical), [spatial](#spatial), [dynamics](#dynamics), [statistical tests](#statistical-tests), [processing (tools for preparing data)](#processing-tools-for-preparing-data), [plotting data](#plotting-data), [pandas](#pandas) and [emerging](#emerging).

## Continuous

```{list-table}
:header-rows: 1

* - Name (Alphabetical order)
  - API
  - Tutorial
  - Reference(s)
* - Additive Bias (Mean Error)
  - [API](api.md#scores.continuous.additive_bias)
  - [Tutorial](project:./tutorials/Additive_and_multiplicative_bias.md)
  - [Mean Error (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#meanerror)
* - Anomaly Correlation Coefficient (ACC)
  - [API](api.md#scores.continuous.correlation.anomaly_correlation_coefficient)
  - [Tutorial](project:./tutorials/Anomaly_Correlation_Coefficient.md)
  - [Anomaly correlation (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#AC); [Jolliffe and Stephenson (2012)](https://doi.org/10.1002/9781119960003); [Wilks (2011)](https://doi.org/10.1016/c2010-0-65519-2)
* - Consistent Expectile Score
  - [API](api.md#scores.continuous.consistent_expectile_score)
  - [Tutorial](project:./tutorials/Consistent_Scores.md)
  - [Gneiting (2011)](https://doi.org/10.1198/jasa.2011.r10138); [Taggart (2022)](https://doi.org/10.1002/qj.4206)
* - Consistent Huber Score
  - [API](api.md#scores.continuous.consistent_huber_score)
  - [Tutorial](project:./tutorials/Consistent_Scores.md)
  - [Taggart (2022a)](https://doi.org/10.1002/qj.4206); [Taggart (2022b)](https://doi.org/10.1214/21-EJS1957)
* - Consistent Quantile Score
  - [API](api.md#scores.continuous.consistent_quantile_score)
  - [Tutorial](project:./tutorials/Consistent_Scores.md)
  - [Gneiting (2011)](https://doi.org/10.1198/jasa.2011.r10138); [Taggart (2022)](https://doi.org/10.1002/qj.4206)
* - Flip-Flop Index
  -
  -
  -
* -
    - Flip-Flop Index
  - [API](api.md#scores.continuous.flip_flop_index)
  - [Tutorial](project:./tutorials/Flip_Flop_Index.md)
  - [Griffiths et al. (2019)](https://doi.org/10.1002/met.1732); [Griffiths et al. (2021)](https://doi.org/10.1071/ES21010)
* -
    - Flip-Flop Index - Proportion Exceeding
  - [API](api.md#scores.continuous.flip_flop_index_proportion_exceeding)
  - [Tutorial](project:./tutorials/Flip_Flop_Index.md)
  - [Griffiths et al. (2019)](https://doi.org/10.1002/met.1732); [Griffiths et al. (2021)](https://doi.org/10.1071/ES21010)
* - Interval Score
  - [API](api.md#scores.continuous.interval_score)
  - [Tutorial](project:./tutorials/Quantile_Interval_And_Interval_Score.md)
  - [Gneiting and Raftery (2007) - Section 6.2](https://doi.org/10.1198/016214506000001437)
* - Isotonic Fit, *see Isotonic Regression*
  - &mdash;
  - &mdash;
  - &mdash;
* - Isotonic Regression (Isotonic Fit, Reliability Diagram)
  - [API](api.md#scores.continuous.isotonic_fit)
  - [Tutorial](project:./tutorials/Isotonic_Regression_And_Reliability_Diagrams.md)
  - [de Leeuw et al. (2009)](https://doi.org/10.18637/jss.v032.i05); [Dimitriadis et al. (2020)](https://doi.org/10.1073/pnas.2016191118); [Jordan et al. (2020), version 2](https://doi.org/10.48550/arXiv.1904.04761)
* - Kling–Gupta Efficiency (KGE)
  - [API](api.md#scores.continuous.kge)
  - [Tutorial](project:./tutorials/Kling_Gupta_Efficiency.md)
  - [Gupta et al. (2009)](https://doi.org/10.1016/j.jhydrol.2009.08.003); [Kling et al. (2012)](https://doi.org/10.1016/j.jhydrol.2012.01.011); [Knoben et al. (2019)](https://doi.org/10.5194/hess-23-4323-2019)
* - Mean Absolute Error (MAE)
  - [API](api.md#scores.continuous.mae)
  - [Tutorial](project:./tutorials/Mean_Absolute_Error.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Mean_absolute_error)
* - Mean Elementary Score, *see Murphy Score*
  - &mdash;
  - &mdash;
  - &mdash;
* - Mean Error (Additive Bias)
  - [API](api.md#scores.continuous.mean_error)
  - [Tutorial](project:./tutorials/Additive_and_multiplicative_bias.md)
  - [Mean Error (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#meanerror)
* - Mean Squared Error (MSE)
  - [API](api.md#scores.continuous.mse)
  - [Tutorial](project:./tutorials/Mean_Squared_Error.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Mean_squared_error)
* - Multiplicative Bias
  - [API](api.md#scores.continuous.multiplicative_bias)
  - [Tutorial](project:./tutorials/Additive_and_multiplicative_bias.md)
  - [Multiplicative bias (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#multiplicative_bias)
* - Murphy Score (Mean Elementary Score)
  -
  -
  -
* -
    - Murphy Score (Mean Elementary Score)
  - [API](api.md#scores.continuous.murphy_score)
  - [Tutorial](project:./tutorials/Murphy_Diagrams.md)
  - [Ehm et al. (2016) - Theorem 1](https://doi.org/10.1111/rssb.12154); [Taggart (2022) - Theorem 5.3](https://doi.org/10.1214/21-ejs1957)
* -
    - Murphy Score (Mean Elementary Score) - Theta Values
  - [API](api.md#scores.continuous.murphy_thetas)
  - [Tutorial](project:./tutorials/Murphy_Diagrams.md)
  - [Ehm et al. (2016) - Corollary 2 (p.521)](https://doi.org/10.1111/rssb.12154); [Taggart (2022) - Corollary 5.6](https://doi.org/10.1214/21-ejs1957)
* - Nash-Sutcliffe Model Efficiency Coefficient (NSE)
  - [API](api.md#scores.continuous.nse)
  - [Tutorial](project:./tutorials/NSE.md)
  - [Nash and Sutcliffe (1970)](https://doi.org/10.1016/0022-1694%2870%2990255-6)
* - Pearson's Correlation Coefficient
  - [API](api.md#scores.continuous.correlation.pearsonr)
  - [Tutorial](project:./tutorials/Pearsons_Correlation.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Pearson_correlation_coefficient)
* - Percent Bias (PBIAS)
  - [API](api.md#scores.continuous.pbias)
  - [Tutorial](project:./tutorials/Additive_and_multiplicative_bias.md)
  - [Percent Bias (CRAN hydroGOF)](https://search.r-project.org/CRAN/refmans/hydroGOF/html/pbias.html); [Sorooshian et al. (1993)](https://doi.org/10.1029/92WR02617); [Alfieri et al. (2014)](https://doi.org/10.1016/j.jhydrol.2014.06.035); [Dawson et al. (2007)](https://doi.org/10.1016/j.envsoft.2006.06.008); [Moriasi et al. (2007)](https://doi.org/10.13031/2013.23153)
* - Percent Within X
  - [API](api.md#scores.continuous.percent_within_x)
  - [Tutorial](project:./tutorials/Percent_Within_X.md)
  - &mdash;
* - Pinball Loss, *see Quantile Loss*
  - &mdash;
  - &mdash;
  - &mdash;
* - Quantile Interval Score
  - [API](api.md#scores.continuous.quantile_interval_score)
  - [Tutorial](project:./tutorials/Quantile_Interval_And_Interval_Score.md)
  - [Winkler (1972) ](https://doi.org/10.2307/2284720)
* - Quantile Loss (Quantile Score, Pinball Loss)
  - [API](api.md#scores.continuous.quantile_score)
  - [Tutorial](project:./tutorials/Quantile_Loss.md)
  - [Gneiting (2011) - Theorem 9](https://doi.org/10.1198/jasa.2011.r10138)
* - Quantile-Quantile (QQ) Plots
  - [API](api.md#scores.continuous.qq)
  - [Tutorial](project:./tutorials/Q-Q_plots.md)
  - [Déqué (2011)](https://doi.org/10.1002/9781119960003.ch5)
* - Quantile Score, *see Quantile Loss*
  - &mdash;
  - &mdash;
  - &mdash;
* - Relative Economic Value
  -
  -
  -
* -
    - Relative Economic Value
  - [API](api.md#scores.continuous.relative_economic_value)
  - [Tutorial](project:./tutorials/Relative_Economic_Value_Score.md)
  - [Richardson (2000)](https://doi.org/10.1002/qj.49712656313)
* -
    - Relative Economic Value From Rates
  - [API](api.md#scores.continuous.relative_economic_value_from_rates)
  - [Tutorial](project:./tutorials/Relative_Economic_Value_Score.md)
  - [Richardson (2000)](https://doi.org/10.1002/qj.49712656313)
* - Reliability Diagram, *see Isotonic Regression*
  - &mdash;
  - &mdash;
  - &mdash;
* - Root Mean Squared Error (RMSE)
  - [API](api.md#scores.continuous.rmse)
  - [Tutorial](project:./tutorials/Root_Mean_Squared_Error.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Root-mean-square_deviation)
* - Spearman's Correlation Coefficient
  - [API](api.md#scores.continuous.correlation.spearmanr)
  - [Tutorial](project:./tutorials/Spearmans_Correlation.md)
  - [Spearman (1904)](https://doi.org/10.2307/1412159)
* - Threshold Weighted Absolute Error
  - [API](api.md#scores.continuous.tw_absolute_error)
  - [Tutorial](project:./tutorials/Threshold_Weighted_Scores.md)
  - [Taggart (2022)](https://doi.org/10.1002/qj.4206)
* - Threshold Weighted Expectile Score
  - [API](api.md#scores.continuous.tw_expectile_score)
  - [Tutorial](project:./tutorials/Threshold_Weighted_Scores.md)
  - [Taggart (2022)](https://doi.org/10.1002/qj.4206)
* - Threshold Weighted Huber Loss
  - [API](api.md#scores.continuous.tw_huber_loss)
  - [Tutorial](project:./tutorials/Threshold_Weighted_Scores.md)
  - [Taggart (2022)](https://doi.org/10.1002/qj.4206)
* - Threshold Weighted Quantile Score
  - [API](api.md#scores.continuous.tw_quantile_score)
  - [Tutorial](project:./tutorials/Threshold_Weighted_Scores.md)
  - [Taggart (2022)](https://doi.org/10.1002/qj.4206)
* - Threshold Weighted Squared Error
  - [API](api.md#scores.continuous.tw_squared_error)
  - [Tutorial](project:./tutorials/Threshold_Weighted_Scores.md)
  - [Taggart (2022)](https://doi.org/10.1002/qj.4206)
```

## Probability

```{list-table}
:header-rows: 1

* - Name (Alphabetical order)
  - API
  - Tutorial
  - Reference(s)
* - Brier Score
  - [API](api.md#scores.probability.brier_score)
  - [Tutorial](project:./tutorials/Brier_Score.md)
  - [Brier (1950)](https://doi.org/10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2)
* - Brier Score for Ensembles
  - [API](api.md#scores.probability.brier_score_for_ensemble)
  - [Tutorial](project:./tutorials/Brier_Score.md)
  - [Ferro (2013)](https://doi.org/10.1002/qj.2270)
* - Continuous Ranked Probability Score (CRPS) for Cumulative Distribution Functions (CDFs)
  -
  -
  -
* -
    - Adjust Forecast for CRPS
  - [API](api.md#scores.probability.adjust_fcst_for_crps)
  - &mdash;
  - &mdash;
* -
    - CRPS CDF Brier Decomposition
  - [API](api.md#scores.probability.crps_cdf_brier_decomposition)
  - [Tutorial](project:./tutorials/CRPS_for_CDFs.md)
  - &mdash;
* -
    - CRPS for CDFs
  - [API](api.md#scores.probability.crps_cdf)
  - [Tutorial](project:./tutorials/CRPS_for_CDFs.md)
  - [Matheson and Winkler (1976)](https://doi.org/10.1287/mnsc.22.10.1087); [Gneiting and Ranjan (2011)](https://doi.org/10.1198/jbes.2010.08110)
* -
    - CRPS Step Threshold Weights
  - [API](api.md#scores.probability.crps_step_threshold_weight)
  - &mdash;
  - &mdash;
* - Continuous Ranked Probability Score (CRPS) for Ensembles
  -
  -
  -
* -
    - CRPS for Ensembles
  - [API](api.md#scores.probability.crps_for_ensemble)
  - [Tutorial](project:./tutorials/CRPS_for_Ensembles.md)
  - [Ferro (2014)](https://doi.org/10.1002/qj.2270); [Gneiting and Raftery (2007)](https://doi.org/10.1198/016214506000001437); [Zamo and Naveau (2018)](https://doi.org/10.1007/s11004-017-9709-7)
* -
    - Threshold-Weighted CRPS (twCRPS) for Ensembles
  - [API](api.md#scores.probability.tw_crps_for_ensemble)
  - [Tutorial](project:./tutorials/Threshold_Weighted_CRPS_for_Ensembles.md)
  - [Allen et al. (2023)](https://doi.org/10.1137/22M1532184); [Allen (2024)](https://doi.org/10.18637/jss.v110.i08)
* -
    - Interval-Threshold-Weighted CRPS (twCRPS) for Ensembles
  - [API](api.md#scores.probability.interval_tw_crps_for_ensemble)
  - [Tutorial](project:./tutorials/Threshold_Weighted_CRPS_for_Ensembles.md)
  - [Allen et al. (2023)](https://doi.org/10.1137/22M1532184); [Allen (2024)](https://doi.org/10.18637/jss.v110.i08)
* -
    - Tail-Threshold-Weighted CRPS (twCRPS) for Ensembles
  - [API](api.md#scores.probability.tail_tw_crps_for_ensemble)
  - [Tutorial](project:./tutorials/Threshold_Weighted_CRPS_for_Ensembles.md)
  - [Allen et al. (2023)](https://doi.org/10.1137/22M1532184); [Allen (2024)](https://doi.org/10.18637/jss.v110.i08)
* - Isotonic Fit, *see Isotonic Regression*
  - &mdash;
  - &mdash;
  - &mdash;
* - Isotonic Regression (Isotonic Fit, Reliability Diagram)
  - [API](api.md#scores.probability.isotonic_fit)
  - [Tutorial](project:./tutorials/Isotonic_Regression_And_Reliability_Diagrams.md)
  - [de Leeuw et al. (2009)](https://doi.org/10.18637/jss.v032.i05); [Dimitriadis et al. (2020)](https://doi.org/10.1073/pnas.2016191118); [Jordan et al. (2020), version 2](https://doi.org/10.48550/arXiv.1904.04761)
* - Mean Elementary Score, *see Murphy Score*
  - &mdash;
  - &mdash;
  - &mdash;
* - Murphy Score (Mean Elementary Score)
  -
  -
  -
* -
    - Murphy Score (Mean Elementary Score)
  - [API](api.md#scores.probability.murphy_score)
  - [Tutorial](project:./tutorials/Murphy_Diagrams.md)
  - [Ehm et al. (2016) - Theorem 1](https://doi.org/10.1111/rssb.12154); [Taggart (2022) - Theorem 5.3](https://doi.org/10.1214/21-ejs1957)
* -
    - Murphy Score (Mean Elementary Score) - Theta Values
  - [API](api.md#scores.probability.murphy_thetas)
  - [Tutorial](project:./tutorials/Murphy_Diagrams.md)
  - [Ehm et al. (2016) - Corollary 2 (p.521)](https://doi.org/10.1111/rssb.12154); [Taggart (2022) - Corollary 5.6](https://doi.org/10.1214/21-ejs1957)
* - Probability Integral Transform (PIT)
  -
  -
  -
* -
    - PIT for Ensembles or CDFs
  - [API](api.md#scores.probability.Pit)
  - [Tutorial](project:./tutorials/PIT.md)
  - [Gneiting and Ranjan (2013)](https://doi.org/10.1214/13-EJS823); [Taggart (2022)](https://nla.gov.au/nla.obj-3079961862/view); [Renard et al. (2010)](https://doi.org/10.1029/2009WR008328)
* -
    - PIT for Predictive CDFs Evaluated at Observations
  - [API](api.md#scores.probability.PitFcstAtObs)
  - [Tutorial](project:./tutorials/PIT.md)
  - [Gneiting and Ranjan (2013)](https://doi.org/10.1214/13-EJS823); [Taggart (2022)](https://nla.gov.au/nla.obj-3079961862/view); [Renard et al. (2010)](https://doi.org/10.1029/2009WR008328)
* - Rank Histogram
  - [API](api.md#scores.probability.rank_histogram)
  - [Tutorial](project:./tutorials/Rank_Histogram.md)
  - [Hamill (2001)](https://doi.org/10.1175/1520-0493(2001)129<0550:IORHFV>2.0.CO;2)
* - Receiver (Relative) Operating Characteristic (ROC)
  -
  -
  -
* -
    - ROC Area Under Curve (ROC AUC)
  - [API](api.md#scores.probability.roc_auc)
  - [Tutorial](project:./tutorials/ROC.md)
  - [Hanley and McNeil (1982)](https://doi.org/10.1148/radiology.143.1.7063747); [Mason and Graham (2002)](https://doi.org/10.1256/003590002320603584); [Mann and Whitney (1947)](https://doi.org/10.1214/aoms/1177730491)
* -
    - ROC Curve Data
  - [API](api.md#scores.probability.roc_curve_data)
  - [Tutorial](project:./tutorials/ROC.md)
  - [Fawcett and Niculescu-Mizil (2007)](https://doi.org/10.1007/s10994-007-5011-0); [Gneiting and Vogel (2022)](https://doi.org/10.1007/s10994-021-06115-2); [Hand (2009)](https://doi.org/10.1007/s10994-009-5119-5); [Hand and Anagnostopoulos (2013)](https://doi.org/10.1016/j.patrec.2012.12.004); [Hand and Anagnostopoulos (2023)](https://doi.org/10.1007/s11634-021-00490-3); [Pesce et al. (2010)](https://doi.org/10.1016/j.acra.2010.04.001)
* - Relative Economic Value
  -
  -
  -
* -
    - Relative Economic Value
  - [API](api.md#scores.probability.relative_economic_value)
  - [Tutorial](project:./tutorials/Relative_Economic_Value_Score.md)
  - [Richardson (2000)](https://doi.org/10.1002/qj.49712656313)
* -
    - Relative Economic Value From Rates
  - [API](api.md#scores.probability.relative_economic_value_from_rates)
  - [Tutorial](project:./tutorials/Relative_Economic_Value_Score.md)
  - [Richardson (2000)](https://doi.org/10.1002/qj.49712656313)
* - Reliability Diagram, *see Isotonic Regression*
  - &mdash;
  - &mdash;
  - &mdash;
```

## Categorical

```{list-table}
:header-rows: 1

* - Name (Alphabetical order)
  - API
  - Tutorial
  - Reference(s)
* - Binary Contingency Scores and Binary Contingency Tables
  - [API](api.md#scores.categorical.BinaryContingencyManager); [API](api.md#scores.categorical.BasicContingencyManager)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Methods for dichotomous (yes/no) forecasts](https://jwgfvr.github.io/forecastverification/index.html#Dichotomous)
* -
    - Accuracy (Fraction Correct)
  - [API](api.md#scores.categorical.BasicContingencyManager.accuracy)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Accuracy (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#ACC)
* -
    - Base Rate
  - [API](api.md#scores.categorical.BasicContingencyManager.base_rate)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Hogan and Mason (2011)](https://doi.org/10.1002/9781119960003.ch3)
* -
    - Bias Score (Frequency Bias)
  - [API](api.md#scores.categorical.BasicContingencyManager.bias_score)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Bias Score (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#BIAS)
* -
    - Cohen's Kappa (Heidke Skill Score)
  - [API](api.md#scores.categorical.BasicContingencyManager.cohens_kappa)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Heidke Skill Score (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#HSS)
* -
    - Critical Success Index (Threat Score)
  - [API](api.md#scores.categorical.BasicContingencyManager.critical_success_index)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Threat score (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#CSI)
* -
    - Equitable Threat Score (Gilbert Skill Score)
  - [API](api.md#scores.categorical.BasicContingencyManager.equitable_threat_score)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Hogan et al. (2010)](https://doi.org/10.1175/2009WAF2222350.1); [Equitable Threat score (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#ETS)
* -
    - F1 Score
  - [API](api.md#scores.categorical.BasicContingencyManager.f1_score)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/F-score)
* -
    - False Alarm Rate (Probability of False Detection (POFD))
  - [API](api.md#scores.categorical.BasicContingencyManager.false_alarm_rate)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Probability of false detection (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#POFD)
* -
    - False Alarm Ratio (FAR)
  - [API](api.md#scores.categorical.BasicContingencyManager.false_alarm_ratio)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [False alarm ratio (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#FAR)
* -
    - Forecast Rate
  - [API](api.md#scores.categorical.BasicContingencyManager.forecast_rate)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Hogan and Mason (2011)](https://doi.org/10.1002/9781119960003.ch3)
* -
    - Fraction Correct (Accuracy)
  - [API](api.md#scores.categorical.BasicContingencyManager.fraction_correct)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Accuracy (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#ACC)
* -
    - Frequency Bias (Bias Score)
  - [API](api.md#scores.categorical.BasicContingencyManager.frequency_bias)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Bias Score (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#BIAS)
* -
    - Gilbert Skill Score (Equitable Threat Score)
  - [API](api.md#scores.categorical.BasicContingencyManager.gilberts_skill_score)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Hogan et al. (2010)](https://doi.org/10.1175/2009WAF2222350.1); [Equitable Threat score (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#ETS)
* -
    - Hanssen and Kuipers' Discriminant (Peirce's Skill Score, True Skill Statistic)
  - [API](api.md#scores.categorical.BasicContingencyManager.hanssen_and_kuipers_discriminant)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Hanssen and Kuipers discriminant (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#HK)
* -
    - Heidke Skill Score (Cohen's Kappa)
  - [API](api.md#scores.categorical.BasicContingencyManager.heidke_skill_score)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Heidke skill score (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#HSS)
* -
    - Hit Rate (True Positive Rate, Probability of Detection (POD), Sensitivity, Recall)
  - [API](api.md#scores.categorical.BasicContingencyManager.hit_rate)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Probability of detection (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#POD)
* -
    - Negative Predictive Value
  - [API](api.md#scores.categorical.BasicContingencyManager.negative_predictive_value)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Positive_and_negative_predictive_values); [Monaghan et al. (2021)](https://doi.org/10.3390/medicina57050503)
* -
    - Odds Ratio
  - [API](api.md#scores.categorical.BasicContingencyManager.odds_ratio)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Stephenson (2000)](https://doi.org/10.1175/1520-0434(2000)015<0221:UOTORF>2.0.CO;2)
* -
    - Odds Ratio Skill Score (Yule's Q)
  - [API](api.md#scores.categorical.BasicContingencyManager.odds_ratio_skill_score)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Stephenson (2000)](https://doi.org/10.1175/1520-0434(2000)015<0221:UOTORF>2.0.CO;2)
* -
    - Peirce's Skill Score (True Skill Statistic, Hanssen and Kuipers' Discriminant)
  - [API](api.md#scores.categorical.BasicContingencyManager.peirce_skill_score)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Peirce (1884)](https://doi.org/10.1126/science.ns-4.93.453.b); [Hanssen and Kuipers discriminant (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#HK)
* -
    - Positive Predictive Value (Success Ratio, Precision)
  - [API](api.md#scores.categorical.BasicContingencyManager.positive_predictive_value)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Positive_and_negative_predictive_values); [Success ratio (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#SR); [Monaghan et al. (2021)](https://doi.org/10.3390/medicina57050503)
* -
    - Precision (Success Ratio, Positive Predictive Value)
  - [API](api.md#scores.categorical.BasicContingencyManager.precision)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Precision_and_recall); [Success ratio (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#SR)
* -
    - Probability of Detection (POD) (Hit Rate, True Positive Rate, Sensitivity, Recall)
  - [API](api.md#scores.categorical.BasicContingencyManager.probability_of_detection)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Probability of detection (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#POD)
* -
    - Probability of False Detection (POFD) (False Alarm Rate)
  - [API](api.md#scores.categorical.BasicContingencyManager.probability_of_false_detection)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Probability of false detection (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#POFD)
* -
    - Recall (Hit Rate, Probability of Detection (POD), True Positive Rate, Sensitivity)
  - [API](api.md#scores.categorical.BasicContingencyManager.recall)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Precision_and_recall); [Probability of detection (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#POD)
* -
    - Sensitivity (Hit Rate, Probability of Detection (POD), True Positive Rate, Recall)
  - [API](api.md#scores.categorical.BasicContingencyManager.sensitivity)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Sensitivity_and_specificity); [Monaghan et al. (2021)](https://doi.org/10.3390/medicina57050503)
* -
    - Specificity (True Negative Rate)
  - [API](api.md#scores.categorical.BasicContingencyManager.specificity)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Sensitivity_and_specificity); [Monaghan et al. (2021)](https://doi.org/10.3390/medicina57050503)
* -
    - Success Ratio (Precision, Positive Predictive Value)
  - [API](api.md#scores.categorical.BasicContingencyManager.success_ratio)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Success ratio (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#SR)
* -
    - Symmetric Extremal Dependence Index (SEDI)
  - [API](api.md#scores.categorical.BasicContingencyManager.symmetric_extremal_dependence_index)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Ferro and Stephenson (2011)](https://doi.org/10.1175/WAF-D-10-05030.1)
* -
    - Threat Score (Critical Success Index)
  - [API](api.md#scores.categorical.BasicContingencyManager.threat_score)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Threat score (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#CSI)
* -
    - True Negative Rate (Specificity)
  - [API](api.md#scores.categorical.BasicContingencyManager.true_negative_rate)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Sensitivity_and_specificity)
* -
    - True Positive Rate (Hit Rate, Probability of Detection (POD), Sensitivity, Recall)
  - [API](api.md#scores.categorical.BasicContingencyManager.true_positive_rate)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Probability of detection (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#POD)
* -
    - True Skill Statistic (Peirce's Skill Score, Hanssen and Kuipers' Discriminant)
  - [API](api.md#scores.categorical.BasicContingencyManager.true_skill_statistic)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Hanssen and Kuipers discriminant (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#HK)
* -
    - Yule's Q (Odds Ratio Skill Score)
  - [API](api.md#scores.categorical.BasicContingencyManager.yules_q)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - [Stephenson (2000)](https://doi.org/10.1175/1520-0434(2000)015<0221:UOTORF>2.0.CO;2)
* - FIxed Risk Multicategorical (FIRM)
  - [API](api.md#scores.categorical.firm)
  - [Tutorial](project:./tutorials/FIRM.md)
  - [Taggart et al. (2022)](https://doi.org/10.1002/qj.4266)
* - POD - implementation as used in ROC (***NOTE:*** **Please use contingency table classes instead, this API may be removed in future**)
  - [API](api.md#scores.categorical.probability_of_detection)
  - [Tutorial](project:./tutorials/ROC.md)
  - [Probability of detection (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#POD)
* - POFD - implementation as used in ROC (***NOTE:*** **Please use contingency table classes instead, this API may be removed in future**)
  - [API](api.md#scores.categorical.probability_of_false_detection)
  - [Tutorial](project:./tutorials/ROC.md)
  - [Probability of false detection (WWRP/WGNE Joint Working Group on Forecast Verification Research)](https://jwgfvr.github.io/forecastverification/index.html#POFD)
* - Relative Economic Value
  -
  -
  -
* -
    - Relative Economic Value
  - [API](api.md#scores.categorical.relative_economic_value)
  - [Tutorial](project:./tutorials/Relative_Economic_Value_Score.md)
  - [Richardson (2000)](https://doi.org/10.1002/qj.49712656313)
* -
    - Relative Economic Value From Rates
  - [API](api.md#scores.categorical.relative_economic_value_from_rates)
  - [Tutorial](project:./tutorials/Relative_Economic_Value_Score.md)
  - [Richardson (2000)](https://doi.org/10.1002/qj.49712656313)
* - Risk Matrix Score
  -
  -
  -
* -
    - Risk Matrix Score
  - [API](api.md#scores.categorical.risk_matrix_score)
  - [Tutorial](project:./tutorials/Risk_Matrix_Score.md)
  - [Taggart and Wilke (2025)](https://doi.org/10.5194/nhess-25-2657-2025)
* -
    - Risk Matrix Score - Matrix Weights to Array
  - [API](api.md#scores.categorical.matrix_weights_to_array)
  - [Tutorial](project:./tutorials/Risk_Matrix_Score.md)
  - [Taggart and Wilke (2025)](https://doi.org/10.5194/nhess-25-2657-2025)
* -
    - Risk Matrix Score - Warning Scaling to Weight Array
  - [API](api.md#scores.categorical.weights_from_warning_scaling)
  - [Tutorial](project:./tutorials/Risk_Matrix_Score.md)
  - [Taggart and Wilke (2025)](https://doi.org/10.5194/nhess-25-2657-2025)
* - Stable Equitable Error in Probability Space (SEEPS)
  - [API](api.md#scores.categorical.seeps)
  - [Tutorial](project:./tutorials/SEEPS.md)
  - [Rodwell et al. (2010)](https://doi.org/10.1002/qj.656)
* - Threshold Event Operator
  - [API](api.md#scores.categorical.ThresholdEventOperator)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - &mdash;
* -
    - Make Contingency Manager
  - [API](api.md#scores.categorical.ThresholdEventOperator.make_contingency_manager)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - &mdash;
* -
    - Make Event Tables
  - [API](api.md#scores.categorical.ThresholdEventOperator.make_event_tables)
  - [Tutorial](project:./tutorials/Binary_Contingency_Scores.md)
  - &mdash;
```

## Spatial

```{list-table}
:header-rows: 1

* - Name (Alphabetical order)
  - API
  - Tutorial
  - Reference(s)
* - Fractions Skill Score (FSS)
  -
  -
  -
* -
    - FSS - 2D
  - [API](api.md#scores.spatial.fss_2d)
  - [Tutorial](project:./tutorials/Fractions_Skill_Score.md)
  - [Roberts and Lean (2008)](https://doi.org/10.1175/2007mwr2123.1); [Mittermaier (2021)](https://doi.org/10.1175/mwr-d-18-0106.1)
* -
    - FSS - 2D Binary
  - [API](api.md#scores.spatial.fss_2d_binary)
  - [Tutorial](project:./tutorials/Fractions_Skill_Score.md)
  - &mdash;
* -
    - FSS - 2D Single Field
  - [API](api.md#scores.spatial.fss_2d_single_field)
  - [Tutorial](project:./tutorials/Fractions_Skill_Score.md)
  - [Roberts and Lean (2008)](https://doi.org/10.1175/2007mwr2123.1); [Faggian et al. (2015)](https://doi.org/10.54302/mausam.v66i3.555)
```

## Dynamics

```{list-table}
:header-rows: 1

* - Name (Alphabetical order)
  - API
  - Tutorial
  - Reference(s)
* - Energy Budget
  - [API](api.md#scores.dynamics.energy_components_lat_lon)
  - [Tutorial](project:./tutorials/Energy_Budgets.md)
  - [Trenberth et al. (2002)](https://doi.org/10.1175/1520-0442(2002)015<3343:AOAEBF>2.0.CO;2); [Sha et al. (2025)](https://doi.org/10.1029/2025MS005138); [Taylor (2011)](https://doi.org/10.1007/978-3-642-11640-7_12); [Eldred et al. (2022)](https://doi.org/10.1002/qj.4353)
* - Energy Exchanges
  - [API](api.md#scores.dynamics.energy_exchanges_lat_lon)
  - [Tutorial](project:./tutorials/Energy_Budgets.md)
  - [Taylor (2011)](https://doi.org/10.1007/978-3-642-11640-7_12)
```

## Statistical Tests

```{list-table}
:header-rows: 1

* - Name (Alphabetical order)
  - API
  - Tutorial
  - Reference(s)
* - Diebold Mariano test (for multiple time series of score differentials)
  - [API](api.md#scores.stats.statistical_tests.diebold_mariano)
  - [Tutorial](project:./tutorials/Diebold_Mariano_Test_Statistic.md)
  - [Diebold and Mariano (1995)](https://doi.org/10.1080/07350015.1995.10524599); [Harvey et al. (1997)](https://doi.org/10.1016/S0169-2070(96)00719-4); [Hering and Genton (2011)](https://doi.org/10.1198/TECH.2011.10136)
* - Diebold Mariano test (for single time series of score differentials)
  - [API](api.md#scores.stats.statistical_tests.diebold_mariano_1d)
  - [Tutorial](project:./tutorials/Diebold_Mariano_Test_Statistic.md)
  - [Diebold and Mariano (1995)](https://doi.org/10.1080/07350015.1995.10524599); [Harvey et al. (1997)](https://doi.org/10.1016/S0169-2070(96)00719-4); [Hering and Genton (2011)](https://doi.org/10.1198/TECH.2011.10136)
```

## Processing (tools for preparing data)

```{list-table}
:header-rows: 1

* - Name (Alphabetical order)
  - API
  - Description
* - Aggregate
  - [API](api.md#scores.processing.aggregate)
  - Utilised to calculate weighted or unweighted means in most verification scores.
* - Binary Discretise
  - [API](api.md#scores.processing.binary_discretise)
  - Converts the values of `data` to 0 or 1 for each threshold in `thresholds` according to the operation defined by `mode`.
* - Binary Discretise Proportion
  - [API](api.md#scores.processing.binary_discretise_proportion)
  - Returns the proportion of `data` in each category. The categories are defined by the relationship of data to threshold as specified by the operation `mode`.
* - Block Bootstrap
  - [API](api.md#scores.processing.block_bootstrap)
  - Creates new arrays by repeatedly bootstrapping along specified dimensions and stacking the new arrays along a new "iteration" dimension. Additionally, it includes internal functions for chunk size calculation and handling Dask arrays for chunk size limitation. See the [tutorial](project:./tutorials/Block_Bootstrapping.md).
* - Broadcast and Match Not-a-Number (NaN)
  - [API](api.md#scores.processing.broadcast_and_match_nan)
  - Input xarray data objects are 'matched' - they are broadcast against each other (forced to have the same dimensions), and the position of nans are forced onto all DataArrays. This matching process is applied across all supplied DataArrays, as well as all DataArrays inside supplied Datasets.
* - Comparative Discretise
  - [API](api.md#scores.processing.comparative_discretise)
  - Converts the values of `data` to 0 or 1 based on how they relate to the specified values in `comparison` via the `mode` operator.
* - Cumulative Distribution Functions (CDFs)
  -
  -
* -
    - Add Thresholds
  - [API](api.md#scores.processing.cdf.add_thresholds)
  - Takes a CDF data array with dimension `threshold_dim` and adds values from `new_thresholds`. The CDF is then filled to replace any NaN values. The array `cdf` requires at least 2 non-NaN values along `threshold_dim`.
* -
    - CDF Envelope
  - [API](api.md#scores.processing.cdf.cdf_envelope)
  - Reconstructs CDFs from known points along a predictive distribution.
* -
    - Decreasing CDFs
  - [API](api.md#scores.processing.cdf.decreasing_cdfs)
  - Checks CDF values decrease beyond specified tolerance; that is, whenever the sum of the incremental decreases exceeds tolerarance. Intended use is for CDFs with increasing coordinates along `threshold_dim` dimension, and where either each CDF is always NaN or always non-NaN.
* -
    - Fill CDF
  - [API](api.md#scores.processing.cdf.fill_cdf)
  - Fills NaNs in a CDF of a real-valued random variable along `threshold_dim` with appropriate values between 0 and 1.
* -
    - Integrate Square Piecewise Linear
  - [API](api.md#scores.processing.cdf.integrate_square_piecewise_linear)
  - Calculates integral values and collapses `threshold_dim`.
* -
    - Observed CDF
  - [API](api.md#scores.processing.cdf.observed_cdf)
  - Returns a data array of observations converted into CDF format, such that: returned_value = 0 if threshold < observation, and returned_value = 1 if threshold >= observation.
* -
    - Propagate Not-a-Number (NaN)
  - [API](api.md#scores.processing.cdf.propagate_nan)
  - Propagates the NaN values from a "cdf" variable along the `threshold_dim`.
* -
    - Round Values
  - [API](api.md#scores.processing.cdf.round_values)
  - Round data array to specified precision.
* - Isotonic Fit, *see Isotonic Regression*
  - &mdash;
  - &mdash;
* - Isotonic Regression (Isotonic Fit, Reliability Diagram)
  - [API](api.md#scores.processing.isotonic_fit)
  - See "Isotonic Regression (Isotonic Fit, Reliability Diagram)" entries in [Continuous](#continuous) and [Probability](#probability)
* - Proportion Exceeding
  - [API](api.md#scores.processing.proportion_exceeding)
  - Calculates the proportion of `data` equal to or exceeding `thresholds`.
* - Reliability Diagram, *see Isotonic Regression*
  - &mdash;
  - &mdash;
```

## Plotting Data

```{list-table}
:header-rows: 1

* - Name (Alphabetical order)
  - API
  - Tutorial
  - Reference(s)
* - Murphy Diagrams (Plots of the Murphy Score)
  -
  -
  -
* -
    - Murphy Score (Mean Elementary Score)
  - [API](api.md#scores.plotdata.murphy_score)
  - [Tutorial](project:./tutorials/Murphy_Diagrams.md)
  - [Ehm et al. (2016) - Theorem 1](https://doi.org/10.1111/rssb.12154); [Taggart (2022) - Theorem 5.3](https://doi.org/10.1214/21-ejs1957)
* -
    - Murphy Score (Mean Elementary Score) - Theta Values
  - [API](api.md#scores.plotdata.murphy_thetas)
  - [Tutorial](project:./tutorials/Murphy_Diagrams.md)
  - [Ehm et al. (2016) - Corollary 2 (p.521)](https://doi.org/10.1111/rssb.12154); [Taggart (2022) - Corollary 5.6](https://doi.org/10.1214/21-ejs1957)
* - Quantile-Quantile (QQ) Plots
  - [API](api.md#scores.plotdata.qq)
  - [Tutorial](project:./tutorials/Q-Q_plots.md)
  - [Déqué (2011)](https://doi.org/10.1002/9781119960003.ch5)
* - Rank Histogram
  - [API](api.md#scores.plotdata.rank_histogram)
  - [Tutorial](project:./tutorials/Rank_Histogram.md)
  - [Hamill (2001)](https://doi.org/10.1175/1520-0493(2001)129<0550:IORHFV>2.0.CO;2)
* - Receiver (Relative) Operating Characteristic (ROC)
  - [API](api.md#scores.plotdata.roc)
  - [Tutorial](project:./tutorials/ROC.md)
  - [Fawcett and Niculescu-Mizil (2007)](https://doi.org/10.1007/s10994-007-5011-0); [Gneiting and Vogel (2022)](https://doi.org/10.1007/s10994-021-06115-2); [Hand (2009)](https://doi.org/10.1007/s10994-009-5119-5); [Hand and Anagnostopoulos (2013)](https://doi.org/10.1016/j.patrec.2012.12.004); [Hand and Anagnostopoulos (2023)](https://doi.org/10.1007/s11634-021-00490-3); [Pesce et al. (2010)](https://doi.org/10.1016/j.acra.2010.04.001)
* - Relative Economic Value
  -
  -
  -
* -
    - Relative Economic Value
  - [API](api.md#scores.plotdata.relative_economic_value)
  - [Tutorial](project:./tutorials/Relative_Economic_Value_Score.md)
  - [Richardson (2000)](https://doi.org/10.1002/qj.49712656313)
* -
    - Relative Economic Value From Rates
  - [API](api.md#scores.plotdata.relative_economic_value_from_rates)
  - [Tutorial](project:./tutorials/Relative_Economic_Value_Score.md)
  - [Richardson (2000)](https://doi.org/10.1002/qj.49712656313)

```
## Pandas

```{list-table}
:header-rows: 1

* - Name (Alphabetical order)
  - API
  - Tutorial
  - Reference(s)
* - Mean Absolute Error
  - [API](api.md#scores.pandas.continuous.mae)
  - [Tutorial](project:./tutorials/Pandas_API.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Mean_absolute_error)
* - Mean Squared Error
  - [API](api.md#scores.pandas.continuous.mse)
  - [Tutorial](project:./tutorials/Pandas_API.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Mean_squared_error)
* - Root Mean Squared Error
  - [API](api.md#scores.pandas.continuous.rmse)
  - [Tutorial](project:./tutorials/Pandas_API.md)
  - [Wikipedia](https://en.wikipedia.org/wiki/Root-mean-square_deviation)
```


## Emerging

```{Caution}
  This section of the API contains implementations of novel metrics that are still undergoing mathematical peer review. These implementations may change in line with the peer review process.
```

```{list-table}
:header-rows: 1

* - Name (Alphabetical order)
  - API
  - Tutorial
  - Reference(s)
* - Risk Matrix Score has moved to the [categorical](#categorical) area following peer-reviewed publication
  - &mdash;
  - &mdash;
  - &mdash;
```
