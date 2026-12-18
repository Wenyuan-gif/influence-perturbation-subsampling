S6 自适应与固定必选数量的配对比较

1. 整个压缩包解压到本地短路径，例如 D:\S6。进入 FixedVsAdaptive，双击 START.bat。
2. 已含离线 Python 3.11.9、NumPy 2.3.5 和 SciPy 1.16.3。仅支持 Windows 64 位。无需安装或联网。
3. 只开一个窗口。先验证12条历史记录，再运行三进程。每条结果单独保存，估时在运行48条后显示。
4. 建议接通电源并避免睡眠。中途关闭可在原目录重新双击 START.bat。请保留 results 文件夹，勿修改文件。
5. 看到 DONE: S6_results.zip 后只发该压缩包。若出现报错，发窗口末尾截图。请勿把本运行包作为投稿附件。

Analysis plan for supplementary Table S6
Conditional MSE relative to the full data fit. This is a supplementary comparison motivated by the original results.
Cases 1/3, 5/7 and 9/11 are linear, logistic and probit regression with mean-zero normal or t(3) covariates.
n=10000, pilot=200, r=1000 or 3000, M=20, m=200, gamma weights. Dataset and pilot held fixed per case.
For each design use repetition indices 0 through 199, in order, from the original conditional experiment.
Use IF aggregation based on T in ALL arms, including IF0. IF0 has uniform probabilities but differs from the EP benchmark in aggregation.
IF0/10/25/50 fix the number of top pilot scores at 0/10/25/50 percent of r. Adaptive minimizes J for integer s from 0 through floor(r/2).
Use the same pilot, ranking (ties by record index), sampling uniforms and RNG stream identifiers within a repetition.
Perturbation draws need not match observation by observation because the selected sets and gamma shapes differ.
Source adaptive.csv contains the original conditional replicate_metrics.csv rows for method=new, algorithm=3, gamma, M=20, m=200, restricted to the above cases, budgets and repetitions.
The engine is unchanged. To regenerate an archived fit call study.fit_arm(case,r,rep,'Adaptive') with the bundled Python and engine.
All controls check the first archived fit, full-data target, counts and input hashes. Pilot bitwise agreement is recorded, with numerical checks on estimates and variances.
If s matches Adaptive, the fixed arm is identical under these RNG keys and reuses the archived row. Such ties are not independent evidence of an advantage.
paired.csv gives per-arm coefficients, squared Euclidean errors, first-stage counts and failures. summary.csv uses the same complete repetitions for all five arms within each setting.
ratio_to_adaptive = MSE(arm)/MSE(Adaptive). paired_difference = mean squared error of arm minus that of Adaptive.
MCSE and pointwise 95% paired t intervals refer to Monte Carlo uncertainty of this difference conditional on data and pilot. No adjustment for multiplicity.
designs.csv reports s, share, residual inclusion probability and pilot J. J is not observed MSE. No claims about unconditional risk or relative runtime.
The ZIP contains aggregate results, replicate rows, design details, controls, metadata and sources. No health records are involved.
