"""Paired metrics for each design cell; no pooling correlated M/m prefixes."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from engine import Z975,CASES

KEYS=["case","model","dgp","algorithm","method","dist","r","m","M"]
def summarize(root):
    root=Path(root);cfg=json.loads((root/"manifest.json").read_text(encoding="utf8"))["config"]
    summaries=[];coverages=[];pairs=[];failures=[];diagnostics=[];completion=[];replicates=[]
    conditional_mode=cfg["mode"]=="conditional"
    for case in cfg["cases"]:
        rows=[];completed=0
        for path in sorted((root/"cells").glob(f"case{case:02d}_*.json")):
            state=json.loads(path.read_text(encoding="utf8"))
            if state.get("complete"):
                completed+=1;rows.extend(state["rows"])
        completion.append(dict(case=case,completed_cells=completed,planned_cells=cfg["reps"]*len(cfg["r"])))
        if not rows:continue
        df=pd.DataFrame(rows)
        df=df.drop_duplicates(["rep","algorithm","method","dist","r","m","M"])
        if "warmup" in df:df=df[~df.warmup.astype(bool)].copy()
        if df.empty:continue
        required=[f"{name}{j}" for name in ("beta","truth","full","var_cond","var_unc") for j in range(3)]
        for key in required:df[key]=pd.to_numeric(df[key],errors="coerce")
        df["mse_true_row"]=sum((df[f"beta{j}"]-df[f"truth{j}"])**2 for j in range(3))
        df["mse_full_row"]=sum((df[f"beta{j}"]-df[f"full{j}"])**2 for j in range(3))
        if conditional_mode:df["mse_true_row"]=np.nan
        raw_columns=["case","rep","algorithm","method","dist","r","m","M","status","error",
                     "experiment_mode","data_rep","pilot_rep","data_sha256","pilot_sha256",
                     "protected_n","actual_n","J","J_uniform","mse_true_row","mse_full_row","total_seconds",
                     "inner_fits"]+required
        replicates.extend(df[[x for x in raw_columns if x in df]].to_dict("records"))
        assert not df.duplicated(["rep","algorithm","method","dist","r","m","M"]).any()
        for keys,group in df.groupby(KEYS,dropna=False):
            base=dict(zip(KEYS,keys));ok=group[group.status=="ok"]
            item=dict(base,experiment_mode=cfg["mode"],attempted=len(group),success=len(ok),failures=len(group)-len(ok),
                      failure_rate=1-len(ok)/len(group))
            for column,label in (("mse_true_row","mse_unconditional"),("mse_full_row","mse_to_full")):
                vals=ok[column].dropna()
                item[label+"_valid"]=len(vals)
                item[label]=vals.mean()
                item[label+"_mcse"]=vals.std(ddof=1)/np.sqrt(len(vals)) if len(vals)>1 else np.nan
            for column in ("pilot_seconds","score_seconds","design_seconds","sampling_seconds","weight_seconds",
                           "fit_seconds","variance_seconds","total_seconds","point_seconds","actual_n","protected_n","inner_fits"):
                item[column+"_mean"]=ok[column].mean() if len(ok) else np.nan
                item[column+"_median"]=ok[column].median() if len(ok) else np.nan
            item["all_attempts_seconds_mean"]=group.total_seconds.mean()
            item["timing_use"]="formal_serial_timing" if cfg["purpose"]=="timing" else "descriptive_only"
            summaries.append(item)
            if base["algorithm"] not in (2,3) or base["method"]=="Full":continue
            for j in range(3):
                for conditional in ((True,) if conditional_mode else (False,)):
                    target=f"full{j}" if conditional else f"truth{j}"
                    var=f"var_cond{j}" if conditional else f"var_unc{j}"
                    valid=ok[np.isfinite(ok[var])&(ok[var]>=0)&np.isfinite(ok[target])&np.isfinite(ok[f"beta{j}"])]
                    se=np.sqrt(valid[var]);err=(valid[f"beta{j}"]-valid[target]).abs()
                    covered=err<=Z975*se
                    cp=covered.mean() if len(valid) else np.nan
                    coverages.append(dict(base,parameter=f"beta{j+1}",
                        target="fixed_full_given_data_and_design" if conditional else "true_beta",
                        interval_rule="candidate_first_order_normal_95",
                        attempted=len(group),successful_fits=len(ok),valid_intervals=len(valid),
                        invalid_intervals=len(ok)-len(valid),coverage=cp,
                        coverage_mcse=np.sqrt(cp*(1-cp)/len(valid)) if len(valid) else np.nan,
                        coverage_including_failures=covered.sum()/len(group),
                        mean_length=2*Z975*se.mean() if len(valid) else np.nan,
                        bias=(valid[f"beta{j}"]-valid[target]).mean() if len(valid) else np.nan))
        for (algorithm,r,dist,m,M),new in df[df.method=="new"].groupby(["algorithm","r","dist","m","M"]):
            references=[("paper",dist,m,M)]
            if algorithm==3:references.append(("paper_original",dist,m,M))
            if algorithm==3:
                references += [("A_repeat","none",0,M),("L_repeat","none",0,M),
                               ("A","none",0,1),("L","none",0,1),
                               ("A_Pois_repeat","none",0,M),("L_Pois_repeat","none",0,M),
                               ("A_Pois","none",0,1),("L_Pois","none",0,1)]
            elif algorithm==1:references += [("A","none",0,1),("L","none",0,1),
                                            ("A_Pois","none",0,1),("L_Pois","none",0,1)]
            for method,other_dist,other_m,other_M in references:
                other=df[(df.algorithm==algorithm)&(df.r==r)&(df.method==method)&
                         (df.dist==other_dist)&(df.m==other_m)&(df.M==other_M)]
                if other.empty:continue
                matched=new[new.status=="ok"].merge(other[other.status=="ok"],on="rep",suffixes=("_new","_ref"))
                item=dict(case=case,algorithm=algorithm,r=r,dist=dist,m=m,M=M,
                          reference=method,paired_success=len(matched),new_attempted=len(new),reference_attempted=len(other))
                for column,label in (("mse_true_row","unconditional"),("mse_full_row","to_full")):
                    a=matched[column+"_new"];b=matched[column+"_ref"];diff=(a-b).dropna()
                    item[label+"_valid_pairs"]=len(diff)
                    item[label+"_ratio"]=a.mean()/b.mean() if len(b) and b.mean()>0 else np.nan
                    item[label+"_difference"]=diff.mean()
                    sem=diff.std(ddof=1)/np.sqrt(len(diff)) if len(diff)>1 else np.nan
                    item[label+"_difference_mc_low"]=diff.mean()-Z975*sem
                    item[label+"_difference_mc_high"]=diff.mean()+Z975*sem
                pairs.append(item)
        errors=df[df.status!="ok"].groupby(["case","algorithm","method","dist","r","m","M","error"],dropna=False).size().reset_index(name="count")
        failures.extend(errors.to_dict("records"))
        diag=df[(df.method=="new")&(df.algorithm==1)]
        wanted=[x for x in ["case","rep","r","dist","status","error","pilot_error","pilot_n","protected_n","actual_n","J","J_uniform"] if x in diag]
        diagnostics.extend(diag[wanted].to_dict("records"))
    def write(records,name,columns=None):
        frame=pd.DataFrame(records,columns=columns) if columns else pd.DataFrame(records)
        frame.to_csv(root/name,index=False,encoding="utf-8-sig")
        return frame
    s=write(summaries,"summary.csv")
    write(coverages,"coverage.csv")
    write(pairs,"paired_comparisons.csv")
    write(failures,"failures.csv",["case","algorithm","method","dist","r","m","M","error","count"])
    write(diagnostics,"dataset_diagnostics.csv")
    write(completion,"completed_cells.csv")
    write(replicates,"replicate_metrics.csv")
    setup_checks=[]
    for path in sorted((root/"setup").glob("case*.json")):
        state=json.loads(path.read_text(encoding="utf8"))
        setup_checks.append(dict(file=path.name,**{k:state.get(k) for k in
            ("mode","data_rep","pilot_rep","data_sha256","pilot_sha256","pilot_error")}))
    write(setup_checks,"setup_checks.csv")
    fixed_valid=True
    if conditional_mode:
        for case in cfg["cases"]:
            subset=[s for s in setup_checks if s["file"].startswith(f"case{case:02d}_")]
            if subset and (len({x["data_sha256"] for x in subset})!=1 or
                           len({x["pilot_sha256"] for x in subset})!=1):fixed_valid=False
        if not fixed_valid:raise RuntimeError("Conditional data or pilot changed across repetitions")
    if len(s):
        s.to_csv(root/"mse.csv",index=False,encoding="utf-8-sig")
        cols=KEYS+["attempted","success","failure_rate","timing_use"]+[x for x in s if "seconds" in x]
        s[cols].to_csv(root/"time_summary.csv",index=False,encoding="utf-8-sig")
    note=f"""阶段：{cfg['stage']}；模式：{cfg['mode']}。
条件阶段：每个情景固定同一份数据和同一次先导估计；重复仅重新抽样、扰动，MSE与覆盖目标均为固定Full。
无条件阶段：每次重新生成数据并估计先导；MSE与覆盖目标为真实参数。mse_to_full仅为跨数据的辅助误差，不标为严格条件MSE。
条件阶段mse_unconditional为空，无条件阶段不输出固定数据条件覆盖率。
A_Pois/L_Pois：独立伯努利入样，pi=min(1,c*score)，总和r；所抽对象拟合权重1/pi。
A评分为||H0^-1*g||，L评分为||g||；score相对最大值下界1e-12，属于明确的数值稳定化。
A/L仍为有放回参照；*_repeat均匹配外层M次并等权平均，方差解析估计，无内层扰动。
新方法沿用v1：一个先导、一次评分，确定必选集合；外层重新抽样，每个外层固定成员后扰动m次。
新方法与paper使用共同候选方差修正与That外层合并；paper_original保留原文S逆矩阵外层组合。
每个外层的点估计取第一次扰动，内层其余拟合用于方差。这是明确的实现约定，非已核实作者代码。
所有区间仍是候选一阶正态近似；不声称完整理论证明或精确复现作者区间。
必选对象也按所选分布扰动；入样概率1不等于Gamma/Beta权重恒为1。
Full每份数据只拟合一次，在不同r之间复用；条件阶段所有重复的Full相同。
期望人数r不包含额外先导成本；先导拟合和扫描耗时计入，actual_n报告实际唯一人数。
所有失败保留，不通过重新抽样隐藏失败。不同r/扰动共享数据，不视为独立重复。
只有专门timing入口经预热的串行同机计时用于效率比较。匹配M不代表匹配拟合次数。
replicate_metrics.csv为逐次估计和方差对角线，可核查异常；setup_checks.csv核查固定数据和先导指纹。
条件阶段仅固定一份数据每情景，结论依赖该数据和先导；不代表所有固定数据。
"""
    (root/"结果说明.txt").write_text(note,encoding="utf8")
    audit=dict(complete=all(z["completed_cells"]==z["planned_cells"] for z in completion),
               completed_cells=sum(z["completed_cells"] for z in completion),
               planned_cells=sum(z["planned_cells"] for z in completion),
               recorded_summary_groups=len(s),failed_rows=sum(z.get("count",0) for z in failures),
               candidate_inference=True,full_simulation_claim=False,
               experiment_mode=cfg["mode"],fixed_data_and_pilot_verified=fixed_valid if conditional_mode else None)
    (root/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    print("Summary written:",root,flush=True)

if __name__=="__main__":summarize(sys.argv[1])
