from pathlib import Path
import sys,zipfile
def package(root):
    root=Path(root)
    target=root/"share_results.zip"
    names=["manifest.json","audit.json","progress.json","summary.csv","mse.csv","coverage.csv",
           "time_summary.csv","paired_comparisons.csv","failures.csv","dataset_diagnostics.csv",
           "completed_cells.csv","replicate_metrics.csv","setup_checks.csv","critical_values_used.json","calibration_audit.json","结果说明.txt","查看图表.html"]
    with zipfile.ZipFile(target,"w",zipfile.ZIP_DEFLATED) as z:
        for name in names:
            p=root/name
            if p.exists():z.write(p,name)
        for p in (root/"cells").glob("*.json"):z.write(p,"cells/"+p.name)
        for p in (root/"setup").glob("*.json"):z.write(p,"setup/"+p.name)
        for p in (root/"figures").glob("*.svg"):z.write(p,"figures/"+p.name)
        for p in root.glob("error_case*.txt"):z.write(p,p.name)
    with zipfile.ZipFile(target) as z:
        if z.testzip() is not None:raise RuntimeError("ZIP integrity check failed")
    return target
if __name__=="__main__":print(package(sys.argv[1]))
