from pathlib import Path
import argparse, zipfile, re, json
import pandas as pd

def standardize(df):
    df = df.copy()
    df.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_") for c in df.columns]
    for c in df.select_dtypes(include=["object"]).columns:
        df[c] = df[c].map(lambda x: x.strip() if isinstance(x, str) else x)
    for c in ("month", "quarter"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce").dt.strftime("%Y-%m-%d")
    for c in ("share_of_messages", "rank", "work_related"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def main():
    ap = argparse.ArgumentParser(description="Clean OpenAI Signals CSV files without overwriting raw data.")
    ap.add_argument("--zip", default="data/raw/data-download-csv(1).zip")
    ap.add_argument("--project-dir", default=".")
    args = ap.parse_args()
    project = Path(args.project_dir).resolve()
    archive = Path(args.zip)
    if not archive.is_absolute():
        archive = project / archive
    extract_dir = project / "data/raw/extracted"
    output_dir = project / "data/processed"
    report_dir = project / "reports"
    extract_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        raise FileNotFoundError(f"ZIP not found: {archive}")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extract_dir)
    files = sorted(extract_dir.rglob("*.csv"))
    profiles, issues = [], []
    for path in files:
        raw = pd.read_csv(path)
        clean = standardize(raw)
        duplicates = int(clean.duplicated().sum())
        if duplicates:
            clean = clean.drop_duplicates()
        out = output_dir / path.name
        clean.to_csv(out, index=False)
        profiles.append({"file_name":path.name,"source_rows":len(raw),"processed_rows":len(clean),
                         "columns":len(raw.columns),"missing_cells":int(raw.isna().sum().sum()),
                         "exact_duplicates_removed":duplicates})
        for col, count in raw.isna().sum().items():
            if count:
                issues.append({"file_name":path.name,"column":col,"issue":"missing_values",
                               "count":int(count),"action":"Retained; not imputed"})
        if "share_of_messages" in clean.columns:
            v = clean["share_of_messages"].dropna()
            n = int(((v < 0) | (v > 1)).sum())
            if n:
                issues.append({"file_name":path.name,"column":"share_of_messages",
                               "issue":"outside_0_1_range","count":n,"action":"Flagged; not clipped"})
    pd.DataFrame(profiles).to_csv(report_dir/"file_profile_summary.csv", index=False)
    pd.DataFrame(issues, columns=["file_name","column","issue","count","action"]).to_csv(report_dir/"data_quality_issues.csv", index=False)
    summary = {"files_processed":len(files),"source_rows":int(sum(x["source_rows"] for x in profiles)),
               "processed_rows":int(sum(x["processed_rows"] for x in profiles)),
               "duplicates_removed":int(sum(x["exact_duplicates_removed"] for x in profiles)),
               "missing_cells_retained":int(sum(x["missing_cells"] for x in profiles))}
    (report_dir/"cleaning_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
