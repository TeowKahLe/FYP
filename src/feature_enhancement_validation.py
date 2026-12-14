"""Step 10: controlled, train-fold selection of engineered features for a tuned hybrid.

Requires prior FYP modules: src.hybrid_enhancement, src.feature_engineering,
and src.evaluation. It never opens data/processed/test.csv. The outer validation
is diagnostic only and cannot alter the selected configuration.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
import json
import re
import time
import numpy as np
import pandas as pd

from src.hybrid_enhancement import Settings, load_data, fit_and_predict
from src.feature_engineering import extend_experiment_data
from src.evaluation import evaluate_predictions, save_reports

GROUPS = {
    "Existing Features": "Existing Features",
    "Momentum": "Momentum and Oscillators",
    "Returns": "Return History",
    "EMA": "EMA Trends",
    "Momentum + Returns + EMA": "Momentum + Returns + EMA",
}


def get_tuned_enhanced_settings(root: Path, *, epochs: int | None = None) -> tuple[Settings, dict]:
    """Choose enhanced architecture optimizer by the TRAIN-only inner-CV score.

    This choice is made using previous optimization files, not Step 10 validation.
    """
    path = root / "results" / "hybrid_optimization_comparison" / "optimization_summary.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run Step 07 or restore its results. "
            "Do not silently replace tuned parameters with arbitrary defaults."
        )
    table = pd.read_csv(path)
    needed = {"architecture", "optimizer", "best_inner_cv_rmse", "best_parameters"}
    if not needed.issubset(table.columns):
        raise ValueError(f"Optimization summary missing {sorted(needed-set(table.columns))}")
    selected = table[table["architecture"].eq("Attention-Spearman-LSTM-XGBoost")].copy()
    selected["best_inner_cv_rmse"] = pd.to_numeric(selected["best_inner_cv_rmse"], errors="raise")
    selected = selected.dropna(subset=["best_inner_cv_rmse"])
    if selected.empty:
        raise ValueError("No trained enhanced-hybrid optimizer record found")
    selected = selected.sort_values(["best_inner_cv_rmse", "optimizer"]).iloc[0]
    params = json.loads(selected["best_parameters"])
    accepted = Settings.__dataclass_fields__.keys()
    unknown = set(params).difference(accepted)
    if unknown:
        raise ValueError(f"Tuned parameter keys are not recognized: {sorted(unknown)}")
    cfg = replace(Settings(), **params)
    # Reuse the MAX_EPOCHS and seed actually used in Step 07, where recorded.
    manifest_path = root / "results" / "hybrid_optimization_comparison" / "methodology_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        overrides = {}
        if "max_epochs" in manifest:
            overrides["epochs"] = int(manifest["max_epochs"])
        if "seed" in manifest:
            overrides["seed"] = int(manifest["seed"])
        cfg = replace(cfg, **overrides)
    if epochs is not None:
        if epochs < 1:
            raise ValueError("epochs must be a positive integer")
        cfg = replace(cfg, epochs=int(epochs))
    proof = {
        "optimizer": str(selected["optimizer"]),
        "inner_cv_rmse": float(selected["best_inner_cv_rmse"]),
        "source": str(path.relative_to(root)),
        "training_budget_source": str(manifest_path.relative_to(root)) if manifest_path.exists() else "Settings defaults; Step 07 methodology manifest was missing",
        "tuned_parameters": params,
        "effective_settings": asdict(cfg),
    }
    return cfg, proof


def training_folds(n: int) -> list[dict]:
    """Two growing-prefix folds: fit, subsequent early-stop, subsequent score.

    One observation is purged between adjacent partitions because the forecast
    target is the next trading session. There is no outer-validation contact.
    """
    if n < 900:
        raise ValueError("At least 900 training rows required for these fixed folds")
    folds=[]
    for i, frac in enumerate((0.60, 0.80), start=1):
        score_start = int(n * frac)
        score_size = min(int(n * 0.10), n-score_start)
        stop_size = max(100, int(n * 0.10))
        stop_start = score_start-stop_size-1
        fit_end = stop_start-1
        if fit_end <= 30:
            raise ValueError("Training history too short for fold definition")
        folds.append({
            "fold": i,
            "fit_idx": np.arange(0, fit_end, dtype=int),
            "stop_idx": np.arange(stop_start, score_start-1, dtype=int),
            "score_idx": np.arange(score_start, score_start+score_size, dtype=int),
        })
    return folds


def _make_data(base: dict, group: str) -> dict:
    if group != "Momentum + Returns + EMA":
        return extend_experiment_data(base, GROUPS[group])
    # Independently engineer only the selected three groups, not volatility features.
    from src.feature_engineering import create_engineered_features, FEATURE_GROUPS
    new = dict(base)
    new["frames"] = base["frames"]
    new["feature_names"] = list(base["feature_names"])
    new["tab"] = {k: v.copy() for k, v in base["tab"].items()}
    e = create_engineered_features(base["aligned"])
    columns=[]
    for group_key in ("Momentum and Oscillators", "Return History", "EMA Trends"):
        columns.extend(FEATURE_GROUPS[group_key])
    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate engineered feature names")
    for split, frame in base["frames"].items():
        row_ids = frame["row_id"].to_numpy(dtype=int)
        subset = e.iloc[row_ids]
        if not np.array_equal(subset["row_id"].to_numpy(dtype=int), row_ids):
            raise ValueError("Engineered feature alignment failure")
        arr = subset[columns].to_numpy(dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"Invalid engineered features: {split}")
        new["tab"][split] = np.column_stack((base["tab"][split], arr))
    new["feature_names"] += columns
    return new


def _prediction_records(pred: pd.DataFrame, *, name: str, split: str, fold: int | None = None) -> list[dict]:
    return [
        {"model":name, "split":split, "fold":fold,
         "feature_date": str(r.date)[:10], "target_date":str(r.target_date)[:10],
         "current_close":float(r.close), "actual":float(r.target_close), "predicted":float(r.predicted)}
        for r in pred.itertuples(index=False)
    ]


def make_figures(results_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d=Path(results_dir)
    figures=d/"figures"; figures.mkdir(parents=True, exist_ok=True)
    scores=pd.read_csv(d/"training_fold_summary.csv").sort_values("mean_RMSE")
    val=pd.read_csv(d/"validation_leaderboard.csv").sort_values("RMSE")
    pred=pd.read_csv(d/"validation_predictions.csv")
    created=[]
    def save(fig,name):
        p=figures/name; fig.savefig(p,dpi=220,bbox_inches="tight"); plt.close(fig); created.append(p)
    def barplot(data,metric,title,name,reverse=False):
        fig,ax=plt.subplots(figsize=(10,5))
        labels=list(data["model"])
        values=data[metric].to_numpy(float)
        ax.barh(labels,values)
        ax.invert_yaxis()
        ax.set_xlabel(metric.replace("_"," ")+ (" (USD/barrel)" if "RMSE" in metric or metric=="MAE" else ""))
        ax.set_title(title)
        width=max(0.005,float(np.ptp(values))*0.15)
        ax.set_xlim(0,max(values)*1.17)
        for i,v in enumerate(values): ax.text(v+width*.1,i,f"{v:.4f}",va="center")
        ax.grid(axis="x",alpha=.2);fig.tight_layout();save(fig,name)
    barplot(scores,"mean_RMSE","Chronological training-fold mean RMSE — selection metric","01_training_fold_rmse.png")
    barplot(val,"RMSE","Outer validation RMSE — exploratory diagnostic","02_validation_rmse.png")
    barplot(val,"MAE","Outer validation MAE — exploratory diagnostic","03_validation_mae.png")
    fig,ax=plt.subplots(figsize=(12,5))
    first=True
    for model,group in pred.groupby("model"):
        group=group.sort_values("target_date")
        x=pd.to_datetime(group["target_date"])
        if first:
            ax.plot(x,group["actual"],c="black",lw=1.7,label="Actual"); first=False
        ax.plot(x,group["predicted"],lw=.95,alpha=.8,label=model)
    ax.set(title="Actual and predicted Brent closing prices — outer validation",ylabel="USD/barrel")
    ax.legend(ncol=2,fontsize=8);fig.autofmt_xdate();fig.tight_layout();save(fig,"04_actual_vs_predicted.png")
    fig,ax=plt.subplots(figsize=(12,5))
    for model,group in pred.groupby("model"):
        group=group.sort_values("target_date")
        x=pd.to_datetime(group["target_date"])
        rolling=np.sqrt(((group["predicted"]-group["actual"])**2).rolling(30,min_periods=30).mean())
        ax.plot(x,rolling,label=model,alpha=.9)
    ax.set(title="30-session rolling RMSE — outer validation",ylabel="USD/barrel")
    ax.legend(ncol=2,fontsize=8);fig.autofmt_xdate();fig.tight_layout();save(fig,"05_rolling_rmse.png")
    fig,ax=plt.subplots(figsize=(10,5))
    for model,group in pred.groupby("model"):
        ax.hist(group["predicted"]-group["actual"],bins=35,histtype="step",lw=1.3,label=model)
    ax.axvline(0,c="black",lw=.8);ax.legend(fontsize=8)
    ax.set(xlabel="Prediction error (USD/barrel)",ylabel="Observations",title="Forecast-error distribution — outer validation")
    fig.tight_layout();save(fig,"06_error_distribution.png")
    fig,ax=plt.subplots(figsize=(10,4))
    means=scores.set_index("model")["mean_RMSE"]
    base=float(means.loc["Existing Features"])
    delta=100*(base-means)/base
    delta=delta.drop("Existing Features").sort_values()
    ax.barh(delta.index,delta.values)
    ax.axvline(0,c="black",lw=.8)
    ax.set(xlabel="RMSE improvement vs existing features (%)",title="Feature enhancement: training-fold improvement")
    fig.tight_layout();save(fig,"07_training_fold_improvement.png")
    return created


def execute(root: Path | str, *, epochs: int | None = None, outer_validation: bool = True):
    """Select features ONLY using training folds; validate without re-selection.

    For each group: 2 internal chronological fits + 1 final outer-validation
    fit. The test set is neither opened nor scored. These are expensive fits.
    """
    root=Path(root).resolve()
    cfg, tuning_proof=get_tuned_enhanced_settings(root,epochs=epochs)
    base=load_data(root)
    out=root/"results"/"feature_enhancement_validation"
    out.mkdir(parents=True,exist_ok=True)
    folds=training_folds(len(base["frames"]["train"]))
    records=[]; fold_rows=[]; used={}; durations=[]
    for name in GROUPS:
        data=_make_data(base,name)
        used[name]={"candidate_feature_names":data["feature_names"]}
        for fold in folds:
            start=time.perf_counter()
            print(f"{name} | training fold {fold['fold']} ...",flush=True)
            pred, _, selected=fit_and_predict(
                data,cfg,attention=True,spearman=True,
                fit_idx=fold["fit_idx"],stop_idx=fold["stop_idx"],
                predict_idx=fold["score_idx"],predict_split="train")
            rec=_prediction_records(pred,name=name,split=f"train_fold_{fold['fold']}",fold=fold["fold"])
            one=evaluate_predictions(pd.DataFrame(rec)).iloc[0]
            fold_rows.append({"model":name,"fold":fold["fold"],
                              "RMSE":float(one.RMSE),"MAE":float(one.MAE),
                              "MAPE_percent":float(one.MAPE_percent),
                              "direction_accuracy_percent":float(one.direction_accuracy_percent),
                              "observations":int(one.observations)})
            records.extend(rec)
            durations.append({"model":name,"fold":fold["fold"],"seconds":time.perf_counter()-start})
            used[name][f"fold_{fold['fold']}_selected"]=[data["feature_names"][i] for i in selected]
    train=pd.DataFrame(fold_rows)
    train.to_csv(out/"training_fold_metrics.csv",index=False)
    fold_summary=train.groupby("model",as_index=False).agg(
        mean_RMSE=("RMSE","mean"),std_RMSE=("RMSE","std"),
        mean_MAE=("MAE","mean"),mean_MAPE_percent=("MAPE_percent","mean"),
        mean_direction_accuracy_percent=("direction_accuracy_percent","mean"))
    fold_summary=fold_summary.sort_values(["mean_RMSE","mean_MAE","model"]).reset_index(drop=True)
    fold_summary.to_csv(out/"training_fold_summary.csv",index=False)
    winner=str(fold_summary.iloc[0]["model"])
    (out/"selected_configuration.json").write_text(json.dumps({
        "selected_feature_configuration":winner,
        "selection_metric":"lowest mean RMSE across two chronological folds inside TRAIN",
        "outer_validation_used_for_selection":False,
        "test_labels_used":False,
        "tuned_architecture":"Attention-Spearman-LSTM-XGBoost",
        "tuned_parameters_from_step07":tuning_proof,
        "feature_groups_evaluated":list(GROUPS),
        "note":"Exploratory research; prior tuning results and outer validation were previously viewed",
    },indent=2),encoding="utf-8")
    if outer_validation:
        val_records=[]
        for name in GROUPS:
            print(f"{name} | outer validation diagnostic ...",flush=True)
            data=_make_data(base,name)
            pred, history, indices=fit_and_predict(data,cfg,attention=True,spearman=True)
            rec=_prediction_records(pred,name=name,split="validation")
            val_records.extend(rec)
            used[name]["validation_selected"]=[data["feature_names"][i] for i in indices]
            pd.DataFrame({"epoch":np.arange(1,len(history["loss"])+1),
                          "train_loss":history["loss"],"inner_stop_loss":history["val_loss"]}).to_csv(
                out/("loss_"+re.sub(r"[^A-Za-z0-9]+","_",name)+".csv"),index=False)
        pd.DataFrame(val_records).to_csv(out/"validation_predictions.csv",index=False)
        metrics=save_reports(out/"validation_predictions.csv",out/"evaluation")
        metrics.sort_values("RMSE").to_csv(out/"validation_leaderboard.csv",index=False)
        figures=make_figures(out)
    else:
        figures=[]
    pd.DataFrame(durations).to_csv(out/"training_runtime.csv",index=False)
    pd.DataFrame(records).to_csv(out/"training_fold_predictions.csv",index=False)
    (out/"selected_features.json").write_text(json.dumps(used,indent=2),encoding="utf-8")
    return fold_summary, (pd.read_csv(out/"validation_leaderboard.csv") if outer_validation else None), figures
