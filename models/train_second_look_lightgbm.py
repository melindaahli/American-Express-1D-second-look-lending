"""Train and evaluate LightGBM as Stage 2 for thin-file applicants.

Stage 1 Logistic Regression scores all applicants. This script trains LightGBM
only on thin-file applicants that time-forward Stage 1 models would refer, then
scores the thin-file applicants actually referred in holdout and test data.
It uses weeks 64-67 for early stopping, 68-69 for parameter selection, 70-72
for probability calibration, and 73-75 to select the second-look cutoff under
the approved-pool default-rate limit. Weeks 76-91 are held out for final
evaluation. The selected model, predictions, metrics, and run configuration
are saved under models/artifacts, data/predictions, and reports/second_look_lightgbm.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "models"))

from splits import SEGMENT, get_features_target_segment, make_splits
from logistic_baseline import apply_calibrator, build_preprocessor, clean_X, fit_calibrator
from drift import drift_adjust, fit_thin_file_drift
from policy import (
    INCLUSION_PENALTY_PER_POINT, MAX_APPROVED_DEFAULT_RATE, SELECTION_DEFAULT_RATE,
    inclusive_profit_score, pick_policy_cutoff,
)
from notebooks.train_lightgbm import DEFAULT_PARAMS, apply_prep, fit_prep


FEATURES_DIR = ROOT_DIR / "data" / "features"
PREDICTIONS_DIR = ROOT_DIR / "data" / "predictions"
ARTIFACTS_DIR = ROOT_DIR / "models" / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports" / "second_look_lightgbm"
STAGE1_PATH = PREDICTIONS_DIR / "logistic_labeled_predictions.csv"
STAGE1_SCORE_PATH = PREDICTIONS_DIR / "logistic_score_predictions.csv"
# labeled splits written by logistic_baseline.py, stacked when STAGE1_PATH does not exist
STAGE1_LABELED_SPLITS = ["train", "calibration", "policy_validation", "holdout"]
LOGISTIC_ARTIFACT_PATH = ARTIFACTS_DIR / "logistic_pipeline.joblib"
SECOND_LOOK_CUTOFF = 0.20
REPAID_VALUE = 2_000
DEFAULT_COST = -8_000
EXCLUDED_FEATURES = [SEGMENT, "external_coverage"]
EARLY_STOP_END_WEEK = 69
MODEL_SELECTION_START_WEEK = 68
CALIBRATION_END_WEEK = 72
TRAIN_ROUTE_WARMUP_END_WEEK = 15
TRAIN_ROUTE_CALIBRATION_WEEKS = 8
TRAIN_ROUTE_FOLD_WEEKS = 8
# Stage 1 columns joined onto the rows; never model inputs
STAGE1_COLUMNS = ["p_default", "first_pass_approve", "p_stage1"]

# LightGBM starts from the Stage 1 log-odds (init_score) and learns corrections to it
PROBABILITY_CLIP = 1e-4
CALIBRATION_METHOD = "sigmoid"
CORRECTION_PARAMS = {**DEFAULT_PARAMS, "metric": "binary_logloss", "learning_rate": 0.02}
MAX_BOOST_ROUNDS = 5_000
EARLY_STOPPING_ROUNDS = 200
TRAIN_POPULATIONS = ("referred", "all_thin_file")
# True: LightGBM corrects the Stage 1 score; False: LightGBM on its own
STAGE1_SCORE_OPTIONS = (True, False)
CUTOFF_GRID = np.round(np.arange(0.10, 0.4001, 0.005), 3)
CANDIDATES = (
    {"num_leaves": 7, "min_child_samples": 300},
    {"num_leaves": 15, "min_child_samples": 200, "lambda_l2": 10.0},
    {"num_leaves": 15, "min_child_samples": 500, "feature_fraction": 0.5},
    {"num_leaves": 31, "min_child_samples": 300, "lambda_l2": 10.0, "feature_fraction": 0.6},
)


def stage1_margin(p_stage1) -> np.ndarray:
    """Stage 1 probability of default as log-odds, the starting point for LightGBM."""
    p = np.clip(np.asarray(p_stage1, dtype=float), PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    return np.log(p / (1 - p))


def predict_with_base(
    model: lgb.Booster, X: pd.DataFrame, p_stage1, num_iteration=None, use_stage1_score: bool = True
) -> np.ndarray:
    """Probability of default: Stage 1 log-odds plus the LightGBM correction.

    With use_stage1_score=False the model is independent of Stage 1 and the base is 0.
    """
    correction = np.asarray(model.predict(X, raw_score=True, num_iteration=num_iteration))
    base = stage1_margin(p_stage1) if use_stage1_score else 0.0
    return 1 / (1 + np.exp(-(base + correction)))


def train_correction(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    p_train,
    X_early: pd.DataFrame,
    y_early: pd.Series,
    p_early,
    params: dict,
    use_stage1_score: bool = True,
) -> lgb.Booster:
    """Fit LightGBM on top of the Stage 1 score (or on its own), early-stopping on LogLoss only."""
    train_data = lgb.Dataset(
        X_train, y_train, init_score=stage1_margin(p_train) if use_stage1_score else None
    )
    early_data = lgb.Dataset(
        X_early, y_early, init_score=stage1_margin(p_early) if use_stage1_score else None,
        reference=train_data,
    )
    return lgb.train(
        {**CORRECTION_PARAMS, **params},
        train_data,
        num_boost_round=MAX_BOOST_ROUNDS,
        valid_sets=[early_data],
        valid_names=["early_stop"],
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False)
        ],
    )


def benchmark_profit(stage1: pd.DataFrame, extra_approvals: int) -> float:
    """Stage 1 plus the same number of referred thin-file applicants with the lowest Stage 1 score."""
    referred = stage1.loc[(stage1[SEGMENT] == 1) & ~stage1["first_pass_approve"]]
    chosen = referred.nsmallest(extra_approvals, "p_default")["case_id"]
    approved = stage1["first_pass_approve"] | stage1["case_id"].isin(chosen)
    target = stage1.loc[approved, "target"]
    return float((target == 0).sum() * REPAID_VALUE + (target == 1).sum() * DEFAULT_COST)


def read_stage1_file(path: Path) -> pd.DataFrame:
    """Read one Stage 1 predictions file, or build the labeled one from the per-split files.

    logistic_baseline.py writes one file per split (logistic_{split}_predictions.csv)
    rather than a single labeled file, so when the default combined file is missing
    the labeled splits are stacked instead.
    """
    if path.is_file():
        return pd.read_csv(path)
    if path != STAGE1_PATH:
        raise FileNotFoundError(f"Missing {path}")
    split_files = [PREDICTIONS_DIR / f"logistic_{split}_predictions.csv" for split in STAGE1_LABELED_SPLITS]
    missing = [str(p) for p in split_files if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing Stage 1 prediction file(s):\n  " + "\n  ".join(missing)
            + "\n\nRun models/logistic_baseline.py first."
        )
    return pd.concat([pd.read_csv(p) for p in split_files], ignore_index=True)


def load_stage1_predictions(path: Path) -> pd.DataFrame:
    predictions = read_stage1_file(path)
    if "p_default" not in predictions and "predicted_default_probability" in predictions:
        predictions = predictions.rename(
            columns={"predicted_default_probability": "p_default"}
        )
    required = ["case_id", "p_default", "first_pass_approve"]
    missing = [column for column in required if column not in predictions]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    if predictions["case_id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate case_id values")
    predictions["first_pass_approve"] = predictions["first_pass_approve"].astype(bool)
    optional = [column for column in (SEGMENT,) if column in predictions]
    return predictions[required + optional]


def attach_stage1_routes(frame: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Join first-stage routes to a labeled time split and verify complete coverage."""
    route_columns = ["case_id", "p_default", "first_pass_approve"]
    routed = frame.merge(
        predictions[route_columns],
        on="case_id",
        how="left",
        validate="one_to_one",
    )
    if routed["first_pass_approve"].isna().any():
        raise ValueError("Stage 1 predictions do not cover every requested applicant")
    routed["first_pass_approve"] = routed["first_pass_approve"].astype(bool)
    return routed


def make_time_forward_train_routes(
    train_df: pd.DataFrame,
    logistic_artifact: dict,
) -> pd.DataFrame:
    """Generate out-of-time Stage 1 routes for Stage 2 training rows."""
    threshold = float(logistic_artifact["stage1_threshold"])
    regularization = float(logistic_artifact["model"].C)
    routed_folds = []
    first_score_week = TRAIN_ROUTE_WARMUP_END_WEEK + TRAIN_ROUTE_CALIBRATION_WEEKS + 1
    last_train_week = int(train_df["WEEK_NUM"].max())

    for score_start in range(first_score_week, last_train_week + 1, TRAIN_ROUTE_FOLD_WEEKS):
        score_end = min(score_start + TRAIN_ROUTE_FOLD_WEEKS - 1, last_train_week)
        calibration_start = score_start - TRAIN_ROUTE_CALIBRATION_WEEKS
        historical = train_df.loc[train_df["WEEK_NUM"] < calibration_start]
        calibration_frame = train_df.loc[
            train_df["WEEK_NUM"].between(calibration_start, score_start - 1)
        ]
        score_frame = train_df.loc[
            train_df["WEEK_NUM"].between(score_start, score_end)
        ]
        X_historical, y_historical, _ = get_features_target_segment(historical)
        X_calibration, y_calibration, _ = get_features_target_segment(calibration_frame)
        X_score, _, _ = get_features_target_segment(score_frame)
        X_historical = clean_X(X_historical)
        X_calibration = clean_X(X_calibration)
        X_score = clean_X(X_score)

        preprocessor, _, _ = build_preprocessor(X_historical)
        historical_matrix = np.asarray(
            preprocessor.fit_transform(X_historical), dtype=np.float32
        )
        calibration_matrix = np.asarray(
            preprocessor.transform(X_calibration), dtype=np.float32
        )
        score_matrix = np.asarray(preprocessor.transform(X_score), dtype=np.float32)
        model = LogisticRegression(
            C=regularization,
            solver="lbfgs",
            max_iter=1_000,
            random_state=42,
        )
        model.fit(historical_matrix, y_historical)
        calibration_raw = model.predict_proba(calibration_matrix)[:, 1]
        raw_probability = model.predict_proba(score_matrix)[:, 1]
        calibrator = fit_calibrator(
            "isotonic",
            calibration_raw,
            y_calibration,
        )
        probability = calibrator.predict(raw_probability)
        fold_routes = score_frame[["case_id", "WEEK_NUM", SEGMENT, "target"]].copy()
        fold_routes["p_stage1"] = probability
        fold_routes["first_pass_approve"] = probability < threshold
        routed_folds.append(fold_routes)
        print(
            f"Stage 1 time-forward routes weeks {score_start}-{score_end}: "
            f"fit through week {int(historical['WEEK_NUM'].max())}, "
            f"calibrated on weeks {calibration_start}-{score_start - 1}, "
            f"scored {len(score_frame):,} applicants"
        )

    if not routed_folds:
        raise ValueError("Training data is too short to create time-forward Stage 1 routes")
    return pd.concat(routed_folds, ignore_index=True)


def load_stage1_holdout(path: Path, holdout: pd.DataFrame) -> pd.DataFrame:
    predictions = pd.read_csv(path)
    if "p_default" not in predictions and "predicted_default_probability" in predictions:
        predictions = predictions.rename(
            columns={"predicted_default_probability": "p_default"}
        )
    required = ["case_id", "p_default", "first_pass_approve"]
    missing = [column for column in required if column not in predictions]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    holdout_metadata = holdout[["case_id", "target", SEGMENT]]
    routed = predictions[required].merge(
        holdout_metadata,
        on="case_id",
        how="inner",
        validate="one_to_one",
    )
    if len(routed) != len(holdout_metadata):
        raise ValueError(f"{path} does not cover every holdout applicant")
    routed["first_pass_approve"] = routed["first_pass_approve"].astype(bool)
    return routed


def model_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features, target, _ = get_features_target_segment(frame)
    features = features.drop(columns=EXCLUDED_FEATURES + STAGE1_COLUMNS, errors="ignore")
    return features, target


def metrics_for_group(
    target: pd.Series,
    probabilities: np.ndarray,
    group: str,
    version: str,
    cutoff: float,
) -> dict:
    approved = probabilities < cutoff
    return {
        "group": group,
        "version": version,
        "rows": len(target),
        "default_rate": float(target.mean()),
        "mean_predicted_default": float(probabilities.mean()),
        "roc_auc": roc_auc_score(target, probabilities),
        "pr_auc": average_precision_score(target, probabilities),
        "logloss": log_loss(target, probabilities, labels=[0, 1]),
        "brier": brier_score_loss(target, probabilities),
        "second_look_approval_rate": float(approved.mean()),
        "default_rate_of_second_look_approvals": (
            float(target[approved].mean()) if approved.any() else np.nan
        ),
    }


def two_stage_metrics(
    stage1: pd.DataFrame,
    second_probabilities: pd.Series,
    second_cutoff: float,
) -> dict:
    frame = stage1.merge(
        second_probabilities.rename("p_second"),
        left_on="case_id",
        right_index=True,
        how="left",
        validate="one_to_one",
    )
    thin = frame[SEGMENT].eq(1).to_numpy()
    first_approved = frame["first_pass_approve"].to_numpy()
    rescued = thin & ~first_approved & (frame["p_second"].to_numpy() < second_cutoff)
    approved = first_approved | rescued
    target = frame["target"].to_numpy()
    segment = frame[SEGMENT].to_numpy()
    repaid = target == 0
    established_repaid = repaid & (segment == 0)
    thin_repaid = repaid & (segment == 1)
    approved_repaid = approved & repaid
    approved_default = approved & (target == 1)
    established_approval = float(approved[established_repaid].mean())
    thin_approval = float(approved[thin_repaid].mean())
    return {
        "second_cutoff": second_cutoff,
        "rows": len(frame),
        "approved_count": int(approved.sum()),
        "approval_rate": float(approved.mean()),
        "default_rate_of_approved": float(target[approved].mean()) if approved.any() else np.nan,
        "expected_profit": float(
            approved_repaid.sum() * REPAID_VALUE + approved_default.sum() * DEFAULT_COST
        ),
        "established_repayers_approved": established_approval,
        "thin_file_repayers_approved": thin_approval,
        "inclusion_gap": established_approval - thin_approval,
        "rescued": int(rescued.sum()),
        "rescued_default_rate": float(target[rescued].mean()) if rescued.any() else np.nan,
        "inclusive_profit_score": float(inclusive_profit_score(
            approved_repaid.sum() * REPAID_VALUE + approved_default.sum() * DEFAULT_COST,
            established_approval - thin_approval,
        )),
    }


def run(
    stage1_path: Path = STAGE1_PATH,
    second_cutoff: float = SECOND_LOOK_CUTOFF,
    logistic_artifact_path: Path = LOGISTIC_ARTIFACT_PATH,
    max_approved_default_rate: float = MAX_APPROVED_DEFAULT_RATE,
    selection_default_rate: float = SELECTION_DEFAULT_RATE,
) -> None:
    train_df = pd.read_csv(FEATURES_DIR / "train_features.csv", low_memory=False)
    test_df = pd.read_csv(FEATURES_DIR / "test_features.csv", low_memory=False)
    splits = make_splits(train_df, test_df)
    if not logistic_artifact_path.is_file():
        raise FileNotFoundError(
            f"Missing {logistic_artifact_path}. Run models/logistic_baseline.py first."
        )
    if not STAGE1_SCORE_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {STAGE1_SCORE_PATH}. Score the unlabeled test split with the logistic model first."
        )

    logistic_artifact = joblib.load(logistic_artifact_path)
    stage1_predictions = load_stage1_predictions(stage1_path)
    train_routes = make_time_forward_train_routes(splits["train"], logistic_artifact)
    # every thin-file train row with its out-of-time Stage 1 score (as p_default)
    train_thin_routes = train_routes.loc[
        train_routes[SEGMENT] == 1, ["case_id", "p_stage1", "first_pass_approve"]
    ].rename(columns={"p_stage1": "p_default"})
    train_thin_frame = splits["train"].merge(
        train_thin_routes, on="case_id", how="inner", validate="one_to_one"
    )
    train_referral_frame = train_thin_frame.loc[~train_thin_frame["first_pass_approve"]].copy()

    tune_routes = attach_stage1_routes(splits["tune"], stage1_predictions)
    early_stop_frame = tune_routes.loc[tune_routes["WEEK_NUM"] < MODEL_SELECTION_START_WEEK]
    model_selection_frame = tune_routes.loc[
        tune_routes["WEEK_NUM"].between(MODEL_SELECTION_START_WEEK, EARLY_STOP_END_WEEK)
    ]
    calibration_frame = tune_routes.loc[
        (tune_routes["WEEK_NUM"] > EARLY_STOP_END_WEEK)
        & (tune_routes["WEEK_NUM"] <= CALIBRATION_END_WEEK)
    ]
    policy_frame = tune_routes.loc[tune_routes["WEEK_NUM"] > CALIBRATION_END_WEEK]

    def thin(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[frame[SEGMENT] == 1].copy()

    def referred_thin(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.loc[(frame[SEGMENT] == 1) & ~frame["first_pass_approve"]].copy()

    early_stop_referrals = referred_thin(early_stop_frame)
    model_selection_referrals = referred_thin(model_selection_frame)
    calibration_referrals = referred_thin(calibration_frame)
    policy_referrals = referred_thin(policy_frame)
    if not len(train_referral_frame) or not len(early_stop_referrals):
        raise ValueError("No routed thin-file applicants are available for model fitting")
    if not len(model_selection_referrals) or model_selection_referrals["target"].nunique() < 2:
        raise ValueError("Candidate-selection weeks need both repayment and default referrals")
    if calibration_referrals["target"].nunique() < 2:
        raise ValueError("Calibration weeks need both repayment and default outcomes")
    if policy_referrals["target"].nunique() < 2:
        raise ValueError("Policy-validation weeks need both repayment and default outcomes")

    # who LightGBM learns from: only the applicants Stage 1 refers, or every thin-file applicant
    train_populations = {
        "referred": train_referral_frame,
        "all_thin_file": train_thin_frame,
    }
    # rows from weeks 64-69 added to the final fit, for each population
    later_populations = {
        "referred": [early_stop_referrals, model_selection_referrals],
        "all_thin_file": [thin(early_stop_frame), thin(model_selection_frame)],
    }

    X_train_all, _ = model_data(train_thin_frame)
    prep_rules = fit_prep(X_train_all)

    def prepared(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, np.ndarray]:
        X, y = model_data(frame)
        return apply_prep(X, prep_rules), y, frame["p_default"].to_numpy()

    X_early, y_early, p_early_stage1 = prepared(early_stop_referrals)
    X_selection, y_selection, p_selection_stage1 = prepared(model_selection_referrals)
    X_calibration, y_calibration, p_calibration_stage1 = prepared(calibration_referrals)
    baseline_loss = log_loss(y_selection, np.clip(p_selection_stage1, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP), labels=[0, 1])
    baseline_auc = roc_auc_score(y_selection, p_selection_stage1)

    tuning_rows = []
    print(
        "Routed thin-file applicants: "
        f"train referred={len(train_referral_frame):,}, train all thin-file={len(train_thin_frame):,}, "
        f"early-stop={len(y_early):,}, candidate-selection={len(y_selection):,}, "
        f"calibration={len(calibration_referrals):,}, "
        f"policy-validation={len(policy_referrals):,}"
    )
    print(f"Stage 1 alone on candidate-selection weeks: LogLoss={baseline_loss:.5f}, AUC={baseline_auc:.4f}")
    candidate_id = 0
    for use_stage1_score in STAGE1_SCORE_OPTIONS:
        for population in TRAIN_POPULATIONS:
            X_train, y_train, p_train_stage1 = prepared(train_populations[population])
            for candidate in CANDIDATES:
                candidate_model = train_correction(
                    X_train, y_train, p_train_stage1,
                    X_early, y_early, p_early_stage1,
                    candidate, use_stage1_score,
                )
                selection_probability = predict_with_base(
                    candidate_model, X_selection, p_selection_stage1,
                    num_iteration=candidate_model.best_iteration,
                    use_stage1_score=use_stage1_score,
                )
                candidate_loss = log_loss(y_selection, selection_probability, labels=[0, 1])
                tuning_rows.append(
                    {
                        "candidate": candidate_id,
                        "use_stage1_score": use_stage1_score,
                        "train_population": population,
                        "params": repr(candidate),
                        "param_dict": candidate,
                        "best_iteration": candidate_model.best_iteration,
                        "selection_logloss": candidate_loss,
                        "selection_roc_auc": roc_auc_score(y_selection, selection_probability),
                        "baseline_logloss": baseline_loss,
                        "baseline_roc_auc": baseline_auc,
                    }
                )
                kind = "stacked" if use_stage1_score else "independent"
                print(
                    f"Candidate {candidate_id} ({kind}, {population}, {candidate}): "
                    f"best_iteration={candidate_model.best_iteration}, "
                    f"LogLoss={candidate_loss:.5f}, AUC={tuning_rows[-1]['selection_roc_auc']:.4f}"
                )
                candidate_id += 1

    tuning = pd.DataFrame(tuning_rows)
    best_row = tuning.loc[tuning["selection_logloss"].idxmin()]
    # best of the other kind (independent if stacked won, and vice versa), reported on the holdout
    other_row = tuning.loc[
        tuning.loc[tuning["use_stage1_score"] != best_row["use_stage1_score"], "selection_logloss"].idxmin()
    ]
    best_loss = float(best_row["selection_logloss"])
    if best_loss >= baseline_loss:
        print(
            "\nWARNING: no LightGBM candidate beat Stage 1 alone on the candidate-selection weeks "
            f"(best LogLoss {best_loss:.5f} vs. {baseline_loss:.5f})."
        )

    def fit_final(row: pd.Series) -> dict:
        """Refit one candidate on its population plus weeks 64-69 and calibrate it on weeks 70-72."""
        use_stage1_score = bool(row["use_stage1_score"])
        population = str(row["train_population"])
        frame = pd.concat(
            [train_populations[population], *later_populations[population]], ignore_index=True
        )
        X_fit, y_fit, p_fit = prepared(frame)
        model = lgb.train(
            {**CORRECTION_PARAMS, **row["param_dict"]},
            lgb.Dataset(
                X_fit, y_fit, init_score=stage1_margin(p_fit) if use_stage1_score else None
            ),
            num_boost_round=max(1, int(row["best_iteration"])),
        )
        iteration = model.current_iteration()
        p_calibration_raw = predict_with_base(
            model, X_calibration, p_calibration_stage1,
            num_iteration=iteration, use_stage1_score=use_stage1_score,
        )
        return {
            "model": model,
            "iteration": iteration,
            "calibrator": fit_calibrator(CALIBRATION_METHOD, p_calibration_raw, y_calibration),
            "use_stage1_score": use_stage1_score,
            "train_population": population,
            "params": dict(row["param_dict"]),
        }

    # thin-file risk trend, from every labeled week before calibration
    drift = fit_thin_file_drift(
        pd.concat([splits["train"], tune_routes.loc[tune_routes["WEEK_NUM"] <= EARLY_STOP_END_WEEK]])
    )
    print(f"Thin-file default log-odds change per week: {drift['slope']:+.5f}")

    fitted = fit_final(best_row)
    other_fitted = fit_final(other_row)
    final_model = fitted["model"]
    final_iteration = fitted["iteration"]
    best_params = fitted["params"]
    best_population = fitted["train_population"]

    def second_look_probability(
        frame: pd.DataFrame, fit: dict = fitted
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series | None]:
        """Raw, calibrated and drift-adjusted second-look probabilities for referred applicants."""
        X, y, p_stage1 = prepared(frame)
        raw = predict_with_base(
            fit["model"], X, p_stage1,
            num_iteration=fit["iteration"], use_stage1_score=fit["use_stage1_score"],
        )
        calibrated = apply_calibrator(CALIBRATION_METHOD, fit["calibrator"], raw)
        return raw, calibrated, drift_adjust(calibrated, frame["WEEK_NUM"].to_numpy(), drift), y

    policy_routes = attach_stage1_routes(policy_frame.drop(columns=[
        "p_default", "first_pass_approve"
    ], errors="ignore"), stage1_predictions)
    policy_referrals = referred_thin(policy_routes)
    _, _, p_policy, _ = second_look_probability(policy_referrals)
    policy_probabilities = pd.Series(
        p_policy,
        index=policy_referrals["case_id"].to_numpy(),
        name="p_second",
    )
    policy_threshold_rows = [
        {
            "policy": "stage1_only",
            **two_stage_metrics(policy_routes, policy_probabilities, 0.0),
        },
        *[
        {
            "policy": f"second_cutoff_{cutoff:.3f}",
            **two_stage_metrics(policy_routes, policy_probabilities, cutoff),
        }
        for cutoff in CUTOFF_GRID
        ],
    ]
    policy_thresholds = pd.DataFrame(policy_threshold_rows)
    # same number of extra approvals, picked by the Stage 1 score instead
    policy_thresholds["benchmark_profit"] = [
        benchmark_profit(policy_routes, int(rescued)) for rescued in policy_thresholds["rescued"]
    ]
    policy_thresholds["beats_benchmark"] = (
        policy_thresholds["expected_profit"] > policy_thresholds["benchmark_profit"]
    )
    # highest Inclusive Profit Score under the selection ceiling, never below the baseline's profit
    stage1_profit = float(
        policy_thresholds.loc[policy_thresholds["second_cutoff"] == 0.0, "expected_profit"].iloc[0]
    )
    picked_cutoff = pick_policy_cutoff(policy_thresholds, stage1_profit, selection_default_rate)
    selected_cutoff = 0.0 if picked_cutoff is None else picked_cutoff
    policy_thresholds["approved_default_rate_limit"] = max_approved_default_rate
    policy_thresholds["meets_default_rate_limit"] = (
        policy_thresholds["default_rate_of_approved"] <= max_approved_default_rate
    )
    policy_thresholds["selected"] = np.isclose(
        policy_thresholds["second_cutoff"], selected_cutoff
    )

    holdout_routes = attach_stage1_routes(splits["holdout"], stage1_predictions)
    holdout_referrals = referred_thin(holdout_routes)
    p_hold_raw, p_hold_undrifted, p_hold, y_hold = second_look_probability(holdout_referrals)
    _, _, p_hold_other, _ = second_look_probability(holdout_referrals, other_fitted)
    assert y_hold is not None
    y_hold = y_hold.reset_index(drop=True)
    kind = "stacked" if fitted["use_stage1_score"] else "independent"
    other_kind = "stacked" if other_fitted["use_stage1_score"] else "independent"
    group = "stage1_rejected_thin_file_holdout"
    metrics = pd.DataFrame(
        [
            {"model": f"{kind} (selected)", **metrics_for_group(y_hold, p_hold_raw, group, "raw", second_cutoff)},
            {"model": f"{kind} (selected)", **metrics_for_group(y_hold, p_hold_undrifted, group, "calibrated", second_cutoff)},
            {"model": f"{kind} (selected)", **metrics_for_group(y_hold, p_hold, group, "calibrated + drift", second_cutoff)},
            {"model": f"best {other_kind}", **metrics_for_group(y_hold, p_hold_other, group, "calibrated + drift", second_cutoff)},
            {
                "model": "stage1 logistic",
                **metrics_for_group(
                    y_hold, holdout_referrals["p_default"].to_numpy(), group, "calibrated", second_cutoff
                ),
            },
        ]
    )

    def holdout_policy(name: str, probabilities: np.ndarray, cutoff: float) -> dict:
        series = pd.Series(probabilities, index=holdout_referrals["case_id"].to_numpy(), name="p_second")
        row = two_stage_metrics(holdout_routes, series, cutoff)
        return {
            "policy": name,
            **row,
            "benchmark_profit": benchmark_profit(holdout_routes, row["rescued"]),
        }

    two_stage = pd.DataFrame(
        [
            holdout_policy("logistic_stage1_only", p_hold, 0.0),
            holdout_policy(f"plus_{kind}_lightgbm_selected_cutoff", p_hold, selected_cutoff),
            holdout_policy(f"plus_{kind}_lightgbm_selected_cutoff_no_drift", p_hold_undrifted, selected_cutoff),
            holdout_policy(f"plus_{kind}_lightgbm_{second_cutoff:.0%}_breakeven", p_hold, second_cutoff),
            holdout_policy(f"plus_{other_kind}_lightgbm_selected_cutoff", p_hold_other, selected_cutoff),
            holdout_policy(f"plus_{other_kind}_lightgbm_{second_cutoff:.0%}_breakeven", p_hold_other, second_cutoff),
        ]
    )

    score_stage1 = load_stage1_predictions(STAGE1_SCORE_PATH)
    score_routes = attach_stage1_routes(splits["score"], score_stage1)
    score_referrals = referred_thin(score_routes)
    p_score_raw, p_score_undrifted, p_score, _ = second_look_probability(score_referrals)
    score_predictions = score_referrals[["case_id"]].copy()
    score_predictions["p_default_raw"] = p_score_raw
    score_predictions["p_default_undrifted"] = p_score_undrifted
    score_predictions["p_default"] = p_score
    score_predictions["score"] = 1 - score_predictions["p_default"]
    if score_predictions["case_id"].duplicated().any():
        raise ValueError("Duplicate case_id values in second-look score predictions")

    combined_score_path = PREDICTIONS_DIR / "two_stage_lightgbm_score.csv"
    combined_score = score_stage1.merge(
        score_predictions[["case_id", "p_default"]].rename(
            columns={"p_default": "p_second_look"}
        ),
        on="case_id",
        how="left",
        validate="one_to_one",
    )
    referred_test = (combined_score[SEGMENT] == 1) & ~combined_score[
        "first_pass_approve"
    ].astype(bool)
    if combined_score.loc[referred_test, "p_second_look"].isna().any():
        raise ValueError("LightGBM did not score every referred thin-file test applicant")
    combined_score["p_final"] = np.where(
        referred_test,
        combined_score["p_second_look"],
        combined_score["p_default"],
    )
    combined_score["score_final"] = 1 - combined_score["p_final"]
    combined_score["approved_final"] = combined_score["first_pass_approve"].astype(bool) | (
        referred_test & (combined_score["p_second_look"] < selected_cutoff)
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": final_model,
            "prep_rules": prep_rules,
            "calibrator": fitted["calibrator"],
            "best_iteration": final_iteration,
            "best_params": best_params,
            "train_population": best_population,
            "uses_stage1_score": fitted["use_stage1_score"],
            "calibration_method": CALIBRATION_METHOD,
            "drift": drift,
            "second_look_cutoff": selected_cutoff,
            "reference_cutoff": second_cutoff,
            "max_approved_default_rate": max_approved_default_rate,
            "inclusion_penalty_per_point": INCLUSION_PENALTY_PER_POINT,
            "selection_default_rate": selection_default_rate,
            "excluded_features": EXCLUDED_FEATURES,
        },
        ARTIFACTS_DIR / "second_look_lightgbm.joblib",
    )
    metrics.to_csv(REPORTS_DIR / "metrics.csv", index=False)
    two_stage.to_csv(REPORTS_DIR / "two_stage.csv", index=False)
    policy_thresholds.to_csv(REPORTS_DIR / "policy_thresholds.csv", index=False)
    tuning.drop(columns="param_dict").assign(
        selected=lambda frame: frame["candidate"].eq(best_row["candidate"])
    ).to_csv(REPORTS_DIR / "tuning_results.csv", index=False)
    pd.Series(
        {
            "train_referrals": len(train_referral_frame),
            "early_stop_referrals": len(early_stop_referrals),
            "candidate_selection_referrals": len(model_selection_referrals),
            "calibration_referrals": len(calibration_referrals),
            "policy_validation_referrals": len(policy_referrals),
            "holdout_referrals": len(holdout_referrals),
            "selected_params": repr(best_params),
            "selected_train_population": best_population,
            "selected_uses_stage1_score": fitted["use_stage1_score"],
            "thin_file_drift_per_week": drift["slope"],
            "calibration_method": CALIBRATION_METHOD,
            "selected_iteration": int(final_iteration),
            "selected_second_cutoff": selected_cutoff,
            "reference_second_cutoff": second_cutoff,
            "max_approved_default_rate": max_approved_default_rate,
            "inclusion_penalty_per_point": INCLUSION_PENALTY_PER_POINT,
            "selection_default_rate": selection_default_rate,
            "stage1_threshold": float(logistic_artifact["stage1_threshold"]),
            "train_route_weeks": (
                f"{TRAIN_ROUTE_WARMUP_END_WEEK + TRAIN_ROUTE_CALIBRATION_WEEKS + 1}-"
                f"{int(splits['train']['WEEK_NUM'].max())}"
            ),
            "early_stop_weeks": f"64-{MODEL_SELECTION_START_WEEK - 1}",
            "candidate_selection_weeks": f"{MODEL_SELECTION_START_WEEK}-{EARLY_STOP_END_WEEK}",
            "calibration_weeks": f"{EARLY_STOP_END_WEEK + 1}-{CALIBRATION_END_WEEK}",
            "policy_validation_weeks": f"{CALIBRATION_END_WEEK + 1}-75",
            "holdout_weeks": "76-91",
        },
        name="value",
    ).to_json(REPORTS_DIR / "run_config.json", indent=2)
    importance = pd.DataFrame(
        {
            "feature": final_model.feature_name(),
            "gain_importance": final_model.feature_importance(importance_type="gain"),
            "split_importance": final_model.feature_importance(importance_type="split"),
        }
    ).sort_values("gain_importance", ascending=False)
    importance.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
    holdout_referrals.assign(
        p_default_raw=p_hold_raw,
        p_default_undrifted=p_hold_undrifted,
        p_default=p_hold,
    ).to_csv(PREDICTIONS_DIR / "second_look_lightgbm_holdout.csv", index=False)
    score_predictions.to_csv(PREDICTIONS_DIR / "second_look_lightgbm_score.csv", index=False)
    combined_score.to_csv(combined_score_path, index=False)
    print(f"Selected parameters: {best_params}")
    print(f"Best iteration: {final_iteration}")
    print(f"Training population: {best_population}")
    print(f"Builds on the Stage 1 score: {fitted['use_stage1_score']}")
    print(f"Validation-selected second-look cutoff: {selected_cutoff:.2%}")
    picked = policy_thresholds.loc[policy_thresholds["selected"]].iloc[0]
    print(
        f"Weeks 73-75 at that cutoff: default rate {picked['default_rate_of_approved']:.2%}, "
        f"Inclusive Profit Score {picked['inclusive_profit_score']:,.0f}, profit {picked['expected_profit']:,.0f} vs. "
        f"{picked['benchmark_profit']:,.0f} for Stage 1 approving the same number by its own score"
    )
    print("\nHoldout model metrics:")
    print(metrics.round(4).to_string(index=False))
    print("\nTwo-stage holdout comparison:")
    print(two_stage.round(4).to_string(index=False))
    print(f"\nSaved reports to {REPORTS_DIR}")
    if combined_score_path.is_file():
        print(f"Combined test scores saved to {combined_score_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, default=STAGE1_PATH)
    parser.add_argument("--second-cutoff", type=float, default=SECOND_LOOK_CUTOFF)
    parser.add_argument("--logistic-artifact", type=Path, default=LOGISTIC_ARTIFACT_PATH)
    parser.add_argument(
        "--max-approved-default-rate", type=float, default=MAX_APPROVED_DEFAULT_RATE,
        help="ceiling on the approved pool's default rate when picking the cutoff",
    )
    args = parser.parse_args()
    if not 0 < args.second_cutoff < 1:
        parser.error("--second-cutoff must be between 0 and 1")
    if not 0 < args.max_approved_default_rate < 1:
        parser.error("--max-approved-default-rate must be between 0 and 1")
    run(
        args.stage1,
        args.second_cutoff,
        args.logistic_artifact,
        args.max_approved_default_rate,
    )