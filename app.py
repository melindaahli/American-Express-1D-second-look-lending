"""
Streamlit demo for the Second-Look Lending models.

Run from the repository root:

    streamlit run app.py

Compares lending policies on the holdout applicants (weeks 76-91):

- Baseline: logistic regression alone (models/logistic_baseline.py).
- Baseline + second look: thin-file applicants the baseline does not approve are
  re-scored by a second-look model, either LightGBM
  (models/train_second_look_lightgbm.py) or a random forest
  (models/train_second_look_random_forest.py).

Business impact shows profit and fairness for each pipeline. The applicant page uses
packaged models when they can be loaded and otherwise falls back to the matching
precomputed holdout prediction. Model performance compares the models on the
applicants the second look scores.
"""

import sys
from typing import Any
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve

ROOT_DIR = Path(__file__).resolve().parent
PREDICTIONS_DIR = ROOT_DIR / "data" / "predictions"
ARTIFACTS_DIRS = [ROOT_DIR / "artifacts", ROOT_DIR / "models" / "artifacts"]
FEATURES_PATH = ROOT_DIR / "data" / "features" / "train_features.csv"

sys.path.insert(0, str(ROOT_DIR))
from models.predict_logistic import score_dataframe
from models.splits import get_features_target_segment
from models.train_second_look_lightgbm import DEFAULT_COST, REPAID_VALUE
from notebooks.train_lightgbm import apply_prep

BASELINE = "logistic_regression"
STAGE1_PREDICTIONS = PREDICTIONS_DIR / "logistic_holdout_predictions.csv"
DEFAULT_SECOND_CUTOFF = 0.20
DEFAULT_RATE_LIMIT = 0.10

# Second-look models: each scores only thin-file applicants the baseline did not approve,
# so their probabilities live in p_<name> columns (NaN for everyone else), not pd_* columns.
SECOND_LOOK_MODELS = {
    "second_look_lightgbm": {
        "short": "LightGBM",
        "predictions": PREDICTIONS_DIR / "second_look_lightgbm_holdout.csv",
        "probability_column": "p_default",
        "artifact": "second_look_lightgbm.joblib",
        "command": "python models/train_second_look_lightgbm.py",
    },
    "second_look_random_forest": {
        "short": "Random forest",
        "predictions": PREDICTIONS_DIR / "two_stage_random_forest_holdout.csv",
        "probability_column": "p_second_look",
        "artifact": "second_look_random_forest.joblib",
        "command": "python models/train_second_look_random_forest.py",
    },
}
LABELS = {
    BASELINE: "Logistic Regression (baseline)",
    "second_look_lightgbm": "Second-look LightGBM",
    "second_look_random_forest": "Second-look random forest",
}
POLICY_BASELINE = "Baseline (logistic regression)"
POLICY_PIPELINE = "Baseline + second look"
POLICY_LOOSER = "Baseline, looser thin-file cutoff"
PREDICTION_SPECS = {
    BASELINE: {
        "filenames": (
            "logistic_holdout_predictions.csv",
            "holdout_logistic_regression.csv",
        ),
        "probability_columns": (
            "predicted_default_probability",
            "p_default",
            "pd",
        ),
    },
}
ARTIFACT_SPECS = {
    BASELINE: ("logistic_pipeline.joblib", "logistic_regression.joblib"),
    **{name: (spec["artifact"],) for name, spec in SECOND_LOOK_MODELS.items()},
}


def label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " ").title())


def short_label(name: str) -> str:
    return SECOND_LOOK_MODELS[name]["short"]


def find_artifact(filenames: tuple[str, ...]) -> Path | None:
    for folder in ARTIFACTS_DIRS:
        for filename in filenames:
            candidate = folder / filename
            if candidate.is_file():
                return candidate
    return None


def read_prediction_file(path: Path, model_name: str, probability_columns: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"case_id", "target", "is_thin_file"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    if frame["case_id"].isna().any() or frame["case_id"].duplicated().any():
        raise ValueError(f"{path.name} must contain one non-missing row per case_id")

    probability_column = next(
        (column for column in probability_columns if column in frame.columns),
        None,
    )
    if probability_column is None:
        raise ValueError(
            f"{path.name} needs one probability column from {list(probability_columns)}"
        )

    output = frame[["case_id", "target", "is_thin_file", probability_column]].copy()
    output = output.rename(columns={probability_column: f"pd_{model_name}"})
    probabilities = output[f"pd_{model_name}"]
    if probabilities.isna().any() or not probabilities.between(0, 1).all():
        raise ValueError(f"{path.name} contains missing or invalid probabilities")
    return output


@st.cache_data
def load_predictions() -> pd.DataFrame | None:
    """Return one row per holdout applicant and one probability column per model."""
    model_frames = []
    for model_name, spec in PREDICTION_SPECS.items():
        path = next(
            (
                PREDICTIONS_DIR / filename
                for filename in spec["filenames"]
                if (PREDICTIONS_DIR / filename).is_file()
            ),
            None,
        )
        if path is not None:
            model_frames.append(
                (
                    model_name,
                    read_prediction_file(path, model_name, spec["probability_columns"]),
                )
            )

    if not model_frames:
        return None

    _, merged = model_frames[0]
    reference = merged.set_index("case_id")[["target", "is_thin_file"]].sort_index()
    for model_name, frame in model_frames[1:]:
        candidate = frame.set_index("case_id")[["target", "is_thin_file"]].sort_index()
        if not reference.equals(candidate):
            raise ValueError(
                f"{label(model_name)} predictions do not cover the same holdout applicants "
                "with matching target and segment values."
            )
        merged = merged.merge(
            frame[["case_id", f"pd_{model_name}"]],
            on="case_id",
            validate="one_to_one",
        )
    return merged


@st.cache_data
def load_routes() -> tuple[pd.DataFrame, list[str], dict[str, str]]:
    """Baseline route for every holdout applicant, plus each second-look model's probability.

    Columns: case_id, first_pass_approve (the baseline's decision), referred (thin-file
    and not approved by the baseline) and p_<model> per second-look model (NaN unless
    referred). Also returns the models that loaded and, for the rest, why not.
    """
    routes = pd.read_csv(
        STAGE1_PREDICTIONS, usecols=["case_id", "first_pass_approve", "is_thin_file"]
    )
    routes["first_pass_approve"] = routes["first_pass_approve"].astype(bool)
    routes["referred"] = (routes["is_thin_file"] == 1) & ~routes["first_pass_approve"]

    available: list[str] = []
    problems: dict[str, str] = {}
    for name, spec in SECOND_LOOK_MODELS.items():
        path = spec["predictions"]
        if not path.is_file():
            problems[name] = f"no `{path.name}` found. Run `{spec['command']}` first."
            continue
        second = pd.read_csv(path, usecols=["case_id", spec["probability_column"]])
        second = second.rename(columns={spec["probability_column"]: f"p_{name}"})
        merged = routes.merge(second, on="case_id", how="left", validate="one_to_one")
        if merged.loc[merged["referred"], f"p_{name}"].isna().any():
            problems[name] = (
                f"`{path.name}` does not cover every thin-file applicant the baseline turns "
                f"down. Rerun `{spec['command']}`."
            )
            continue
        routes = merged
        available.append(name)
    return routes.drop(columns="is_thin_file"), available, problems


def policy_summary(frame: pd.DataFrame, approved: pd.Series, name: str) -> dict:
    """Approval, risk, profit and inclusion numbers for one policy on the holdout."""
    repaid = frame["target"] == 0
    established = approved[repaid & (frame["is_thin_file"] == 0)].mean()
    thin_file = approved[repaid & (frame["is_thin_file"] == 1)].mean()
    return {
        "Policy": name,
        "Approved": int(approved.sum()),
        "Approval rate": approved.mean(),
        "Default rate (approved)": frame.loc[approved, "target"].mean() if approved.any() else 0.0,
        # same value assumptions as the second-look training scripts
        "Expected profit": float(
            (approved & repaid).sum() * REPAID_VALUE + (approved & ~repaid).sum() * DEFAULT_COST
        ),
        "Repayers approved: established": established,
        "Repayers approved: thin-file": thin_file,
        "Inclusion gap": established - thin_file,
    }


def pipeline_approved(frame: pd.DataFrame, model: str, cutoff: float) -> pd.Series:
    """Baseline approvals plus the referred thin-file applicants the second look approves."""
    return frame["first_pass_approve"] | (frame["referred"] & (frame[f"p_{model}"] < cutoff))


def build_policies(
    frame: pd.DataFrame, model: str, second_cutoff: float
) -> tuple[dict[str, pd.Series], float | None]:
    """Baseline, pipeline and benchmark approvals, plus the benchmark's implied logistic cutoff.

    The benchmark approves as many extra referred thin-file applicants as the second
    look does, but picks them by their logistic probability: no new model, only a
    looser baseline cutoff for thin-file applicants.
    """
    baseline = frame["first_pass_approve"]
    pipeline = pipeline_approved(frame, model, second_cutoff)
    extra = int((pipeline & ~baseline).sum())
    looser_ids = frame.loc[frame["referred"], f"pd_{BASELINE}"].nsmallest(extra).index
    looser = baseline.copy()
    looser.loc[looser_ids] = True
    implied_cutoff = float(frame.loc[looser_ids, f"pd_{BASELINE}"].max()) if extra else None
    policies = {
        POLICY_BASELINE: baseline,
        POLICY_PIPELINE: pipeline,
        POLICY_LOOSER: looser,
    }
    return policies, implied_cutoff


def score_second_look(model: str, raw_row: pd.DataFrame, artifact: dict) -> float:
    """Calibrated second-look probability of default, scored with the training code's prep."""
    features, _, _ = get_features_target_segment(raw_row)
    if model == "second_look_lightgbm":
        features = features.drop(columns=artifact.get("excluded_features", []), errors="ignore")
        prepared = apply_prep(features, artifact["prep_rules"])
        # the final model is trained without a validation set, so best_iteration is stored separately
        raw = artifact["model"].predict(prepared, num_iteration=artifact["best_iteration"])
        return float(artifact["calibrator"].predict(raw)[0])
    if model == "second_look_random_forest":
        # imported here so a missing training dependency only turns off live scoring; this
        # module puts models/ on the path that its own logistic_baseline import needs
        from models.train_second_look_random_forest import apply_calibrator
        from models.train_second_look_random_forest import prep as random_forest_prep

        prepared = random_forest_prep(
            features, artifact["encoder"], artifact["dropped_columns"], artifact["edu_map"]
        )
        raw = artifact["model"].predict_proba(prepared[artifact["feature_columns"]])[:, 1]
        return float(apply_calibrator(artifact["calibration_method"], artifact["calibrator"], raw)[0])
    raise ValueError(f"Unknown second-look model: {model}")


@st.cache_resource
def load_models(model_names: tuple[str, ...]) -> tuple[dict[str, Any], dict[str, str]]:
    """Load packaged models without allowing an optional model to crash the app."""
    loaded: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for model_name in model_names:
        filenames = ARTIFACT_SPECS.get(model_name)
        if filenames is None:
            continue
        path = find_artifact(filenames)
        if path is None:
            errors[model_name] = "No packaged model artifact was found."
            continue
        try:
            loaded[model_name] = joblib.load(path)
        except Exception as error:
            errors[model_name] = f"Could not load {path.name}: {error}"
    return loaded, errors


@st.cache_data
def load_applicants(case_ids: tuple) -> pd.DataFrame:
    """Load the selected applicants' raw feature rows, indexed by case_id."""
    if not FEATURES_PATH.is_file():
        return pd.DataFrame()
    features = pd.read_csv(FEATURES_PATH, low_memory=False)
    return features[features["case_id"].isin(case_ids)].set_index("case_id")


def score_applicant(
    case_id: int,
    feature_rows: pd.DataFrame,
    loaded_models: dict[str, Any],
    model_names: list[str],
    predictions: pd.DataFrame,
) -> tuple[dict, dict]:
    """Score one applicant, falling back to saved holdout probabilities when needed."""
    results = {}
    errors = {}
    raw_row = None
    if not feature_rows.empty and case_id in feature_rows.index:
        raw_row = feature_rows.loc[[case_id]].reset_index()

    if BASELINE in loaded_models and raw_row is not None:
        try:
            artifact = loaded_models[BASELINE]
            # dict artifacts come from logistic_baseline.py; a missing preprocessor
            # raises here and falls back to the saved probability
            if isinstance(artifact, dict):
                scored = score_dataframe(raw_row, artifact)
                results[BASELINE] = float(scored.iloc[0]["predicted_default_probability"])
            else:
                features, _, _ = get_features_target_segment(raw_row)
                results[BASELINE] = float(artifact.predict_proba(features)[0, 1])
        except Exception as error:
            errors[BASELINE] = f"Packaged scoring failed: {error}"

    saved_row = predictions.loc[predictions["case_id"] == case_id].iloc[0]
    for model_name in model_names:
        if model_name not in results:
            results[model_name] = float(saved_row[f"pd_{model_name}"])
    return results, errors


st.set_page_config(page_title="Second-Look Lending", layout="wide")
st.title("Second-Look Lending")

try:
    preds = load_predictions()
except (OSError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Prediction files could not be loaded: {error}")
    st.stop()

if preds is None or not STAGE1_PREDICTIONS.is_file():
    st.warning(
        f"No baseline holdout predictions were found in `{PREDICTIONS_DIR}`. "
        "Run `python models/logistic_baseline.py` first."
    )
    st.stop()

# column labels are typed as Hashable, so make them str before using string methods
models = [
    column.removeprefix("pd_")
    for column in map(str, preds.columns)
    if column.startswith("pd_")
]

try:
    routes, second_looks, second_look_problems = load_routes()
except (OSError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Baseline routes or second-look predictions could not be loaded: {error}")
    st.stop()
preds = preds.merge(routes, on="case_id", how="left", validate="one_to_one")
if preds["first_pass_approve"].isna().any():
    st.error(f"`{STAGE1_PREDICTIONS.name}` does not cover every holdout applicant.")
    st.stop()


def show_missing_second_looks() -> None:
    for name, message in second_look_problems.items():
        st.caption(f"{label(name)} not shown: {message}")


st.caption(f"Testing on {len(preds):,} held-out applicants (weeks 76-91)")

PAGES = ["Business impact", "Score an applicant", "Model performance"]
st.session_state.setdefault("page", PAGES[0])


def go_to(name: str) -> None:
    st.session_state["page"] = name


st.sidebar.markdown("**Pages**")
for name in PAGES:
    st.sidebar.button(
        name,
        on_click=go_to,
        args=(name,),
        width="stretch",
        type="primary" if st.session_state["page"] == name else "secondary",
    )
page = st.session_state["page"]


def stage1_settings() -> tuple[float | None, float]:
    """The baseline's approval threshold and the default-rate limit, from its artifact."""
    loaded, _ = load_models((BASELINE,))
    logistic = loaded.get(BASELINE)
    if not isinstance(logistic, dict):
        return None, DEFAULT_RATE_LIMIT
    threshold = float(logistic["stage1_threshold"]) if "stage1_threshold" in logistic else None
    assumptions = logistic.get("policy_assumptions") or {}
    limit = float(assumptions.get("max_approved_default_rate", DEFAULT_RATE_LIMIT))
    return threshold, limit


def recommended_cutoff(model: str) -> float:
    """The cutoff the training script picked on weeks 73-75 within the default limit."""
    loaded, _ = load_models((model,))
    artifact = loaded.get(model) or {}
    return float(artifact.get("second_look_cutoff", DEFAULT_SECOND_CUTOFF))


def current_cutoff(model: str) -> float:
    """The cutoff chosen on the Business impact page, or the recommended one."""
    return float(st.session_state.get(f"cutoff_{model}", recommended_cutoff(model)))


def second_cutoff_slider(model: str) -> float:
    key = f"cutoff_{model}"
    st.session_state.setdefault(key, recommended_cutoff(model))
    value = st.slider(
        f"Approve a thin-file applicant the baseline turned down if the {short_label(model)} "
        "second look's chance of default is below",
        0.0,
        1.0,
        step=0.01,
        value=st.session_state[key],
    )
    st.session_state[key] = value
    return value


def money(value: float) -> str:
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def money_md(value: float) -> str:
    """money() for Markdown text: Streamlit reads text between two $ signs as LaTeX math."""
    return money(value).replace("$", "\\$")


def best_pipeline_card(title: str, rule: str, stats: list[tuple[str, str]]) -> str:
    """HTML for the green "best pipeline" box: a large title, one rule line and a stats line.

    stats holds (value, label) pairs, shown inline with the value in bold. The green is
    translucent so the box reads in both light and dark themes. Use &#36; for dollar
    signs: st.markdown would read text between two $ signs as LaTeX.
    """
    stats_line = "".join(
        f'<span style="margin-right:28px;white-space:nowrap;">'
        f'<b style="font-size:1.25rem;">{value}</b> {stat_label}</span>'
        for value, stat_label in stats
    )
    html = f"""
<div style="background:rgba(33,195,84,0.10);border:1px solid rgba(33,195,84,0.45);
            border-radius:8px;padding:14px 18px;margin-bottom:12px;">
  <div style="font-size:1.6rem;font-weight:700;line-height:1.3;">{title}</div>
  <div style="margin:2px 0 10px;">{rule}</div>
  <div style="line-height:1.8;">{stats_line}</div>
</div>
"""
    # one line: Markdown would turn indented HTML lines into code blocks
    return " ".join(html.split())


if page == "Business impact":
    st.subheader("Profit and fairness: baseline vs. baseline + second look")
    if not second_looks:
        for message in second_look_problems.values():
            st.warning(message)
        st.stop()

    _, rate_limit = stage1_settings()
    baseline = policy_summary(preds, preds["first_pass_approve"], POLICY_BASELINE)

    def pipeline_at(model: str, cutoff: float, frame: pd.DataFrame = preds) -> dict:
        return policy_summary(frame, pipeline_approved(frame, model, cutoff), POLICY_PIPELINE)

    # each pipeline at the cutoff its training script picked on earlier applicants
    recommended = {name: pipeline_at(name, recommended_cutoff(name)) for name in second_looks}
    best_model = max(recommended, key=lambda name: recommended[name]["Expected profit"])
    best = recommended[best_model]
    best_extra_profit = best["Expected profit"] - baseline["Expected profit"]
    st.markdown(
        best_pipeline_card(
            title=f"Baseline + {short_label(best_model)} second look",
            rule=(
                f"Approve thin-file applicants the baseline turns down when the "
                f"{short_label(best_model).lower()} puts their chance of default below "
                f"<b>{recommended_cutoff(best_model):.0%}</b>."
            ),
            stats=[
                (f"+{money(best_extra_profit).replace('$', '&#36;')}", "extra profit"),
                (
                    f"{baseline['Inclusion gap'] * 100:.1f} &rarr; {best['Inclusion gap'] * 100:.1f} pts",
                    "fairness gap",
                ),
                (f"{best['Default rate (approved)']:.2%}", "default rate"),
                (f"+{best['Approved'] - baseline['Approved']:,}", "extra loans"),
            ],
        ),
        unsafe_allow_html=True,
    )

    comparison = pd.DataFrame(
        [
            {
                "Policy": "Baseline",
                "Second-look cutoff": "-",
                "Extra profit vs. baseline": 0.0,
                "Fairness gap (pts)": baseline["Inclusion gap"] * 100,
                "Default rate of approved loans": baseline["Default rate (approved)"],
            },
            *[
                {
                    "Policy": f"Baseline + {short_label(name)} second look",
                    "Second-look cutoff": f"{recommended_cutoff(name):.0%}",
                    "Extra profit vs. baseline": summary["Expected profit"] - baseline["Expected profit"],
                    "Fairness gap (pts)": summary["Inclusion gap"] * 100,
                    "Default rate of approved loans": summary["Default rate (approved)"],
                }
                for name, summary in recommended.items()
            ],
        ]
    ).set_index("Policy")
    st.dataframe(
        comparison.style.format(
            {
                "Extra profit vs. baseline": "${:,.0f}",
                "Fairness gap (pts)": "{:.1f}",
                "Default rate of approved loans": "{:.2%}",
            }
        )
    )
    st.caption(
        "Fairness gap: how much less often thin-file applicants who repay get approved "
        "than established applicants who repay. 0 = equal."
    )
    show_missing_second_looks()

    st.divider()
    if len(second_looks) > 1:
        model = st.radio(
            "Try other cutoffs for",
            second_looks,
            index=second_looks.index(best_model),
            format_func=lambda name: f"{short_label(name)} second look",
            horizontal=True,
        )
    else:
        model = second_looks[0]
    second_cutoff = second_cutoff_slider(model)
    current = pipeline_at(model, second_cutoff)
    extra_profit = current["Expected profit"] - baseline["Expected profit"]
    extra_loans = current["Approved"] - baseline["Approved"]
    columns = st.columns(3)
    columns[0].metric(
        "Extra profit vs. baseline",
        f"{'+' if extra_profit >= 0 else ''}{money(extra_profit)}",
        f"{extra_loans:,} extra loans approved",
        delta_color="off",
    )
    columns[1].metric(
        "Fairness gap",
        f"{current['Inclusion gap'] * 100:.1f} pts",
        f"{(current['Inclusion gap'] - baseline['Inclusion gap']) * 100:+.1f} pts vs. baseline",
        delta_color="inverse",
    )
    columns[2].metric(
        "Default rate of approved loans",
        f"{current['Default rate (approved)']:.2%}",
        f"{(current['Default rate (approved)'] - rate_limit) * 100:+.2f} pts vs. {rate_limit:.0%} limit",
        delta_color="inverse",
    )

    # profit and fairness across cutoffs, so the trade-off is visible at a glance
    # 10-28%: below 10% almost nobody is approved; above 28% profit falls steeply
    cutoffs = np.round(np.arange(0.10, 0.281, 0.01), 2)
    sweep = [pipeline_at(model, cutoff) for cutoff in cutoffs]
    profit_by_cutoff = [(row["Expected profit"] - baseline["Expected profit"]) / 1e6 for row in sweep]
    gap_by_cutoff = [row["Inclusion gap"] * 100 for row in sweep]

    figure, (profit_axis, gap_axis) = plt.subplots(1, 2, figsize=(10, 3.2))
    for axis, values, title in (
        (profit_axis, profit_by_cutoff, "Extra profit vs. baseline ($M)"),
        (gap_axis, gap_by_cutoff, "Fairness gap (pts, lower is fairer)"),
    ):
        axis.plot(cutoffs * 100, values)
        axis.axvline(second_cutoff * 100, color="gray", linestyle=":", label="Your cutoff")
        axis.set_title(title, fontsize=10)
        axis.set_xlabel(f"{short_label(model)} second-look cutoff (%)")
    profit_axis.axhline(0, color="lightgray", linewidth=1)
    gap_axis.axhline(baseline["Inclusion gap"] * 100, color="lightgray", linewidth=1)
    profit_axis.legend(fontsize=8)
    st.pyplot(figure)
    plt.close(figure)
    st.caption(
        f"Profit assumes {money_md(REPAID_VALUE)} per repaid loan and {money_md(DEFAULT_COST)} "
        "per default."
    )

elif page == "Score an applicant":
    st.subheader("Score an applicant")
    candidates = preds.groupby("is_thin_file").head(200)
    if second_looks:
        # make sure there are thin-file applicants who actually reach the second look
        candidates = pd.concat(
            [candidates, preds.loc[preds["referred"]].head(200)]
        ).drop_duplicates("case_id")
    loaded_models, model_load_errors = load_models(tuple(models))
    feature_rows = load_applicants(tuple(candidates["case_id"]))

    for model_name, message in model_load_errors.items():
        st.info(
            f"{label(model_name)} packaged scoring is unavailable ({message}) "
            "Using its saved holdout probability instead."
        )
    if feature_rows.empty and loaded_models:
        st.info(
            f"`{FEATURES_PATH}` is unavailable, so saved holdout probabilities are being used."
        )

    applicant_type = st.radio(
        "Applicant type", ["Thin-file", "Established"], horizontal=True
    )
    pool = candidates[
        candidates["is_thin_file"] == int(applicant_type == "Thin-file")
    ]
    if second_looks and applicant_type == "Thin-file":
        if st.checkbox("Only applicants the baseline turned down", value=True):
            pool = pool[pool["referred"]]
    case_id = st.selectbox("Applicant (case_id)", pool["case_id"])
    target_by_case = pool.set_index("case_id")["target"]
    outcome = "defaulted" if bool(target_by_case.at[case_id]) else "repaid"
    st.markdown(f"**Historical holdout outcome:** {outcome}")

    probabilities, scoring_errors = score_applicant(
        case_id, feature_rows, loaded_models, models, preds
    )
    for model_name, message in scoring_errors.items():
        st.info(
            f"{label(model_name)} {message} Using its saved holdout probability instead."
        )

    stage1_threshold, _ = stage1_settings()
    applicant = preds.loc[preds["case_id"] == case_id].iloc[0]
    baseline_approves = bool(applicant["first_pass_approve"])
    p_baseline = probabilities[BASELINE]
    threshold_text = f" (approves below {stage1_threshold:.1%})" if stage1_threshold else ""

    columns = st.columns(1 + len(second_looks))
    columns[0].metric(
        f"{POLICY_BASELINE}{threshold_text}",
        f"{p_baseline:.1%} chance of default",
        "Approve" if baseline_approves else "Decline",
        delta_color="normal" if baseline_approves else "inverse",
    )
    for column, model in zip(columns[1:], second_looks):
        title = f"Baseline + {short_label(model)} second look"
        if baseline_approves:
            column.metric(title, f"{p_baseline:.1%} chance of default", "Approve (no second look needed)")
            continue
        if not applicant["is_thin_file"]:
            column.metric(
                title,
                f"{p_baseline:.1%} chance of default",
                "Decline (second look is for thin-file applicants)",
                delta_color="inverse",
            )
            continue
        # score live from the packaged model; fall back to the saved holdout probability
        p_second = float(applicant[f"p_{model}"])
        second_model, second_errors = load_models((model,))
        if model in second_model and case_id in feature_rows.index:
            try:
                p_second = score_second_look(
                    model, feature_rows.loc[[case_id]].reset_index(), second_model[model]
                )
            except Exception as error:
                st.info(
                    f"{label(model)} packaged scoring failed: {error} "
                    "Using its saved holdout probability instead."
                )
        elif model in second_errors:
            st.info(
                f"{label(model)} packaged scoring is unavailable "
                f"({second_errors[model]}) Using its saved holdout probability instead."
            )
        cutoff = current_cutoff(model)
        second_approves = p_second < cutoff
        column.metric(
            f"{title} (approves below {cutoff:.0%})",
            f"{p_second:.1%} chance of default (second look)",
            "Approve on second look" if second_approves else "Decline",
            delta_color="normal" if second_approves else "inverse",
        )
    show_missing_second_looks()

elif page == "Model performance":
    st.subheader("Model performance where the policies differ")
    if not second_looks:
        for message in second_look_problems.values():
            st.warning(message)
        st.stop()

    referred = preds["referred"]
    group = preds.loc[referred]
    st.caption(
        f"Only the {int(referred.sum()):,} thin-file holdout applicants the baseline turns down: "
        "the only applicants the second-look models score. Everyone else gets the same "
        "logistic regression decision under every policy."
    )
    model_columns = {BASELINE: f"pd_{BASELINE}", **{name: f"p_{name}" for name in second_looks}}
    scores = pd.DataFrame(
        [
            {
                "Model": label(name),
                "ROC-AUC": roc_auc_score(group["target"], group[column]),
                "LogLoss": log_loss(group["target"], group[column], labels=[0, 1]),
                "Brier": brier_score_loss(group["target"], group[column]),
            }
            for name, column in model_columns.items()
        ]
    ).set_index("Model")
    st.dataframe(scores.style.format("{:.4f}"))
    auc_by_model: dict = scores["ROC-AUC"].to_dict()
    for column, name in zip(st.columns(len(second_looks)), second_looks):
        column.metric(
            f"{label(name)} ROC-AUC vs. baseline",
            f"{auc_by_model[label(name)]:.4f}",
            f"{auc_by_model[label(name)] - auc_by_model[label(BASELINE)]:+.4f}",
        )
    st.caption(
        "ROC-AUC: how well each model ranks defaulters above repayers (higher is better). "
        "LogLoss and Brier: how accurate the probabilities are (lower is better)."
    )
    show_missing_second_looks()

    left, _ = st.columns(2)
    with left:
        st.subheader("ROC curve")
        figure, axis = plt.subplots(figsize=(5, 4))
        for name, column in model_columns.items():
            false_positive_rate, true_positive_rate, _ = roc_curve(group["target"], group[column])
            axis.plot(false_positive_rate, true_positive_rate, label=label(name))
        axis.plot([0, 1], [0, 1], "--", color="lightgray")
        axis.set_xlabel("False positive rate")
        axis.set_ylabel("True positive rate")
        axis.legend()
        st.pyplot(figure)
        plt.close(figure)

    # benchmark: is the new model what helps, or just a second cutoff for thin-file applicants?
    st.subheader("Does a second-look model beat just loosening the baseline's cutoff?")
    baseline_profit = policy_summary(preds, preds["first_pass_approve"], POLICY_BASELINE)["Expected profit"]
    benchmark_rows = []
    for name in second_looks:
        cutoff = current_cutoff(name)
        policies, implied_cutoff = build_policies(preds, name, cutoff)
        model_extra = policies[POLICY_PIPELINE] & ~policies[POLICY_BASELINE]
        looser_extra = policies[POLICY_LOOSER] & ~policies[POLICY_BASELINE]
        benchmark_rows.append(
            {
                "Second-look model": f"{short_label(name)} (cutoff {cutoff:.0%})",
                "Extra loans": int(model_extra.sum()),
                "Extra profit: model's picks": policy_summary(
                    preds, policies[POLICY_PIPELINE], POLICY_PIPELINE
                )["Expected profit"] - baseline_profit,
                "Extra profit: baseline's own picks": policy_summary(
                    preds, policies[POLICY_LOOSER], POLICY_LOOSER
                )["Expected profit"] - baseline_profit,
                "Default rate: model's picks": (
                    preds.loc[model_extra, "target"].mean() if model_extra.any() else 0.0
                ),
                "Default rate: baseline's picks": (
                    preds.loc[looser_extra, "target"].mean() if looser_extra.any() else 0.0
                ),
            }
        )
    st.dataframe(
        pd.DataFrame(benchmark_rows)
        .set_index("Second-look model")
        .style.format(
            {
                "Extra loans": "{:,}",
                "Extra profit: model's picks": "${:,.0f}",
                "Extra profit: baseline's own picks": "${:,.0f}",
                "Default rate: model's picks": "{:.1%}",
                "Default rate: baseline's picks": "{:.1%}",
            }
        )
    )
    st.caption(
        "For each model, the baseline approves the same number of extra thin-file applicants "
        "with no new model, picking the ones it rates least risky. If its picks do as well, "
        "the gain comes from giving thin-file applicants a second cutoff, not from the model."
    )
