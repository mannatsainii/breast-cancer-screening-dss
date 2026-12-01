"""Breast Cancer Screening Decision Support System - web interface.

Run:  streamlit run app.py
"""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.tree import export_text

from src.advisor import HIGH_CONFIDENCE, LOW_CONFIDENCE
from src.data import CLASS_NAMES, load_data
from src.features import BASE_MEANING
from src.model import build_models, cross_validate_models, evaluate, pick_best, train_models
from src.screening import check_measurements, screen, validate_features

warnings.filterwarnings("ignore", category=FutureWarning)

AUTHOR = "Mannat Saini"
SECTIONS = ["Screen a patient", "Batch screening", "Model comparison", "How it works"]

st.set_page_config(page_title="Breast Cancer Screening DSS", page_icon="🩺", layout="wide")

# ------------------------------------------------------------------ look and feel
st.markdown(
    """
<style>
/* tighter page, header stays in place while the content scrolls under it */
[data-testid="stMainBlockContainer"] { padding-top: 1rem; padding-bottom: 2rem; max-width: 1280px; }
/* Streamlit wraps the header in an extra div, so the wrapper is what must be sticky */
[data-testid="stLayoutWrapper"]:has(> .st-key-app_header) { position: sticky; top: 0; z-index: 100; }
.st-key-app_header {
    background: #ffffff; padding: 0.6rem 0 0.4rem 0; margin-bottom: 0.75rem;
    border-bottom: 1px solid #e2e8e6; box-shadow: 0 6px 10px -8px rgba(15, 118, 110, 0.45);
}
.hdr-title { font-size: 1.55rem; font-weight: 700; color: #0F766E; line-height: 1.2; }
.hdr-sub   { font-size: 0.85rem; color: #64748b; margin: 0.15rem 0 0.5rem 0; }
/* always-visible, slim scrollbar so it is obvious the page scrolls */
[data-testid="stMain"]::-webkit-scrollbar { width: 10px; }
[data-testid="stMain"]::-webkit-scrollbar-track { background: #f1f5f4; }
[data-testid="stMain"]::-webkit-scrollbar-thumb { background: #94b8b3; border-radius: 6px; }
[data-testid="stMain"]::-webkit-scrollbar-thumb:hover { background: #0F766E; }
/* smaller metric numbers so words like Malignant are not cut off */
[data-testid="stMetricValue"] { font-size: 1.45rem; }
/* flow cards on the "How it works" page */
.flow-card { text-align: center; padding: 0.2rem 0; }
.flow-card .num { font-size: 1.6rem; font-weight: 700; color: #0F766E; }
.flow-card .ttl { font-weight: 600; margin-bottom: 0.2rem; }
.flow-card .txt { font-size: 0.85rem; color: #475569; }
</style>
""",
    unsafe_allow_html=True,
)

RULES = pd.DataFrame(
    [
        ["R1", f"confidence below {LOW_CONFIDENCE:.0%}", "INCONCLUSIVE", "Repeat the test and consult a doctor"],
        ["R2", f"Malignant and confidence {HIGH_CONFIDENCE:.0%} or more", "URGENT", "Refer to a specialist immediately"],
        ["R3", "Malignant (any other confidence)", "HIGH", "Schedule further tests (biopsy) soon"],
        ["R4", f"Benign and confidence {HIGH_CONFIDENCE:.0%} or more", "LOW", "Continue routine yearly screening"],
        ["R5", "Benign (any other confidence)", "MODERATE", "Follow-up check in 3 to 6 months"],
    ],
    columns=["Rule", "IF", "Risk level", "THEN advice"],
)


@st.cache_resource(show_spinner="Training the models (a few seconds)...")
def get_system():
    """Train everything once and keep it in memory while the app is open."""
    X_train, X_test, y_train, y_test, features = load_data()
    models = train_models(build_models(), X_train, y_train)
    results = {name: evaluate(m, X_test, y_test) for name, m in models.items()}
    cv = cross_validate_models(
        build_models(), np.vstack([X_train, X_test]), np.concatenate([y_train, y_test])
    )
    return {
        "models": models, "results": results, "cv": cv, "best": pick_best(results),
        "X_train": X_train, "X_test": X_test, "y_test": y_test, "features": features,
    }


def show_risk(risk, text):
    """Show the recommendation in a colour that matches how serious it is."""
    box = {"URGENT": st.error, "HIGH": st.warning, "MODERATE": st.info,
           "INCONCLUSIVE": st.info, "LOW": st.success}[risk]
    box(f"**{risk}**: {text}")


system = get_system()
models, features = system["models"], system["features"]

# ------------------------------------------------------------------ sticky header + navigation
with st.container(key="app_header"):
    st.markdown(
        '<div class="hdr-title">Breast Cancer Screening Decision Support System</div>'
        f'<div class="hdr-sub">AI Lab mini project &nbsp;|&nbsp; Machine learning + rule-based expert system'
        f" &nbsp;|&nbsp; by {AUTHOR}</div>",
        unsafe_allow_html=True,
    )
    section = st.segmented_control(
        "Section", SECTIONS, default=SECTIONS[0], key="section", label_visibility="collapsed"
    ) or SECTIONS[0]

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox(
        "Model used for screening", list(models), index=list(models).index(system["best"])
    )
    st.caption(f"Best model (fewest missed cancers): **{system['best']}**")
    st.divider()
    st.markdown(
        "**How it works**\n\n1. Provide 30 tumour measurements\n2. The model predicts Malignant or "
        "Benign and how sure it is\n3. Five IF-THEN rules turn that into a risk level and advice"
    )
    st.divider()
    st.caption(f"Built by {AUTHOR} for the AI Lab (18B1WCI772).")
model = models[model_name]


# ------------------------------------------------------------------ sections
def page_single():
    st.subheader("Screen one patient")
    st.write(
        "Pick a sample patient, change any measurement if you like, and the result updates instantly."
    )
    options = ["Average patient"] + [f"Test patient #{i}" for i in range(len(system["X_test"]))]
    choice = st.selectbox("Start from", options, index=1)
    if choice == "Average patient":
        start = system["X_train"].mean(axis=0)
        known_label = None
    else:
        index = int(choice.split("#")[1])
        start = system["X_test"][index]
        known_label = CLASS_NAMES[int(system["y_test"][index])]

    groups = [
        ("Average", [i for i, n in enumerate(features) if n.startswith("mean ")]),
        ("Variation", [i for i, n in enumerate(features) if n.endswith(" error")]),
        ("Worst case", [i for i, n in enumerate(features) if n.startswith("worst ")]),
    ]
    left, right = st.columns([5, 6], gap="large")

    values = np.array(start, dtype=float)
    with right:
        st.markdown("**Measurements** (editable)")
        tabs = st.tabs([f"{name} values" for name, _ in groups])
        for tab, (name, idx) in zip(tabs, groups):
            short = [features[i].removeprefix("mean ").removeprefix("worst ").removesuffix(" error") for i in idx]
            table = pd.DataFrame({
                "Measurement": short,
                "Value": np.asarray(start)[idx],
                "What it measures": [BASE_MEANING[n] for n in short],
            })
            with tab:
                edited = st.data_editor(
                    table, key=f"ed_{choice}_{name}", hide_index=True, width="stretch",
                    height=388, disabled=["Measurement", "What it measures"],
                    column_config={
                        "Measurement": st.column_config.TextColumn(width=145),
                        "Value": st.column_config.NumberColumn(width=80),
                        "What it measures": st.column_config.TextColumn(width="large"),
                    },
                )
                values[idx] = pd.to_numeric(edited["Value"], errors="coerce").to_numpy(dtype=float)
        st.caption(
            "Average = mean over the cells in the sample. Variation = how much the measurement varies. "
            "Worst case = the mean of the three largest values."
        )

    with left:
        st.markdown("**Result**")
        problem = check_measurements(values)
        if problem:
            st.error(problem)
            return
        row = screen(model, values.reshape(1, -1)).iloc[0]
        show_risk(row["Risk"], row["Recommendation"])
        c1, c2, c3 = st.columns(3)
        c1.metric("Prediction", row["Prediction"])
        c2.metric("Confidence", f"{row['Confidence']:.0%}")
        c3.metric("Rule fired", row["Rule"])
        probabilities = model.predict_proba(values.reshape(1, -1))[0]
        st.bar_chart(
            pd.DataFrame({"Probability": probabilities}, index=[CLASS_NAMES[int(c)] for c in model.classes_]),
            horizontal=True, height=170, color="#0F766E",
        )
        if known_label and np.allclose(values, start):
            st.caption(f"Label recorded in the dataset for this patient: **{known_label}**")


def page_batch():
    st.subheader("Screen many patients from a CSV file")
    left, right = st.columns(2, gap="large")
    with left:
        st.write("Upload a CSV with one row per patient and the 30 measurement columns.")
        sample = pd.DataFrame(system["X_test"][:10], columns=features)
        st.download_button(
            "Download a sample CSV (10 patients)", sample.to_csv(index=False),
            file_name="sample_patients.csv", mime="text/csv",
        )
    with right:
        uploaded = st.file_uploader("Upload CSV", type="csv")
    if uploaded is None:
        st.info("Download the sample file on the left, then upload it on the right to see the results.")
        return
    try:
        data = validate_features(pd.read_csv(uploaded), features)
    except ValueError as error:
        st.error(str(error))
        return
    except Exception:
        st.error("Could not read this file. Please upload a valid CSV.")
        return

    report = screen(model, data.to_numpy())
    report.insert(0, "Row", range(1, len(report) + 1))
    counts = report["Risk"].value_counts()
    cols = st.columns(5)
    for col, level in zip(cols, ["URGENT", "HIGH", "MODERATE", "LOW", "INCONCLUSIVE"]):
        col.metric(level.title(), int(counts.get(level, 0)))
    st.dataframe(report.style.format({"Confidence": "{:.0%}"}), hide_index=True, width="stretch")
    st.download_button(
        "Download results as CSV", report.to_csv(index=False),
        file_name="screening_results.csv", mime="text/csv",
    )


def page_compare():
    st.subheader("How good are the three models?")
    st.write("Tested on 114 patients the models had never seen. Positive class = Malignant (cancer).")
    results = pd.DataFrame(system["results"]).T
    st.dataframe(results.style.format("{:.3f}").highlight_max(axis=0, color="#cdeae6"), width="stretch")
    st.caption("The best score in each column is highlighted.")
    st.bar_chart(results[["Accuracy", "Recall"]], stack=False, horizontal=True, height=260,
                 color=["#0F766E", "#7CC7BF"])

    st.markdown("**Cross-validation**: the same test repeated on 5 different splits of all 569 patients, "
                "a fairer check than a single split.")
    cv = pd.DataFrame(system["cv"]).T
    cv_styled = (
        cv.style.format("{:.3f}")
        .highlight_max(subset=["CV Accuracy", "CV Recall"], color="#cdeae6")
        .highlight_min(subset=["CV Accuracy Std", "CV Recall Std"], color="#cdeae6")
    )
    st.dataframe(cv_styled, width="stretch")
    st.caption("Highlighted: the highest scores and the lowest spread (Std), meaning the most stable model.")

    st.markdown("**Confusion matrices**: rows are the real answer, columns are the prediction.")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, (name, m) in zip(axes, models.items()):
        ConfusionMatrixDisplay.from_estimator(
            m, system["X_test"], system["y_test"],
            display_labels=[CLASS_NAMES[0], CLASS_NAMES[1]], ax=ax, colorbar=False, cmap="Blues",
        )
        ax.set_title(name)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.info(f"**{system['best']}** is used by default because it misses the fewest cancers (highest recall).")


def page_how():
    st.subheader("How the system makes a decision")
    steps = [
        ("1", "Input", "30 numbers measured from a breast tumour sample"),
        ("2", "AI model", "Predicts Malignant or Benign and how sure it is"),
        ("3", "Expert rules", "Five IF-THEN rules turn that into a risk level"),
        ("4", "Advice", "Risk level plus a recommended next step"),
    ]
    for col, (num, title, text) in zip(st.columns(4), steps):
        with col.container(border=True):
            st.markdown(
                f'<div class="flow-card"><div class="num">{num}</div><div class="ttl">{title}</div>'
                f'<div class="txt">{text}</div></div>',
                unsafe_allow_html=True,
            )
    st.markdown("**The five rules** (checked top to bottom, the first match wins)")
    st.dataframe(RULES, hide_index=True, width="stretch")
    with st.expander("Rules learned by the Decision Tree (readable by a human)"):
        st.code(export_text(models["Decision Tree"], feature_names=features))


{"Screen a patient": page_single, "Batch screening": page_batch,
 "Model comparison": page_compare, "How it works": page_how}[section]()

st.divider()
st.caption(
    f"{AUTHOR} | AI Lab mini project | Built on a public research dataset (Wisconsin Diagnostic Breast Cancer); "
    "not clinically validated."
)
