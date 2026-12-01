"""AutoMatch AI: Intelligent Car Model Prediction System (Streamlit UI)."""
from __future__ import annotations

import streamlit as st

from src.image_service import get_car_image, search_links
from src.predictor import (
    AutoMatchPredictor, ModelLoadError, ModelNotFoundError, Prediction, PredictionError,
)
from src.utils import (
    BEST_PARAMS, REFERENCE_YEAR, TEST_METRICS, VALIDATION_METRICS, YEAR_MAX, YEAR_MIN,
    KM_MAX, PRICE_MAX, PRICE_MIN, esc, format_km, format_price, validate_inputs,
)

st.set_page_config(page_title="AutoMatch AI", page_icon="🚗", layout="wide")

PAGES = ["Home", "Car Prediction", "Model Performance", "About the Project"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
:root{--bg:#0B1120;--bg2:#111827;--accent:#38BDF8;--accent2:#0EA5E9;--text:#F8FAFC;--muted:#94A3B8;--border:#1E293B;}
html,body,.stApp{background:var(--bg);color:var(--text);font-family:'Inter',sans-serif;}
h1,h2,h3,.display{font-family:'Sora',sans-serif!important;letter-spacing:-0.02em;}
#MainMenu,footer,header[data-testid="stHeader"]{visibility:hidden;height:0;}
.block-container{padding-top:2rem;max-width:1180px;}
[data-testid="stSidebar"]{background:var(--bg2);border-right:1px solid var(--border);}
.brand{font-family:'Sora',sans-serif;font-weight:700;font-size:1.45rem;color:var(--text);}
.brand span{color:var(--accent);}
.brand small{font-size:.7rem;background:var(--accent);color:var(--bg);padding:2px 7px;border-radius:6px;margin-left:6px;vertical-align:middle;}
.hero{padding:3.2rem 2.4rem;border:1px solid var(--border);border-radius:20px;
 background:radial-gradient(900px 300px at 85% -10%,rgba(56,189,248,.18),transparent 60%),var(--bg2);}
.hero h1{font-size:3rem;line-height:1.08;margin:.2rem 0 .8rem;}
.hero p{color:var(--muted);font-size:1.08rem;max-width:620px;}
.card{background:var(--bg2);border:1px solid var(--border);border-radius:14px;padding:1.3rem 1.4rem;height:100%;
 transition:border-color .2s,transform .2s;}
.card:hover{border-color:var(--accent2);transform:translateY(-2px);}
.card h4{margin:.1rem 0 .4rem;font-family:'Sora',sans-serif;font-size:1.02rem;}
.card p{color:var(--muted);font-size:.93rem;margin:0;}
.metric{background:var(--bg2);border:1px solid var(--border);border-radius:14px;padding:1.5rem;text-align:left;}
.metric .value{font-family:'Sora',sans-serif;font-size:2.6rem;font-weight:700;color:var(--accent);}
.metric .name{font-weight:600;margin-bottom:.3rem;}
.metric .sub{color:var(--muted);font-size:.9rem;}
.result{background:linear-gradient(160deg,rgba(14,165,233,.16),var(--bg2) 55%);border:1px solid var(--accent2);
 border-radius:18px;padding:2rem;animation:rise .45s ease-out both;}
@keyframes rise{from{opacity:0;transform:translateY(10px);}to{opacity:1;transform:none;}}
.result .label{color:var(--muted);font-size:.9rem;}
.result .model{font-family:'Sora',sans-serif;font-size:2.7rem;font-weight:700;line-height:1.1;margin:.3rem 0 .2rem;}
.result .brand-line{color:var(--accent);font-weight:600;margin-bottom:1rem;}
.chips{display:flex;flex-wrap:wrap;gap:.45rem;}
.chip{border:1px solid var(--border);background:var(--bg);color:var(--text);border-radius:999px;padding:.25rem .8rem;font-size:.85rem;}
.chip b{color:var(--muted);font-weight:500;margin-right:.35rem;}
.bar-row{margin:.7rem 0;}
.bar-top{display:flex;justify-content:space-between;font-size:.92rem;}
.bar-track{height:8px;background:var(--border);border-radius:6px;margin-top:.3rem;overflow:hidden;}
.bar-fill{height:100%;background:linear-gradient(90deg,var(--accent2),var(--accent));border-radius:6px;}
.placeholder{border:1px dashed var(--border);border-radius:14px;padding:2.4rem 1.2rem;text-align:center;color:var(--muted);background:var(--bg2);}
.attr{color:var(--muted);font-size:.78rem;margin-top:.4rem;}
.attr a{color:var(--accent);}
.note{color:var(--muted);font-size:.85rem;}
div[data-testid="stFormSubmitButton"] button,.stButton button{width:100%;background:var(--accent);color:var(--bg);
 border:0;border-radius:10px;font-weight:600;padding:.65rem 1rem;transition:background .2s,transform .15s;}
div[data-testid="stFormSubmitButton"] button:hover,.stButton button:hover{background:var(--accent2);color:var(--text);transform:translateY(-1px);}
[data-testid="stForm"]{background:var(--bg2);border:1px solid var(--border);border-radius:16px;padding:1.4rem;}
@media (prefers-reduced-motion:reduce){.result{animation:none;}.card,.stButton button{transition:none;}}
@media (max-width:700px){.hero h1{font-size:2.1rem;}.hero{padding:2rem 1.3rem;}.result .model{font-size:2rem;}}
</style>
"""


def go_to_prediction() -> None:
    st.session_state["nav"] = "Car Prediction"


@st.cache_resource(show_spinner="Loading trained model…")
def get_predictor() -> AutoMatchPredictor:
    return AutoMatchPredictor.load()


def select_or_text(label: str, options: list[str], default: str | None = None) -> str:
    """Selectbox of model-learned categories; plain text input only if they cannot be read."""
    if options:
        index = options.index(default) if default in options else 0
        return st.selectbox(label, options, index=index)
    st.caption(f"Valid {label.lower()} values could not be read from the model, so free text is accepted.")
    return st.text_input(label).strip()


# ---------------------------------------------------------------- pages
def render_home() -> None:
    st.markdown(
        """<div class="hero"><div class="brand">Auto<span>Match</span><small>AI</small></div>
        <h1>Tell us the specs.<br>We'll name the car.</h1>
        <p>AutoMatch AI predicts the most likely model of a used car from its brand, year, mileage,
        fuel, transmission and price, using a Random Forest trained on Egyptian used-car listings.</p></div>""",
        unsafe_allow_html=True,
    )
    st.write("")
    st.button("Predict Your Car Model", on_click=go_to_prediction, key="cta")
    st.write("")
    st.subheader("How it works")
    steps = [
        ("You enter the specs", "Brand, year, mileage, fuel type, transmission and price in EGP."),
        ("The model analyses them", "One saved pipeline imputes, scales and encodes the data, then a Random Forest classifies it across 162 car models."),
        ("You get the likely model", "The top prediction, the three highest model scores and an illustrative photo."),
    ]
    for col, (title, text) in zip(st.columns(3), steps):
        col.markdown(f'<div class="card"><h4>{esc(title)}</h4><p>{esc(text)}</p></div>', unsafe_allow_html=True)


def render_scores(prediction: Prediction) -> None:
    st.markdown("##### Top 3 model scores")
    for name, score in prediction.top_scores:
        st.markdown(
            f'<div class="bar-row"><div class="bar-top"><span>{esc(name)}</span><span>{score * 100:.1f}%</span></div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{max(score * 100, 1):.1f}%"></div></div></div>',
            unsafe_allow_html=True,
        )
    st.markdown('<div class="note">Scores are estimated probabilities from the Random Forest, not guaranteed certainty.</div>',
                unsafe_allow_html=True)


def render_image(brand: str, model: str) -> None:
    with st.spinner("Finding a representative image…"):
        result = get_car_image(brand, model)
    image = result.image
    if image is None:
        reason = ("The image service could not be reached." if result.network_error
                  else "No reliable image of this exact model was found.")
        links = " · ".join(f'<a href="{esc(url)}" target="_blank" rel="noopener">{esc(name)}</a>'
                           for name, url in search_links(brand, model).items())
        st.markdown(f'<div class="placeholder"><div style="font-size:2.4rem">🚘</div>'
                    f'<div style="margin:.4rem 0">{esc(reason)}</div><div class="attr">Search for it: {links}</div></div>',
                    unsafe_allow_html=True)
        return
    st.image(image.url)
    license_html = (f'<a href="{esc(image.license_url)}" target="_blank" rel="noopener">{esc(image.license_name)}</a>'
                    if image.license_url else esc(image.license_name))
    family_note = "" if image.same_generation else "<br>Same model family; the generation may differ from the prediction."
    st.markdown(
        f'<div class="attr">Photo: {esc(image.author)} · {license_html} · '
        f'<a href="{esc(image.source_url)}" target="_blank" rel="noopener">Wikimedia Commons</a>{family_note}<br>'
        f'Illustrative only. It is not the vehicle you entered.</div>',
        unsafe_allow_html=True,
    )


def render_result(prediction: Prediction, specs: dict) -> None:
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        chips = "".join(f'<span class="chip"><b>{esc(k)}</b>{esc(v)}</span>' for k, v in specs["display"].items())
        st.markdown(
            f'<div class="result"><div class="label">Most likely model</div>'
            f'<div class="model">{esc(prediction.label)}</div>'
            f'<div class="brand-line">{esc(specs["brand"])}</div><div class="chips">{chips}</div></div>',
            unsafe_allow_html=True,
        )
        if specs["km_missing"]:
            st.caption("Mileage 0 is treated as missing (as during training), so the model fills it in itself.")
        if prediction.top_scores:
            st.write("")
            render_scores(prediction)
    with right:
        render_image(specs["brand"], prediction.label)


def render_prediction() -> None:
    st.title("Car Prediction")
    st.caption("Enter the car's specifications. Every prediction comes from the trained model.")
    try:
        predictor = get_predictor()
    except ModelNotFoundError as exc:
        st.error("The trained model file was not found. Place it at `models/automatch_car_model.pkl`.")
        st.markdown("Locations checked:\n" + "\n".join(f"- `{p}`" for p in exc.searched))
        st.caption("You can also set the AUTOMATCH_MODEL_PATH environment variable.")
        return
    except ModelLoadError as exc:
        st.error(str(exc))
        return
    except Exception:
        st.error("Something went wrong while loading the model.")
        return

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            brand = select_or_text("Brand", predictor.options("brand"), "Hyundai")
            fuel = select_or_text("Fuel type", predictor.options("fuel"))
        with c2:
            year = st.number_input("Manufacturing year", YEAR_MIN, YEAR_MAX, 2022, step=1)
            transmission = select_or_text("Transmission", predictor.options("transmission"))
        with c3:
            km = st.number_input("Mileage (KM)", 0, KM_MAX, 45_000, step=1_000)
            price = st.number_input("Price (EGP)", PRICE_MIN, PRICE_MAX, 1_200_000, step=10_000)
        submitted = st.form_submit_button("Predict Car Model")

    if submitted:
        problems = validate_inputs(int(year), int(km), int(price))
        if not (brand and fuel and transmission):
            problems.append("Brand, fuel type and transmission are required.")
        if problems:
            for problem in problems:
                st.error(problem)
        else:
            try:
                prediction = predictor.predict(brand, int(year), int(km), fuel, transmission, int(price))
            except PredictionError as exc:
                st.error(str(exc))
            else:
                st.session_state["result"] = (prediction, {
                    "brand": brand,
                    "km_missing": int(km) == 0,
                    "display": {"Year": int(year), "Mileage": format_km(int(km)), "Fuel": fuel,
                                "Transmission": transmission, "Price": format_price(int(price)),
                                "Age": f"{REFERENCE_YEAR - int(year)} yrs"},
                })

    if "result" in st.session_state:
        st.write("")
        render_result(*st.session_state["result"])


def metric_card(name: str, value: float, text: str) -> str:
    return (f'<div class="metric"><div class="name">{esc(name)}</div><div class="value">{value:.2f}%</div>'
            f'<div class="sub">{esc(text)}</div></div>')


def render_performance() -> None:
    st.title("Model Performance")
    st.caption("Final tuned Random Forest, evaluated on the held-out test set (162 car model classes).")
    explanations = {
        "Accuracy": "Share of test cars whose model was predicted correctly.",
        "Macro F1": "F1 averaged equally across all models, so rare models count as much as popular ones.",
        "Weighted F1": "F1 averaged by how common each model is, reflecting typical listings.",
    }
    for col, (name, value) in zip(st.columns(3), TEST_METRICS.items()):
        col.markdown(metric_card(name, value, explanations[name]), unsafe_allow_html=True)
    st.write("")
    st.subheader("Validation results")
    st.table({"Metric": list(VALIDATION_METRICS), "Score (%)": [f"{v:.2f}" for v in VALIDATION_METRICS.values()]})
    st.info("The model is not perfect: roughly 3 in 10 test predictions are wrong. Similar trims and "
            "generations of the same model are the hardest to tell apart from these specs alone.")
    st.caption("Also evaluated with a classification report, confusion matrix, feature importance and error analysis. "
               "Most important features: price, year, car age, mileage and brand.")


def render_about() -> None:
    st.title("About the Project")
    st.caption("Built with classical Machine Learning (scikit-learn). No deep learning, NLP or computer vision is used.")
    sections = [
        ("Dataset preparation",
         "Data comes from Used Car Listings from Hatla2ee (19,503 records). Price and mileage were converted to numbers; "
         "mileage above 1,000,000 KM and prices above 30,000,000 EGP were removed; zero mileage was treated as missing. "
         "Models with fewer than 20 training samples were dropped, leaving 162 classes. The original train, validation "
         "and test splits were preserved. The description column is not used."),
        ("Feature engineering",
         f"One feature is derived: car_age = {REFERENCE_YEAR} − year. The same reference year is used at prediction time."),
        ("Random Forest",
         "A multi-class Random Forest Classifier predicts the model from brand, year, mileage, fuel, transmission, price and "
         "car age. Imputation, scaling and one-hot encoding live inside a single scikit-learn Pipeline."),
        ("Hyperparameter optimization",
         "RandomizedSearchCV with 3-fold cross-validation, scored by Macro F1. Best parameters: "
         + ", ".join(f"{k}={v}" for k, v in BEST_PARAMS.items()) + "."),
        ("Model evaluation",
         "Accuracy, Macro F1 and Weighted F1 on validation and test sets, plus a classification report, confusion matrix, "
         "feature importance and error analysis."),
    ]
    for title, text in sections:
        st.markdown(f'<div class="card" style="margin-bottom:.8rem"><h4>{esc(title)}</h4><p>{esc(text)}</p></div>',
                    unsafe_allow_html=True)
    st.caption("Car images come from Wikimedia Commons and are illustrative only.")


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.session_state.setdefault("nav", PAGES[0])
    with st.sidebar:
        st.markdown('<div class="brand">Auto<span>Match</span><small>AI</small></div>', unsafe_allow_html=True)
        st.caption("Intelligent Car Model Prediction System")
        st.radio("Navigate", PAGES, key="nav", label_visibility="collapsed")
    {"Home": render_home, "Car Prediction": render_prediction,
     "Model Performance": render_performance, "About the Project": render_about}[st.session_state["nav"]]()


main()
