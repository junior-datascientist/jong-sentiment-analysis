from pathlib import Path

import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Tweet sentiment", layout="centered")

MODEL_PATH = Path(__file__).resolve().parent / "sentiment_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error("Model not found. Run train.py first.")
    st.stop()

model = load_model()
classes = list(model.named_steps["clf"].classes_)

st.title("Tweet sentiment")
st.write("Enter a tweet or a short message and see how the model classifies it.")

text = st.text_area("Your text", height=140, placeholder="Type something here...")

if st.button("Predict", type="primary"):
    cleaned = " ".join(text.split())

    if len(cleaned) < 3:
        st.warning("Add a bit more text before predicting.")
    else:
        prediction = str(model.predict([cleaned])[0])

        if hasattr(model, "predict_proba"):
            scores = model.predict_proba([cleaned])[0]
        else:
            raw = model.decision_function([cleaned])[0]
            shifted = np.exp(raw - np.max(raw))
            scores = shifted / shifted.sum()

        confidence = float(scores[classes.index(prediction)])
        result = f"Sentiment: **{prediction}** ({confidence:.1%} confidence)"

        if prediction == "Positive":
            st.success(result)
        elif prediction == "Negative":
            st.error(result)
        elif prediction == "Neutral":
            st.info(result)
        else:
            st.warning(result)

        st.progress(confidence)

        with st.expander("See all scores"):
            for label, score in sorted(
                zip(classes, scores), key=lambda item: item[1], reverse=True
            ):
                st.write(f"{label}  {float(score):.1%}")
                st.progress(float(score))
