"""Run with streamlit run app.py. Built-in examples require no network access."""

import io
import json

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.data import ROOT
from ui.style import cards, header


@st.cache_data
def assets():
    with np.load(ROOT / "samples.npz", allow_pickle=False) as data:
        return json.loads((ROOT / "metrics.json").read_text()), dict(data)


@st.cache_resource
def runtime():
    from src.models import encoder

    with np.load(ROOT / "projection.npz", allow_pickle=False) as f:
        return encoder(), dict(f)


def upload(b):
    from src.explainability import explain

    with Image.open(io.BytesIO(b), formats=["JPEG", "PNG"]) as img:
        if img.width * img.height > 12000000:
            raise ValueError("Large image")
        im = ImageOps.exif_transpose(img).convert("RGB")
    net, params = runtime()
    return im, explain(net, im, params)


def overlay(im, cam, opacity):
    h = np.asarray(
        Image.fromarray(cam.astype("float32")).resize(
            im.size, Image.Resampling.BILINEAR
        )
    ).clip(0, 1)
    rgb = np.stack(
        [255 * np.ones_like(h), 200 * (1 - h) + 38, np.full_like(h, 45)], axis=2
    )
    alpha = (opacity * h)[:, :, None]
    return Image.fromarray(
        (np.asarray(im) * (1 - alpha) + rgb * alpha).clip(0, 255).astype("uint8")
    )


def main():
    header(
        "QuantaLeaf",
        "PLANT IMAGING",
        "Explore how a potato leaf classifier makes a prediction, then compare seven models on the same leaves.",
    )
    report, samples = assets()
    labels = [s.replace("_", " ").capitalize() for s in report["labels"]]
    choice = st.sidebar.selectbox("Held-out example", labels)
    file = st.sidebar.file_uploader(
        "Or upload a potato leaf", type=["jpg", "jpeg", "png"]
    )
    alpha = st.sidebar.slider("Grad-CAM opacity", 0, 100, 70, 5)
    st.sidebar.caption(
        "The three examples use saved model outputs. A first upload downloads ImageNet V2 weights. Only use non-sensitive plant images."
    )
    if file:
        try:
            im, r = upload(file.getvalue())
        except (ValueError, Image.DecompressionBombError, OSError, RuntimeError):
            st.error(
                "Could not process this image. Check the PNG or JPEG, pixel limit and model download. Clear the upload to explore saved examples."
            )
            return
    else:
        prefix = str(labels.index(choice)) + "_"
        r = {k[len(prefix) :]: v for k, v in samples.items() if k.startswith(prefix)}
        im = Image.fromarray(r["image"])
    p = r["probs"]
    cards(
        [
            ("Logistic prediction", labels[int(p.argmax())]),
            ("Uncalibrated score", f"{max(p):.1%}"),
            ("Source label", choice if not file else "Unknown"),
        ]
    )
    view, compare, card = st.tabs(
        ["Image & explanation", "Kernel comparison", "Model card"]
    )
    with view:
        a, b, c = st.columns([1, 1, 1.2])
        a.image(im, caption="Original", width="stretch")
        b.image(
            overlay(im, r["cam"], alpha / 100),
            caption="Grad-CAM · warm areas support this logit",
            width="stretch",
        )
        with c:
            st.markdown("**Linear SHAP · logit contribution**")
            st.bar_chart(
                pd.DataFrame(
                    {"Contribution": r["phi"]}, index=[f"PC {i}" for i in range(1, 10)]
                ),
                horizontal=True,
                height=260,
                color="#087A73",
            )
            st.caption(
                f"Baseline {float(r['base']):+.3f} plus contributions {sum(r['phi']):+.3f} gives logit {float(r['logit']):+.3f}."
            )
        st.write(
            "Both explanations target the predicted class of the logistic model. Component contributions are relative to the training mean. The heatmap is coarse and does not delineate lesions."
        )
        st.dataframe(
            pd.DataFrame({"Class": labels, "Score": p}),
            hide_index=True,
            width="stretch",
        )
    with compare:
        st.info(
            "Z, ZZ and Pauli X use exact nine-qubit statevectors simulated on a classical CPU. These data provide no evidence of quantum advantage."
        )
        scores = report["scores"]
        df = pd.DataFrame(
            [
                {
                    "Classifier": n,
                    "Accuracy": s["accuracy"],
                    "Balanced accuracy": s["balanced"],
                    "CV mean": s["cv"],
                    "95% interval": " – ".join(f"{v:.1%}" for v in s["ci"]),
                    "Train alignment": s.get("train_alignment"),
                }
                for n, s in scores.items()
            ]
        )
        st.bar_chart(
            df,
            x="Classifier",
            y=["Accuracy", "Balanced accuracy"],
            stack=False,
            color=["#087A73", "#749DC3"],
        )
        st.dataframe(df, hide_index=True, width="stretch")
        n = st.selectbox("Inspect confusion matrix", list(scores))
        st.caption("Rows are true classes. Columns are predictions.")
        st.table(pd.DataFrame(scores[n]["confusion"], index=labels, columns=labels))
    with card:
        st.subheader("What was evaluated")
        st.write(
            "PlantVillage · 170 distinct mapped leaves. The 121 training leaves entered stratified five-fold cross-validation. The 49 held-out leaves included 20 early blight, 20 late blight and 9 healthy examples. Intervals resample test leaves within class 2,000 times."
        )
        st.write(
            "Frozen ImageNet V2 ResNet50 features enter a training-only scaler, nine principal components and range scaling. The logistic head is used for the image demo. The other six models are benchmark comparisons only."
        )
        st.warning(
            "Controlled images only. A high score is possible for an irrelevant upload. No field validation or treatment advice."
        )
        st.download_button(
            "Download benchmark JSON", json.dumps(report, indent=2), "metrics.json"
        )


if __name__ == "__main__":
    main()
