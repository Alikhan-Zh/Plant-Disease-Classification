
import streamlit as st
import pandas as pd
import requests
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="PlantCare",
    page_icon="🌱",
    layout="wide"
)



st.markdown("""
<style>
.stApp {
    background-color: #F5F8F3;
}
h1, h2, h3 {
    color: #245B3B;
}
[data-testid="stSidebar"] {
    background-color: #EDF3EA;
}
.stButton button {
    background-color: #286341;
    color: white;
    border-radius: 9px;
}
</style>
""", unsafe_allow_html=True)



DATA_PATH = Path("data/splits.csv")

if DATA_PATH.exists():
    splits = pd.read_csv(DATA_PATH)
    classes = (
        splits[["label_idx", "label"]]
        .drop_duplicates()
        .sort_values("label_idx")
    )
else:
    classes = pd.DataFrame(columns=["label_idx", "label"])

plantdoc = pd.DataFrame([
    ["PlantVillage only", "MobileNetV3-Small", 23.02, 19.33],
    ["PlantVillage only", "MobileViT-XXS", 29.52, 26.16],
    ["Fine-tuned from ImageNet", "MobileNetV3-Small", 56.36, 55.53],
    ["Fine-tuned from ImageNet", "MobileViT-XXS", 63.98, 63.13],
    ["Fine-tuned from PlantVillage", "MobileNetV3-Small", 55.37, 54.53],
    ["Fine-tuned from PlantVillage", "MobileViT-XXS", 60.03, 59.25],
], columns=["Setting", "Model", "Accuracy (%)", "Macro-F1 (%)"])



st.sidebar.title("🌱 PlantCare")
st.sidebar.caption("Plant Disease Classification")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Model Comparison",
        "Dataset & Results",
        "About"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Plant disease detection")


if page == "Home":

    st.title("🌱 PlantCare")
    st.subheader("Plant Disease Detection System")
    st.write(
        "Upload a photograph of a plant leaf to analyze "
        "its condition using machine learning."
    )

    st.divider()

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.header("📷 Upload Plant Image")

        model_name = st.selectbox(
            "Select classification model",
            ["MobileViT-XXS", "MobileNetV3-Small"]
        )

        st.caption(
            "Choose one of the two trained models to classify the leaf image."
        )

        uploaded_file = st.file_uploader(
            "Choose a leaf image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Uploaded plant image",
                use_container_width=True
            )

    with right:
        st.header("🔍 Disease Analysis")

        if uploaded_file:

            st.write("Selected model:", model_name)

            if st.button(
                "Analyze Plant",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("Analyzing plant image..."):

                    try:
                        response = requests.post(
                            "http://127.0.0.1:8000/predict",
                            files={
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    uploaded_file.type
                                )
                            },
                            data={
                                "model_name":model_name
                            },
                            timeout=60
                        )

                        if response.status_code == 200:

                            result = response.json()

                            prediction = result["prediction"]
                            top_3 = result["top_3"]

                            st.success("Analysis completed successfully!")

                            st.subheader("Predicted Disease")

                            st.markdown(
                                f"### {prediction['display_name']}"
                            )

                            st.metric(
                                "Model Confidence",
                                f"{prediction['confidence']:.2f}%"
                            )

                            st.divider()

                            st.subheader("Top 3 Predictions")

                            top_df = pd.DataFrame(top_3)

                            top_df = top_df.rename(columns={
                                "display_name": "Disease",
                                "confidence": "Confidence (%)"
                            })

                            st.dataframe(
                                top_df[["Disease", "Confidence (%)"]],
                                use_container_width=True,
                                hide_index=True
                            )

                            st.bar_chart(
                                top_df.set_index("Disease")[
                                    "Confidence (%)"
                                ]
                            )

                            st.info(
                                "This result is an AI-based prediction, "
                                "not a confirmed plant disease diagnosis. "
                                "Model confidence does not guarantee accuracy."
                            )

                        else:
                            st.error(
                                f"Server error: {response.status_code}"
                            )
                            st.write(response.text)

                    except requests.exceptions.RequestException as e:
                        st.error(f"Connection error: {e}")

                    except (KeyError, ValueError) as e:
                        st.error(f"Invalid API response: {e}")

        else:
            st.info("Upload an image to begin the analysis.")

    st.divider()

    st.subheader("Project Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("PlantVillage Images", "54,305")
    c2.metric("Disease Classes", "38")
    c3.metric("ML Architectures", "2")


# comparison

elif page == "Model Comparison":

    import plotly.express as px

    st.markdown("""
    <div style="padding: 15px 0 25px 0;">
        <div style="color:#39764C;font-size:13px;
                    letter-spacing:2px;font-weight:600;">
            PLANTCARE / ANALYTICS
        </div>
        <h1 style="color:#204D35;font-size:38px;">
            Model Performance
        </h1>
        <p style="color:#718276;font-size:16px;">
            Experimental comparison of lightweight deep learning
            architectures across laboratory and field datasets.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # KPI cards
    a, b = st.columns(2)

    with a:
        st.metric("PlantVillage — Best accuracy", "99.80%",
                  "MobileNetV3-Small")

    with b:
        st.metric("PlantDoc — Best accuracy", "63.98%",
                  "MobileViT-XXS")

    c, d = st.columns(2)

    with c:
        st.metric("Combined parameters", "2.52M",
                  "Both models")

    with d:
        st.metric("Training runs", "6",
                  "3 seeds per architecture")

    st.divider()

    # PlantVillage
    st.subheader("01 / PlantVillage Performance")
    st.caption("Mean test accuracy across three random seeds.")

    pv = pd.DataFrame({
        "Model": ["MobileNetV3-Small", "MobileViT-XXS"],
        "Accuracy": [99.80, 99.71]
    })

    fig = px.bar(
        pv,
        x="Model",
        y="Accuracy",
        text="Accuracy",
        color="Model",
        color_discrete_sequence=["#347A50", "#91B59A"],
        range_y=[0, 105]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        template="plotly_white",
        showlegend=False,
        height=350,
        yaxis_title="Test Accuracy (%)",
        xaxis_title="",
        margin=dict(t=35, b=20, l=20, r=20),
        font=dict(family="Arial", color="#405447")
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # PlantDoc
    st.subheader("02 / PlantDoc Cross-Domain Performance")
    st.caption("Mean accuracy after fine-tuning from ImageNet.")

    field = pd.DataFrame({
        "Model": ["MobileNetV3-Small", "MobileViT-XXS"],
        "Accuracy": [56.36, 63.98]
    })

    fig2 = px.bar(
        field,
        x="Accuracy",
        y="Model",
        orientation="h",
        text="Accuracy",
        color="Model",
        color_discrete_sequence=["#91B59A", "#347A50"],
        range_x=[0, 100]
    )

    fig2.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig2.update_layout(
        template="plotly_white",
        showlegend=False,
        height=300,
        xaxis_title="Accuracy (%)",
        yaxis_title="",
        margin=dict(t=25, b=20, l=20, r=50),
        font=dict(family="Arial", color="#405447")
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.info(
        "MobileViT-XXS achieved higher accuracy on PlantDoc "
        "after fine-tuning from ImageNet. This indicates better "
        "cross-domain performance in this experiment."
    )

    st.divider()

    # Specifications
    st.subheader("03 / Architecture Specifications")

    specs = pd.DataFrame({
        "Architecture": ["MobileNetV3-Small", "MobileViT-XXS"],
        "Parameters (M)": [1.5568, 0.9632],
        "PlantVillage (%)": [99.80, 99.71],
        "PlantDoc (%)": [56.36, 63.98]
    })

    st.dataframe(
        specs,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Source: results/summary.csv and "
        "results/plantdoc/plantdoc_summary.csv"
    )


# datasets results

elif page == "Dataset & Results":

    st.title("📚 Dataset & Experimental Results")

    st.subheader("PlantVillage")

    c1, c2, c3 = st.columns(3)
    c1.metric("Images", "54,305")
    c2.metric("Classes", "38")
    c3.metric("Crops", "14")

    st.write(
        "PlantVillage contains controlled laboratory images "
        "of healthy and diseased plant leaves."
    )

    st.divider()

    st.subheader("PlantDoc")

    c1, c2 = st.columns(2)
    c1.metric("Images", "2,578")
    c2.metric("Classes", "28")

    st.write(
        "PlantDoc contains real-world field images and is used "
        "to evaluate cross-domain model performance."
    )

    st.divider()

    st.subheader("PlantDoc Experimental Results")

    st.dataframe(
        plantdoc,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("PlantVillage Class Mapping")

    if not classes.empty:
        st.write("The project uses 38 indexed disease classes.")

        st.dataframe(
            classes,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.warning("Class mapping file is not available.")

# about

elif page == "About":

    st.title("🌿 About PlantCare")

    st.write("""
    PlantCare is a machine learning project designed to
    support farmers in identifying plant diseases from leaf images.

    The project compares two lightweight architectures:

    - MobileNetV3-Small
    - MobileViT-XXS

    The models were evaluated using PlantVillage laboratory
    images and PlantDoc real-world field images.
    """)

    st.divider()

    st.subheader("Technology Stack")

    technologies = pd.DataFrame({
        "Component": [
            "Machine Learning",
            "Backend",
            "Frontend",
            "Datasets",
            "API"
        ],
        "Technology": [
            "PyTorch / MobileNetV3 / MobileViT",
            "Python / FastAPI",
            "Streamlit",
            "PlantVillage / PlantDoc",
            "REST API"
        ]
    })

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Project Objective")

    st.write(
        "To develop an accessible plant disease classification "
        "system that can support farmers through image-based analysis."
    )

st.sidebar.caption("PlantCare | Research Project")
