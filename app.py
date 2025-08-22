import streamlit as st
import pandas as pd
import pickle

# --- Page Configuration ---
st.set_page_config(
    page_title="Mushroom Edibility Predictor",
    page_icon="🍄",
    layout="wide"
)

# --- Load Model, Columns, and Categories ---


@st.cache_resource
def load_artifacts():
    with open('mushroom_model.pkl', 'rb') as f_model:
        model = pickle.load(f_model)
    with open('model_columns.pkl', 'rb') as f_cols:
        model_columns = pickle.load(f_cols)
    with open('unique_categories.pkl', 'rb') as f_cats:
        categories = pickle.load(f_cats)
    return model, model_columns, categories


model, model_columns, categories = load_artifacts()

# --- App Title and Description ---
st.title("🍄 Mushroom Edibility Predictor")
st.markdown(
    "Select the physical characteristics of a mushroom to predict if it's edible or poisonous.")
st.markdown("---")

# --- User Input ---
st.header("Mushroom Characteristics")

# Create columns for a cleaner layout
col1, col2, col3 = st.columns(3)

# Dictionary to hold user inputs
input_data = {}

with col1:
    st.subheader("Cap & Gills")
    input_data['cap-shape'] = st.selectbox("Cap Shape",
                                           categories['cap-shape'])
    input_data['cap-surface'] = st.selectbox(
        "Cap Surface", categories['cap-surface'])
    input_data['cap-color'] = st.selectbox("Cap Color",
                                           categories['cap-color'])
    input_data['bruises'] = st.selectbox("Bruises?", categories['bruises'])
    input_data['gill-attachment'] = st.selectbox(
        "Gill Attachment", categories['gill-attachment'])
    input_data['gill-spacing'] = st.selectbox(
        "Gill Spacing", categories['gill-spacing'])
    input_data['gill-size'] = st.selectbox("Gill Size",
                                           categories['gill-size'])
    input_data['gill-color'] = st.selectbox(
        "Gill Color", categories['gill-color'])

with col2:
    st.subheader("Stalk")
    input_data['stalk-shape'] = st.selectbox(
        "Stalk Shape", categories['stalk-shape'])
    input_data['stalk-root'] = st.selectbox(
        "Stalk Root", categories['stalk-root'])
    input_data['stalk-surface-above-ring'] = st.selectbox(
        "Stalk Surface Above Ring", categories['stalk-surface-above-ring'])
    input_data['stalk-surface-below-ring'] = st.selectbox(
        "Stalk Surface Below Ring", categories['stalk-surface-below-ring'])
    input_data['stalk-color-above-ring'] = st.selectbox(
        "Stalk Color Above Ring", categories['stalk-color-above-ring'])
    input_data['stalk-color-below-ring'] = st.selectbox(
        "Stalk Color Below Ring", categories['stalk-color-below-ring'])

with col3:
    st.subheader("Veil, Ring & Other")
    input_data['veil-type'] = st.selectbox("Veil Type",
                                           categories['veil-type'])
    input_data['veil-color'] = st.selectbox(
        "Veil Color", categories['veil-color'])
    input_data['ring-number'] = st.selectbox(
        "Ring Number", categories['ring-number'])
    input_data['ring-type'] = st.selectbox("Ring Type",
                                           categories['ring-type'])
    input_data['spore-print-color'] = st.selectbox(
        "Spore Print Color", categories['spore-print-color'])
    input_data['population'] = st.selectbox(
        "Population", categories['population'])
    input_data['habitat'] = st.selectbox("Habitat", categories['habitat'])
    input_data['odor'] = st.selectbox("Odor", categories['odor'])


# --- Prediction Logic ---
if st.button("Classify Mushroom", type="primary"):

    # 1. Create a DataFrame for the input, initialized with zeros
    input_df = pd.DataFrame(columns=model_columns)
    input_df.loc[0] = 0

    # 2. One-hot encode the user's input
    # For each feature, find the corresponding one-hot column and set it to 1
    for feature, value in input_data.items():
        # Construct the column name like 'feature_value'
        column_name = f"{feature}_{value}"
        # Check if this column exists in our model's training columns
        if column_name in model_columns:
            input_df.loc[0, column_name] = 1

    # 3. Make a prediction (0 for Edible, 1 for Poisonous)
    prediction = model.predict(input_df)[0]

    # --- Display the result ---
    st.markdown("---")
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("### **Prediction: POISONOUS** ☠️")
        st.warning("This mushroom is predicted to be poisonous. Do not eat.")
    else:
        st.success("### **Prediction: EDIBLE** 🍴")
        st.info("This mushroom is predicted to be edible. Always be certain of a mushroom's identity before consumption.")

st.markdown("---")
st.info("""
**About this model:**  
This mushroom edibility predictor uses a machine learning model trained on the UCI Mushroom Dataset. The model analyzes various physical characteristics of mushrooms to predict whether they are edible or poisonous.  
**Note:** This tool is for educational purposes only and should not be used for real-life mushroom identification or consumption decisions.
""")
