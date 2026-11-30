from pathlib import Path
from datetime import datetime, timezone

import joblib
import pandas as pd
import streamlit as st

st.title("Product discontinuation prediction")
st.write(
    "Choose a product, then enter the figures you want the model to use. "
    "This model estimates whether that product will be discontinued at the next range refresh."
)

project_path = Path(__file__).parent
model_path = project_path / "models" / "retalix_forest_v1.joblib"


@st.cache_resource
def load_model():
    return joblib.load(model_path)


@st.cache_data
def load_products():
    return pd.read_csv(project_path / "data" / "raw" / "ProductDetails.csv")


model = load_model()
products = load_products()

st.subheader("Choose the product for this prediction")
st.write(
    "Type a product ID to narrow down the list, then choose a match. "
    "This loads its supplier, categories, sourcing and seasonality."
)

# The searchable selector only accepts IDs from the product table.
product_key = st.selectbox(
    "Product ID",
    products["ProductKey"].sort_values().tolist(),
    index=None,
    placeholder="Type a product ID to search",
)

if product_key is None:
    st.stop()

product = products.loc[products["ProductKey"] == product_key].iloc[0]

with st.expander("Product details loaded automatically"):
    st.table(pd.DataFrame({
        "Detail": [
            "Supplier ID", "Smaller category ID", "Broader category ID",
            "Sourcing", "Seasonal product",
        ],
        "Recorded value": [
            str(product["Supplier"]),
            str(product["HierarchyLevel1"]),
            str(product["HierarchyLevel2"]),
            "Imported" if product["DIorDOM"] == "DI" else "Domestic",
            "Yes" if product["Seasonal"] else "No",
        ],
    }))

st.subheader("Enter the inputs for this prediction")
st.write(
    "Enter the price and demand for the point in time you want to predict. "
    "The model will use these values for the selected product. "
    "You can enter recorded figures or try a different scenario."
)

# Submit the weekly inputs together when the user requests a prediction.
with st.form("prediction_inputs"):
    weeks_before = st.number_input(
        "How many weeks before refresh?",
        min_value=1,
        max_value=24,
        value=12,
        help="How far before the next refresh these price and demand figures apply.",
    )

    catalogue_season = st.selectbox(
        "Catalogue season at this point in time",
        ["Spring/summer", "Autumn/winter"],
        index=None,
        placeholder="Choose the catalogue season",
    )

    status_labels = {
        "RI": "RI listed for the next range",
        "RO": "RO not listed or not yet listed for the next range",
    }
    status = st.selectbox(
        "Current range status (the retailer's plan for the next range)",
        ["RI", "RO"],
        format_func=status_labels.get,
        index=None,
        placeholder="Choose the current range status",
    )

    price = st.number_input(
        "Selling price to use for this prediction (£)",
        min_value=0.0,
        value=None,
        help="Enter the price at this point in time. Will use median if blank.",
    )

    forecast = st.number_input(
        "Forecast demand to use (units per week)",
        min_value=0.0,
        value=None,
        help="Expected average units per week from this point until refresh.",
    )

    actuals = st.number_input(
        "Average demand so far (units per week)",
        min_value=0.0,
        value=None,
        help="Average units per week since the previous refresh, up to this point.",
    )

    submitted = st.form_submit_button("Predict discontinuation", type="primary")

if submitted:
    if any(value is None for value in [catalogue_season, status, forecast, actuals]):
        st.error("Complete all required fields before submitting. Only selling price is optional.")
        st.stop()

    # Apply the same input rules used in the notebook.
    inputs = pd.DataFrame([{
        "SpringSummer": catalogue_season == "Spring/summer",
        "WeeksOut": -weeks_before,
        "Status": status,
        "SalePriceIncVAT": price if price is not None and price > 0 else float("nan"),
        "ForecastPerWeek": forecast,
        "ActualsPerWeek": actuals,
        "Supplier": product["Supplier"],
        "HierarchyLevel1": product["HierarchyLevel1"],
        "HierarchyLevel2": product["HierarchyLevel2"],
        "DIorDOM": product["DIorDOM"],
        "Seasonal": product["Seasonal"],
        "DemandGap": forecast - actuals,
    }])

    prediction = model.predict(inputs)[0] #only row anyways
    probability = model.predict_proba(inputs)[0, 1] #false and true probabilities

    st.subheader("Prediction: discontinued" if prediction else "Prediction: retained")
    st.write(f"product {product_key}, using the inputs entered above.")
    st.metric("Estimated ∞ of discontinuation", f"{probability:.1%}") # format (:) as percentage with 1 decimal place

    
    
    # Record completed predictions for monitoring.
    log_path = project_path / "logs" / "predictions.csv"
    log_path.parent.mkdir(exist_ok=True)

    record = pd.DataFrame([{
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_path.stem,
        "ProductKey": product_key,
        "WeeksOut": -weeks_before,
        "Status": status,
        "ForecastPerWeek": forecast,
        "ActualsPerWeek": actuals,
        "predicted_discontinued": bool(prediction),
        "probability": float(probability),
    }])

    record.to_csv(
        log_path,
        mode="a", #append to file aka new row
        header=not log_path.exists(),
        index=False,
    )



# Show  prediction record.
with st.expander("Prediction monitoring"):
    log_path = project_path / "logs" / "predictions.csv"

    if log_path.exists() and log_path.stat().st_size > 0:
        logs = pd.read_csv(log_path)

        st.metric("Predictions recorded", len(logs))

        if not logs.empty:
            st.metric(
                "Predicted discontinued",
                f"{logs['predicted_discontinued'].mean():.1%}",
            )

            st.write("Latest predictions")
            st.dataframe(logs.tail(10), hide_index=True)
    else:
        st.info("No predictions recorded yet.")