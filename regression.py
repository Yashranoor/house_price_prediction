from datetime import date
from math import isfinite
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "house_prediction.pkl"
COLUMNS_PATH = APP_DIR / "model_columns.pkl"

saved_model = None
saved_columns = []


@st.cache_resource(show_spinner=False)
def load_assets(model_path: str, columns_path: str):
    model = joblib.load(model_path)
    columns = joblib.load(columns_path)
    return model, [str(column) for column in columns]


@st.cache_data(show_spinner=False)
def get_condition_map():
    return {"Poor": 0, "Average": 1, "Good": 2, "Excellent": 3}


@st.cache_data(show_spinner=False)
def get_locations():
    return [
        "Military Road",
        "Bunder Road",
        "Barrage Colony",
        "Airport Road",
        "Shikarpur Road",
        "Old Sukkur",
        "Rohri",
    ]


def load_model_and_columns():
    global saved_model, saved_columns

    missing_assets = [
        path.name for path in (MODEL_PATH, COLUMNS_PATH) if not path.is_file()
    ]
    if missing_assets:
        st.error(
            "Required model file(s) are missing beside regression.py: "
            + ", ".join(missing_assets)
        )
        st.info("Add both trained model files to the project folder, then restart the app.")
        st.stop()

    try:
        saved_model, saved_columns = load_assets(str(MODEL_PATH), str(COLUMNS_PATH))
    except (OSError, EOFError, ImportError, AttributeError, ValueError, TypeError) as error:
        st.error(f"Could not load the saved model files: {error}")
        st.stop()

    if not saved_columns:
        st.error("The saved model columns file is empty.")
        st.stop()


def build_input_frame(
    location: str,
    area_marla: float,
    bedrooms: int,
    bathrooms: int,
    floors: int,
    house_age: int,
    condition: str,
    condition_numbers: dict[str, int],
    garage: str,
    corner_plot: str,
    near_main_road: str,
    model_columns: list[str],
):
    location_variants = {
        f"location_{location}",
        f"location_{location.replace(' ', '_')}",
    }

    feature_row = {
        "area_marla": float(area_marla),
        "bedrooms": int(bedrooms),
        "bathrooms": int(bathrooms),
        "floors": int(floors),
        "house_age": int(house_age),
        "condition": int(condition_numbers[condition]),
        "garage": int(garage == "Yes"),
        "corner_plot": int(corner_plot == "Yes"),
        "near_main_road": int(near_main_road == "Yes"),
        "listed_year": int(date.today().year),
    }

    for column_name in location_variants:
        if column_name in model_columns:
            feature_row[column_name] = 1
            break

    data_frame = pd.DataFrame([feature_row], columns=feature_row.keys())
    return data_frame.reindex(columns=model_columns, fill_value=0)


def main():
    st.set_page_config(
        page_title="Sukkur House Price Predictor",
        page_icon="🏠",
        layout="centered",
    )

    load_model_and_columns()
    condition_numbers = get_condition_map()
    locations = get_locations()

    st.title("🏠 Sukkur House Price Predictor")
    st.write(
        "Enter the property details below to estimate its market price "
        "using the trained Random Forest model."
    )

    with st.form("prediction_form"):
        st.subheader("Property Specifications")
        col1, col2 = st.columns(2)

        with col1:
            location = st.selectbox("Location", locations, index=0)
            area_marla = st.number_input(
                "Area (in Marla)",
                min_value=1.0,
                max_value=50.0,
                value=5.0,
                step=0.5,
            )
            bedrooms = st.number_input(
                "Bedrooms", min_value=1, max_value=10, value=3, step=1
            )
            bathrooms = st.number_input(
                "Bathrooms", min_value=1, max_value=10, value=2, step=1
            )
            floors = st.selectbox("Floors", [1, 2, 3], index=1)

        with col2:
            house_age = st.number_input(
                "House Age (Years)", min_value=0, max_value=100, value=5, step=1
            )
            condition = st.selectbox("Condition", list(condition_numbers), index=2)
            garage = st.radio("Garage Available?", ["Yes", "No"], horizontal=True)
            corner_plot = st.radio("Corner Plot?", ["Yes", "No"], horizontal=True)
            near_main_road = st.radio("Near Main Road?", ["Yes", "No"], horizontal=True)

        submitted = st.form_submit_button(
            "Predict Price", type="primary", use_container_width=True
        )

    if submitted:
        try:
            input_frame = build_input_frame(
                location=location,
                area_marla=area_marla,
                bedrooms=bedrooms,
                bathrooms=bathrooms,
                floors=floors,
                house_age=house_age,
                condition=condition,
                condition_numbers=condition_numbers,
                garage=garage,
                corner_plot=corner_plot,
                near_main_road=near_main_road,
                model_columns=saved_columns,
            )
            predicted_lakh = float(saved_model.predict(input_frame)[0])
            if not isfinite(predicted_lakh):
                raise ValueError("The model returned a non-finite prediction.")
        except (AttributeError, IndexError, TypeError, ValueError, KeyError) as error:
            st.error(f"Could not generate a prediction: {error}")
        else:
            total_rupees = predicted_lakh * 100_000
            st.success(f"Estimated price: **{predicted_lakh:,.1f} Lakh PKR**")
            st.info(f"Exact value: **PKR {total_rupees:,.0f}**")


if __name__ == "__main__":
    main()