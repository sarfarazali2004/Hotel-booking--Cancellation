import streamlit as st
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model

import pickle

model = load_model("hotel_booking_ann.keras")

with open("preprocessor.pkl", "rb") as file:
    preprocessor = pickle.load(file)

# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.title("🏨 Hotel Booking Cancellation Prediction")

st.write(
    "Predict whether a hotel booking is likely to be cancelled "
    "using an Artificial Neural Network (ANN)."
)

st.divider()


# --------------------------------------------------
# CATEGORICAL OPTIONS
# --------------------------------------------------

hotel_options = [
    "Resort Hotel",
    "City Hotel"
]

meal_options = [
    "BB",
    "FB",
    "HB",
    "SC",
    "Undefined"
]

market_segment_options = [
    "Direct",
    "Corporate",
    "Online TA",
    "Offline TA/TO",
    "Complementary",
    "Groups",
    "Undefined",
    "Aviation"
]

distribution_channel_options = [
    "Direct",
    "Corporate",
    "TA/TO",
    "Undefined",
    "GDS"
]

reserved_room_options = [
    "C", "A", "D", "E", "G",
    "F", "H", "L", "P", "B"
]

assigned_room_options = [
    "C", "A", "D", "E", "G",
    "F", "I", "B", "H", "P",
    "L", "K"
]

deposit_options = [
    "No Deposit",
    "Refundable",
    "Non Refund"
]

customer_type_options = [
    "Transient",
    "Contract",
    "Transient-Party",
    "Group"
]

country_options = [
    'ABW', 'AGO', 'AIA', 'ALB', 'AND', 'ARE', 'ARG', 'ARM', 'ASM', 'ATA',
    'ATF', 'AUS', 'AUT', 'AZE', 'BDI', 'BEL', 'BEN', 'BFA', 'BGD', 'BGR',
    'BHR', 'BHS', 'BIH', 'BLR', 'BOL', 'BRA', 'BRB', 'BWA', 'CAF', 'CHE',
    'CHL', 'CHN', 'CIV', 'CMR', 'CN', 'COL', 'COM', 'CPV', 'CRI', 'CUB',
    'CYM', 'CYP', 'CZE', 'DEU', 'DJI', 'DMA', 'DNK', 'DOM', 'DZA', 'ECU',
    'EGY', 'ESP', 'EST', 'ETH', 'FIN', 'FJI', 'FRA', 'FRO', 'GAB', 'GBR',
    'GEO', 'GGY', 'GHA', 'GIB', 'GLP', 'GNB', 'GRC', 'GTM', 'GUY', 'HKG',
    'HND', 'HRV', 'HUN', 'IDN', 'IMN', 'IND', 'IRL', 'IRN', 'IRQ', 'ISL',
    'ISR', 'ITA', 'JAM', 'JEY', 'JOR', 'JPN', 'KAZ', 'KEN', 'KHM', 'KIR',
    'KNA', 'KOR', 'KWT', 'LAO', 'LBN', 'LBY', 'LCA', 'LIE', 'LKA', 'LTU',
    'LUX', 'LVA', 'MAC', 'MAR', 'MCO', 'MDG', 'MDV', 'MEX', 'MKD', 'MLI',
    'MLT', 'MMR', 'MNE', 'MOZ', 'MRT', 'MUS', 'MWI', 'MYS', 'MYT', 'NAM',
    'NCL', 'NGA', 'NIC', 'NLD', 'NOR', 'NPL', 'NZL', 'OMN', 'PAK', 'PAN',
    'PER', 'PHL', 'PLW', 'POL', 'PRI', 'PRT', 'PRY', 'PYF', 'QAT', 'ROU',
    'RUS', 'RWA', 'SAU', 'SDN', 'SEN', 'SGP', 'SLE', 'SLV', 'SMR', 'SRB',
    'STP', 'SUR', 'SVK', 'SVN', 'SWE', 'SYC', 'SYR', 'TGO', 'THA', 'TJK',
    'TMP', 'TUN', 'TUR', 'TWN', 'TZA', 'UGA', 'UKR', 'UMI', 'URY', 'USA',
    'UZB', 'VEN', 'VGB', 'VNM', 'ZAF', 'ZMB', 'ZWE'
]


# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.subheader(" Enter Booking Details")

col1, col2 = st.columns(2)


# --------------------------------------------------
# COLUMN 1
# --------------------------------------------------

with col1:

    hotel = st.selectbox(
        "Hotel",
        hotel_options
    )

    lead_time = st.number_input(
        "Lead Time",
        min_value=0,
        value=100
    )

    arrival_date_year = st.number_input(
        "Arrival Year",
        min_value=2015,
        max_value=2030,
        value=2017
    )

    arrival_date_month = st.selectbox(
        "Arrival Month",
        [
            "January", "February", "March",
            "April", "May", "June",
            "July", "August", "September",
            "October", "November", "December"
        ]
    )

    arrival_date_week_number = st.number_input(
        "Arrival Week Number",
        min_value=1,
        max_value=53,
        value=27
    )

    arrival_date_day_of_month = st.number_input(
        "Arrival Day of Month",
        min_value=1,
        max_value=31,
        value=15
    )

    meal = st.selectbox(
        "Meal",
        meal_options
    )

    country = st.selectbox(
        "Country",
        country_options
    )

    market_segment = st.selectbox(
        "Market Segment",
        market_segment_options
    )

    distribution_channel = st.selectbox(
        "Distribution Channel",
        distribution_channel_options
    )

    is_repeated_guest = st.selectbox(
        "Is Repeated Guest?",
        [0, 1]
    )

    previous_cancellations = st.number_input(
        "Previous Cancellations",
        min_value=0,
        value=0
    )


# --------------------------------------------------
# COLUMN 2
# --------------------------------------------------

with col2:

    previous_bookings_not_canceled = st.number_input(
        "Previous Bookings Not Cancelled",
        min_value=0,
        value=0
    )

    reserved_room_type = st.selectbox(
        "Reserved Room Type",
        reserved_room_options
    )

    assigned_room_type = st.selectbox(
        "Assigned Room Type",
        assigned_room_options
    )

    booking_changes = st.number_input(
        "Booking Changes",
        min_value=0,
        value=0
    )

    deposit_type = st.selectbox(
        "Deposit Type",
        deposit_options
    )

    days_in_waiting_list = st.number_input(
        "Days in Waiting List",
        min_value=0,
        value=0
    )

    customer_type = st.selectbox(
        "Customer Type",
        customer_type_options
    )

    adr = st.number_input(
        "ADR (Average Daily Rate)",
        min_value=0.0,
        value=100.0
    )

    required_car_parking_spaces = st.number_input(
        "Required Car Parking Spaces",
        min_value=0,
        value=0
    )

    total_of_special_requests = st.number_input(
        "Total Special Requests",
        min_value=0,
        value=0
    )

    Total_guests = st.number_input(
        "Total Guests",
        min_value=1,
        value=2
    )

    total_stay = st.number_input(
        "Total Stay (Nights)",
        min_value=0,
        value=3
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

st.divider()

if st.button(
    "🔮 Predict Cancellation",
    use_container_width=True
):

    # Create input DataFrame

    input_data = pd.DataFrame({

        "hotel": [hotel],

        "lead_time": [lead_time],

        "arrival_date_year": [arrival_date_year],

        "arrival_date_month": [arrival_date_month],

        "arrival_date_week_number": [
            arrival_date_week_number
        ],

        "arrival_date_day_of_month": [
            arrival_date_day_of_month
        ],

        "meal": [meal],

        "country": [country],

        "market_segment": [market_segment],

        "distribution_channel": [
            distribution_channel
        ],

        "is_repeated_guest": [
            is_repeated_guest
        ],

        "previous_cancellations": [
            previous_cancellations
        ],

        "previous_bookings_not_canceled": [
            previous_bookings_not_canceled
        ],

        "reserved_room_type": [
            reserved_room_type
        ],

        "assigned_room_type": [
            assigned_room_type
        ],

        "booking_changes": [
            booking_changes
        ],

        "deposit_type": [
            deposit_type
        ],

        "days_in_waiting_list": [
            days_in_waiting_list
        ],

        "customer_type": [
            customer_type
        ],

        "adr": [adr],

        "required_car_parking_spaces": [
            required_car_parking_spaces
        ],

        "total_of_special_requests": [
            total_of_special_requests
        ],

        "Total_guests": [
            Total_guests
        ],

        "total_stay": [
            total_stay
        ]
    })


    # --------------------------------------------------
    # PREPROCESS INPUT
    # --------------------------------------------------

    input_processed = preprocessor.transform(
        input_data
    )


    # --------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------

    prediction_probability = model.predict(
        input_processed,
        verbose=0
    )[0][0]


    # --------------------------------------------------
    # THRESHOLD = 0.5
    # --------------------------------------------------

    prediction = (
        1
        if prediction_probability > 0.5
        else 0
    )


    # --------------------------------------------------
    # DISPLAY RESULT
    # --------------------------------------------------

    st.subheader(" Prediction Result")



    if prediction == 1:

        st.error(
            "🔴 Booking is likely to be CANCELLED"
        )

        

    else:

        st.success(
            "🟢 Booking is likely to be RETAINED"
        )

       