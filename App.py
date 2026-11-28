import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(
    page_title="GPS Vehicle Tracking",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 GPS Vehicle Tracking System")
st.caption("GPS-Based Vehicle Tracking and Location Estimation Using Kalman Filter")

uploaded_file = st.file_uploader(
    "Upload GPS Dataset (CSV)",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(), use_container_width=True)

    columns = list(df.columns)

    col1, col2, col3 = st.columns(3)

    with col1:
        lat_col = st.selectbox("Latitude Column", columns)

    with col2:
        lon_col = st.selectbox("Longitude Column", columns)

    with col3:
        time_options = ["None"] + columns
        time_col = st.selectbox("Timestamp (Optional)", time_options)

    noise_level = st.slider("GPS Noise (Meters)", 1, 30, 5)

    interval = st.number_input(
        "Time Interval (Seconds)",
        min_value=1,
        value=5
    )

    if st.button("Run Kalman Filter", type="primary"):

        gps = df[[lat_col, lon_col]].copy()

        gps.columns = ["latitude", "longitude"]

        gps = gps.dropna().reset_index(drop=True)

        if len(gps) < 3:
            st.error("Dataset must contain at least 3 GPS points.")

        else:

            lat0 = gps["latitude"].iloc[0]
            lon0 = gps["longitude"].iloc[0]

            gps["x"] = (
                (gps["longitude"] - lon0)
                * 111320
                * np.cos(np.radians(lat0))
            )

            gps["y"] = (
                (gps["latitude"] - lat0)
                * 110540
            )

            np.random.seed(42)

            gps["noisy_x"] = (
                gps["x"]
                + np.random.normal(0, noise_level, len(gps))
            )

            gps["noisy_y"] = (
                gps["y"]
                + np.random.normal(0, noise_level, len(gps))
            )

            state = np.array([
                gps["noisy_x"].iloc[0],
                gps["noisy_y"].iloc[0],
                0.0,
                0.0
            ])

            P = np.eye(4) * 100

            H = np.array([
                [1, 0, 0, 0],
                [0, 1, 0, 0]
            ])

            R = np.eye(2) * 10

            filtered_x = []
            filtered_y = []

            for i in range(len(gps)):

                dt = interval

                if time_col != "None":
                    try:
                        timestamps = pd.to_datetime(
                            df[time_col],
                            errors="coerce"
                        )

                        valid_times = timestamps.dropna()

                        if len(valid_times) > i and i > 0:
                            dt = (
                                timestamps.iloc[i]
                                - timestamps.iloc[i-1]
                            ).total_seconds()

                            if dt <= 0:
                                dt = interval

                    except:
                        dt = interval

                F = np.array([
                    [1, 0, dt, 0],
                    [0, 1, 0, dt],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1]
                ])

                G = np.array([
                    [dt**2 / 2, 0],
                    [0, dt**2 / 2],
                    [dt, 0],
                    [0, dt]
                ])

                Q = G @ (np.eye(2) * 0.01) @ G.T

                z = np.array([
                    gps["noisy_x"].iloc[i],
                    gps["noisy_y"].iloc[i]
                ])

                state = F @ state
                P = F @ P @ F.T + Q

                innovation = z - H @ state
                S = H @ P @ H.T + R
                K = P @ H.T @ np.linalg.inv(S)

                state = state + K @ innovation
                P = (np.eye(4) - K @ H) @ P

                filtered_x.append(state[0])
                filtered_y.append(state[1])

            gps["filtered_x"] = filtered_x
            gps["filtered_y"] = filtered_y

            gps["filtered_lat"] = (
                lat0 + gps["filtered_y"] / 110540
            )

            gps["filtered_lon"] = (
                lon0 + gps["filtered_x"] /
                (111320 * np.cos(np.radians(lat0)))
            )

            noisy_error = np.sqrt(
                (gps["x"] - gps["noisy_x"])**2
                + (gps["y"] - gps["noisy_y"])**2
            )

            filtered_error = np.sqrt(
                (gps["x"] - gps["filtered_x"])**2
                + (gps["y"] - gps["filtered_y"])**2
            )

            st.success("Kalman Filter Completed Successfully!")

            st.subheader("Performance Metrics")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("GPS Points", len(gps))

            c2.metric(
                "Noisy RMSE",
                f"{np.sqrt(np.mean(noisy_error**2)):.2f} m"
            )

            c3.metric(
                "Filtered RMSE",
                f"{np.sqrt(np.mean(filtered_error**2)):.2f} m"
            )

            c4.metric(
                "Filtered MAE",
                f"{np.mean(filtered_error):.2f} m"
            )

            st.subheader("GPS Route Comparison")

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=gps["x"],
                y=gps["y"],
                mode="lines",
                name="Original GPS"
            ))

            fig.add_trace(go.Scatter(
                x=gps["noisy_x"],
                y=gps["noisy_y"],
                mode="markers",
                name="Noisy GPS"
            ))

            fig.add_trace(go.Scatter(
                x=gps["filtered_x"],
                y=gps["filtered_y"],
                mode="lines",
                name="Kalman Filter"
            ))

            fig.update_layout(
                xaxis_title="X Position (Meters)",
                yaxis_title="Y Position (Meters)",
                height=600
            )

            st.plotly_chart(fig, use_container_width=True)

            st.subheader("GPS Location Map")

            map_data = pd.DataFrame({
                "latitude": gps["latitude"],
                "longitude": gps["longitude"]
            })

            st.map(map_data)

            st.subheader("Filtered GPS Data")

            st.dataframe(
                gps[[
                    "latitude",
                    "longitude",
                    "filtered_lat",
                    "filtered_lon"
                ]],
                use_container_width=True
            )

            csv = gps.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Filtered Dataset",
                data=csv,
                file_name="filtered_gps_data.csv",
                mime="text/csv"
            )

else:

    st.info("Upload a GPS CSV file to begin tracking.")

    st.markdown("""
    ### Project Features
    - GPS Dataset Upload
    - Automatic GPS Column Selection
    - Timestamp Optional
    - GPS Noise Simulation
    - Kalman Filter Location Estimation
    - RMSE and MAE Evaluation
    - Route Visualization
    - Filtered Dataset Download
    """)