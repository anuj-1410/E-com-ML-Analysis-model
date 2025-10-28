# ## E-commerce Customer Analytics Dashboard and Recommendation Engine (Final Enhanced Version)
# ==============================================================================
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import datetime as dt
import plotly.express as px

# --- Page Configuration ---
st.set_page_config(
    page_title="Customer Analytics & Offer Engine",
    page_icon="📊",
    layout="wide"
)

# --- Caching Functions for Performance ---
@st.cache_resource
def load_models_and_artifacts():
    """Load all trained models and helper objects from disk."""
    with open('artifacts/kmeans_model.pkl', 'rb') as f: kmeans_model = pickle.load(f)
    with open('artifacts/classifier_model.pkl', 'rb') as f: classifier_model = pickle.load(f)
    with open('artifacts/preprocessor.pkl', 'rb') as f: preprocessor = pickle.load(f)
    with open('artifacts/persona_map.pkl', 'rb') as f: persona_map = pickle.load(f)
    # Load the augmented data for the "on-the-fly" feature engineering
    df_augmented = pd.read_csv('online_retail_II.csv', parse_dates=['InvoiceDate'])
    return kmeans_model, classifier_model, preprocessor, persona_map, df_augmented

@st.cache_data
def load_data():
    """Load the final customer data for dashboard visualization."""
    df = pd.read_csv('customer_data_final.csv')
    return df

# --- Feature Engineering Function for Live Prediction ---
# This function takes a dataframe of raw transactions and calculates the RFM & ReturnRate features.
def create_rfm_from_transactions(dataframe, existing_snapshot_date):
    if dataframe.empty:
        return pd.DataFrame(), None

    customer_ids = dataframe['Customer ID'].unique()
    
    # Use the snapshot date from the training data for consistency in bulk processing
    snapshot_date = pd.to_datetime(existing_snapshot_date)
    
    df_rfm_list = []
    for cid in customer_ids:
        df_customer = dataframe[dataframe['Customer ID'] == cid]
        df_purchases = df_customer[df_customer['Quantity'] > 0].copy()
        df_returns = df_customer[df_customer['Quantity'] < 0].copy()
        
        if df_purchases.empty:
            # Handle cases where a customer only has returns
            if not df_returns.empty:
                recency = (snapshot_date - df_returns['InvoiceDate'].max()).days
            else:
                recency = 365 # Default recency if no transactions
            freq = 0
            monetary = 0
            return_rate = 1.0
        else:
            df_purchases['TotalPrice'] = df_purchases['Quantity'] * df_purchases['Price']
            recency = (snapshot_date - df_purchases['InvoiceDate'].max()).days
            freq = df_purchases['Invoice'].nunique()
            monetary = df_purchases['TotalPrice'].sum()
            
            total_items_purchased = df_purchases['Quantity'].sum()
            # --- CORRECTED LINE ---
            # Take the absolute value of each quantity first, then sum them up.
            total_items_returned = df_returns['Quantity'].abs().sum()
            return_rate = (total_items_returned / total_items_purchased) if total_items_purchased > 0 else 0

        df_rfm_list.append({
            'Customer ID': cid,
            'Recency': recency,
            'Frequency': freq,
            'Monetary': monetary,
            'ReturnRate': min(1.0, return_rate) # Cap at 1.0
        })

    return pd.DataFrame(df_rfm_list), snapshot_date

# --- Load All Artifacts ---
try:
    kmeans_model, classifier_model, preprocessor, persona_map, df_augmented = load_models_and_artifacts()
    df_final = load_data()
    load_success = True
except FileNotFoundError:
    st.error("Model/data files not found. Please run the `model_training.py` script first to generate them.")
    load_success = False

# --- Main App Logic ---
if load_success:
    # --- Sidebar: What-If Scenario Builder ---
    st.sidebar.header("🎯 What-If Scenario Builder")
    st.sidebar.markdown("Use the sliders to create a customer profile and see their predicted segment and recommended offer.")
    
    recency = st.sidebar.slider("Recency (days since last purchase)", 1, 730, 50)
    frequency = st.sidebar.number_input("Frequency (total purchases)", 1, 500, 5)
    monetary = st.sidebar.number_input("Monetary (total spent ₹)", 1.0, 300000.0, 500.0, format="%.2f")
    return_rate_percent = st.sidebar.slider("Return Rate (%)", 0, 100, 5)
    return_rate = return_rate_percent / 100.0

    if st.sidebar.button("Run Prediction", type="primary"):
        with st.sidebar:
            with st.spinner("Analyzing profile..."):
                # Create a dataframe from the slider inputs
                features_to_predict = ['Recency', 'Frequency', 'Monetary', 'ReturnRate']
                df_input = pd.DataFrame([[recency, frequency, monetary, return_rate]], columns=features_to_predict)
                
                # Preprocess the input data
                input_scaled = preprocessor.transform(df_input)
                
                # Predict Cluster and Persona
                cluster_pred = kmeans_model.predict(input_scaled)[0]
                persona_name = persona_map.get(cluster_pred, "Unknown Segment")
                
                # Recommend Offer based on predicted persona (more reliable than classifier)
                if persona_name == 'Champions':
                    offer_pred = 'Loyalty Program & Premium Access'
                elif persona_name == 'At-Risk Customers':
                    offer_pred = '50% Off Win-Back Campaign'
                elif persona_name == 'Fraudulent Returners':
                    offer_pred = 'Review Account & Limit Returns'
                elif persona_name == 'New Customers':
                    offer_pred = '15% Off Welcome Discount'
                else:
                    offer_pred = '15% Off Welcome Discount'  # Default for unknown personas
                
                # Display Results with smaller font size
                st.markdown("### ✅ Prediction Results")
                st.markdown(f"**Predicted Customer Persona:**<br><span style='font-size: 18px;'>{persona_name}</span>", unsafe_allow_html=True)
                st.markdown(f"**Recommended Marketing Action:**<br><span style='font-size: 18px;'>{offer_pred}</span>", unsafe_allow_html=True)

    # --- Main Content Area with Tabs ---
    st.title("📊 Customer Analytics Dashboard")
    
    tab1, tab2, tab3 = st.tabs(["Overall Dashboard", "Segment Deep Dive", "Bulk Processing Engine"])

    # --- Tab 1: Overall Dashboard ---
    with tab1:
        st.header("Visualizing Customer Segments")
        
        # Row 1: 3D view - full width with square aspect ratio
        fig = px.scatter_3d(df_final, x='Recency', y='Frequency', z='Monetary', color='Persona',
                            hover_name='Customer ID', title="",
                            color_discrete_map={'Champions': 'gold', 'At-Risk Customers': 'orange',
                                                'New Customers': 'lightgreen', 'Fraudulent Returners': 'red'})
        fig.update_traces(marker=dict(size=4))
        
        # Set square aspect ratio for 3D plot
        fig.update_layout(
            scene=dict(
                aspectmode='cube',  # Makes the plot cubic (square in all dimensions)
                xaxis_title='Recency',
                yaxis_title='Frequency',
                zaxis_title='Monetary'
            ),
            height=500  # Increase height for better visualization
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Row 2: Segment Distribution and Averages - 2 columns
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Segment Distribution")
            st.bar_chart(df_final['Persona'].value_counts())
        with col2:
            st.subheader("Segment Averages")
            st.dataframe(df_final.groupby('Persona')[['Recency', 'Frequency', 'Monetary', 'ReturnRate']].mean().round(2))

    # --- Tab 2: Segment Deep Dive ---
    with tab2:
        st.header("Deep Dive into Customer Segments")
        persona_to_explore = st.selectbox("Choose a Persona to Explore", df_final['Persona'].unique())
        
        if persona_to_explore:
            df_segment = df_final[df_final['Persona'] == persona_to_explore]
            
            st.subheader(f"Analytics for: {persona_to_explore} ({len(df_segment)} customers)")
            
            # Display Key Metrics
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            col_m1.metric("Avg. Recency (Days)", f"{df_segment['Recency'].mean():.1f}")
            col_m2.metric("Avg. Frequency", f"{df_segment['Frequency'].mean():.1f}")
            col_m3.metric("Avg. Spending (₹)", f"{df_segment['Monetary'].mean():,.2f}")
            col_m4.metric("Avg. Return Rate", f"{df_segment['ReturnRate'].mean():.1%}")
            
            # Display detailed plots
            st.subheader("Behavioral Patterns for this Segment")
            fig_rec = px.histogram(df_segment, x='Recency', nbins=50, title='Recency Distribution')
            st.plotly_chart(fig_rec, use_container_width=True)

            fig_freq_mon = px.scatter(df_segment, x='Frequency', y='Monetary', title='Frequency vs. Monetary Relationship')
            st.plotly_chart(fig_freq_mon, use_container_width=True)

    # --- Tab 3: Bulk Processing Engine ---
    with tab3:
        st.header("Bulk Customer Classification & Recommendation Engine")
        st.markdown("Upload a CSV file containing raw transaction data (`Invoice`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `Price`, `Customer ID`, `Country`) to get a full report with predicted personas and recommended offers.")
        
        uploaded_file = st.file_uploader("Upload your transaction CSV", type="csv")

        if uploaded_file is not None:
            with st.spinner("Processing new transactions... This may take a moment."):
                df_new_transactions = pd.read_csv(uploaded_file, parse_dates=['InvoiceDate'])
                
                # --- Perform Feature Engineering on the uploaded file ---
                df_engineered_new, snapshot_date = create_rfm_from_transactions(df_new_transactions, df_augmented['InvoiceDate'].max())
                
                if not df_engineered_new.empty:
                    features_for_pred = ['Recency', 'Frequency', 'Monetary', 'ReturnRate']
                    df_to_predict = df_engineered_new.set_index('Customer ID')[features_for_pred]

                    # --- Preprocess and Predict ---
                    X_scaled_new = preprocessor.transform(df_to_predict)
                    df_engineered_new['Predicted_Cluster'] = kmeans_model.predict(X_scaled_new)
                    df_engineered_new['Predicted_Persona'] = df_engineered_new['Predicted_Cluster'].map(persona_map)
                    
                    # Recommend offers based on predicted persona (more reliable than classifier)
                    def assign_offer_by_persona(persona):
                        if persona == 'Champions':
                            return 'Loyalty Program & Premium Access'
                        elif persona == 'At-Risk Customers':
                            return '50% Off Win-Back Campaign'
                        elif persona == 'Fraudulent Returners':
                            return 'Review Account & Limit Returns'
                        elif persona == 'New Customers':
                            return '15% Off Welcome Discount'
                        else:
                            return '15% Off Welcome Discount'  # Default for unknown personas
                    
                    df_engineered_new['Recommended_Offer'] = df_engineered_new['Predicted_Persona'].apply(assign_offer_by_persona)
                    
                    st.subheader("✅ Processing Complete!")
                    st.dataframe(df_engineered_new[['Predicted_Persona', 'Recommended_Offer', 'Recency', 'Frequency', 'Monetary', 'ReturnRate']])
                    
                    # --- Add a download button ---
                    st.download_button(
                        label="Download Results as CSV",
                        data=df_engineered_new.to_csv(index=True).encode('utf-8'),
                        file_name='customer_segmentation_results.csv',
                        mime='text/csv',
                    )
                else:
                    st.error("Could not find any valid customer transactions in the uploaded file.")

