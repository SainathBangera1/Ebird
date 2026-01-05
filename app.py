# app.py - UPDATED WITH ERROR HANDLING
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Nifty50 Option Predictor",
    page_icon="📈",
    layout="centered"
)

# Custom CSS for mobile optimization
st.markdown("""
<style>
    .stButton > button {
        width: 100%;
        height: 3em;
        font-size: 1.2em;
    }
    .stNumberInput, .stTextInput, .stSelectbox {
        font-size: 1.1em;
    }
    .metric-value {
        font-size: 1.5em !important;
    }
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1rem;
            padding-bottom: 1rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("📊 Nifty50 Option Analytics")
st.markdown("Predict Call/Put Buy amounts and Profits")

# Check if model files exist
def check_model_files():
    """Check if required model files exist"""
    required_files = ['model1.pkl', 'scaler1.pkl', 'model2.pkl', 'scaler2.pkl']
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        st.error(f"❌ Missing model files: {', '.join(missing_files)}")
        st.info("""
        **To fix this:**
        1. Run `train_models.py` to generate model files
        2. Make sure all .pkl files are in the same directory as app.py
        3. Restart the Streamlit app
        """)
        return False
    return True

# Load models if they exist
@st.cache_resource
def load_models():
    """Load pre-trained models and scalers"""
    try:
        model1 = joblib.load('model1.pkl')
        scaler1 = joblib.load('scaler1.pkl')
        model2 = joblib.load('model2.pkl')
        scaler2 = joblib.load('scaler2.pkl')
        return model1, scaler1, model2, scaler2, True
    except Exception as e:
        st.error(f"❌ Error loading models: {str(e)}")
        return None, None, None, None, False

# Check files and load models
models_available = check_model_files()
model1, scaler1, model2, scaler2, models_loaded = load_models()

# Sidebar
with st.sidebar:
    st.header("ℹ️ Instructions")
    
    if not models_available:
        st.error("**Step 1:** Train models first")
        st.code("python train_models.py")
        st.info("This will create 4 .pkl files")
    elif not models_loaded:
        st.error("**Step 2:** Fix loading errors")
    else:
        st.success("✅ Models loaded successfully!")
    
    st.header("📱 Mobile Tips")
    st.markdown("""
    - Use **sliders** for PCR/OPCR
    - Tap **outside** inputs to confirm
    - **Rotate** for better view
    - **Refresh** if app slows
    """)

# Main interface
st.header("🎯 Input Parameters")

if models_loaded:
    # Create tabs for better mobile experience
    tab_input, tab_info = st.tabs(["📝 Input Form", "📊 Data Info"])
    
    with tab_input:
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                input_date = st.text_input(
                    "Date",
                    value="05/01/2026",
                    placeholder="DD/MM/YYYY"
                )
                
                input_day = st.selectbox(
                    "Day",
                    ["Monday", "Tuesday", "Wednesday", "Thursday", 
                     "Friday", "Saturday", "Sunday"],
                    index=4
                )
                
                input_option_name = st.number_input(
                    "Strike Price",
                    min_value=25000,
                    max_value=27000,
                    value=26000,
                    step=50
                )
            
            with col2:
                input_ce_prev = st.number_input(
                    "CE Previous",
                    min_value=0.0,
                    value=100.0,
                    step=1.0,
                    format="%.2f"
                )
                
                input_pe_prev = st.number_input(
                    "PE Previous",
                    min_value=0.0,
                    value=80.0,
                    step=1.0,
                    format="%.2f"
                )
                
                # Use sliders for better mobile experience
                input_pcr = st.slider(
                    "PCR",
                    min_value=0.0,
                    max_value=3.0,
                    value=1.0,
                    step=0.01,
                    help="Put-Call Ratio"
                )
                
                input_opcr = st.slider(
                    "OPCR",
                    min_value=0.0,
                    max_value=3.0,
                    value=0.9,
                    step=0.01,
                    help="Overall Put-Call Ratio"
                )
            
            # Submit button
            submitted = st.form_submit_button(
                "🚀 Get Predictions",
                use_container_width=True,
                type="primary"
            )
    
    with tab_info:
        st.markdown("""
        ### About the Models
        
        **Model 1**: Uses 4 features:
        - CE Previous Price
        - PE Previous Price  
        - PCR (Put-Call Ratio)
        - OPCR (Overall PCR)
        
        **Model 2**: Uses 3 features:
        - CE Previous Price
        - PE Previous Price
        - PCR - OPCR Difference
        
        **Targets to Predict**:
        - CE Buy Amount
        - PE Buy Amount
        - CE Profit
        - PE Profit
        """)
        
        # Show sample data
        if st.checkbox("Show sample data"):
            sample_data = {
                'CE-previous': [100.0, 80.0, 120.0],
                'PE-previous': [80.0, 90.0, 70.0],
                'PCR': [1.0, 0.8, 1.2],
                'OPCR': [0.9, 0.7, 1.0]
            }
            st.dataframe(pd.DataFrame(sample_data))
    
    # Make predictions when form is submitted
    if submitted:
        st.success("✅ Generating predictions...")
        
        try:
            # Prepare inputs
            input_m1 = np.array([[input_ce_prev, input_pe_prev, input_pcr, input_opcr]])
            input_m2 = np.array([[input_ce_prev, input_pe_prev, input_pcr - input_opcr]])
            
            # Scale inputs
            input_m1_scaled = scaler1.transform(input_m1)
            input_m2_scaled = scaler2.transform(input_m2)
            
            # Make predictions
            pred_m1 = model1.predict(input_m1_scaled)[0]
            pred_m2 = model2.predict(input_m2_scaled)[0]
            
            # Display results
            st.header("📊 Prediction Results")
            
            # Create columns for side-by-side display
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Model 1")
                st.metric("CE Buy", f"₹{pred_m1[0]:.2f}")
                st.metric("PE Buy", f"₹{pred_m1[1]:.2f}")
                st.metric("CE Profit", f"₹{pred_m1[2]:.2f}", 
                         delta="Profit" if pred_m1[2] >= 0 else "Loss")
                st.metric("PE Profit", f"₹{pred_m1[3]:.2f}", 
                         delta="Profit" if pred_m1[3] >= 0 else "Loss")
            
            with col2:
                st.subheader("Model 2")
                st.metric("CE Buy", f"₹{pred_m2[0]:.2f}")
                st.metric("PE Buy", f"₹{pred_m2[1]:.2f}")
                st.metric("CE Profit", f"₹{pred_m2[2]:.2f}", 
                         delta="Profit" if pred_m2[2] >= 0 else "Loss")
                st.metric("PE Profit", f"₹{pred_m2[3]:.2f}", 
                         delta="Profit" if pred_m2[3] >= 0 else "Loss")
            
            # Comparison table
            st.subheader("📈 Model Comparison")
            
            comparison = pd.DataFrame({
                'Metric': ['CE Buy', 'PE Buy', 'CE Profit', 'PE Profit'],
                'Model 1': pred_m1,
                'Model 2': pred_m2,
                'Difference': pred_m1 - pred_m2
            })
            
            st.dataframe(comparison, use_container_width=True)
            
            # Recommendation
            st.subheader("💡 Recommendation")
            
            # Simple logic: choose model with higher predicted profit
            total_profit_m1 = pred_m1[2] + pred_m1[3]
            total_profit_m2 = pred_m2[2] + pred_m2[3]
            
            if total_profit_m1 > total_profit_m2:
                st.success(f"**Recommend using Model 1** - Higher total profit: ₹{total_profit_m1:.2f}")
            elif total_profit_m2 > total_profit_m1:
                st.success(f"**Recommend using Model 2** - Higher total profit: ₹{total_profit_m2:.2f}")
            else:
                st.info("**Both models similar** - Choose based on other factors")
                
        except Exception as e:
            st.error(f"❌ Prediction error: {str(e)}")
            st.info("Try adjusting the input values or retraining the models.")
    
    # Footer
    st.markdown("---")
    st.caption("⚡ Pre-trained models loaded | 📱 Mobile optimized")
    
else:
    # Show setup instructions
    st.warning("⚠️ Models not loaded. Please set up first.")
    
    with st.expander("🔧 Setup Instructions"):
        st.markdown("""
        ### Step-by-Step Setup
        
        1. **Create training script** (`train_models.py`)
        ```python
        # Copy the training code above
        # Save as train_models.py
        ```
        
        2. **Run training script**
        ```bash
        python train_models.py
        ```
        
        3. **Check generated files**
        ```
        model1.pkl
        scaler1.pkl  
        model2.pkl
        scaler2.pkl
        ```
        
        4. **Run Streamlit app**
        ```bash
        streamlit run app.py
        ```
        
        5. **Deploy to Streamlit Cloud**
           - Upload all files to GitHub
           - Connect at share.streamlit.io
           - Set main file to `app.py`
        """)
        
        st.info("💡 **Tip**: Start with the 'train_models_simple.py' script if you encounter errors.")

# Always show quick action buttons
st.markdown("---")
col1, col2, col3 = st.columns(3)
with col1:
    if st.button("🔄 Retrain Models", use_container_width=True):
        st.info("Run: `python train_models.py` in terminal")
with col2:
    if st.button("📁 Check Files", use_container_width=True):
        import glob
        pkl_files = glob.glob("*.pkl")
        if pkl_files:
            st.success(f"Found {len(pkl_files)} .pkl files")
            for f in pkl_files:
                st.write(f"• {f}")
        else:
            st.error("No .pkl files found")
with col3:
    if st.button("🆘 Help", use_container_width=True):
        st.info("Email support or check documentation")