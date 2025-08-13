import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
import io
import base64
from datetime import datetime
import hashlib

# Set page config
st.set_page_config(
    page_title="ML Classification & Bias Detection App",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
    .stButton > button {
        width: 100%;
        border-radius: 0.5rem;
        font-weight: bold;
    }
    .report-section {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">📊 ML Classification & Bias Detection App</h1>', unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 1.2rem; color: #666;'>Upload data, train models, and analyze fairness in one comprehensive tool</p>", unsafe_allow_html=True)

# Sidebar for controls
with st.sidebar:
    st.header("🎛️ Controls")
    
    # File upload
    st.subheader("📁 Data Upload")
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv", help="Upload your dataset in CSV format")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
            
            # Column selection
            st.subheader("🎯 Model Configuration")
            
            # Target column selection
            target_col = st.selectbox(
                "Select target column:",
                df.columns.tolist(),
                help="Choose the column you want to predict"
            )
            
            # Sensitive attribute column selection
            sensitive_col = st.selectbox(
                "Select sensitive attribute:",
                [col for col in df.columns if col != target_col],
                help="Choose the column representing a sensitive attribute (e.g., gender, race)"
            )
            
            # Train button
            if st.button("🚀 Train Model & Analyze", type="primary", use_container_width=True):
                st.session_state.train_model = True
                st.session_state.df = df
                st.session_state.target_col = target_col
                st.session_state.sensitive_col = sensitive_col
                st.rerun()
                
        except Exception as e:
            st.error(f"❌ Error loading file: {str(e)}")

# Main content area
if 'train_model' in st.session_state and st.session_state.train_model:
    df = st.session_state.df
    target_col = st.session_state.target_col
    sensitive_col = st.session_state.sensitive_col
    
    # Data overview section
    with st.container():
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.subheader("📋 Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Rows", f"{df.shape[0]:,}")
        with col2:
            st.metric("Total Columns", f"{df.shape[1]:,}")
        with col3:
            st.metric("Target Column", target_col)
        with col4:
            st.metric("Sensitive Attribute", sensitive_col)
        
        # Show sample data
        with st.expander("📊 View Sample Data"):
            st.dataframe(df.head(10), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Subtle horizontal rule
        st.markdown("<hr style='margin: 2rem 0; border: none; border-top: 1px solid #e0e0e0;'>", unsafe_allow_html=True)
    
    # Model training and analysis
    with st.spinner("🔄 Processing data and training models..."):
        
        # Data preprocessing
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.subheader("🔧 Data Preprocessing")
        
        # Create a copy for processing
        df_processed = df.copy()
        
        # Handle missing values
        missing_info = []
        for col in df_processed.columns:
            if df_processed[col].isnull().sum() > 0:
                missing_count = df_processed[col].isnull().sum()
                if df_processed[col].dtype in ['int64', 'float64']:
                    median_val = df_processed[col].median()
                    df_processed[col].fillna(median_val, inplace=True)
                    missing_info.append(f"{col}: {missing_count} missing values filled with median ({median_val:.2f})")
                else:
                    mode_val = df_processed[col].mode()[0]
                    df_processed[col].fillna(mode_val, inplace=True)
                    missing_info.append(f"{col}: {missing_count} missing values filled with mode ({mode_val})")
        
        if missing_info:
            st.info("Missing values handled:")
            for info in missing_info:
                st.write(f"• {info}")
        else:
            st.success("✅ No missing values found")
        
        # Label encoding
        label_encoders = {}
        categorical_columns = df_processed.select_dtypes(include=['object']).columns
        
        if len(categorical_columns) > 0:
            st.write("Label encoding categorical variables:")
            for col in categorical_columns:
                le = LabelEncoder()
                df_processed[col] = le.fit_transform(df_processed[col].astype(str))
                label_encoders[col] = le
                st.write(f"• {col}: {len(le.classes_)} unique values encoded")
        else:
            st.write("✅ No categorical variables found")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Subtle horizontal rule
        st.markdown("<hr style='margin: 2rem 0; border: none; border-top: 1px solid #e0e0e0;'>", unsafe_allow_html=True)
        
        # Prepare features and target
        X = df_processed.drop([target_col, sensitive_col], axis=1)
        y = df_processed[target_col]
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Model training
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.subheader("🤖 Model Training")
        
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42, n_estimators=100)
        }
        
        # Evaluate all models
        model_scores = {}
        progress_bar = st.progress(0)
        
        for i, (name, model) in enumerate(models.items()):
            with st.status(f"Training {name}...", expanded=False):
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted')
                recall = recall_score(y_test, y_pred, average='weighted')
                f1 = f1_score(y_test, y_pred, average='weighted')
                
                model_scores[name] = {
                    'model': model,
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'predictions': y_pred
                }
                
                progress_bar.progress((i + 1) / len(models))
        
        # Find best model
        best_model_name = max(model_scores.keys(), key=lambda x: model_scores[x]['f1'])
        best_model_data = model_scores[best_model_name]
        
        st.success(f"🏆 Best model: **{best_model_name}** (F1 Score: {best_model_data['f1']:.4f})")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Subtle horizontal rule
        st.markdown("<hr style='margin: 2rem 0; border: none; border-top: 1px solid #e0e0e0;'>", unsafe_allow_html=True)
        
        # Model Performance
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.subheader("📈 Model Performance")
        
        # Performance metrics with progress bars
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.write(f"**Accuracy:** {best_model_data['accuracy']:.4f}")
            st.progress(best_model_data['accuracy'])
            
        with col2:
            st.write(f"**Precision:** {best_model_data['precision']:.4f}")
            st.progress(best_model_data['precision'])
            
        with col3:
            st.write(f"**Recall:** {best_model_data['recall']:.4f}")
            st.progress(best_model_data['recall'])
            
        with col4:
            st.write(f"**F1 Score:** {best_model_data['f1']:.4f}")
            st.progress(best_model_data['f1'])
        
        # Confusion Matrix with Plotly
        st.subheader("📊 Confusion Matrix")
        cm = confusion_matrix(y_test, best_model_data['predictions'])
        
        # Create Plotly confusion matrix
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm,
            x=['Predicted 0', 'Predicted 1'],
            y=['Actual 0', 'Actual 1'],
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 16},
            colorscale='Blues',
            showscale=True
        ))
        
        fig_cm.update_layout(
            title=f'Confusion Matrix - {best_model_name}',
            xaxis_title='Predicted',
            yaxis_title='Actual',
            width=600,
            height=400
        )
        
        st.plotly_chart(fig_cm, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Subtle horizontal rule
        st.markdown("<hr style='margin: 2rem 0; border: none; border-top: 1px solid #e0e0e0;'>", unsafe_allow_html=True)
        
        # Bias Detection and Fairness Analysis
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.subheader("⚖️ Bias Detection & Fairness Analysis")
        
        # Get sensitive attribute values for test set
        test_indices = X_test.index
        original_sensitive_values = df.iloc[test_indices][sensitive_col]
        
        # Create analysis DataFrame
        bias_analysis_df = pd.DataFrame({
            'sensitive_group': original_sensitive_values,
            'predictions': best_model_data['predictions']
        })
        
        # Calculate group statistics
        group_stats = bias_analysis_df.groupby('sensitive_group').agg({
            'predictions': ['count', 'sum']
        }).round(4)
        group_stats.columns = ['total_count', 'positive_count']
        group_stats['positive_rate'] = (group_stats['positive_count'] / group_stats['total_count']).round(4)
        
        # Calculate fairness metrics
        positive_rates = group_stats['positive_rate'].values
        max_rate = positive_rates.max()
        min_rate = positive_rates.min()
        
        disparate_impact = min_rate / max_rate if max_rate > 0 else 0
        fairness_score = 1 - abs(max_rate - min_rate)
        
        # Display fairness metrics with progress bars
        st.write("**Fairness Metrics:**")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.write(f"**Disparate Impact:** {disparate_impact:.4f}")
            st.progress(disparate_impact)
            
        with col2:
            st.write(f"**Fairness Score:** {fairness_score:.4f}")
            st.progress(fairness_score)
            
        with col3:
            st.write(f"**Max Rate:** {max_rate:.4f}")
            st.progress(max_rate)
            
        with col4:
            st.write(f"**Min Rate:** {min_rate:.4f}")
            st.progress(min_rate)
        
        # Subtle horizontal rule
        st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid #e0e0e0;'>", unsafe_allow_html=True)
        
        # Group-wise statistics table
        st.write("**Group-wise Statistics:**")
        st.dataframe(group_stats, use_container_width=True)
        
        # Subtle horizontal rule
        st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid #e0e0e0;'>", unsafe_allow_html=True)
        
        # Bias visualization with Plotly
        st.write("**Positive Prediction Rate by Sensitive Group:**")
        
        # Create bar chart with Plotly
        group_names = group_stats.index.astype(str)
        rates = group_stats['positive_rate'].values
        
        # Define colors
        colors_list = ['red' if rate < max_rate * 0.8 else 'blue' for rate in rates]
        
        fig_bias = go.Figure(data=[
            go.Bar(
                x=group_names,
                y=rates,
                marker_color=colors_list,
                text=[f'{rate:.3f}' for rate in rates],
                textposition='auto',
                name='Positive Rate'
            )
        ])
        
        # Add threshold line
        threshold = max_rate * 0.8
        fig_bias.add_hline(
            y=threshold,
            line_dash="dash",
            line_color="red",
            annotation_text=f"20% below max rate ({threshold:.3f})",
            annotation_position="top right"
        )
        
        fig_bias.update_layout(
            title='Positive Prediction Rate by Sensitive Group',
            xaxis_title='Sensitive Group',
            yaxis_title='Positive Prediction Rate',
            showlegend=True,
            width=800,
            height=500
        )
        
        st.plotly_chart(fig_bias, use_container_width=True)
        
        # Subtle horizontal rule
        st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid #e0e0e0;'>", unsafe_allow_html=True)
        
        # Interpretation
        st.write("**Interpretation:**")
        if disparate_impact < 0.8:
            st.warning("⚠️ **Potential bias detected:** Disparate impact is below 0.8, indicating possible unfair treatment across groups.")
        else:
            st.success("✅ **Fair treatment:** Disparate impact is above 0.8, indicating relatively fair treatment across groups.")
        
        if fairness_score < 0.8:
            st.warning("⚠️ **Low fairness score:** The model shows significant differences in positive prediction rates across groups.")
        else:
            st.success("✅ **Good fairness score:** The model shows relatively consistent positive prediction rates across groups.")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Subtle horizontal rule
        st.markdown("<hr style='margin: 2rem 0; border: none; border-top: 1px solid #e0e0e0;'>", unsafe_allow_html=True)
        
        # Store data for PDF generation
        st.session_state.report_data = {
            'df': df,
            'target_col': target_col,
            'sensitive_col': sensitive_col,
            'best_model_name': best_model_name,
            'best_model_data': best_model_data,
            'group_stats': group_stats,
            'disparate_impact': disparate_impact,
            'fairness_score': fairness_score,
            'fig_cm': fig_cm,
            'fig_bias': fig_bias,
            'cm': cm
        }

# Subtle horizontal rule
st.markdown("<hr style='margin: 2rem 0; border: none; border-top: 1px solid #e0e0e0;'>", unsafe_allow_html=True)

# PDF Report Generation
if 'report_data' in st.session_state:
    st.markdown('<div class="report-section">', unsafe_allow_html=True)
    st.subheader("📄 Generate Report")
    
    if st.button("📊 Generate Text Report", type="primary", use_container_width=True):
        with st.spinner("Generating report..."):
            
            def generate_report():
                # Create comprehensive text report
                report_lines = []
                
                # Header
                report_lines.append("=" * 80)
                report_lines.append("ML CLASSIFICATION & BIAS DETECTION REPORT")
                report_lines.append("=" * 80)
                report_lines.append(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                report_lines.append("")
                
                # Dataset Information
                report_lines.append("DATASET INFORMATION")
                report_lines.append("-" * 40)
                report_lines.append(f"Total Rows: {st.session_state.report_data['df'].shape[0]:,}")
                report_lines.append(f"Total Columns: {st.session_state.report_data['df'].shape[1]:,}")
                report_lines.append(f"Target Column: {st.session_state.report_data['target_col']}")
                report_lines.append(f"Sensitive Attribute: {st.session_state.report_data['sensitive_col']}")
                report_lines.append("")
                
                # Model Performance
                report_lines.append("MODEL PERFORMANCE")
                report_lines.append("-" * 40)
                report_lines.append(f"Best Model: {st.session_state.report_data['best_model_name']}")
                report_lines.append(f"Accuracy: {st.session_state.report_data['best_model_data']['accuracy']:.4f}")
                report_lines.append(f"Precision: {st.session_state.report_data['best_model_data']['precision']:.4f}")
                report_lines.append(f"Recall: {st.session_state.report_data['best_model_data']['recall']:.4f}")
                report_lines.append(f"F1 Score: {st.session_state.report_data['best_model_data']['f1']:.4f}")
                report_lines.append("")
                
                # Fairness Analysis
                report_lines.append("FAIRNESS ANALYSIS")
                report_lines.append("-" * 40)
                report_lines.append(f"Disparate Impact: {st.session_state.report_data['disparate_impact']:.4f}")
                report_lines.append(f"Fairness Score: {st.session_state.report_data['fairness_score']:.4f}")
                report_lines.append(f"Max Positive Rate: {st.session_state.report_data['group_stats']['positive_rate'].max():.4f}")
                report_lines.append(f"Min Positive Rate: {st.session_state.report_data['group_stats']['positive_rate'].min():.4f}")
                report_lines.append("")
                
                # Group Statistics
                report_lines.append("GROUP-WISE STATISTICS")
                report_lines.append("-" * 40)
                report_lines.append(f"{'Group':<20} {'Total Count':<15} {'Positive Count':<15} {'Positive Rate':<15}")
                report_lines.append("-" * 70)
                
                group_data = st.session_state.report_data['group_stats'].reset_index()
                for _, row in group_data.iterrows():
                    group_name = str(row.name)
                    total_count = int(row['total_count'])
                    positive_count = int(row['positive_count'])
                    positive_rate = row['positive_rate']
                    report_lines.append(f"{group_name:<20} {total_count:<15} {positive_count:<15} {positive_rate:<15.4f}")
                
                report_lines.append("")
                
                # Interpretation
                report_lines.append("INTERPRETATION")
                report_lines.append("-" * 40)
                disparate_impact = st.session_state.report_data['disparate_impact']
                fairness_score = st.session_state.report_data['fairness_score']
                
                if disparate_impact < 0.8:
                    report_lines.append("⚠️  POTENTIAL BIAS DETECTED: Disparate impact is below 0.8, indicating possible unfair treatment across groups.")
                else:
                    report_lines.append("✅  FAIR TREATMENT: Disparate impact is above 0.8, indicating relatively fair treatment across groups.")
                
                if fairness_score < 0.8:
                    report_lines.append("⚠️  LOW FAIRNESS SCORE: The model shows significant differences in positive prediction rates across groups.")
                else:
                    report_lines.append("✅  GOOD FAIRNESS SCORE: The model shows relatively consistent positive prediction rates across groups.")
                
                report_lines.append("")
                report_lines.append("=" * 80)
                report_lines.append("End of Report")
                report_lines.append("=" * 80)
                
                # Convert to bytes
                report_text = "\n".join(report_lines)
                buffer = io.BytesIO()
                buffer.write(report_text.encode('utf-8'))
                buffer.seek(0)
                return buffer
            
            # Generate report
            report_buffer = generate_report()
            
            # Create download button
            st.download_button(
                label="📥 Download Text Report",
                data=report_buffer.getvalue(),
                file_name=f"ml_bias_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )
            
            st.success("✅ Report generated successfully! Click the button above to download.")
        
        st.markdown('</div>', unsafe_allow_html=True)

# Sidebar information
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This app provides:
    
    • **Automated ML Pipeline**
    • **Bias Detection**
    • **Fairness Analysis**
    • **Interactive Visualizations**
    • **PDF Report Generation**
    
    **Models:**
    - Logistic Regression
    - Random Forest
    - Gradient Boosting
    
    **Fairness Metrics:**
    - Disparate Impact
    - Fairness Score
    - Group-wise Analysis
    """)
    
    st.header("📋 How to Use")
    st.markdown("""
    1. Upload CSV file
    2. Select target column
    3. Select sensitive attribute
    4. Click 'Train Model & Analyze'
    5. Review results and generate report
    """)

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: #666;'>Built with ❤️ using Streamlit, Plotly, and scikit-learn</p>", unsafe_allow_html=True)
