# 📊 ML Classification & Bias Detection App

A comprehensive Streamlit web application for machine learning classification tasks with built-in bias detection and fairness analysis capabilities. This tool allows users to upload datasets, train multiple ML models, and analyze potential biases in model predictions across sensitive attributes.

## 🚀 Features

### Core Functionality
- **Automated ML Pipeline**: Train multiple classification models (Logistic Regression, Random Forest, Gradient Boosting)
- **Bias Detection**: Analyze model fairness across sensitive attributes (gender, race, age, etc.)
- **Interactive Visualizations**: Dynamic charts and progress bars for model performance and fairness metrics
- **Report Generation**: Download comprehensive text reports with all analysis results

### Model Performance Analysis
- **Real-time Progress Bars**: Visual representation of accuracy, precision, recall, and F1 scores
- **Confusion Matrix**: Interactive heatmap visualization using Plotly
- **Model Comparison**: Automatic selection of best-performing model based on F1 score

### Fairness Analysis
- **Disparate Impact**: Measure potential bias across sensitive groups
- **Fairness Score**: Calculate overall model fairness
- **Group-wise Statistics**: Detailed breakdown of predictions by sensitive attribute
- **Bias Visualization**: Interactive bar charts showing prediction rates across groups

## 🛠️ Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd ml-bias-detection-app
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser**
   Navigate to `http://localhost:8501` to access the application

## 📋 Requirements

The application requires the following Python packages:

```
streamlit>=1.40.0
pandas>=2.0.0
numpy>=1.24.0
plotly>=6.3.0
scikit-learn>=1.3.0
seaborn>=0.13.0
```

## 🎯 How to Use

### 1. Data Upload
- Upload your CSV dataset using the file uploader in the sidebar
- Ensure your dataset contains both target and sensitive attribute columns

### 2. Model Configuration
- **Target Column**: Select the column you want to predict (binary classification)
- **Sensitive Attribute**: Choose a column representing a sensitive attribute (e.g., gender, race, age)

### 3. Model Training
- Click "🚀 Train Model & Analyze" to start the automated pipeline
- The app will:
  - Preprocess your data (handle missing values, encode categorical variables)
  - Train three different models
  - Select the best performing model
  - Analyze fairness across sensitive groups

### 4. Review Results
- **Dataset Overview**: View basic statistics and sample data
- **Model Performance**: See accuracy, precision, recall, and F1 scores with progress bars
- **Confusion Matrix**: Interactive visualization of model predictions
- **Bias Analysis**: Fairness metrics and group-wise statistics
- **Interpretation**: Automated bias detection and recommendations

### 5. Generate Report
- Click "📊 Generate Text Report" to create a comprehensive analysis report
- Download the report as a text file for further analysis or sharing

## 📊 Understanding the Metrics

### Model Performance Metrics
- **Accuracy**: Overall correct predictions / total predictions
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1 Score**: Harmonic mean of precision and recall

### Fairness Metrics
- **Disparate Impact**: Ratio of positive prediction rates between groups
  - Values < 0.8 indicate potential bias
  - Values ≥ 0.8 suggest fair treatment
- **Fairness Score**: Overall measure of fairness (1 - |max_rate - min_rate|)
  - Values < 0.8 indicate significant differences across groups
  - Values ≥ 0.8 suggest consistent treatment

## 🔧 Technical Details

### Supported Models
- **Logistic Regression**: Linear classification with regularization
- **Random Forest**: Ensemble method using multiple decision trees
- **Gradient Boosting**: Sequential ensemble learning

### Data Preprocessing
- **Missing Value Handling**: 
  - Numerical columns: Median imputation
  - Categorical columns: Mode imputation
- **Categorical Encoding**: Label encoding for all categorical variables
- **Data Splitting**: 80% training, 20% testing with stratification

### Bias Detection Methodology
- **Statistical Parity**: Equal positive prediction rates across groups
- **Disparate Impact Analysis**: Industry standard 80% rule
- **Group-wise Analysis**: Detailed breakdown by sensitive attribute values


## 🎨 UI Features

### Modern Design
- **Clean Layout**: Wide layout with organized sections
- **Progress Bars**: Real-time visual feedback for metrics
- **Interactive Charts**: Plotly-based visualizations
- **Subtle Dividers**: Light gray horizontal rules for section separation

### User Experience
- **Responsive Design**: Adapts to different screen sizes
- **Intuitive Navigation**: Clear section headers and logical flow
- **Visual Feedback**: Success/error messages and loading indicators
- **Downloadable Reports**: Easy export of analysis results

## 🔍 Example Use Cases

### 1. Hiring Bias Analysis
- **Dataset**: Job application data with hiring decisions
- **Target**: Hired (Yes/No)
- **Sensitive Attribute**: Gender, Race, or Age
- **Analysis**: Check if hiring model shows bias against protected groups

### 2. Loan Approval Fairness
- **Dataset**: Loan application data with approval decisions
- **Target**: Loan Approved (Yes/No)
- **Sensitive Attribute**: Race, Gender, or Location
- **Analysis**: Ensure loan approval model treats all groups fairly

### 3. Healthcare Prediction Equity
- **Dataset**: Medical data with diagnosis predictions
- **Target**: Disease Present (Yes/No)
- **Sensitive Attribute**: Age, Gender, or Ethnicity
- **Analysis**: Verify medical predictions are equitable across demographics

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/) for the web interface
- Machine learning powered by [scikit-learn](https://scikit-learn.org/)
- Visualizations created with [Plotly](https://plotly.com/)
- Data manipulation with [Pandas](https://pandas.pydata.org/)

## 📞 Support

If you encounter any issues or have questions:
1. Check the documentation above
2. Review the error messages in the application
3. Open an issue on the project repository

---

**Built with ❤️ using Streamlit, Plotly, and scikit-learn**
