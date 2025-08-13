# Iris Flower Classification Project

## Overview
This project classifies iris flowers into three species (setosa, versicolor, virginica) based on four features: sepal length, sepal width, petal length, and petal width. It uses a machine learning model trained on the classic Iris dataset.

## Features
- Interactive web interface using Streamlit
- Real-time species prediction with confidence level
- Visualizations including:
  - Probability distribution
  - Feature importance
  - Decision boundary visualization

## Dataset
The model was trained on the [Iris dataset](https://archive.ics.uci.edu/ml/datasets/iris) containing 150 samples with measurements for three iris species.

## Model
- **Algorithm**: Logistic Regression (multiclass)
- **Accuracy**: 97.78% (as reported in the application)
- **Features Used**: Sepal length, sepal width, petal length, petal width

## Installation

### Prerequisites
- Python 3.8 or higher

### Steps
1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/iris-project.git
   ```
2. Navigate to project directory:
   ```bash
   cd iris-project
   ```
3. Create virtual environment:
   ```bash
   python -m venv iris-env
   ```
4. Activate environment:
   - Windows:
     ```
     iris-env\Scripts\activate
     ```
   - macOS/Linux:
     ```
     source iris-env/bin/activate
     ```
5. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
Run the Streamlit application:
```bash
streamlit run app_streamlit.py
```

### Using the Application
1. Adjust the sliders for sepal/petal measurements
2. Click "Predict Species"
3. View results including:
   - Predicted species
   - Confidence level
   - Probability distribution
   - Feature importance
   - Decision boundary visualization

## Troubleshooting

- **ModuleNotFoundError**: Ensure all dependencies are installed by running `pip install -r requirements.txt` in the activated virtual environment.
- **FileNotFoundError**: Verify that `iris_model.pkl` exists in the project directory.
- **Streamlit issues**: Update Streamlit to the latest version: `pip install --upgrade streamlit`

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a new branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add some feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a pull request

## Project Structure
```
iris-project/
├── app_streamlit.py         # Streamlit application
├── iris_model.pkl           # Trained model and artifacts
├── README.md                # Project documentation
└── requirements.txt         # Dependencies
```

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
