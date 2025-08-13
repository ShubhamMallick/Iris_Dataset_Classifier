import joblib
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Load model and artifacts
model_data = joblib.load('iris_model.pkl')
model = model_data['model']
scaler = model_data['scaler']
target_names = model_data['target_names']
feature_names = model_data['feature_names']
accuracy = model_data['accuracy']

# Create colormap
colors = ["#FF9999", "#66B2FF", "#99FF99"]
cmap = LinearSegmentedColormap.from_list("species_cmap", colors, N=3)

def predict_iris(sepal_length, sepal_width, petal_length, petal_width):
    """Predict iris species and return visualizations"""
    # Prepare input
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    input_scaled = scaler.transform(input_data)
    
    # Prediction
    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]
    
    # Create plots
    fig_prob, ax_prob = plt.subplots(figsize=(8, 5))
    bars = ax_prob.bar(target_names, probabilities, color=colors)
    ax_prob.set_ylim(0, 1)
    ax_prob.set_title('Species Probability Distribution', fontsize=14)
    ax_prob.set_ylabel('Probability', fontsize=12)
    for bar in bars:
        height = bar.get_height()
        ax_prob.annotate(f'{height:.1%}',
                         xy=(bar.get_x() + bar.get_width()/2, height),
                         xytext=(0, 5),
                         textcoords='offset points',
                         ha='center', va='bottom',
                         fontsize=10)
    
    # Feature importance visualization
    fig_feat, ax_feat = plt.subplots(figsize=(10, 6))
    coefs = model.coef_[prediction]
    colors_feat = ['#4CAF50' if c > 0 else '#F44336' for c in coefs]
    ax_feat.barh(feature_names, coefs, color=colors_feat)
    ax_feat.set_title('Feature Importance for Prediction', fontsize=14)
    ax_feat.set_xlabel('Coefficient Value', fontsize=12)
    
    # Decision boundary visualization (simplified)
    fig_bound, ax_bound = plt.subplots(figsize=(8, 6))
    xx, yy = np.meshgrid(np.linspace(0, 8, 50), np.linspace(0, 4, 50))
    grid = np.c_[xx.ravel(), yy.ravel(), 
                 np.full_like(xx.ravel(), (petal_length + petal_width)/2),
                 np.full_like(xx.ravel(), petal_width)]
    grid_scaled = scaler.transform(grid)
    probs = model.predict_proba(grid_scaled)[:, prediction]
    probs = probs.reshape(xx.shape)
    contour = ax_bound.contourf(xx, yy, probs, 25, cmap=cmap, alpha=0.8)
    plt.colorbar(contour, ax=ax_bound, label='Probability')
    ax_bound.scatter(sepal_length, sepal_width, c='red', s=100, 
                    edgecolor='black', label='Your Input')
    ax_bound.set_xlabel('Sepal Length (cm)', fontsize=12)
    ax_bound.set_ylabel('Sepal Width (cm)', fontsize=12)
    ax_bound.set_title('Decision Boundary Visualization', fontsize=14)
    ax_bound.legend()
    
    plt.tight_layout()
    
    return target_names[prediction], f"{probabilities[prediction]:.1%}", fig_prob, fig_feat, fig_bound

# Streamlit UI
st.title('🌸 Iris Flower Classification')
st.write('Predict iris species based on sepal and petal measurements')

col1, col2 = st.columns(2)

with col1:
    st.header('Input Features')
    sepal_length = st.slider(feature_names[0], 4.0, 8.0, 5.8, 0.1)
    sepal_width = st.slider(feature_names[1], 2.0, 4.5, 3.0, 0.1)
    petal_length = st.slider(feature_names[2], 1.0, 7.0, 4.0, 0.1)
    petal_width = st.slider(feature_names[3], 0.1, 2.5, 1.2, 0.1)

if st.button('Predict Species'):
    species, confidence, fig_prob, fig_feat, fig_bound = predict_iris(
        sepal_length, sepal_width, petal_length, petal_width
    )
    
    col2.header('Prediction Results')
    col2.subheader(f'Predicted Species: {species}')
    col2.subheader(f'Confidence: {confidence}')
    
    st.write(f'**Model Accuracy**: {accuracy:.2%} (test set performance)')
    
    tab1, tab2, tab3 = st.tabs(["Probability Distribution", "Feature Importance", "Decision Boundary"])
    
    with tab1:
        st.pyplot(fig_prob)
    with tab2:
        st.pyplot(fig_feat)
    with tab3:
        st.pyplot(fig_bound)
