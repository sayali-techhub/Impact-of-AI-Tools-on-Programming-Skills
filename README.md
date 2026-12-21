# Impact of AI Tools on Programming Skills — ML & Statistical Analysis

A data science and machine learning research project analyzing how the adoption of AI coding assistants impacts developer productivity, coding behaviors, and core programming skills.

## Project Overview
This project performs exploratory data analysis (EDA), supervised classification, and unsupervised clustering to uncover patterns in AI tool usage among programmers:
- **Exploratory Analysis:** Evaluates AI tool adoption rates, common coding activities, behavioral shifts, and self-reported productivity.
- **Supervised Learning (Classification):** Compares **Decision Tree**, **Random Forest**, **K-Nearest Neighbors (KNN)**, and **Logistic Regression** using confusion matrices and accuracy metrics.
- **Unsupervised Learning (Clustering):** Uses **K-Means Clustering** (validated via Elbow and Silhouette methods) and **PCA** visualization to segment developer usage profiles.

## Repository Structure
- `research_project_complete.py` — End-to-end data analysis, ML modeling, and visualization script
- `requirements.txt` — Python dependencies required to run the project
- `figure1_ai_use.png` – `figure9_kmeans_pca.png` & `.csv` files — Generated visual figures and model evaluation tables

## Key Visual Results
![AI Tool Usage](figure1_ai_use.png)
![Classification Model Comparison](figure6_classification_comparison.png)
![K-Means PCA Clusters](figure9_kmeans_pca.png)

## How to Run Locally
1. Install the required Python packages:
   pip install -r requirements.txt
2. Run the analysis script:
   python research_project_complete.py
