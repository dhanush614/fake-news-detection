# Fake News Detection using NLP and Machine Learning

## Overview
Misinformation spreads rapidly online, making it difficult to distinguish between real and fake news.  
This project uses **Natural Language Processing (NLP)** and **Machine Learning** techniques to classify news articles as **Real** or **Fake** based on textual patterns.

The project demonstrates an end-to-end ML workflow including data cleaning, feature engineering, exploratory data analysis, model training, and evaluation.

## Research Question
Can we accurately classify news articles as real or fake using text-based features and machine learning techniques?

## Technologies Used
- Python
- Pandas, NumPy
- Scikit-learn
- NLTK
- Matplotlib, Seaborn
- Jupyter Notebook

## Dataset
- Source: Kaggle Fake News Classification Dataset
  https://www.kaggle.com/datasets/saurabhshahane/fake-news-classification
- Total articles: **72,134**
  - Real: 35,028
  - Fake: 37,106
- Features:
  - Title
  - Text
  - Label (0 = Fake, 1 = Real)

## Data Preparation
- Replaced missing values with empty strings
- Combined title and article text into a single `full_text` column
- Cleaned text by:
  - Lowercasing
  - Removing URLs and punctuation
  - Keeping only alphabetic characters
  - Removing stop words

## Feature Engineering
1. **TF-IDF Vectorization**
   - Top 5,000 words used
   - Captures important word patterns

2. **Uppercase Ratio**
   - Measures the proportion of uppercase letters
   - Based on the observation that fake news often uses attention-grabbing capitalization

## Exploratory Data Analysis
- Fake and real articles are evenly distributed
- Fake news articles tend to be **shorter**
- Fake news shows a slightly **higher uppercase usage**
- Word clouds show:
  - Fake news uses more emotional or sensational language
  - Real news is more structured and neutral

## Models Implemented
- Logistic Regression (TF-IDF)
- Multinomial Naive Bayes (TF-IDF)
- Logistic Regression (Uppercase Ratio only)
- Logistic Regression (TF-IDF + Uppercase Ratio)

## Model Performance

| Model | Accuracy |
|-----|---------|
| Logistic Regression (TF-IDF) | **94.73%** |
| Naive Bayes (TF-IDF) | 84.71% |
| Uppercase Ratio Only | 63.40% |
| Logistic Regression (TF-IDF + Uppercase Ratio) | **95.05%** |

Best model: **Logistic Regression with TF-IDF + Uppercase Ratio**

## Evaluation
- Accuracy
- Classification Report
- Confusion Matrix

The best model rarely misclassified real news as fake. Most errors occurred when articles shared similar vocabulary across both classes.

## Ethical Considerations
- Models should not be used alone for content moderation
- Risk of bias based on writing style
- Transparency and human oversight are critical

## Future Improvements
- Transformer-based models (BERT)
- Web application using Flask or FastAPI
- Real-time news ingestion
- Multilingual fake news detection
