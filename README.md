# Cyberbullying Message Classification

## 🎯 Project Overview
This project introduces a machine learning–based approach for detecting **cyberbullying in text messages**. Using a dataset of nearly **48,000 tweets**, the notebook trains and evaluates multiple classification algorithms to determine whether a given message is cyberbullying or not.

The aim of the project is to:
- Explore how different algorithms perform on the **binary cyberbullying classification** task.
- Demonstrate an end-to-end pipeline, from **data preprocessing** to **model evaluation**.
- Provide insights into which methods are more effective in identifying harmful online communication.


## ⚙️ Implementation Details

### Dataset
- Source: `cyberbullying_tweets.csv` (≈47k rows)
- Columns:
  - `text`: raw tweet message
  - `bullying`: original labels (6 categories, later converted into binary: cyberbullying / not_cyberbullying)

### Preprocessing
- Text cleaning (removal of special characters, lowercasing).
- Tokenization and lemmatization with **spaCy**.
- Vectorization using **TF–IDF** features.
- Label encoding of categories.

### Models Implemented
The following algorithms were evaluated:
- **Logistic Regression**
- **K-Nearest Neighbors (KNN)**
- **Random Forest**
- **Linear Support Vector Machine (SVM)**
- **Naive Bayes (MultinomialNB)**

Each classifier was trained and tested using an **80/20 train–test split**.

### Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix


## 📊 Results & Comparison

| Classifier            | Accuracy | Precision | Recall | F1-score |
|-----------------------|----------|-----------|--------|----------|
| Logistic Regression   | **~0.86**| **High**  | **High**| **~0.85**|
| KNN                   | ~0.84    | Moderate  | Moderate| ~0.80   |
| Random Forest         | ~0.85    | High      | High   | ~0.89    |
| Linear SVM            | **~0.86**| **High**  | **High** | **~0.87** |
| Naive Bayes           | ~0.86    | Moderate  | Moderate | ~0.85    |

### 🔎 Key Insights

- Classification efficiency for all models was only slightly influenced by the choice of input data type (Bag-of-Words, TF-IDF, word2vec).  
- Logistic Regression and Support Vector Machines (SVM) demonstrated slightly better performance compared to other models.  
- The Naive Bayes classifier showed relatively low effectiveness when trained on a TF-IDF matrix.  
- The K-Nearest Neighbors (KNN) method showed relatively low performance when trained on a Bag-of-Words matrix.  


## 📌 Conclusion

Considering that Logistic Regression and SVM achieved the best effectiveness, and given the speed advantage of Logistic Regression, the most appropriate solution for this task is the **Logistic Regression classifier trained on Bag-of-Words features**.  

Therefore, Logistic Regression with Bag-of-Words has been identified as the most effective model for binary classification of text messages within the chosen dataset.

This project demonstrates that **classical ML approaches** can still achieve **high performance** in cyberbullying detection tasks. Among all tested classifiers, **Logistic Regression and Linear SVM** showed the strongest results, proving to be effective in capturing subtle linguistic patterns of abusive language.

Future work may include:
- Using deep learning methods (e.g., LSTM, BERT) for better contextual understanding.
- Exploring multi-class classification instead of binary reduction.
- Deploying the model as an API for real-time text moderation.


## 🛠️ Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- spaCy
- Matplotlib, Seaborn
- Jupyter Notebook
