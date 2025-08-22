# 🍄 Mushroom Edibility Prediction Project

This project focuses on a high-stakes classification problem: determining whether a mushroom is edible or poisonous based on its physical characteristics. The primary challenge of this project was working with a dataset composed entirely of categorical features, requiring a robust encoding strategy to prepare the data for a logistic regression model.

---

## 📊 Dataset

The project uses the classic Mushroom Classification dataset from the UCI Machine Learning Repository.

- **Data Source:** Mushroom Classification on Kaggle
- **File Used:** `mushrooms.csv`

### Feature Descriptions

The dataset includes 22 features describing the physical attributes of mushrooms, such as:

- **class:** The target variable, indicating if the mushroom is poisonous (`p`) or edible (`e`).
- **cap-shape, cap-surface, cap-color:** Characteristics of the mushroom's cap.
- **odor:** The scent of the mushroom.
- **gill-attachment, gill-spacing, gill-size, gill-color:** Characteristics of the gills.
- **stalk-shape, stalk-root, stalk-surface-above-ring, etc.:** Characteristics of the stalk.
- **spore-print-color, population, habitat:** Other key identifiers.

---

## 🧹 Data Preprocessing

The entire dataset consisted of categorical data represented by character codes. The preprocessing was focused on converting this into a numerical format suitable for a machine learning model.

- **Target Encoding:** The `class` column was converted to a binary numerical format, with poisonous (`p`) mapped to 1 and edible (`e`) mapped to 0.
- **Feature Encoding:** One-Hot Encoding was applied to all 22 predictor features. This technique converts each categorical feature into multiple binary (0/1) columns, creating a wide, sparse dataset that the logistic regression model can interpret effectively.
- The dataset was clean and contained no missing values, so no imputation was necessary.

---

## 📈 Exploratory Data Analysis (EDA)

The EDA was performed to check the class balance and identify the most predictive features.

### Class Distribution
 
 ![Class Distribution](images/01_mushroom_class_distribution.png)

- **Analysis:** The dataset is very well-balanced, with a nearly 50/50 split between edible and poisonous mushrooms. This is ideal, as it means we don't need to use special techniques like SMOTE or class weighting, and accuracy is a reliable metric for evaluation.

### Key Feature Analysis


![Key Features vs Class](images/02_key_features_vs_class.png)

- **Analysis:** The analysis revealed that several features are extremely strong predictors:
    - **Odor:** This is the most powerful indicator. Mushrooms with odors like 'foul' (`f`) or 'pungent' (`p`) are almost exclusively poisonous, while those with 'none' (`n`) are overwhelmingly edible.
    - **Color:** Features like `spore-print-color` and `gill-color` also showed strong separation between the two classes.

---

## 🤖 Model Training

A `LogisticRegression` model was trained on the fully one-hot encoded dataset.

- **Data Splitting:** The dataset was split into an 80% training set and a 20% testing set.
- **Model:** A standard `LogisticRegression` classifier from scikit-learn was used.

### Model Performance

The model's performance on the unseen test data was evaluated. Due to the strong predictive power of the features, the model achieved a perfect score.

| Metric     | Score   |
|------------|---------|
| Accuracy   | 1.0000  |
| Precision  | 1.0000  |
| Recall     | 1.0000  |
| F1-Score   | 1.0000  |

#### Confusion Matrix

![Confusion Matrix](images/03_confusion_matrix.png)

- **Analysis:** The confusion matrix confirms the perfect performance. The model made zero errors on the test set, correctly identifying all 843 edible and all 782 poisonous mushrooms. There were no False Positives or False Negatives, which is the ideal outcome for a high-stakes problem like this.

---

## 🚀 Web Application

A user-friendly web application was built using Streamlit to serve the trained model.

**Features:**

- Interactive dropdown menus for all 22 mushroom characteristics.
- Real-time classification of whether a mushroom is edible or poisonous based on user input.
- A clean, wide layout for an intuitive user experience.

---

## 📁 Project Structure

```
Day11/
├── app.py                        # Streamlit web application for mushroom edibility prediction
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
├── model_columns.pkl             # Pickled list of model feature columns for prediction
├── mushroom_model.pkl            # Trained logistic regression model (pickle file)
├── unique_categories.pkl         # Pickled unique category values for categorical features
├── data/
│   └── mushrooms.csv             # Original mushroom classification dataset from UCI/Kaggle
├── images/
│   ├── 01_mushroom_class_distribution.png    # Class distribution plot (edible vs poisonous)
│   ├── 02_key_features_vs_class.png          # Key features vs class visualization
│   └── 03_confusion_matrix.png               # Confusion matrix of model predictions
├── notebook/
│   ├── EDA.ipynb                 # Exploratory Data Analysis notebook
│   └── model_training.ipynb      # Model training and evaluation notebook
```
- Each file and folder supports a specific stage: data collection, cleaning, analysis, modeling,


## ⚙️ How to Run the Project Locally

**Clone the Repository:**
```bash
git clone <repository-url>
cd <repository-directory>
```

**Install Dependencies:**  
It is recommended to use a virtual environment.
```bash
pip install -r requirements.txt
```

**Run the Streamlit App:**
```bash
streamlit run app.py
```

Open your web browser and navigate to the local URL provided by Streamlit (usually [http://localhost:8501](http://localhost:8501)).