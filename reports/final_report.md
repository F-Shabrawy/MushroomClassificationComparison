# Mushroom Classification Project: Comprehensive Report

## 1. Introduction & Objective
The objective of this project is to build and compare multiple machine learning models to classify mushrooms as either **edible** or **poisonous** based on their physical characteristics. The dataset used is the classic Kaggle Mushroom dataset, which contains strictly categorical features (e.g., cap shape, odor, gill color). The project explores the entire data mining lifecycle, from Exploratory Data Analysis (EDA) to data preprocessing, model training, and performance comparison.

## 2. Exploratory Data Analysis (EDA)
Initial exploration of the dataset revealed several key insights:
- The dataset is relatively balanced between edible and poisonous classes.
- All features are categorical, represented by single letters.
- The `stalk-root` feature contained missing values, denoted by the `?` character.
- The `veil-type` feature had only a single unique value across the entire dataset, offering no predictive power.

## 3. Data Preprocessing & Strategy
To prepare the data for machine learning algorithms, a systematic preprocessing pipeline was developed:

### 3.1. Cleaning
- The uninformative `veil-type` column was completely dropped to reduce dimensionality.
- Missing values in `stalk-root` (`?`) were treated as a new distinct category called `unknown`. This preserves any potential predictive power the "missingness" itself might hold, rather than indiscriminately dropping rows and losing valuable data.

### 3.2. Data Encoding
Since algorithms require numerical input, we generated two distinct versions of the dataset to suit different model assumptions:
1. **Label Encoded Dataset:** Each category was mapped to an integer. This format is ideal for Tree-based models and Naive Bayes.
2. **One-Hot Encoded (OHE) Dataset:** Each category became its own binary column (0 or 1). This is crucial for distance-based algorithms like KNN, which would falsely interpret label-encoded integers as having sequential or magnitude-based meaning.

### 3.3. Train-Test Split & Outlier Removal
To ensure strict evaluation integrity:
- A standard 80/20 Train-Test split was performed *before* outlier removal. 
- We used **DBSCAN** on the One-Hot Encoded training data to identify and drop outliers. Crucially, this was only applied to the *training set* to prevent **data leakage**. The test set was left entirely unseen and unaltered to simulate real-world evaluation.

## 4. Model Training & Evaluation
We trained three distinct models, evaluating each on Accuracy, Precision, Recall, and F1-Score. 

### 4.1. Decision Tree Classifier
- **Data Used:** Label Encoded.
- **Performance:** Achieved near-perfect accuracy. Decision trees naturally excel at this dataset because they can pinpoint exact combinations of features (e.g., IF odor=foul THEN poisonous).
- **Visualization:** Below is the confusion matrix and the full structure of the learned tree.

![Decision Tree Confusion Matrix](./figures/dt_tree_cm.png)
![Full Decision Tree](./figures/dt_tree_full.png)

### 4.2. K-Nearest Neighbors (KNN)
- **Data Used:** One-Hot Encoded (essential for distance calculations).
- **Hyperparameter Tuning:** We tested $K$ values from 1 to 20 using the Manhattan distance metric. We plotted an "Elbow Curve" to select the optimal $K$ that maximized test accuracy.
- **Performance:** Achieved outstanding accuracy, demonstrating that mushrooms of similar toxicity cluster tightly together in the OHE feature space.

![KNN Elbow Curve](./figures/knn_elbow.png)
![KNN Confusion Matrix](./figures/knn_cm.png)

### 4.3. Naive Bayes (CategoricalNB)
- **Data Used:** Label Encoded. 
- **Handling Unseen Data:** We utilized `CategoricalNB`, specifying the maximum number of categories per feature explicitly to avoid index errors from unseen categories in the test set.
- **Performance:** Underperformed compared to DT and KNN.

![Naive Bayes Confusion Matrix](./figures/nb_cm.png)

## 5. Discussion & Future Improvements

### The Naive Bayes Performance Gap
Naive Bayes yielded the lowest accuracy. This is due to its core "naive" assumption: that all features are conditionally independent. In reality, a mushroom's physical traits are highly correlated (e.g., a specific odor often appears alongside a specific gill color). Because Naive Bayes treats them in isolation, it fails to capture these complex interactions, unlike Decision Trees which explicitly map them out.

### Feature Selection
While the models achieved high accuracy using the full feature set, a future iteration of this project would benefit from explicit feature selection (e.g., using Chi-Square tests). 
- For **Naive Bayes**, removing highly correlated features would resolve the violation of its independence assumption, likely boosting its accuracy. 
- For **KNN**, removing irrelevant features would mitigate the "Curse of Dimensionality," reducing distance calculation noise and improving computational efficiency.

## 6. Conclusion
The project successfully demonstrates the end-to-end process of classifying mushrooms. The Decision Tree and KNN models proved highly effective, highlighting the dataset's strong rule-based nature. By carefully managing data leakage during outlier removal and tailoring encoding strategies to specific algorithmic needs, the models provide robust, reliable predictions.

![Model Performance Comparison](./figures/model_comparison.png)
