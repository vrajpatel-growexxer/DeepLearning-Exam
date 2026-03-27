# Decision log

This file documents three key decision points from your pipeline.
**Each entry is mandatory. Vague or generic answers will be penalised.**
The question to answer is not "what does this technique do" — it is "why did YOU make THIS choice given YOUR data."

---

## Decision 1: Data cleaning strategy
*Complete after Phase 1 (by approximately 1:30)*

**What I did:**
</br>
Answer: I replaced invalid age of 999 values with the median of valid ages.Also handled missing values by mean. Droped unnecessary columns like patient_id and admission_date.

**Why I did it (not why the technique works — why THIS choice given what you observed in the data):**
</br>
Answer: There were 12 values in age column with 999 value (clearly outlier). replacing it with median helps retain the distribution of ages.
Handling missing values with mean helped in glucose_level_mgdl as the mean and median were same in the column. Dropping unnecessary column was necessary because they do not provide useful predictive information.

**What I considered and rejected:**
</br>
Answer: I considered removing rows with invalid age value but rejected it because doing so would result in the loss of valuable data.Instead, removing them median preserves the dataset.

**What would happen if I was wrong here:**
</br>
Answer: It could lead to skewed data, affecting the training and prediction. Missing data can also lead to biased or incomplete learning from the features.

---

## Decision 2: Model architecture and handling class imbalance
*Complete after Phase 2 (by approximately 3:00)*

**What I did:**
</br>
Answer: I chose a fully connected neural network (FNN) with three hidden layers (128, 64, 32 neurons) and used binary cross-entropy as the loss function. To handle the class imbalance, I calculated class weights and incorporated them into the loss function to give more importance to the minority class (readmitted patients).

**Why I did it (not why the technique works — why THIS choice given what you observed in the data):**
</br>
Answer: The dataset is imbalanced, with the majority class (0.0, not readmitted) far outweighing the minority class (1.0, readmitted). Using class weights helps the model focus on the minority class, improving precision and recall for that class. The neural network was selected because it can handle complex patterns and interactions between the features, which are likely in the medical domain.

**What I considered and rejected:**
</br>
Answer: I considered simpler models like Logistic Regression or Random Forests, but rejected them because they might not capture the complex relationships between features. Neural networks, while computationally more intensive, have shown better results in similar healthcare prediction tasks due to their ability to model non-linear relationships.

**What would happen if I was wrong here:**
</br>
Answer: If I failed to account for class imbalance or chose a simpler model, the model might have high accuracy but poor performance on the minority class. The predictions for the readmitted patients (1.0) would likely be inaccurate, leading to a poor model with low generalization ability.

---

## Decision 3: Evaluation metric and threshold selection
*Complete after Phase 3 (by approximately 4:00)*

**What I did:**
</br>
Answer: I used precision, recall, and F1-score as the primary evaluation metrics, focusing on precision for the minority class (readmitted).

**Why I did it (not why the technique works — why THIS choice given what you observed in the data):**
</br>
Answer: Given the class imbalance, accuracy is not a suitable metric as it could be misleading. The minority class (readmitted patients) is more important for the business goal, so precision and recall were prioritized.

**What I considered and rejected:**
</br>
Answer: I considered using accuracy and AUC-ROC as evaluation metrics but rejected them because they would not adequately address the imbalance in the dataset. AUC-ROC was rejected in favor of precision-recall metrics, as it can still provide misleading results when dealing with imbalanced data.

**What would happen if I was wrong here:**
</br>
Answer: If I had used accuracy or stuck with the default threshold, the model would likely have performed well on the majority class, but poorly on the minority class. This would lead to a low recall for the readmitted patients, which is the most important outcome for healthcare readmission prediction, and ultimately reduce the utility of the model in real-world applications.

---

*Word count guidance: aim for 80–150 words per decision. More is not better — precision is.*
