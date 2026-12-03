# Likely questions after the presentation (with short answers)

**Why not accuracy?**
Only 15.8% of people are positive. A model that always says "no" gets 84.2% accuracy and 0% recall. Recall, F1 and ROC-AUC show whether the model actually finds sick people.

**Why did you tune on ROC-AUC and not recall?**
Recall can be pushed to 100% just by predicting "yes" for everyone. ROC-AUC measures how well the model *ranks* sick people above healthy ones, independent of the threshold, and it is stable with imbalanced classes. Recall is then controlled by the threshold (0.5 with balanced class weights) and reported separately.

**How did you handle the class imbalance? Why not SMOTE / undersampling?**
Balanced class weights (LR, DT, RF) and equal priors (NB). This has the same goal as resampling, but it doesn't throw data away (undersampling) or invent synthetic people (SMOTE). It's also simpler to keep leak-free inside cross-validation.

**Why not use the 50/50 balanced dataset?**
It has an artificial 50% prevalence. Precision measured on it would be much higher than in the real population (16%), so the results would be misleading.

**Why did you build the target yourself?**
In the Kaggle "binary" file, the 4,631 prediabetes cases are labelled 0. Our task is "diabetes or prediabetes", so the target is `Diabetes_012 > 0`.

**What is the difference between validation and test set?**
Validation = the 5th fold inside cross-validation, used to choose hyperparameters. Test = 20% kept aside from the start, used once at the end. Choosing the model on the test set would make the test score optimistic.

**How do you know Random Forest is really better than Logistic Regression?**
The difference is small (CV AUC 0.823 vs 0.818), but the CV standard deviation is only about 0.002, so the gap is larger than the fold-to-fold noise, and the test set confirms it (0.822 vs 0.818). Practically, they are close; LR is the better choice when explanations are needed.

**Is the Random Forest overfitting?**
Mildly: train AUC 0.857 vs test 0.822. It's controlled by max_depth = 14 and min_samples_leaf = 5, and its test score is still the best of the four, so the overfitting doesn't hurt generalisation.

**Why is Naive Bayes the worst?**
Its assumptions are broken here: features are correlated (HighBP, HighChol, BMI, Age), so the same evidence gets counted several times, and most features are 0/1, not Gaussian.

**What does C = 0.001 mean in Logistic Regression?**
C is the inverse of regularisation strength. A small C means strong L2 regularisation, i.e. small coefficients. With 200k rows the data is plentiful, so a simple, strongly regularised boundary generalises just as well.

**What is permutation importance?**
Shuffle one feature in the test set and measure how much ROC-AUC drops. The bigger the drop, the more the model relied on that feature. It works the same way for any model, so the four rankings are comparable.

**Why does heavy alcohol have a negative coefficient?**
It's a correlation in this survey, not causation (e.g. people who are already sick may stop drinking). Features describe associations; they don't tell you what causes diabetes.

**Why did you keep the 23,899 duplicate rows?**
Most features are yes/no or small scales, so different people can give identical answers. Removing them would distort the real distribution.

**How would you improve the model?**
Choose the threshold to reach a target recall (for example 85%), try gradient boosting (XGBoost/LightGBM), calibrate the probabilities, add interaction features for LR, and validate on newer BRFSS years.

**Could this be used in practice?**
As a cheap first-step screen to decide who should get a blood test, yes. As a diagnosis, no: precision is only 0.34, the data is self-reported, and recall is poor for people under 35.
