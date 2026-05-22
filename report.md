# Census-Income Marketing Analytics Report

## Income Classification and Customer Segmentation for Targeted Marketing

**Prepared by**

Wenting Luo  
Ph.D. in Statistics and Data Science  
The University of Arizona

**Submitted for Data Scientist Take-Home Assessment**

May 2026

---

## Executive Summary

This project delivers two models for a retail marketing client: a classifier that ranks people by likelihood of earning more than $50,000, and a segmentation model that groups people into interpretable marketing audiences. The best-performing model was `HistGradientBoostingClassifier`, with weighted ROC-AUC of 0.9546 and weighted PR-AUC of 0.6931 on an internal stratified 80/20 test split. For marketing use, the model should be treated as a ranking engine rather than a hard yes/no classifier. The top 5% highest-scored records had a weighted high-income rate of 69.09%, or 10.70 times the population baseline.

The segmentation model selected four customer groups. Segments 2 and 3 are the best high-income marketing audiences, with weighted high-income rates of 13.56% and 10.21%. Segments 0 and 1 are better suited for retirement, value, family, or education-oriented campaigns.

## Data Exploration and Preprocessing

The data is the UCI Census-Income (KDD) dataset, derived from the 1994 and 1995 Current Population Surveys. The local file contains 199,523 records, 40 demographic and employment-related features, one survey `weight`, and one income `label`. The target is `1` when `label == "50000+."` and `0` otherwise.

The data is highly imbalanced: the unweighted positive rate is 6.21%, and the weighted positive rate is 6.41%. Because of this imbalance, accuracy is not a useful primary metric. Evaluation focuses on PR-AUC, ROC-AUC, weighted confusion matrices, and Top-K marketing lift.

Missing values are concentrated in migration and country-of-birth fields. Four migration fields each have 99,696 missing records, while parent/self country-of-birth fields have smaller missing counts. These values were not dropped. They were encoded as an explicit `__MISSING__` category because missingness may reflect survey routing or “not applicable” status and can carry predictive information.

Key findings from exploration:

- Education is strongly associated with income. Professional degrees and doctorates have weighted high-income rates above 50%, while high school graduates are below 4%.
- Work attachment matters. People who worked 52 weeks had a weighted high-income rate of 15.09%, compared with 0.64% for people who worked zero weeks.
- Age follows a lifecycle pattern. The 45-54 group had the highest weighted high-income rate at 16.84%.
- Executive, managerial, professional specialty, finance, communications, utilities, and public administration groups showed higher high-income rates.
- Capital gains, dividends, and weeks worked were much higher among high-income records.

The preprocessing pipeline in `src/01_preprocess.py` loads the raw file, strips whitespace, treats `?` as missing, creates the binary target, converts numeric fields, fills categorical missing values with `__MISSING__`, and saves cleaned data and feature metadata. The `weight` column is retained for sample weighting and population-level reporting, but excluded from model input because it represents survey design rather than an individual customer attribute.

## Classification Model and Evaluation


The classification code is in `src/02_train_evaluate.py`. Three models were trained: Logistic Regression as a linear baseline, Random Forest as a nonlinear tree baseline, and `HistGradientBoostingClassifier` as the primary model.

During model development, I experimented with multiple algorithms and evaluation metrics. Logistic Regression provided a useful benchmark, while Random Forest demonstrated the benefit of nonlinear relationships. HistGradientBoosting consistently produced stronger ranking performance and therefore became the final model. Because the dataset is highly imbalanced, particular attention was given to PR-AUC and Top-K lift in addition to ROC-AUC, as these metrics better reflect how the model would be used in a marketing setting.

The primary model is appropriate for this tabular dataset because gradient-boosted trees capture nonlinear effects and feature interactions across education, work history, age, occupation, and financial variables. In my experiments, tree-based methods consistently outperformed the linear baseline while remaining relatively easy to train and interpret.

The local folder does not include the official external test file, so the project uses a stratified 80/20 internal split with random seed 42. Training and evaluation both use the survey `weight`.


| Model | Weighted ROC-AUC | Weighted PR-AUC | Max F1 |
|---|---:|---:|---:|
| HistGradientBoosting | 0.9546 | 0.6931 | 0.6248 |
| RandomForest | 0.9474 | 0.6282 | 0.5787 |
| LogisticRegression | 0.9474 | 0.6213 | 0.5804 |

HistGradientBoosting achieved the strongest overall performance and was selected as the final classification model. For a retail marketing application, the most important outcome is the model's ability to identify high-income individuals within the highest-ranked portion of the population. The Top-K analysis below demonstrates the model's effectiveness for targeted marketing campaigns.

| Targeted Share | Weighted Precision | Lift vs Baseline |
|---:|---:|---:|
| 1% | 96.90% | 15.01x |
| 5% | 69.09% | 10.70x |
| 10% | 47.85% | 7.41x |
| 20% | 29.25% | 4.53x |

## Business Decisions and Recommendations

Several modeling decisions were guided by business considerations rather than purely predictive performance.

First, missing values were retained as explicit categories instead of removing records. In survey-based demographic data, missing information may itself be informative, and removing observations would reduce the available marketing population.

Second, because only about 6% of the population belongs to the high-income class, overall accuracy was not used as the primary evaluation metric. Instead, the focus was placed on ranking performance, lift, and Top-K precision, which are more relevant for targeted marketing campaigns.

Finally, I recommend that the client use the model as a ranking tool rather than a binary classifier. Instead of using the default 0.5 probability threshold, customers should be ranked by their predicted scores and selected based on campaign budget and business objectives. Based on the results, the top 5% of ranked customers are the best candidates for premium or high-cost campaigns, achieving a high-income rate of 69.09%. The top 10% audience provides broader reach while still maintaining strong marketing lift. The segmentation model should then be used to tailor messaging and promotional strategies for different customer groups.


## Segmentation Model and Findings

The segmentation code is in `src/03_segment.py`.

I evaluated several values of k ranging from 4 to 8 and compared the resulting cluster quality using silhouette scores and business interpretability. Four clusters were ultimately selected because they provided the best balance between cluster separation and meaningful marketing audiences.

The model uses marketing-relevant variables such as age, education, marital status, work status, occupation, industry, household status, capital gains, dividends, and weeks worked. Numeric variables were imputed and scaled, while categorical variables were imputed and one-hot encoded prior to clustering. The final segmentation model was built using `MiniBatchKMeans`.
The resulting segments differ substantially in age, workforce participation, and income distribution, making them useful for designing targeted marketing strategies.

| Segment | Weighted Population Share | Weighted >50K Rate | Avg Age | Avg Weeks Worked | Interpretation |
|---:|---:|---:|---:|---:|---|
| 2 | 26.33% | 13.56% | 38.4 | 46.2 | Higher-potential working adults |
| 3 | 24.19% | 10.21% | 38.0 | 45.7 | Broad working adult segment |
| 0 | 21.08% | 1.72% | 59.6 | 1.3 | Older or mostly out-of-labor-force segment |
| 1 | 28.40% | 0.01% | 9.2 | 0.3 | Children and students |

The segmentation model should be used for messaging and campaign design, not as a replacement for the classifier. A practical workflow is to rank people with the classifier, choose a Top-K audience, then use segment labels to tailor offers and messaging. Segment 2 is the best premium target, segment 3 is suitable for broader campaigns, segment 0 may fit retirement or value-oriented products, and segment 1 is not suitable for direct high-income targeting.

## Limitations

The largest limitation of this project is that only the training dataset was available locally, so model performance was evaluated using an internal stratified train-test split rather than an independent external test set. While this provides a reasonable estimate of performance, additional validation on a separate population would increase confidence in the model's generalizability.

In a production environment, model performance should be monitored over time because demographic characteristics and income distributions may change. Periodic retraining and validation would help ensure that predictions remain accurate and relevant.

Finally, marketing success depends on business outcomes rather than model metrics alone. Future work could evaluate campaign conversion rates, customer engagement, or purchasing behavior to determine whether the model generates measurable business value. Additional analyses such as probability calibration, fairness assessment, and model interpretability could also be considered before deployment.

## References

[1] UCI Machine Learning Repository. Census-Income (KDD)[DB/OL]. [2026-05-22]. https://archive.ics.uci.edu/dataset/117/census+income+kdd.

[2] UCI KDD Archive. Census-Income Database[DB/OL]. [2026-05-22]. https://kdd.ics.uci.edu/databases/census-income/census-income.html.

[3] GRINSZTAJN L, OYALLON E, VAROQUAUX G. Why do tree-based models still outperform deep learning on typical tabular data?[C]//Advances in Neural Information Processing Systems 35. 2022: 507-520.

[4] DAVIS J, GOADRICH M. The relationship between Precision-Recall and ROC curves[C]//Proceedings of the 23rd International Conference on Machine Learning. New York: ACM, 2006: 233-240.



