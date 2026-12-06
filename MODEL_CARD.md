# Model Card - IRIS Classifier

## 1. Model Information

- Model: DecisionTreeClassifier
- Version: Week 9
- Maximum depth: 5
- Random state: 42
- Framework: Scikit-learn
- Environment: Google Cloud Platform
- Student ID: 22F1000634

## 2. Intended Use

The model classifies iris flowers into three species:
Setosa, Versicolor and Virginica.

It is intended for educational purposes and demonstrates
responsible machine learning practices, including fairness,
explainability and drift monitoring.

## 3. Training Dataset

- Dataset: IRIS
- Total samples: 150
- Training samples: 120
- Testing samples: 30
- Training split: 80%
- Testing split: 20%

Input features:

- Sepal length
- Sepal width
- Petal length
- Petal width

Target variable: species

A synthetic sensitive attribute called location was randomly
assigned to each sample with values of 0 or 1.

Location was excluded from model training and used only
for fairness evaluation.

## 4. Overall Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 93.33% |
| Macro Precision | 93.33% |
| Macro Recall | 93.33% |
| Macro F1-score | 93.33% |

## 5. Fairness Evaluation

Fairlearn MetricFrame was used to evaluate model performance
across both location groups.

| Metric | Location 0 | Location 1 | Gap (pp) |
|---|---:|---:|---:|
| Accuracy | 92.31% | 94.12% | 1.81 |
| Precision | 94.44% | 93.33% | 1.11 |
| Recall | 94.44% | 93.33% | 1.11 |
| Test samples | 13 | 17 | - |

The observed performance gaps are relatively small.

However, the sensitive attribute is randomly generated,
and the test dataset is small. These results do not prove
that the model is free from bias.

## 6. Model Explainability

SHAP TreeExplainer was used to explain predictions for
all 150 samples across all three classes.

SHAP additivity verification passed successfully.

### Virginica Feature Importance

| Feature | Mean Absolute SHAP Value |
|---|---:|
| Petal width | 0.2361 |
| Petal length | 0.2138 |
| Sepal width | 0.0268 |
| Sepal length | 0.0198 |

Petal width and petal length are the most influential
features for Virginica predictions.

Higher petal measurements generally contribute toward
Virginica predictions.

## 7. Data Drift Monitoring

Production data was simulated by increasing petal length
by 2.0 cm and petal width by 0.8 cm.

The Kolmogorov-Smirnov test was used with a significance
threshold of 0.05.

| Feature | KS Statistic | P-value | Drift Detected |
|---|---:|---:|---|
| Sepal length | 0.1167 | 0.879933 | No |
| Sepal width | 0.1833 | 0.370345 | No |
| Petal length | 0.5250 | 0.000001536 | Yes |
| Petal width | 0.4250 | 0.000230205 | Yes |

### Impact on Model Performance

- Original accuracy: 93.33%
- Simulated production accuracy: 33.33%
- Accuracy drop: 60 percentage points
- Prediction change rate: 66.67%

The experiment demonstrates that input distribution
changes can significantly degrade model performance.

The production labels were retained from the original
test samples for this simulated measurement-shift experiment.

## 8. Known Limitations

- Small dataset and limited testing samples.
- Synthetic sensitive attribute.
- Limited generalization to real-world production data.
- Decision trees may be sensitive to distribution changes.
- Fairness evaluation does not guarantee absence of bias.
- Simulated drift does not establish real-world concept drift.
- KS test results are exploratory drift alerts.

## 9. Monitoring Recommendations

- Regularly monitor input feature distributions.
- Track model accuracy when ground-truth labels become available.
- Monitor subgroup performance.
- Investigate drift alerts before retraining.
- Validate retrained models before production deployment.
- Maintain model versioning and documentation.

## 10. Conclusion

The IRIS classifier demonstrates explainability, fairness
evaluation, data drift detection and model governance.

Although the model achieves strong baseline performance,
simulated data drift significantly reduces its accuracy.

Continuous monitoring is essential for maintaining
reliable and responsible machine learning systems.
