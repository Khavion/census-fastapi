# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details
The model is a scikit-learn 1.7.2 `RandomForestClassifier` with 200 trees, a maximum depth of 16, at least 2 samples per leaf and `random_state=42`. It was trained in November 2026 for the Udacity Machine Learning DevOps project. Categorical features are one-hot encoded with a fitted `OneHotEncoder` (unknown categories are ignored), and the label is binarized with a `LabelBinarizer`. The model, encoder and binarizer are saved together in `model/` as joblib files so the API can run inference without retraining.

## Intended Use
The model predicts whether a person's annual income is above $50K from census attributes such as age, education, occupation, marital status and hours worked. It is meant for teaching and for demonstrating a tested, continuously deployed ML API. It should not be used to make decisions about real people, such as hiring, lending, insurance or benefits.

## Training Data
The data is the UCI Adult (Census Income) dataset extracted from the 1994 US Census, provided as `data/census.csv` with 32,561 rows and 14 features plus the `salary` label. Spaces after the commas were removed from the raw file before use. About 24% of rows are labeled `>50K`. Missing values appear as `?` in workclass, occupation and native-country and are kept as their own category. The data was split 80/20 with a stratified split on the label (`random_state=42`), and the 26,048-row training part was used to fit the encoder, the binarizer and the model.

## Evaluation Data
The evaluation data is the 20% hold-out set of 6,513 rows from the same split, processed with the encoder and binarizer fitted on the training data.

## Metrics
The model is scored with precision, recall and F1 (F-beta with beta = 1) for the `>50K` class. On the hold-out set it reached a precision of 0.7921, a recall of 0.5906 and an F1 of 0.6767.

`slice_output.txt` lists the same three metrics for every value of every categorical feature in the hold-out set. A few examples show how much performance changes across groups: for women, precision is 0.8725, recall is 0.5306 and F1 is 0.6599, while for men the values are 0.7804, 0.6017 and 0.6795. For the race slices, F1 ranges from 0.4615 (Amer-Indian-Eskimo, 73 rows) to 0.6813 (White, 5,533 rows). Slices with very few rows, such as workclass `Never-worked` with one row, produce unstable scores of 0 or 1 and should not be read as real differences.

## Ethical Considerations
The features include sex, race, marital status and native country, which are protected or sensitive attributes in many settings. The data reflects income patterns from 1994 and the biases of that time, so predictions can reproduce historical gaps between groups. Recall for the `>50K` class is lower for women and for several minority race groups than for the majority groups, which means the model is more likely to miss high earners in those groups. The data was collected by the Census Bureau and does not identify individuals, but any reuse should still respect its original purpose.

## Caveats and Recommendations
The data is more than 30 years old and income levels are not adjusted for inflation, so the $50K threshold does not mean the same thing today. The classes are imbalanced, and the model favors precision over recall at the default 0.5 threshold; if missing high earners is costly, lower the threshold or use class weights and check the slice metrics again. Slice results for groups with fewer than about 100 rows are noisy. Before any use beyond teaching, retrain on current data, run a fairness review across the sensitive attributes, and monitor the slice metrics after every retrain.
