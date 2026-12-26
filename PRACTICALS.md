# 20-day AI and ML practical guide

These are supplementary implementations of the [internship roadmap](README.md). Use [RUNNING.md](RUNNING.md) for the original scripts, notebooks and synthetic setup. The links below point to the tested additions. The Dockerfile passed a syntax and command check only. No container engine was available.

## Setup

Use a fresh Python 3.12 environment. Run commands from the repository for the selected day. The CPU tests used Linux and a shared environment. This package list is a guide rather than a full environment lock.

```bash
python -m pip install numpy pandas matplotlib scikit-learn pydataset imbalanced-learn xgboost optuna
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.3 sentencepiece fastapi uvicorn httpx streamlit joblib mlflow-skinny shap pillow
```

Run `python practical.py` unless a different command is shown below. Use a scratch checkout and keep CSVs, weights, feature files, plots and experiment databases local. Scripts can replace their generated outputs.

| Day | Exercise | Commit |
|---|---|---|
| [1](https://github.com/10ASB/day01-onboarding-ml-landscape-data-stack) | Compare vectorization and analyze Iris and weighted Titanic records | [practical.py](https://github.com/10ASB/day01-onboarding-ml-landscape-data-stack/commit/8c5e01716f4b2275f21689659df371ea19cc2f0c)  |
| [2](https://github.com/10ASB/day02-maths-gradient-descent) | Plot descent paths and explain four learning rates | [practical.py](https://github.com/10ASB/day02-maths-gradient-descent/commit/4b786e7e30dbf1872afcaf69b25304370594eb78)  |
| [3](https://github.com/10ASB/day03-data-preprocessing-eda-feature-engineering) | Separate validation and test data and quantify preprocessing leakage | [practical.py](https://github.com/10ASB/day03-data-preprocessing-eda-feature-engineering/commit/21ac7a0a71f6b3aec2994282a8f15a86000f6152) [telco.py](https://github.com/10ASB/day03-data-preprocessing-eda-feature-engineering/commit/72ca60d727d1208bdffcdf70245c5606d2a20071) |
| [4](https://github.com/10ASB/day04-linear-logistic-regression) | Verify scratch gradients against sklearn and plot regularization paths | [practical.py](https://github.com/10ASB/day04-linear-logistic-regression/commit/d795dcfba6d54b605b5878bbeaac81de967ab48f)  |
| [5](https://github.com/10ASB/day05-model-evaluation-mini-project-kickoff) | Tune thresholds out of fold and evaluate SMOTE with ROC and PR curves | [practical.py](https://github.com/10ASB/day05-model-evaluation-mini-project-kickoff/commit/76e6483d9ac4408a1f3aa206f6784861d9cea13e) [recheck.py](https://github.com/10ASB/day05-model-evaluation-mini-project-kickoff/commit/8c847d6e46a6150880233770a214c9e6fabb2ddc) |
| [6](https://github.com/10ASB/Day-6) | Evaluate SMS classification with stratified splits and training-only vocabulary | [practical.py](https://github.com/10ASB/Day-6/commit/d1265c3cfc9751af31ba4483671bb4efd3d978d5)  |
| [7](https://github.com/10ASB/Day-7) | Check entropy labels and compare OOB and permutation importance | [practical.py](https://github.com/10ASB/Day-7/commit/d0432e8e604efc45802c65e6bf9c0a7e79e7ef12)  |
| [8](https://github.com/10ASB/boosting-hyperparameter-tuning) | Select a boosting model using five-fold training scores | [practical.py](https://github.com/10ASB/boosting-hyperparameter-tuning/commit/89be3ba66b9532a9a57ba65d3cbe21ac31b682ad)  |
| [9](https://github.com/10ASB/unsupervised-learning-dimensionality-reduction) | Score unusual customer profiles after PCA | [practical.py](https://github.com/10ASB/unsupervised-learning-dimensionality-reduction/commit/84bc6c25b56edde7eaa398163cf68c5782020362)  |
| [10](https://github.com/10ASB/mini-project-1-build-polish-present) | Benchmark delivery classifiers on a separate synthetic holdout | [practical.py](https://github.com/10ASB/mini-project-1-build-polish-present/commit/4f517a715bcde96d135df8f0536f0b0887dc0003)  |
| [11](https://github.com/10ASB/day11-neural-networks-from-scratch) | Check backpropagation with finite differences on two moons | [practical.py](https://github.com/10ASB/day11-neural-networks-from-scratch/commit/6105f19e02e4abdc466f5e8dcee69854ab7ca638)  |
| [12](https://github.com/10ASB/day12-pytorch-deep-learning) | Train a regularized MLP and restore the best validation checkpoint | [practical.py](https://github.com/10ASB/day12-pytorch-deep-learning/commit/0c2bf2f2fed12f4b7bc9436af60a47c21aae86c0)  |
| [13](https://github.com/10ASB/day13-computer-vision) | Extract frozen ResNet18 features for a held-out digits classifier | [practical.py](https://github.com/10ASB/day13-computer-vision/commit/33b1045a2e6e9e8ad2c12fc00dbc140a7a2d24a3)  |
| [14](https://github.com/10ASB/day14-nlp-transformers) | Fine-tune a FLAN-T5 encoder block against a TF-IDF baseline | [practical.py](https://github.com/10ASB/day14-nlp-transformers/commit/cfaa7562936ea5d2423e7645fd3a4c4ccab68d55)  |
| [15](https://github.com/10ASB/day15-llm-embeddings-rag) | Retrieve embedded notes and generate answers with FLAN-T5 | [practical.py](https://github.com/10ASB/day15-llm-embeddings-rag/commit/b2887162474e3023d8f3501f103cd73cc7d730df)  |
| [16](https://github.com/10ASB/day16-model-deployment) | Serialize a trained estimator and serve predictions through FastAPI and Streamlit | [practical.py](https://github.com/10ASB/day16-model-deployment/commit/c089df347a63c5120b45ca5e4aadc000cbeade88) [Dockerfile](https://github.com/10ASB/day16-model-deployment/commit/807db4dfd500f7719eab22350b57514278bda89f) |
| [17](https://github.com/10ASB/day17-mlops-responsible-ai) | Log five-zone recall, drift and verified SHAP contributions in MLflow | [practical.py](https://github.com/10ASB/day17-mlops-responsible-ai/commit/1ac9cb54f36f08880ca24ca797cf09f41249e2fb)  |
| [18](https://github.com/10ASB/day18-capstone-build) | Extract glass bottle features and establish a validation baseline | [practical.py](https://github.com/10ASB/day18-capstone-build/commit/1b0234c891a040968d0997f45eebdf4329b043eb)  |
| [19](https://github.com/10ASB/day19-capstone-evaluation) | Tune the defect threshold on validation data and export held-out results | [practical.py](https://github.com/10ASB/day19-capstone-evaluation/commit/c392cfedeb8d697345b20cf8992a04ea1c8f3b1d)  |
| [20](https://github.com/10ASB/day20-final-demo) | Present the held-out defect report and classify uploaded images locally | [practical.py](https://github.com/10ASB/day20-final-demo/commit/ed08a66e2621883773151d0f3129acb0f7b9b985)  |

## Week 1 · Foundations

1. AI includes rule-based and learned systems. ML fits patterns from examples. Deep learning uses layers of learned representations. Generative models produce new outputs. A labeled delay predictor is supervised, grouping customers is unsupervised, adding unlabeled photos to a small labeled set is semi-supervised, and learning dispatch actions from rewards is reinforcement learning. Define the prediction time and decision first, then gather data, split, train, evaluate, serve and monitor latency, drift and cost. For review, branch from main, commit a focused change, push the branch and open a pull request with test evidence.
   - Iris has 150 observations, no missing fields, 50 examples per species, the longest average petals in class 2 and a petal length/width correlation of 0.963.
   - The grouped Titanic table covers 2,201 people including crew. Overall survival was 32.3%. First-class survival was 62.5% versus 25.2% in third class. Female survival was 73.2% versus 21.2% for males. Children had 52.3% survival versus 31.3% for adults. Weighting rows by frequency matters.
2. A feature row dotted with the weight vector gives the linear score before bias. Variance measures squared spread around the mean. Bayes' rule updates a prior with likelihood and evidence. Correlation alone cannot establish a cause. Backpropagation uses the chain rule to combine local derivatives. Open descent.png to compare update sizes.
3. Run `python prepare_demo.py` once in a clean checkout before practical.py. For the separate full EDA, obtain the [IBM Telco CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv) locally and run `python telco.py PATH_TO_CSV`. Inspect churn.png, correlations.png and telco_summary.md. Test ROC AUC was 0.838. Missingness may be independent of data (MCAR), explained by observed variables (MAR), or depend on missing values (MNAR). Flag extreme observations before deciding to remove them. One-hot encoding avoids imposing an order. Target encoding needs out-of-fold fitting. Equal validation scores do not rule out leakage.
4. Inspect regression.png. Least squares can be solved directly or iteratively. Inspect residuals for curvature, unequal spread and dependence. Normal errors matter for classical small-sample inference. L1 can zero coefficients, L2 shrinks them smoothly and ElasticNet mixes both. Logistic regression models log odds and uses the sigmoid for probabilities. One-vs-rest trains separate classifiers while softmax normalizes competing class scores jointly.
5. Run `python recheck.py PATH_TO_DAY04` with the trusted Day 4 repository. Out-of-fold MSE was 0.9163 for regression and F1 was 0.8156 for classification. Stratification keeps label proportions similar. For time-ordered data, train only on earlier records. High training and validation errors suggest underfitting. A widening validation gap suggests overfitting. Prefer recall when missed delays cost more and inspect precision to estimate false alerts. MAPE can explode near zero.

## Week 2 · Delivery project

- Days 6, 8 and 10 need `python prepare_demo.py` once per clean repository. Day 6 uses templates, so the SMS scores show pipeline behavior only. KNN depends on scale, Naive Bayes assumes conditional independence and SVM maximizes a margin.
- Day 7 compares a forest's internal impurity scores with the change after shuffling held-out features. Correlated features can mask one another. Bagging averages parallel trees. Boosting corrects earlier errors sequentially.
- Day 8 selects a model using only training folds. Its independent split is for this script only. The separate demo generator uses the full synthetic table for illustrative tuning logs.
- Day 9 pairs the PCA anomaly exercise with day9.py for silhouette selection, cluster profiles and t-SNE. Inspect local neighborhoods rather than interpreting t-SNE distances as calibrated measurements.
- Day 10 compares a constant baseline, logistic regression and a forest on simulated labels. Run `python check.py` separately to exercise the original API and UI. The API uses its own demo model. Neither experiment reproduces historical delivery results.

## Week 3 · Deep learning

- Day 11 checks analytic gradients numerically before training. Day 12 uses shuffled batches, dropout, AdamW and a validation-selected checkpoint. Evaluation mode disables dropout.
- Day 13 freezes ImageNet ResNet18 and fits a linear classifier on digits 0–2. The earlier lab.py covers CNN training. Days 13, 18 and 20 need the pretrained weights in the torch cache or an initial download.
- Days 14–15 require google/flan-t5-small. Set FLAN_DIR to a local snapshot containing the model, configuration and tokenizer, as used in testing. Otherwise the scripts request the model on first run. Day 14 compares TF-IDF with a fine-tuned encoder on four sample tickets. Day 15 retrieves the closest note, inserts it into a prompt and prints the source beside the answer. The three demonstration questions test retrieval and nonempty generation. Review the source before trusting a generated answer.

## Week 4 · Deployment and capstone

- Day 16 runs training and endpoint checks with `python practical.py`. Start `python -m uvicorn practical:app` and in another terminal run `python -m streamlit run practical.py -- ui`. The local UI returned 20 minutes for 5 km. Load only locally generated joblib files. Optional Docker commands for the API are `docker build -t trip-demo .` and `docker run --rm -p 127.0.0.1:8000:8000 trip-demo`. Image build and launch remain unverified.
- Day 17 writes a local MLflow SQLite database. Compare recall by warehouse zone and standardized distance drift. SHAP contributions plus the base value are checked against predicted probabilities. A disparity warrants investigation into sample sizes, mix and error costs.
- Day 18 runs a synthetic glass bottle sketch demo by default. For authorized real images use `python practical.py IMAGE_ROOT` with separate train, val and test directories each containing good and anomaly subdirectories. This is a supervised split, not the raw MVTec layout. Keep duplicate images and related variants out of different splits. The exercise extracts frozen ResNet18 features and writes features.npz.
- Day 19 runs `python practical.py PATH_TO_DAY18/features.npz`. Choose regularization and threshold by validation F1. Evaluate the selected model once on test data and copy demo.npz to Day 20 locally.
- Day 20 runs `python practical.py` for the report and inference smoke test. Run `python -m streamlit run practical.py` for the dashboard. Present the source label, matrix, missed defects and false alarms. Explain why lowering the threshold may increase recall at the cost of extra inspections. Reviewers should check data provenance, split independence and how the threshold was selected.

The end-to-end test used generated sketches. Its scores are unsuitable for claims about real glass bottle inspection. No original internship images, private datasets or model checkpoints are included. Live presentations, team feedback and viva assessment remain outside this code exercise.

