# Running the 20 daily labs

Use a clean checkout of each linked repository. Tested on Linux with Python 3.12.16 on CPU. The commands cover the listed exercises. They do not establish completion of every roadmap topic or reproduce historical internship results.

## Environment

Create and activate a virtual environment. Install the shared dependencies once if running all days.

```bash
python -m pip install numpy pandas matplotlib seaborn scikit-learn jupyter fastapi uvicorn requests streamlit joblib optuna xgboost
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

The test environment used NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, PyTorch 2.16.0+cpu and the CPU build of XGBoost 3.5.0. Plots ran with MPLBACKEND=Agg. Leave that variable unset for interactive plotting.

## Run from each repository root

Run each Python filename with `python filename.py`. For notebooks, launch `jupyter notebook` and run the cells in order. For days 3, 6, 8 and 10, first run `python prepare_demo.py` once in a clean directory. This generates synthetic inputs locally. Keep generated files out of Git. Use only the locally trained model for the Day 10 demo.

| Day | Files in run order |
|---|---|
| [1](https://github.com/10ASB/day01-onboarding-ml-landscape-data-stack) | `exercises/data_stack.py` |
| [2](https://github.com/10ASB/day02-maths-gradient-descent) | `learning_rates.py`, `math_matters.py`, `scratch_mini.py`, `gradiant_decent_2var.py` |
| [3](https://github.com/10ASB/day03-data-preprocessing-eda-feature-engineering) | `day_3.py` |
| [4](https://github.com/10ASB/day04-linear-logistic-regression) | `linear_regression_scratch.py`, `logistic_regression_scratch.py` |
| [5](https://github.com/10ASB/day05-model-evaluation-mini-project-kickoff) | `model_evaluation.py` |
| [6](https://github.com/10ASB/Day-6) | `testing.py`, `testing2.py`, `testing3.py`, `task1.ipynb`, `task2.ipynb` |
| [7](https://github.com/10ASB/Day-7) | `day07_trees_random_forest.py`, `TASK1.ipynb`, `TASK2.ipynb`, `TASK3.ipynb` |
| [8](https://github.com/10ASB/boosting-hyperparameter-tuning) | `day08_boosting_tuning.ipynb` |
| [9](https://github.com/10ASB/unsupervised-learning-dimensionality-reduction) | `day9.py` |
| [10](https://github.com/10ASB/mini-project-1-build-polish-present) | `check.py` (uses `api/main.py` and `app.py` on local port 8000) |
| [11](https://github.com/10ASB/day11-neural-networks-from-scratch) | `lab.py` |
| [12](https://github.com/10ASB/day12-pytorch-deep-learning) | `lab.py` |
| [13](https://github.com/10ASB/day13-computer-vision) | `lab.py` |
| [14](https://github.com/10ASB/day14-nlp-transformers) | `lab.py` |
| [15](https://github.com/10ASB/day15-llm-embeddings-rag) | `lab.py` |
| [16](https://github.com/10ASB/day16-model-deployment) | `lab.py` |
| [17](https://github.com/10ASB/day17-mlops-responsible-ai) | `lab.py` |
| [18](https://github.com/10ASB/day18-capstone-build) | `lab.py` |
| [19](https://github.com/10ASB/day19-capstone-evaluation) | `lab.py` |
| [20](https://github.com/10ASB/day20-final-demo) | `lab.py` |

Day 9 also accepts `python day9.py --summary`. For manual testing on Day 10, stop the check first. Run `python -m uvicorn api.main:app` and `python -m streamlit run app.py` in separate terminals. Day 16 serves a simple formula with `python -m uvicorn lab:app`. Open http://127.0.0.1:8000/docs to try the endpoints.

Days 14 and 15 cover text classification and retrieval baselines. For Days 18–20 follow the [real MVTec setup](PRACTICALS.md#mvtec-ad-glass-bottle-inspection) before running the scripts.

