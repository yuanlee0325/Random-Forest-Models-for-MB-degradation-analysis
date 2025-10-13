# Random Forest Models for Methylene Blue Degradation Analysis

This repository contains Random Forest models for analyzing methylene blue (MB) photodegradation, supporting both classification (degraded vs. non-degraded) and regression (concentration estimation) tasks based on colourimetric features extracted from experimental images.

---

## 🚀 Features

- **Classification**: Binary classification to detect abnormal wells.
- **Regression**: Predicts MB concentration using colour features.
- **Colourimetric Analysis**: Supports data derived from L, a\*, b\*, hue, and ΔE features.
- **End-to-End Pipeline**: From data preprocessing to model evaluation and visualization.

---

## 📁 Installation and setup

#### Clone the repo into your computer

```
git clone https://github.com/yuanlee0325/Random-Forest-Models-for-MB-degradation-analysis.git
```

##### Create a virtual environment

```
conda create -n data_analysis python>=3.9
conda activate data_analysis
```

##### Install requirements 
```
pip install -r requirements.txt
```
---

## 📊 Model representation

#### 🔍 Classifier: Abnormal Well Detection
This model classifies whether a sample is normal or abnormal based on extracted colour features.
![Classifier Result](data4classification/Random_forest_classifier_summary.png)

#### 📈 Regressor: Concentration Prediction
This model predicts the concentration of MB (0–10 ppm) using the same set of features.
![Regressor Result](data4calibration/regressor_demo.png)

---

## 🛠️ Built With
This project uses the following libraries/frameworks. 
- [NumPy](https://numpy.org)
- [Scipy](https://www.nature.com/articles/s41592-019-0686-2)
- [Seaborn](https://seaborn.pydata.org)
- [Pandas](https://pandas.pydata.org)
- [Matplotlib](https://matplotlib.org)
- [Scikit-Learn](https://scikit-learn.org)
- [Joblib](https://joblib.readthedocs.io/en/stable)

---

## Authors
* [Yuan Li](http://www.linkedin.com/in/yuan-li-4aba90278) (Yuan.Li@liverpool.ac.uk)

---

## License
Distributed under the Unlicense License. See `LICENSE.txt` for more information.


