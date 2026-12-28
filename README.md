# Flarelogue ☀️

### How much of the Sun's recent activity do we need to know to predict what it'll do next?

[Explore the Notebook](notebooks/flarelogue.ipynb) · [Dataset](https://doi.org/10.7910/DVN/EBCFKM) · [My Website](https://iamsantiago.com)

I spent part of my winter break trying to predict solar flares.

I wanted to understand whether observing how the magnetic field of an active region on the Sun evolves over time would allow me to better predict the occurrence of significant solar flares within the next 24 hours.

Naturally, I expected models capable of learning complex temporal relationships to have a considerable advantage.

What I didn't expect was that **Logistic Regression would achieve a higher Average Precision than every neural network I evaluated on the final test dataset**, or that I could accomplish so much using only the latest magnetic measurements.

## Highlights

- Processed **331,185 observation windows** containing over **474 million recorded magnetic feature values**, including overlapping measurements.
- Benchmarked **6 machine learning approaches** across **40 weighted and unweighted configurations**.
- Achieved **0.977 ROC-AUC** and **0.491 Average Precision** using only instantaneous magnetic measurements on a test dataset with 1.34% positive observations.
- Investigated statistical uncertainty through **1,000 active-region bootstrap iterations**.
- Reduced false notifications by **71.1%** while retaining coverage of **91.9%** of the represented significant flare IDs in a retrospective alert simulation.

## The Problem

Solar flares are sudden releases of energy caused by changes in the Sun's magnetic field. Particularly intense flares can disrupt radio communications and affect technological infrastructure.

For this project, I used [SWAN-SF](https://doi.org/10.7910/DVN/EBCFKM), a multivariate time-series dataset derived from observations collected by NASA's Solar Dynamics Observatory between 2010 and 2018.

Each observation contains 24 magnetic field parameters measured every 12 minutes over a 12-hour period.

My objective was to estimate the probability that a particular active region would produce an M- or X-class solar flare within the next 24 hours, and how much information I actually needed to make that prediction.

## Experimental Design

I compared three different ways of representing the same magnetic field data.

| Representation | Information available | Models |
|---|---|---|
| Instantaneous | Latest 24 magnetic measurements | Logistic Regression, XGBoost |
| Statistical | 168 features summarizing recent magnetic behavior | Logistic Regression, XGBoost |
| Sequential | Chronologically ordered magnetic measurements | CNN, GRU, Temporal Transformer, MiniROCKET + LR |

I experimented with 3, 6, and 12 hours of historical information, using climatology (a constant forecast based on how frequently significant flares occurred in the training data) as a reference forecast.

One of the first things I noticed during exploratory analysis was that 98.96% of consecutive observation windows within the same active region overlapped in the first partition. A random train-test split could've created data leakage so to prevent this, I preserved the dataset's temporal partitions, verified that active-region IDs weren't shared across partitions, and introduced temporal cutoffs accounting for the 24-hour forecasting horizon.

| Dataset | Observations | Positive prevalence |
|---|---:|---:|
| Training | 148,028 | 1.58% |
| Validation | 36,955 | 3.21% |
| Calibration | 43,182 | 1.89% |
| Testing | 66,503 | 1.34% |

I selected the three strongest architectures based on validation Average Precision, optimized their hyperparameters, calibrated their probability estimates, and selected decision thresholds by maximizing the True Skill Statistic (TSS) on the calibration partition.

## What I Found

### 01. More history didn't necessarily mean better predictions

![Average Precision across historical observation windows](figures/historical_performance.png)

Every Logistic Regression configuration outperformed every neural network configuration evaluated on the test partition.

The highest Average Precision was achieved by Logistic Regression using three hours of magnetic history (**0.4996**), closely followed by Logistic Regression using only the latest measurements (**0.4913**). For comparison, climatology achieved an AP of 0.0134.

It's really interesting how little the additional information improved performance, especially considering the difference in computational cost. On my M1 MacBook, training and validating instantaneous Logistic Regression took approximately 0.18 seconds, compared with 42.7 seconds for the optimized three-hour GRU.

<details>
<summary><strong>Was the improvement statistically significant?</strong></summary>

<br>

![Bootstrap confidence intervals for differences in Average Precision](figures/confidence_intervals.png)

Because observations from the same active region aren't independent, I performed 1,000 paired bootstrap iterations. The 95% confidence interval for the difference in Average Precision between three-hour and instantaneous Logistic Regression was **[-0.0137, 0.0321]** and because 0 is in the confidence interval, I can't establish a statistically conclusive advantage from incorporating additional magnetic history.

</details>

### 02. Identifying flare-prone regions was easier than identifying high-risk periods within them

This was probably my favorite finding of the entire project.

After obtaining a ROC-AUC of 0.977, I started questioning what my models were actually learning.

Were they simply identifying active regions that were more likely to produce solar flares, or could they also tell when those regions were at greater risk?

To find out, I evaluated each model independently within the 23 test regions containing both positive and negative observations.

![Overall and within-region forecasting performance](figures/within_region.png)

It turns out they could do both, although identifying changes in risk within the same region proved considerably more challenging. For instantaneous Logistic Regression, ROC-AUC dropped from **0.9774 across all observations to 0.7687 within individual regions**.

I thought this might be where historical information would make the biggest difference. Surprisingly, even with 12 hours of history, Logistic Regression's average within-region ROC-AUC only increased to 0.7699.

### 03. Good predictions don't automatically make good alerts

Instantaneous Logistic Regression achieved **94.85% recall** but only **13.29% precision**, correctly identifying 848 of the 894 positive observation windows while generating 5,535 false positives.

<details>
<summary><strong>Explore the precision-recall tradeoff</strong></summary>

![Precision-recall curves and selected decision thresholds](figures/precision_recall.png)

Interestingly, the three-hour Logistic Regression model achieved a higher Average Precision but identified the same number of positive windows while generating 583 additional false positives at its selected threshold.

</details>

Since consecutive observations overlap so much, the model could end up sending multiple alerts for essentially the same situation. I wanted to see how much I could reduce these repeated notifications without compromising the model's ability to detect flares.

After experimenting with different cooldown periods on the calibration dataset, I settled on four hours. This means that once an alert is issued for a particular active region, the system waits at least four hours before sending another alert for that same region.

![Tradeoff between false notifications, flare coverage and alert delays](figures/alert_tradeoff.png)

For instantaneous Logistic Regression, this reduced false notifications from 5,535 to 1,599, a **71.1% reduction**, while maintaining coverage of 57 of the 62 represented flare IDs.

The tradeoff was that three previously detected flares were missed, and 33 received their first alert later, with a median delay of two hours among delayed alerts.

### 04. Which magnetic properties mattered most?

I used SHAP to investigate which magnetic properties contributed the most to the predictions of instantaneous Logistic Regression.

![SHAP beeswarm showing the 15 most influential magnetic features](figures/shap_beeswarm.png)

`R_VALUE`, a logarithmic measure of magnetic flux near strong polarity inversion lines, accounted for approximately **30.4% of the total mean absolute SHAP attribution** across 5,000 randomly sampled test observations.

Interestingly, this was also the strongest individual magnetic feature I identified during exploratory analysis.

*The horizontal axis is limited to the 99.5th percentile of absolute SHAP values for readability. All sampled observations were retained when calculating feature importance.*

## Conclusion

I started this project thinking that the more I knew about the Sun's recent activity, the better my predictions would be. What surprised me was how much I could already predict using just the latest magnetic measurements and a model as simple as Logistic Regression.

One of the things I enjoyed most about this project was seeing how the results kept challenging my initial expectations. I spent the last few weeks learning about solar activity, experimenting with different machine learning models, and trying to make sense of the results. I'm really glad I decided to take on this challenge, as it gave me the opportunity to apply so many of the machine learning concepts that interest me to a scientific problem I was genuinely curious about.

## Limitations & Future Work

The dataset covers part of Solar Cycle 24, and the final evaluation contains a relatively small number of distinct significant flare IDs. SWAN-SF also uses retrospectively processed magnetic observations, so the alert simulation may differ from what I'd observe in a real-time forecasting environment.

A few questions I'd like to investigate further are:

- How well do models trained during one solar cycle generalize to another?
- Could longer observation windows or additional magnetic field representations improve within-region forecasting?
- How can probability calibration adapt to changes in solar activity?
- Can alert policies reduce false notifications while preserving warning time?

## Tech Stack

| Category | Technologies |
|---|---|
| Data processing | Python, NumPy, pandas, SciPy |
| Machine learning | scikit-learn, XGBoost, aeon |
| Deep learning | PyTorch |
| Hyperparameter optimization | Optuna |
| Model interpretability | SHAP |
| Visualization | Matplotlib, Seaborn |
| Environment | Jupyter Notebook, Apple Silicon M1 |

## Reproducing the Project

I developed and tested this project using Python 3.14.5 on a MacBook with an Apple M1 chip. The notebook uses PyTorch's MPS backend when available and otherwise runs on CPU.

1. Clone the repository, create a virtual environment and install the dependencies.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   mkdir -p data/raw
   ```

2. Download the five partition archives from [Harvard Dataverse](https://doi.org/10.7910/DVN/EBCFKM).
3. Place the compressed archives in `data/raw/` without extracting them.

   ```text
   data/raw/
   ├── partition1_instances.tar.gz
   ├── partition2_instances.tar.gz
   ├── partition3_instances.tar.gz
   ├── partition4_instances.tar.gz
   └── partition5_instances.tar.gz
   ```

4. Open [flarelogue.ipynb](notebooks/flarelogue.ipynb) and run the cells sequentially, with `notebooks/` as the working directory.

The notebook automatically creates the directories required to store trained models, preprocessing objects, optimization results and evaluation metrics.

## References

- Angryk et al. (2020). [SWAN-SF: Space Weather Analytics Dataset — Solar Flares](https://doi.org/10.7910/DVN/EBCFKM). Harvard Dataverse.
- Angryk et al. (2020). [Multivariate time series dataset for space weather data analytics](https://doi.org/10.1038/s41597-020-0548-x). Scientific Data.
- Ahmadzadeh et al. (2021). [How to Train Your Flare Prediction Model: Revisiting Robust Sampling of Rare Events](https://doi.org/10.3847/1538-4365/abec88). The Astrophysical Journal Supplement Series.
- Deshmukh et al. (2022). [Machine Learning Approaches to Solar-Flare Forecasting: Is Complex Better?](https://arxiv.org/abs/2202.08776). arXiv.

## License

The source code and documentation in this repository are available under the [MIT License](LICENSE).

This project uses the [SWAN-SF dataset](https://doi.org/10.7910/DVN/EBCFKM), developed by Angryk et al. (2020) and made publicly available through Harvard Dataverse under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).

---

Developed by [Santiago Rodriguez](https://iamsantiago.com) · December 2026