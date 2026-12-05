# AppendiScope: pediatric appendicitis risk model

**🔗 Live: [pediatric-appendicitis-ml.hsyed6712.workers.dev](https://pediatric-appendicitis-ml.hsyed6712.workers.dev)**. Runs entirely in your browser.

AppendiScope is a transparent machine-learning model for children with suspected appendicitis. It was trained on the Regensburg Pediatric Appendicitis Dataset (780 children with a recorded diagnosis, 463 of whom had appendicitis).

It runs in the browser in two stages:

- **Bedside model:** history, examination and blood and urine tests, before any imaging.
- **Ultrasound model:** the bedside inputs plus three ultrasound findings (appendix seen, appendix diameter, free fluid).

Each prediction shows which findings pushed the risk up or down. The page also estimates the Pediatric Appendicitis Score (PAS) from the same inputs, for comparison.

## Results

AUC from 5 × repeated stratified 5-fold cross-validation, on children not used for training:

| Method | AUC |
|---|---|
| **AppendiScope with ultrasound** | **0.96** |
| **AppendiScope bedside** | **0.84** |
| Alvarado score | 0.74 |
| Pediatric Appendicitis Score | 0.70 |

Risk bands, from out-of-fold predictions:

| Model | Band | Sensitivity | Specificity | PPV or NPV |
|---|---|---|---|---|
| Ultrasound | Below 20% (low) | 97% | 66% | NPV 95% |
| Ultrasound | 80% or above (high) | 78% | 97% | PPV 97% |
| Bedside | Below 20% (low) | 95% | 22% | NPV 76% |
| Bedside | 80% or above (high) | 52% | 94% | PPV 93% |

Full numbers are in `metrics.json`.

## Method

- **No leakage.** Inputs are only what is known before the diagnosis. Management, severity, length of stay, the presumptive diagnosis and the existing scores are never used as inputs.
- **Preprocessing:** median imputation, missing-value indicators and standardisation, all fitted inside each training fold.
- **Model:** L2-regularised logistic regression (C = 0.3). A gradient-boosting model was compared and gave a similar AUC (0.84 bedside, 0.98 with ultrasound), so the interpretable model was kept.
- **Browser check:** `tests/verify_js_matches_python.py` confirms the browser version matches scikit-learn to within 0.000002.

To retrain:

```bash
pip install -r requirements.txt
python train.py data/app_data.xlsx
```

## Limitations

- The data come from a single centre (Regensburg, Germany, 2016 to 2021) and were collected retrospectively. The model has **not been externally validated**.
- 59% of the children in this cohort had appendicitis. That is higher than in most emergency departments, so absolute risks may be overestimated elsewhere.
- In this cohort, ultrasound findings depend heavily on the operator.
- AppendiScope supports surgical assessment. It does not replace it.

## Data

Marcinkevičs R., Reis Wolfertstetter P., Klimiene U., et al. *Regensburg Pediatric Appendicitis Dataset*, Zenodo (10.5281/zenodo.7711412), CC BY 4.0. Described in "Interpretable and intervenable ultrasonography-based machine learning models for pediatric appendicitis", *Medical Image Analysis*, 2024.

## Deploy

The site is static, in the `web/` folder. `wrangler.jsonc` deploys it as a Cloudflare Worker with static assets.

MIT licensed (code). Built by **Syed Khawaja Hassan**.
