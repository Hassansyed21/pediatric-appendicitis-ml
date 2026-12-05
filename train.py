"""Pediatric appendicitis risk model (Regensburg Pediatric Appendicitis Dataset, 782 children).

Two transparent logistic-regression models, built only from information a clinician has
BEFORE the diagnosis is known:
  * "Bedside": history, examination and blood/urine tests (usable before imaging)
  * "With ultrasound": the above plus three ultrasound findings
Outcome-related fields (management, severity, length of stay, presumptive diagnosis) and the
derived scores (Alvarado, PAS) are never used as inputs. The scores are used only as baselines.

Evaluation: 5 x repeated stratified 5-fold cross-validation, with all preprocessing fitted
inside each training fold. Outputs metrics.json and web/model.json.

Usage: python train.py data/app_data.xlsx
"""
import json, sys, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

SEED = 7
path = sys.argv[1] if len(sys.argv) > 1 else "data/app_data.xlsx"
raw = pd.read_excel(path, "All cases")
raw = raw[raw["Diagnosis"].notna()].reset_index(drop=True)
y = (raw["Diagnosis"] == "appendicitis").astype(int).values

yn = lambda s: s.map({"yes": 1.0, "no": 0.0})
plus = lambda s: s.map({"no": 0.0, "+": 1.0, "++": 2.0, "+++": 3.0})

def build(df):
    """Encode raw columns into model inputs. NaN = not recorded."""
    X = pd.DataFrame(index=df.index)
    X["age"] = df["Age"]
    X["male"] = (df["Sex"] == "male").astype(float).where(df["Sex"].notna())
    X["temperature"] = df["Body_Temperature"].clip(35, 41.5)
    for c, n in [("Migratory_Pain", "migratory_pain"), ("Lower_Right_Abd_Pain", "rlq_pain"),
                 ("Contralateral_Rebound_Tenderness", "contralateral_rebound"), ("Coughing_Pain", "cough_hop_pain"),
                 ("Nausea", "nausea"), ("Loss_of_Appetite", "anorexia"), ("Dysuria", "dysuria"),
                 ("Psoas_Sign", "psoas_sign"), ("Ipsilateral_Rebound_Tenderness", "ipsilateral_rebound")]:
        X[n] = yn(df[c])
    X["peritonitis"] = df["Peritonitis"].map({"no": 0.0, "local": 1.0, "generalized": 2.0})
    X["diarrhea"] = df["Stool"].str.contains("diarrhea").astype(float).where(df["Stool"].notna())
    X["constipation"] = df["Stool"].str.contains("constipation").astype(float).where(df["Stool"].notna())
    X["wbc"] = df["WBC_Count"]
    X["neutrophil_pct"] = df["Neutrophil_Percentage"]
    X["log_crp"] = np.log1p(df["CRP"])
    X["urine_ketones"] = plus(df["Ketones_in_Urine"])
    X["urine_wbc"] = plus(df["WBC_in_Urine"])
    # ultrasound
    X["us_appendix_seen"] = yn(df["Appendix_on_US"])
    d = df["Appendix_Diameter"]
    X["us_diameter_over_6mm"] = np.where(X["us_appendix_seen"] == 1, (d - 6).fillna(0), 0.0)
    X["us_free_fluid"] = yn(df["Free_Fluids"])
    return X

X_all = build(raw)
US = ["us_appendix_seen", "us_diameter_over_6mm", "us_free_fluid"]
FEATS = {"bedside": [c for c in X_all.columns if c not in US], "ultrasound": list(X_all.columns)}

class Prep:
    """Median/mode imputation + missing indicators + standardisation, fitted on training data only."""
    def fit(self, X):
        self.cols = list(X.columns)
        self.fill = X.median()
        self.miss = [c for c in self.cols if X[c].isna().mean() > 0.04]
        Z = self._raw(X)
        self.mu, self.sd = Z.mean(), Z.std().replace(0, 1)
        return self
    def _raw(self, X):
        Z = X[self.cols].fillna(self.fill)
        for c in self.miss:
            Z[c + "_missing"] = X[c].isna().astype(float)
        return Z
    def transform(self, X):
        return ((self._raw(X) - self.mu) / self.sd).values
    def names(self):
        return self.cols + [c + "_missing" for c in self.miss]

def lr():
    return LogisticRegression(C=0.3, max_iter=5000)

def evaluate(feats):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    auc_lr, auc_gb, brier, oof = [], [], [], np.zeros(len(y))
    for k, (tr, te) in enumerate(cv.split(X_all, y)):
        Xtr, Xte = X_all.iloc[tr][feats], X_all.iloc[te][feats]
        p = Prep().fit(Xtr)
        m = lr().fit(p.transform(Xtr), y[tr])
        pr = m.predict_proba(p.transform(Xte))[:, 1]
        auc_lr.append(roc_auc_score(y[te], pr)); brier.append(brier_score_loss(y[te], pr))
        if k < 5: oof[te] = pr  # first repeat gives one out-of-fold prediction per child
        g = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED).fit(Xtr, y[tr])
        auc_gb.append(roc_auc_score(y[te], g.predict_proba(Xte)[:, 1]))
    return dict(auc=float(np.mean(auc_lr)), auc_sd=float(np.std(auc_lr)), brier=float(np.mean(brier)),
                gbm_auc=float(np.mean(auc_gb))), oof

def op_point(yt, p, t):
    pos = p >= t
    return dict(threshold=t, sensitivity=float((pos & (yt == 1)).sum() / (yt == 1).sum()),
                specificity=float((~pos & (yt == 0)).sum() / (yt == 0).sum()),
                ppv=float((pos & (yt == 1)).sum() / max(pos.sum(), 1)), npv=float((~pos & (yt == 0)).sum() / max((~pos).sum(), 1)))

metrics = {"n": int(len(y)), "appendicitis": int(y.sum()), "models": {}}
oofs = {}
for name, feats in FEATS.items():
    m, oof = evaluate(feats); oofs[name] = oof
    m["low_risk"] = op_point(y, oof, 0.2); m["high_risk"] = op_point(y, oof, 0.8)
    metrics["models"][name] = m
for s, col in [("pas", "Paedriatic_Appendicitis_Score"), ("alvarado", "Alvarado_Score")]:
    ok = raw[col].notna().values
    metrics[s] = dict(auc=float(roc_auc_score(y[ok], raw[col][ok])), n=int(ok.sum()),
                      bedside_auc_same_children=float(roc_auc_score(y[ok], oofs["bedside"][ok])),
                      ultrasound_auc_same_children=float(roc_auc_score(y[ok], oofs["ultrasound"][ok])))
print(json.dumps(metrics, indent=2))
json.dump(metrics, open("metrics.json", "w"), indent=2)

# final models on all data, exported for the browser
os.makedirs("web", exist_ok=True)
out = {}
for name, feats in FEATS.items():
    X = X_all[feats]; p = Prep().fit(X); m = lr().fit(p.transform(X), y)
    out[name] = dict(features=feats, fill=p.fill.round(6).to_dict(), missing=p.miss, names=p.names(),
                     mu=p.mu.round(6).tolist(), sd=p.sd.round(6).tolist(),
                     coef=m.coef_[0].round(6).tolist(), intercept=float(m.intercept_[0]))
json.dump(out, open("web/model.json", "w"), indent=1)
json.dump(metrics, open("web/metrics.json", "w"), indent=1)
print("saved web/model.json")
