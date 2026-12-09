"""Fixed, training-only postprocessor for the heaping of clinical RSNA age labels."""
from pathlib import Path
import math

HERE = Path(__file__).resolve().parent


def age_prior(ages, sexes):
    counts = [[.5]*241 for _ in range(2)]
    for age, sex in zip(ages, sexes, strict=True):
        assert float(age).is_integer() and 0<=age<=240 and sex in (0,1)
        counts[int(sex)][int(age)] += 1
    kernel = [math.exp(-.5*(k/18.)**2) for k in range(-72,73)]
    mass = sum(kernel)
    priors = []
    for sex in (0, 1):
        count=counts[sex]
        broad=[sum(w*count[max(0,min(240,i+j-72))] for j,w in enumerate(kernel))/mass for i in range(241)]
        priors.append([n/b for n,b in zip(count,broad)])
    return priors


def estimate(priors, value, sex):
    relative=priors[int(sex)]
    weight=[r*math.exp(-.5*((value-age)/8.)**2) for age,r in enumerate(relative)]
    total=sum(weight)
    if total==0: return max(0,min(240,round(value)))
    acc=0.
    for age,w in enumerate(weight):
        acc+=w
        if acc>=total*.5: return age
    return 240


def delta_ci(errors, baseline):
    import numpy as np
    delta = errors-baseline
    rng=np.random.default_rng(42)
    means=np.concatenate([delta[rng.integers(0,len(delta),(100,len(delta)))].mean(1) for _ in range(30)])
    low,high=np.quantile(means,[.025,.975])
    return float(delta.mean()),float(low),float(high)


def main():
    import numpy as np
    import pandas as pd
    root = HERE.parents[2]/"dataset/boneage_prepared"
    train = pd.read_csv(root/"splits/train_a_rsna.csv")
    inputs = pd.read_csv(HERE/"prediksi_acuan_224.csv.gz")
    catalog = pd.read_csv(root/"manifest.csv").set_index("case_id")
    assert len(inputs)==inputs.case_id.nunique()==5090 and set(train.case_id).isdisjoint(inputs.case_id)
    ordered = catalog.loc[inputs.case_id]
    assert np.allclose(ordered.bone_age_months,inputs.actual)
    priors=age_prior(train.bone_age_months,train.male)
    inputs["atlas_median"] = [estimate(priors, value, sex) for value,sex in zip(inputs.ensemble_equal,ordered.male)]
    inputs[["case_id","cohort","actual","ensemble_equal","atlas_median"]].to_csv(HERE/"prediksi_atlas.csv.gz",index=False)
    summary=[]
    for key,d in inputs.groupby("cohort"):
        actual=d.actual.to_numpy()
        errors=np.abs(d.atlas_median.to_numpy()-actual)
        for baseline in ("ensemble_equal","resnet50"):
            dr,low,high=delta_ci(errors,np.abs(d[baseline].to_numpy()-actual))
            summary.append(dict(cohort=key,n=len(d),mae=float(errors.mean()),reference=baseline,delta=dr,low=low,high=high))
    table=pd.DataFrame(summary)
    table.to_csv(HERE/"metrik_atlas.csv", index=False)
    print(table.to_string(index=False))


if __name__=="__main__":
    main()
