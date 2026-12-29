"""Run from repo root after extract_features.py. Use --quantum for Qiskit."""
import sys,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

def read(part,file):
    df=pd.read_csv("data/"+file)
    x=np.load("features/X_"+part+".npy")
    y=np.load("features/y_"+part+".npy").ravel()
    mapping={"Potato___Early_blight":0,"Potato___Late_blight":1,"Potato___healthy":2}
    assert len(x)==len(df) and np.array_equal(y,df.label.map(mapping).to_numpy())
    keys=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in df.image_path]
    df["key"]=keys
    if df.groupby("key").label.nunique().max()>1: raise ValueError("Conflicting labels")
    keep=~df.key.duplicated().to_numpy()
    return x[keep],y[keep],np.asarray(keys)[keep]

def sample(tr,va):
    x,y,h=tr
    v,w,g=va
    if set(h)&set(g): raise ValueError("Duplicate images across partitions. Rebuild split before extraction.")
    i,_=train_test_split(np.arange(len(y)),train_size=150,stratify=y,random_state=42)
    j,_=train_test_split(np.arange(len(w)),train_size=60,stratify=w,random_state=42)
    prep=make_pipeline(StandardScaler(),PCA(n_components=9,random_state=42),MinMaxScaler(feature_range=(-1,1)))
    return prep.fit_transform(x[i]),y[i],prep.transform(v[j]),w[j],h[i],g[j]

def run(tr,va,quantum=False):
    x,y,v,w,h,g=sample(tr,va)
    models={"RBF":SVC(C=10),"RF":RandomForestClassifier(n_estimators=200,random_state=42),"KNN":KNeighborsClassifier(7)}
    if quantum:
        from qiskit.circuit.library import ZFeatureMap,ZZFeatureMap,PauliFeatureMap
        from qiskit_machine_learning.kernels import FidelityQuantumKernel
        from qiskit_machine_learning.algorithms import QSVC
        from qiskit_algorithms.utils import algorithm_globals
        algorithm_globals.random_seed=42
        for n,f in [("Z",ZFeatureMap(9,reps=2)),("ZZ",ZZFeatureMap(9,reps=2)),("PauliX",PauliFeatureMap(9,reps=2,paulis=["X"]))]:
            models[n]=QSVC(quantum_kernel=FidelityQuantumKernel(feature_map=f))
    predictions=pd.DataFrame({"hash":g,"label":w})
    for name,model in models.items():
        p=model.fit(x,y).predict(v)
        predictions[name]=p
        print(name,accuracy_score(w,p),balanced_accuracy_score(w,p))
    return pd.DataFrame({"hash":h,"label":y}),predictions

if __name__=="__main__":
    train,pred=run(read("train","train_balanced.csv"),read("val","validation.csv"),"--quantum" in sys.argv)
    folder=Path("results/clean_comparison")
    folder.mkdir(parents=True,exist_ok=True)
    train.to_csv(folder/"training.csv",index=False)
    pred.to_csv(folder/"predictions.csv",index=False)
