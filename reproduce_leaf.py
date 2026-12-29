"""A fixed, small-sample reanalysis of PlantVillage. No clinical or field validation."""
import hashlib,json,random,urllib.request as url,urllib.parse as parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import models,transforms
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from qiskit.circuit.library import ZFeatureMap,ZZFeatureMap,PauliFeatureMap
from qiskit.quantum_info import Statevector

rev='7f7ecc7e1eaca78107e3affe7cb5abd9427e139a'
def manifest(balanced=False,tree=None):
    if tree is None:tree=json.load(url.urlopen('https://api.github.com/repos/spMohanty/PlantVillage-Dataset/git/trees/'+rev+'?recursive=1'))['tree']
    rng=random.Random(42)
    rows=[]
    for label,n,m,total in [('Early_blight',70,28,1000),('Late_blight',70,28,1000),('healthy',10,4,152)]:
        pool=sorted([o for o in tree if o['path'].startswith('raw/color/Potato___'+label+'/') and o['path'].lower().endswith('.jpg')],key=lambda o:o['path'])
        assert len(pool)==total
        rng.shuffle(pool)
        rows.extend((o,label,'train' if i<n else 'test') for i,o in enumerate(pool[:n+m]))
    if balanced:
        seen={o['sha'] for o,_,_ in rows}
        extra=sorted([o for o in tree if o['path'].startswith('raw/color/Potato___healthy/') and o['path'].lower().endswith('.jpg') and o['sha'] not in seen],key=lambda o:o['path'])
        random.Random(43).shuffle(extra)
        rows=[row for row in rows if row[1]=='healthy']+[row for label in ('Early_blight','Late_blight') for part,n in [('train',50),('test',20)] for row in [r for r in rows if r[1]==label and r[2]==part][:n]]
        rows.extend((o,'healthy','train' if i<40 else 'test') for i,o in enumerate(extra[:56]))
    return rows
def load(row):
    o,label,split=row
    f=Path('images')/o['sha']
    if not f.exists():
        f.write_bytes(url.urlopen('https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/'+rev+'/'+parse.quote(o['path']),timeout=60).read())
    b=f.read_bytes()
    assert hashlib.sha1(('blob %d\0'%len(b)).encode()+b).hexdigest()==o['sha']
    return Image.open(f).convert('RGB')
def run(rows,weights,output='leaf_results.json'):
    Path('images').mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool: images=list(pool.map(load,rows))
    assert len(set(hashlib.sha256(im.tobytes()).digest() for im in images))==len(images)==210
    y=np.array([row[1] for row in rows])
    tr=np.array([row[2]=='train' for row in rows])
    assert tr.sum()==150
    tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    torch.manual_seed(42)
    torch.set_num_threads(3)
    net=models.resnet50(weights=None)
    net.load_state_dict(weights)
    net.fc=torch.nn.Identity()
    net.eval()
    with torch.inference_mode():
        x=torch.cat([net(torch.stack([tf(im) for im in images[i:i+12]])) for i in range(0,len(images),12)]).numpy()
    prep=make_pipeline(StandardScaler(),PCA(n_components=9,svd_solver='full'),MinMaxScaler(feature_range=(-1,1)))
    a=prep.fit_transform(x[tr])
    b=prep.transform(x[~tr])
    records=[]
    for o,label,split in rows:records.append(dict(blob=o['sha'],label=label,split=split))
    results={}
    def score(name,p):
        results[name]=dict(correct=int(sum(p==y[~tr])),accuracy=accuracy_score(y[~tr],p),balanced_accuracy=balanced_accuracy_score(y[~tr],p),confusion=confusion_matrix(y[~tr],p).tolist())
        for j,v in zip(np.where(~tr)[0],p):records[j][name]=str(v)
        print(name,results[name],flush=True)
    for name,model in [('RBF',SVC(C=10)),('RF',RandomForestClassifier(n_estimators=200,random_state=42)),('KNN',KNeighborsClassifier(7))]:
        score(name,model.fit(a,y[tr]).predict(b))
    for name,circuit in [('Z',ZFeatureMap(9,reps=2)),('ZZ',ZZFeatureMap(9,reps=2)),('PauliX',PauliFeatureMap(9,paulis=['X'],reps=2))]:
        # Exact fidelity kernels, with no sampling noise.
        states=np.stack([Statevector.from_instruction(circuit.assign_parameters(v)).data for v in np.vstack([a,b])])
        kernel=np.abs(states@states[:len(a)].conj().T)**2
        assert np.allclose(np.diag(kernel),1)
        score(name,SVC(kernel='precomputed').fit(kernel[:len(a)],y[tr]).predict(kernel[len(a):]))
    Path(output).write_text(json.dumps(dict(source=rev,labels=np.unique(y).tolist(),scores=results,records=records),indent=2))
if __name__=='__main__':
    weights=models.ResNet50_Weights.IMAGENET1K_V2.get_state_dict(progress=True,check_hash=True)
    run(manifest(),weights)
    run(manifest(True),weights,'balanced_results.json')
