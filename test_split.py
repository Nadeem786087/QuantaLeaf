"""Synthetic smoke test only."""
from compare_clean import np,run,sample
rng=np.random.default_rng(7)
def mock(n,offset):
    return rng.normal(size=(n,16)),np.arange(n)%3,np.arange(n)+offset
a,b=mock(300,0),mock(120,300)
train,pred=run(a,b)
assert len(train)==150 and len(pred)==60 and not set(train.hash)&set(pred.hash)
assert np.array_equal(sample(a,b)[0],sample(a,(b[0]*100,b[1],b[2]))[0])
try: sample(a,a)
except ValueError: pass
else: raise AssertionError("Overlap accepted")
print("Synthetic smoke test passed")
