from data.dependencies.tsdm.datasets.ushcn_debrouwer2019 import USHCN_DeBrouwer2019
ds = USHCN_DeBrouwer2019()
_ = ds.dataset
print("USHCN ready:", _.shape)
