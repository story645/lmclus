from lmclus.lmclus import LMCLUS
from lmclus.gendata import sim3clust

#seed = (682308277, 149388728, 402002436)
D = sim3clust()
C, labelmap = LMCLUS(D, 2, 3, .1, debug=True)
print C
print labelmap

D2 = sim3clust(seed=seed)
C2, l2 = LMCLUS(D, 2, 3, .1, debug=True)

assert D2==D
assert C==C2
assert labelmap==l2