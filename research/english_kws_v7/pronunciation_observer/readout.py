"""Fixed linear comparisons. Model inputs are encoder windows only, in their registered order."""
from itertools import combinations
import numpy as np

NAMES = ('MERO','MIRO','NERO','MEMO','VOSEN','BOSEN_S','VOZEN','BOSEN_Z')
CONTROLS = ('HEY','PARTIAL_M','PARTIAL_V','OPEN_HEY','OPEN_PLAIN')
CLASSES = NAMES + CONTROLS
PAIRS = tuple(combinations(range(4),2)) + tuple(combinations(range(4,8),2))
CONTRAST = np.array([[0,0,0,0,0],[1,0,0,0,0],[0,1,0,0,0],
                     [0,0,1,0,0],[0,0,0,0,0],[0,0,0,1,0],[0,0,0,0,1],[0,0,0,1,1]])
# Six global windows; four M-family and five V-family windows follow.
POSITION = (7,6,8,10,12)


def coefficients():
    # Scale fixed normalized vectors so each source term contributes its indicated mass.
    whole = np.ones(15)
    whole[:6] = 2
    def expanded(v):
        return (np.array([.30,.45,.25])[:,None] * (v/v.sum())[None,:]).ravel()
    out = [expanded(whole)]
    for a,b in PAIRS:
        slots = np.zeros(15)
        for k in np.flatnonzero(CONTRAST[a] != CONTRAST[b]):
            slots[POSITION[k]] = 1
        out.append(.75 * expanded(slots) + .25 * expanded(whole))
    return np.stack(out)


def load_model(path):
    with np.load(path, allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def final_scores(global_scores, pair_scores, mix):
    # Each candidate must win all family comparisons, and its family must beat the alternatives.
    strength = np.full(8, np.inf)
    for i,(a,b) in enumerate(PAIRS):
        signed = mix*pair_scores[i]+(1-mix)*(global_scores[b]-global_scores[a])
        strength[a] = min(strength[a], -signed)
        strength[b] = min(strength[b], signed)
    family = int(np.argmax([max(global_scores[:4]), max(global_scores[4:8]),
                            max(global_scores[8:])]))
    if family==2:
        return -1, 0.0
    start=4*family
    best=start+int(np.argmax(strength[start:start+4]))
    return best,float(strength[best])


def predict(model,features):
    flat = np.asarray(features,dtype='d').reshape(-1)
    scores = flat@model['weights']+model['bias']
    k,margin = final_scores(scores[:len(CLASSES)], scores[len(CLASSES):],float(model['mix']))
    if k < 0:
        return {'prediction':'OTHER','reason':'open_or_partial'}
    if margin <= model['thresholds'][k]:
        return {'prediction':'OTHER','raw':NAMES[k],'margin':margin,'reason':'insufficient_competition_margin'}
    return {'prediction':NAMES[k],'raw':NAMES[k],'margin':margin,'reason':'accepted'}
