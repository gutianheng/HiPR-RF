"""S3R train-set distances and the author's two-stage open-set decisions."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler


def distances(x, center, inverse):
    centered = x.astype(np.float64) - center
    squared = np.einsum("ij,ij->i", centered @ inverse, centered)
    # A covariance pseudoinverse can produce negative roundoff around zero.
    return np.sqrt(np.maximum(0., squared))


def fit_geometry(x, labels, outlier_check):
    centers, inverses, thresholds = [], [], []
    for label in range(20):
        cls = x[labels == label]
        if len(cls) < 2:
            raise ValueError(f"Too few Known Train samples for class {label}")
        center = cls.mean(axis=0)
        inverse = np.linalg.pinv(np.cov(cls, rowvar=False, bias=True))
        thresholds.append(outlier_check(distances(cls,center,inverse)))
        centers.append(center)
        inverses.append(inverse)
    return dict(centers=np.stack(centers),inverses=np.stack(inverses),theta=np.array(thresholds))


def classify(x, geometry):
    scores = np.column_stack([t - distances(x,c,p) for t,c,p in
                              zip(geometry["theta"],geometry["centers"],geometry["inverses"],strict=True)])
    return scores.argmax(1),scores.max(1)


def rejected_clusters(features, all_labels, rejected, known_thresholds, outlier_check):
    # Select the number of clusters using only the stage-one rejected features.
    x = features[rejected]
    if len(x) == 0:
        return dict(rejected=0, clusters=0), np.empty(0,dtype=np.int32)
    if len(x) < 3:
        return dict(rejected=len(x), clusters=None, reason="too few rows for the native test"), None
    center = x.mean(0)
    precision = np.linalg.pinv(np.cov(x,rowvar=False,bias=True))
    threshold = outlier_check(distances(x,center,precision))
    trials = []
    if threshold <= np.max(known_thresholds):
        groups = np.zeros(len(x),dtype=int)
    else:
        scaled = MinMaxScaler().fit_transform(x)
        best, groups = np.inf, None
        for k in range(2,min(15,len(x))):
            assignment = KMeans(n_clusters=k,init="k-means++",random_state=51,n_init=10).fit_predict(scaled)
            if np.unique(assignment).size != k:
                continue
            db = davies_bouldin_score(scaled,assignment)
            trials.append(dict(k=k,db=float(db),silhouette=float(silhouette_score(scaled,assignment))))
            if db < best:
                best, groups = db, assignment.copy()
        if groups is None:
            return dict(rejected=len(x),clusters=None,reason="no distinct clustering candidate"), None
    # Truth is used only after model and assignments have been fixed.
    k = int(groups.max()+1)
    actual = all_labels[rejected]
    if k == 1:
        hits = (actual>=20).sum()
        return dict(rejected=len(x),clusters=1,unknown_acc=float(hits/(all_labels>=20).sum()),
                    unknown_precision=float(hits/len(x)),theta_u1=float(threshold)), groups
    matrix = np.zeros((k,25),dtype=int)
    np.add.at(matrix,(groups,actual),1)
    unknown = matrix[:,20:]
    hits = np.zeros(5)
    for j in range(5):
        i = unknown[:,j].argmax()
        if unknown[i,j] >= .5*unknown[i].sum():
            hits[j] = unknown[i,j]
    counts = np.bincount(all_labels,minlength=25)[20:]
    acc = hits/counts
    return dict(rejected=len(x),clusters=k,theta_u1=float(threshold), candidates=trials,
                unknown_confusion=unknown.tolist(),unknown_accuracy_by_class=acc.tolist(),
                unknown_acc=float(acc.mean()),unknown_precision=float(hits.sum()/len(x))), groups
