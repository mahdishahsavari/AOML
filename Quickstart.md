```py

!pip install amol

from aoml import AOMLClassifier, AOMLRegressor, AOMLClusterer

clf = AOMLClassifier(path="density_matrix", basis_dim=64, lr=1e-2,
                     epochs=200, device="cuda").fit(X_train, y_train)
proba = clf.predict_proba(X_test)

reg = AOMLRegressor(path="schrodinger", basis_dim=64, device="cuda").fit(X, y)
clu = AOMLClusterer(n_clusters=3, basis_dim=32, device="cuda")
labels = clu.fit_predict(X)
```
