import pandas as pd
import numpy as np
import sklearn.metrics as skm  # similarity metrics
import scipy.spatial.distance as sc  # distance metrics

#%% Import data
file_path = 'Test de películas (anónimo)(1-12).xlsx'
data = pd.read_excel(file_path, index_col=0)

#%% Select columns

def select_columns(x):
    csel = np.arange(9, 246, 3)
    users1 = list(x.iloc[:, 6])
    cnames1 = list(x.columns.values[csel])
    x = x[cnames1]
    x.index = users1
    return x

# --- MATRIZ ORIGINAL (con NaN) Y BINARIZADA ---
datan_raw = select_columns(data)  # matriz original con calificaciones y NaN  # <--

#%% Average rating of the movies (usar datos originales)
movie_prom = datan_raw.mean(axis=0)
user_prom = datan_raw.mean(axis=1)

#%% Change the stars to like or dislike (sin perder "no vistas")
cnames = list(datan_raw.columns.values)
fnames = np.array(datan_raw.index)

seen_mask = datan_raw.notna()  # True si el usuario calificó (sí vio)  # <--

datan = (datan_raw > 3).astype(int)  # 1 = like (>3), 0 = lo demás (pero usamos seen_mask)  # <--

#%% Calculate similarity indices in users by sklearn (con binaria)
cf_m = skm.confusion_matrix(datan.iloc[0, :], datan.iloc[1, :])
sim_simple = skm.accuracy_score(datan.iloc[0, :], datan.iloc[1, :])
print('Simple : %0.4f' % sim_simple)

# Nota: jaccard_score para binario
sim_jac = skm.jaccard_score(datan.iloc[0, :], datan.iloc[1, :])
print('Jaccard: %0.4f' % sim_jac)

#%% Calculation of distances by scipy (sobre binaria)
d1 = sc.euclidean(datan.iloc[0, :], datan.iloc[5, :])
print('euclidean : %0.4f' % d1)
d2 = sc.canberra(datan.iloc[0, :], datan.iloc[5, :])
print('canberra: %0.4f' % d2)

#%% Calculate all possible combinations by scipy
D1 = sc.pdist(datan, 'matching')
D1 = sc.squareform(D1)

D2 = sc.pdist(datan, 'jaccard')
D2 = sc.squareform(D2)

#%% Select a user and determine the other most similar user
user = 1
D_user = D1[user]
D_user_sort = np.sort(D_user)
indx_user = np.argsort(D_user)

#%% Recommendation version 1. The most similar user
User = datan.loc[fnames[user]]
User_sim = datan.loc[fnames[indx_user[1]]]

unseen = ~seen_mask.loc[fnames[user]]  # SOLO no vistas del usuario objetivo  # <--

indx_recomen = (User_sim == 1) & (unseen)  # filtro limpio  # <--
recomend1 = list(User.index[indx_recomen])
print('
Movie list recommended (v1):
')
print(recomend1)

#%% Recommendation version 2. The k most similar users
k = 5
User = datan.loc[fnames[user]]
User_sim = np.mean(datan.loc[fnames[indx_user[1:k+1]]], axis=0)
User_sim = (User_sim > 0.5).astype(int)

indx_recomen = (User_sim == 1) & (unseen)  # SOLO no vistas  # <--
recomend2 = list(User.index[indx_recomen])
print('
Movie list recommended (v2):
')
print(recomend2)

#%% SIMILARITY WITH MULTISTATE VARIABLES
# Para multivalor, usamos otra copia y permitimos NaN -> 0 solo en esta sección

datan_ms = select_columns(data)
datan_ms = datan_ms.fillna(0)  # Solo para esta parte multivalor

cf_m = skm.confusion_matrix(datan_ms.iloc[0, :], datan_ms.iloc[1, :])
sim_simple = skm.accuracy_score(datan_ms.iloc[0, :], datan_ms.iloc[1, :])
print('Simple (multistate): %0.4f' % sim_simple)

sim_jac_w = skm.jaccard_score(datan_ms.iloc[0, :], datan_ms.iloc[1, :], average='weighted')
print('Jaccard (multistate, weighted): %0.4f' % sim_jac_w)

#%% GENERATION OF AUXILIARY VARIABLES
# Ejemplo de dummies por columna
cnames_ms = list(datan_ms.columns.values)
dummy1 = pd.get_dummies(datan_ms[cnames_ms[1]])

datan_dummy = pd.get_dummies(datan_ms[cnames_ms[0]], prefix=cnames_ms[0])
for col in cnames_ms[1:]:
    tmp = pd.get_dummies(datan_ms[col], prefix=col)
    datan_dummy = datan_dummy.join(tmp)

del tmp

#%% DISTANCES WITH QUANTITATIVE VARIABLES
# Otra copia para tratar las calificaciones como cuantitativas

datan_q = select_columns(data)
datan_q = datan_q.fillna(0)

Dq1 = sc.pdist(datan_q, 'euclidean')
Dq1 = sc.squareform(Dq1)

Dq2 = sc.pdist(datan_q, 'cosine')
Dq2 = sc.squareform(Dq2)

Dq3 = sc.pdist(datan_q, 'correlation')
Dq3 = sc.squareform(Dq3)
