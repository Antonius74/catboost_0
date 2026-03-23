# CatBoost: Algoritmo di Machine Learning per Regressione

## 1. Introduzione e Teoria

### Cos'è CatBoost?
CatBoost (Categorical Boosting) è un algoritmo di machine learning avanzato che appartiene alla famiglia dei **gradient boosting**. È specializzato nell'elaborazione efficiente di dati categorici, ma funziona ottimamente anche con dati numerici come nel nostro caso.

### Come funziona il Gradient Boosting?
Immagina di voler imparare a prevedere il prezzo delle case. Invece di creare un unico modello complesso, CatBoost costruisce **molti modelli semplici** in sequenza, dove ogni modello successivo cerca di correggere gli errori del modello precedente.

**Esempio pratico:**
- Primo modello: Prevede un prezzo base per tutte le case
- Secondo modello: Analizza gli errori del primo e aggiusta le previsioni
- Terzo modello: Corregge gli errori rimanenti del secondo
- E così via per 1000 modelli (iterazioni)

La formula matematica del boosting:

$$
F(x) = F_0(x) + \eta \times f_1(x) + \eta \times f_2(x) + \cdots + \eta \times f_n(x)
$$

Dove:
- $F(x)$ è la previsione finale
- $F_0(x)$ è la previsione iniziale
- $\eta$ è il learning rate (0.1 nel nostro codice)
- $f_1(x), f_2(x), \ldots$ sono i modelli successivi

### Caratteristiche uniche di CatBoost:
- **Gestione automatica delle categorie**: Anche se nel nostro dataset non ci sono feature categoriche, CatBoost è progettato per gestirle senza bisogno di codifica one-hot
- **Riduzione overfitting**: Usa tecniche speciali per evitare di "imparare a memoria" i dati di training
- **Robustezza**: Meno sensibile alla scelta dei parametri rispetto ad altri algoritmi

## 2. Dati Utilizzati (Input/Output)

### Dataset: California Housing
Il codice utilizza il dataset **California Housing** della libreria scikit-learn, che contiene informazioni sui valori delle case in California.

### Struttura dell'Input (Features):
Il dataset ha 8 feature numeriche che descrivono le proprietà:

1. **MedInc**: Reddito mediano della zona (in decine di migliaia di dollari)
2. **HouseAge**: Età mediana delle case nella zona (anni)
3. **AveRooms**: Numero medio di stanze per abitazione
4. **AveBedrms**: Numero medio di camere da letto per abitazione
5. **Population**: Popolazione della zona
6. **AveOccup**: Numero medio di occupanti per abitazione
7. **Latitude**: Latitudine geografica
8. **Longitude**: Longitudine geografica

**Esempio di dato grezzo:**
```
MedInc: 8.3252, HouseAge: 41.0, AveRooms: 6.984, AveBedrms: 1.024, 
Population: 322.0, AveOccup: 2.555, Latitude: 37.88, Longitude: -122.23
```

### Output (Target):
- **y**: Valore mediano delle case nella zona (in centinaia di migliaia di dollari)
- Esempio: Un valore di 4.526 rappresenta $452,600

### Dimensionalità:
- Dataset completo: 20,640 osservazioni
- Training set (80%): 16,512 osservazioni
- Test set (20%): 4,128 osservazioni

## 3. Analisi del Codice

### Preprocessing e Caricamento Dati

```python
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
```

Queste importazioni caricano le librerie necessarie:
- `numpy` e `pandas` per la manipolazione dei dati
- `fetch_california_housing` per caricare il dataset predefinito

```python
housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = housing.target
```

Il dataset viene caricato e convertito in un DataFrame pandas, con le colonne nominate correttamente secondo le feature originali.

### Divisione Train-Test

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

Il dataset viene diviso in:
- **Training set (80%)**: Dati usati per addestrare il modello
- **Test set (20%)**: Dati usati per valutare le prestazioni

Il `random_state=42` garantisce che la divisione sia riproducibile.

### Identificazione Feature Categoriche

```python
categorical_features_indices = np.where(X.dtypes == 'object')[0]
```

Questa linea cerca colonne di tipo 'object' (stringhe/categorie), ma nel nostro dataset tutte le feature sono numeriche, quindi risulterà una lista vuota.

### Configurazione e Addestramento del Modello

```python
model = CatBoostRegressor(
    iterations=1000,
    learning_rate=0.1,
    depth=6,
    cat_features=categorical_features_indices,
    random_seed=42,
    verbose=False
)
```

**Parametri spiegati:**
- `iterations=1000`: Numero di modelli sequenziali da costruire
- `learning_rate=0.1`: Quanto ogni modello successivo influenza la previsione finale
- `depth=6`: Profondità massima di ogni albero decisionale
- `cat_features`: Lista delle feature categoriche (vuota nel nostro caso)
- `random_seed=42`: Per risultati riproducibili
- `verbose=False`: Disabilita l'output durante l'addestramento

```python
model.fit(X_train, y_train)
```

Il modello viene addestrato sui dati di training. CatBoost costruisce 1000 alberi sequenzialmente, ottimizzando la funzione di perdita.

### Predizione e Valutazione

```python
y_pred = model.predict(X_test)
```

Il modello addestrato viene usato per fare previsioni sul test set.

### Metriche di Valutazione

```python
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
```

**Spiegazione delle metriche:**

**MSE (Mean Squared Error)**:
$$
MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2
$$
Media dei quadrati degli errori. Penalizza maggiormente gli errori grandi.

**RMSE (Root Mean Squared Error)**:
$$
RMSE = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}
$$
Radice quadrata del MSE, nella stessa unità di misura del target.

**MAE (Mean Absolute Error)**:
$$
MAE = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|
$$
Media degli errori assoluti, meno sensibile agli outlier.

**R² Score (Coefficiente di Determinazione)**:
$$
R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}
$$
Misura quanto bene il modello spiega la variabilità dei dati rispetto alla media.

### Feature Importance

```python
feature_importance = model.get_feature_importance()
```

CatBoost calcola l'importanza di ogni feature basandosi su quanto ciascuna contribuisce a migliorare le previsioni. Le feature più importanti sono quelle che riducono maggiormente l'errore di previsione.

L'output mostrerà quali caratteristiche (come reddito mediano, posizione geografica, etc.) hanno il maggiore impatto sulla previsione del prezzo delle case.