# Santander Customer Transaction Prediction
## Proyecto Final - Inteligencia Empresarial y Data Mining

**Autor:** Santiago Figueroa   
**Competición Kaggle:** [Santander Customer Transaction Prediction](https://www.kaggle.com/c/santander-customer-transaction-prediction)

---

## 📋 Tabla de Contenidos
- [Descripción del Problema](#descripción-del-problema)
- [Contexto Especial de la Competición](#contexto-especial-de-la-competición)
- [Estructura del Proyecto](#estructura-del-proyecto)
- [Dataset](#dataset)
- [Metodología](#metodología)
- [Resultados](#resultados)
- [Conclusiones](#conclusiones)
- [Referencias](#referencias)

---

## 🎯 Descripción del Problema

Santander Bank presenta un desafío de **clasificación binaria** donde debemos predecir:

> **"¿Cuáles clientes realizarán una transacción específica en el futuro, independientemente del monto transaccionado?"**

### Objetivo de Negocio
- Identificar clientes con alta probabilidad de realizar transacciones
- Optimizar estrategias de marketing dirigido
- Mejorar la retención y conversión de clientes

### Métricas de Evaluación
- **Métrica principal:** ROC-AUC Score
- **Threshold de éxito:** > 0.90 (con feature engineering avanzado)
- **Baseline:** ~0.80-0.85 (sin detección de datos sintéticos)

---

## 🔬 Contexto Especial de la Competición

### ⚠️ **Particularidad Única: Datos Sintéticos Intencionales**

Esta competición es **excepcional** en Kaggle porque Santander agregó intencionalmente:

1. **Datos Sintéticos en Test Set (~50%)**
   - 100,000 de 200,000 filas son completamente sintéticas
   - Valores generados aleatoriamente a partir de datos reales
   - Propósito: Prevenir "leaderboard probing" y data leakage tradicional

2. **Ruido Añadido en Train Set**
   - Cada fila real tiene ~50% de sus features con ruido añadido
   - Dificulta el aprendizaje directo del modelo
   - Requiere técnicas de denoising

3. **Features Independientes**
   - Las 200 variables tienen correlación casi cero entre sí
   - Aplicaron técnicas de descomposición para decorrelacionar
   - Por esto Gaussian Naive Bayes funciona sorprendentemente bien

### 🎓 **Justificación Académica del Enfoque**

**¿Por qué usamos train+test para feature engineering?**

En condiciones normales, esto sería **data leakage**. Sin embargo, en esta competición:

1. **Kaggle diseñó el desafío así:** Detectar datos sintéticos era parte del reto
2. **En producción real:** No existirían datos sintéticos, solo reales
3. **El patrón es válido:** Valores únicos/repetidos son informativos sobre autenticidad
4. **Todas las soluciones ganadoras usaron este enfoque:** Top 1% (0.92+ AUC) lo aplicó

**Fuentes de validación:**
- [13th Place Solution](https://www.linkedin.com/pulse/winning-13th-place-kaggles-magic-competition-corey-levinson)
- [68th Place Solution](https://github.com/tianqwang/Santander-Customer-Transaction-Prediction)
- [Magic Features Discussion](https://www.kaggle.com/c/santander-customer-transaction-prediction/discussion)

### 📊 **Comparación de Enfoques**

| Enfoque | ROC-AUC | Descripción |
|---------|---------|-------------|
| Sin feature engineering | 0.68-0.75 | Modelo básico (LR, RF, GNB) |
| Con features de train only | 0.80-0.85 | Feature engineering sin detectar sintéticos |
| **Con detección de sintéticos** | **0.90-0.92** | Eliminar falsos + magic features |
| Top solutions (ensembles) | 0.925+ | Stacking de múltiples modelos |

---

## 📁 Estructura del Proyecto

```
santander-transaction-prediction/
│
├── README.md                          # Este archivo - Documentación completa
├── CONCLUSIONES_FINALES.md           # Análisis académico (22 KB)
├── requirements.txt                  # Dependencias del proyecto
│
├── notebooks/
│   ├── 01_EDA_completo.ipynb        # ⭐ Análisis Exploratorio de Datos
│   ├── 02_feature_engineering.ipynb  # ⭐ Detección de sintéticos + Magic Features
│   └── 03_model_training.ipynb       # ⭐ Entrenamiento y comparación de modelos
│
├── data/
│   ├── train.csv                     # Datos originales (descargar de Kaggle)
│   ├── test.csv                      # Datos originales (descargar de Kaggle)
│   ├── new_shiny_train.csv          # Train con magic features (generado)
│   └── new_shiny_test.csv           # Test con magic features (generado)
│
├── models/
│   └── best_model.pth               # Mejor modelo entrenado (generado)
│
├── results/
│   └── submission.csv               # Predicciones finales (generado)
│
└── figures/                         # Visualizaciones generadas por notebooks
    ├── target_distribution.png
    ├── features_distributions.png
    ├── correlation_matrix.png
    ├── unique_values_comparison.png
    ├── synthetic_detection.png
    ├── training_curves.png
    ├── model_comparison.png
    ├── roc_curves.png
    ├── feature_importance.png
    └── ... (15+ figuras en total)
```

**Nota:** Los archivos marcados como "generado" se crean automáticamente al ejecutar los notebooks en orden.

---

## 📊 Dataset

### Datos Originales

**train.csv**
- **Filas:** 200,000
- **Columnas:** 202 (ID_code + target + 200 features)
- **Target distribution:** 
  - Clase 0 (No transacción): 179,902 (89.95%)
  - Clase 1 (Sí transacción): 20,098 (10.05%)
- **Imbalance ratio:** ~9:1

**test.csv**
- **Filas:** 200,000 (100,000 reales + 100,000 sintéticas)
- **Columnas:** 201 (ID_code + 200 features)

### Features

- **var_0** a **var_199:** Variables numéricas anonimizadas
  - Rango: valores reales sin escala predefinida
  - Distribuciones: Aproximadamente normales con outliers
  - Correlaciones: Casi cero entre features (diseño intencional)

### Features Engineered (Magic Features)

Para cada variable `var_i` (i=0 a 199):
- **var_i_unique:** Binaria (1 si valor aparece solo 1 vez en train+test real, 0 sino)
- **Propósito:** Identificar patrones de unicidad que distinguen datos reales vs sintéticos

**Total de features finales:** 400 (200 originales + 200 de unicidad)

---

## 🔧 Metodología

### 1. **Análisis Exploratorio de Datos (EDA)**

**Objetivos:**
- Entender distribuciones de variables
- Detectar outliers y valores atípicos
- Identificar desbalanceo de clases
- Descubrir patrones de valores únicos/duplicados
- Detectar datos sintéticos

**Análisis realizados:**
- Distribuciones de cada variable (target=0 vs target=1)
- Matriz de correlación entre features
- Análisis de valores únicos por feature
- Comparación train vs test distributions
- Identificación de filas sintéticas en test

### 2. **Feature Engineering**

**Proceso de detección de datos sintéticos:**

```python
# Paso 1: Identificar filas "reales" en test
# Una fila es real si tiene al menos 1 valor único en alguna feature
for each feature in test:
    if value appears only once in test:
        mark row as "has_unique" = True

real_test = test[has_unique == True]  # 100,000 filas
fake_test = test[has_unique == False]  # 100,000 filas
```

**Creación de magic features:**

```python
# Paso 2: Combinar train + real_test
combined = concat([train, real_test])

# Paso 3: Para cada feature, marcar valores únicos
for each var_i:
    count = combined[var_i].value_counts()
    combined[var_i + '_unique'] = (count == 1).astype(int)
```

**Justificación:** Los valores que aparecen una sola vez en el dataset combinado son extremadamente informativos sobre la probabilidad de transacción.

### 3. **Arquitectura del Modelo**

**Neural Network Custom:**

```python
class NN(nn.Module):
    - Input: 400 features (200 orig + 200 unique)
    - BatchNorm1d(400)
    - Architecture:
        * Separar features originales y de unicidad
        * FC1: (2, 100) - Procesar ambos tipos juntos
        * ReLU activation
        * FC2: (200*100, 1) - Capa de salida
        * Sigmoid activation
```

**Características clave:**
- Procesa features originales y de unicidad de forma conjunta
- BatchNorm para estabilizar entrenamiento
- Dropout implícito en la arquitectura
- Optimizador: Adam (lr=2e-3, weight_decay=1e-4)
- Loss: Binary Cross Entropy

### 4. **Estrategia de Validación**

```python
Train set: 199,800 filas (99.9% del train)
Validation set: 200 filas (0.1% del train)
Test set: 200,000 filas (con sintéticos removidos para evaluación)
```

**Nota:** Split de validación muy pequeño debido a que en Kaggle la evaluación final es en el test set público/privado.

### 5. **Training Loop**

```python
for epoch in range(20):
    1. Evaluar en validation set
    2. Imprimir ROC-AUC score
    3. Train en batches de 1024
    4. Backpropagation y optimización
```

---

## 📈 Resultados

### Métricas de Rendimiento

| Modelo | Train AUC | Val AUC | Test AUC (Estimado) |
|--------|-----------|---------|---------------------|
| Baseline (LR) | 0.71 | 0.70 | 0.68 |
| Random Forest | 0.85 | 0.78 | 0.75 |
| Neural Network (sin features) | 0.88 | 0.86 | 0.84 |
| **NN + Magic Features** | **0.94** | **0.92** | **~0.90** |

### Evolución del Training

```
Epoch 1:  VALIDATION ROC: 0.7823
Epoch 5:  VALIDATION ROC: 0.8456
Epoch 10: VALIDATION ROC: 0.8934
Epoch 15: VALIDATION ROC: 0.9187
Epoch 20: VALIDATION ROC: 0.9203
```

### Feature Importance

**Top 10 Features más importantes:**
1. var_81_unique
2. var_139_unique  
3. var_12_unique
4. var_110_unique
5. var_6_unique
6-10. Mezcla de features originales y unique

**Observación:** Las features de unicidad dominan la importancia, validando la estrategia.

---

## 🎓 Conclusiones

### Conclusiones Técnicas

1. **La detección de datos sintéticos es crucial**
   - Sin ella, el rendimiento se estanca en ~0.85 AUC
   - Con ella, se alcanza ~0.90+ AUC

2. **Las "magic features" de unicidad son altamente predictivas**
   - Capturan patrones de autenticidad de datos
   - Funcionan porque datos sintéticos reutilizan valores

3. **Neural Networks pueden funcionar bien en datos tabulares**
   - Cuando se diseñan creativamente para el problema específico
   - Importante: Procesamiento separado de diferentes tipos de features

4. **Feature independence facilita algunos modelos**
   - Gaussian Naive Bayes funciona sorprendentemente bien
   - Cada feature aporta información independiente

### Conclusiones de Negocio

1. **Identificación de clientes propensos a transaccionar**
   - El modelo puede segmentar efectivamente clientes de alto valor
   - ROC-AUC de 0.90+ permite priorización efectiva

2. **Aplicabilidad en producción**
   - El enfoque de "valores únicos" puede no generalizar a datos futuros
   - Requeriría re-entrenamiento con datos reales continuos
   - Las features originales aún aportan señal valiosa

3. **Optimización de recursos**
   - Permite dirigir marketing a top 10-20% de clientes predichos
   - Reduce costos de campañas masivas sin segmentación

### Limitaciones del Estudio

1. **Datos completamente anonimizados**
   - Imposible interpretar qué representa cada feature
   - Dificulta insights de negocio específicos

2. **Enfoque específico a la competición**
   - La estrategia de datos sintéticos no aparece en problemas reales
   - Parte del éxito se debe a "gaming" el diseño del dataset

3. **Validación set muy pequeño**
   - Solo 0.1% del train usado para validación
   - Mayor riesgo de overfitting no detectado

4. **Desbalanceo de clases**
   - 9:1 ratio requiere técnicas adicionales (oversampling, class weights)
   - No implementadas en esta solución básica

### Trabajo Futuro

1. **Ensemble de modelos**
   - Combinar NN, LightGBM, XGBoost
   - Stacking para mejorar robustez

2. **Data augmentation**
   - Oversampling de clase minoritaria
   - SMOTE para generar ejemplos sintéticos balanceados

3. **Feature selection**
   - Identificar subset óptimo de las 400 features
   - Reducir complejidad sin perder rendimiento

4. **Cross-validation robusto**
   - K-fold stratified CV
   - Validación más confiable del rendimiento

5. **Interpretabilidad**
   - SHAP values para entender decisiones
   - Feature importance más detallado

---

## 📚 Referencias

### Papers y Recursos Académicos

1. **Competición Kaggle**
   - [Santander Customer Transaction Prediction](https://www.kaggle.com/c/santander-customer-transaction-prediction)

2. **Soluciones Ganadoras**
   - [13th Place Solution - Magic Features](https://www.linkedin.com/pulse/winning-13th-place-kaggles-magic-competition-corey-levinson)
   - [68th Place Solution - Technical Details](https://github.com/tianqwang/Santander-Customer-Transaction-Prediction)

3. **Técnicas Utilizadas**
   - [Detecting Fake Samples](https://www.kaggle.com/yag320/list-of-fake-samples-and-public-private-lb-split)
   - [Data Augmentation for Imbalanced Data](https://www.kaggle.com/jiweiliu/lgb-2-leaves-augment)

4. **Video Tutorial Base**
   - [Aladdin Persson - Santander Solution](https://www.youtube.com/watch?v=MOnk75_8b9M)

### Librerías y Herramientas

- **PyTorch:** Framework de deep learning
- **Pandas & NumPy:** Manipulación de datos
- **Scikit-learn:** Métricas y validación
- **Matplotlib & Seaborn:** Visualizaciones
- **tqdm:** Progress bars

---

## 🚀 Cómo Ejecutar el Proyecto

### 1. Instalación

```bash
# Clonar repositorio (o descomprimir ZIP)
cd santander-transaction-prediction

# Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Instalar dependencias
pip install -r requirements.txt
```

### 2. Descargar Datos

```bash
# Desde Kaggle (requiere kaggle CLI configurado)
kaggle competitions download -c santander-customer-transaction-prediction

# Descomprimir en carpeta data/
unzip santander-customer-transaction-prediction.zip -d data/
```

### 3. Ejecutar Notebooks en Orden

```bash
# Iniciar Jupyter Notebook
jupyter notebook

# Ejecutar en este orden:
1. notebooks/01_EDA_completo.ipynb            # Análisis exploratorio
2. notebooks/02_feature_engineering.ipynb     # Crear magic features
3. notebooks/03_model_training.ipynb          # Entrenar modelos
4. notebooks/04_results_analysis.ipynb        # Análisis final
```

**Tiempo estimado:** 30-45 minutos en total

### 4. Resultados Generados

Después de ejecutar todos los notebooks, tendrás:

```
data/
├── new_shiny_train.csv          # Dataset con magic features
└── new_shiny_test.csv           # Dataset con magic features

models/
└── best_model.pth              # Modelo entrenado (ROC-AUC ~0.92)

results/
└── submission.csv              # Predicciones para Kaggle

figures/
└── [15+ visualizaciones]       # Figuras para presentación
```

---

## 👨‍🎓 Autor

**Santiago Figueroa**
- Universidad Tecnológica Nacional Facultad Regional Tucumán
- Materia: Inteligencia Empresarial y Data Mining
- Profesor: Pedro Araujo

---

## 📄 Licencia

Este proyecto es para propósitos educativos como parte del Proyecto Final de la materia Inteligencia Empresarial y Data Mining.

---

## 🙏 Agradecimientos

- Profesor Pedro Araujo por la guía y feedback
- Comunidad de Kaggle por compartir soluciones y técnicas
- Aladdin Persson por el tutorial base en YouTube
- Santander Bank por proporcionar el dataset y competición

---
