# ROADMAP COMPLETO: Machine Learning con Regresión Lineal
## El Cuadro General que Nadie Te Explicó al Principio

---

## El Concepto Fundamental

**NO es solo "encontrar los β".**

Machine Learning es un **PROCESO COMPLETO** en 4 pasos:

```
1. OBJETIVO (¿Qué quiero predecir?)
   ↓
2. PREPARAR DATOS (Limpiar, explorar, transformar)
   ↓
3. CONSTRUIR MODELO (Encontrar los β óptimos)
   ↓
4. VALIDAR MODELO (¿Funciona bien?)
   ↓
5. USAR MODELO (Aplicar a casos reales)
```

**Cada paso es ESENCIAL.** Saltar alguno = modelo inútil o poco confiable.

---

# PASO 1: DEFINIR EL OBJETIVO

## ¿Qué Quiero Predecir?

**Ejemplo de la práctica:**
> "Quiero predecir metros cuadrados de pisos que no los tienen informados"

**Otros ejemplos:**
- Predecir precio de una casa
- Predecir consumo de combustible de un coche
- Predecir peso de un bebé al nacer

## Preguntas Clave

1. **¿Qué variable quiero predecir?** (La Y)
   - Metros cuadrados
   - Precio
   - Consumo MPG

2. **¿Qué variables tengo para predecir?** (Las X)
   - Habitaciones, baños, barrio, precio...
   - Peso del coche, cilindros, año...
   - Semanas de gestación, hábitos de la madre...

3. **¿Tiene sentido esta predicción?**
   - ✅ Predecir metros² cuando faltan → SÍ (problema real)
   - ❌ Predecir baños cuando ya los sabes → NO (sin utilidad)

4. **¿Hay relación lógica?**
   - ✅ Metros² ← habitaciones, baños (relación clara)
   - ❌ Temperatura ← precio Airbnb (sin relación)

---

# PASO 2: PREPARAR Y EXPLORAR LOS DATOS

## 2.1 Limpieza de Datos

### Tareas típicas:
- **Eliminar/tratar NAs (valores perdidos)**
  ```r
  # Opción 1: Eliminar filas con NA
  df_limpio <- df[!is.na(df$Square.Meters), ]
  
  # Opción 2: Reemplazar por la media
  df$Square.Meters[is.na(df$Square.Meters)] <- mean(df$Square.Meters, na.rm=TRUE)
  ```

- **Filtrar outliers (valores extremos absurdos)**
  ```r
  # Pisos con menos de 20 m² → probablemente errores
  df$Square.Meters[df$Square.Meters < 20] <- NA
  ```

- **Corregir valores imposibles**
  ```r
  # 0 metros cuadrados es imposible
  df$Square.Meters[df$Square.Meters == 0] <- NA
  ```

---

## 2.2 Análisis Exploratorio (EDA)

### Objetivo: **ENTENDER tus datos antes de modelar**

### Herramientas:

#### Visualizaciones básicas
```r
# Histograma: distribución de una variable
hist(df$Square.Meters)

# Boxplot: ver outliers y cuartiles
boxplot(df$Square.Meters ~ df$Neighbourhood)

# Scatter plot: relación entre dos variables
plot(df$Bedrooms, df$Square.Meters)
```

#### Estadísticas descriptivas
```r
summary(df$Square.Meters)
# Min, Q1, Median, Mean, Q3, Max

mean(df$Square.Meters, na.rm=TRUE)
sd(df$Square.Meters, na.rm=TRUE)
```

---

## 2.3 Tests Estadísticos Exploratorios

### ANOVA para comparar grupos

**Pregunta:** "¿Hay diferencias significativas entre grupos?"

**Ejemplo de la práctica - Ejercicio 9:**
```r
# ¿Tienen todos los barrios los mismos metros cuadrados de media?
test_anova <- aov(Square.Meters ~ Neighbourhood, data = df_madrid)
summary(test_anova)

# Si p-valor < 0.05 → SÍ hay diferencias entre barrios
```

**Interpretación:**
- **p < 0.05:** Los barrios SÍ tienen diferencias significativas
  - **Conclusión:** Vale la pena incluir "Neighbourhood" en el modelo
  
- **p > 0.05:** No hay evidencia de diferencias entre barrios
  - **Conclusión:** Quizás no vale la pena incluir "Neighbourhood"

---

### Tukey HSD (Post-hoc de ANOVA)

**Pregunta:** "¿QUÉ grupos específicos son diferentes entre sí?"

**Ejemplo - Ejercicio 10:**
```r
test_tukey <- TukeyHSD(test_anova, which = "Neighbourhood")

# Muestra comparaciones por pares:
# Chamberí - Centro: p = 0.003 → SON diferentes
# Salamanca - Retiro: p = 0.85 → NO son diferentes
```

**Uso práctico:** Agrupar barrios similares (clustering)

---

## 2.4 Crear Variables Sintéticas

A veces las variables originales no son óptimas. Puedes crear nuevas:

### Transformaciones
```r
# Escala logarítmica (útil para valores muy dispersos)
df$log_price <- log(df$Price)

# Conversión de unidades
df$Square.Meters <- df$Square.Feet * 0.092903
```

### Clustering (agrupar categorías similares)
```r
# En lugar de 50 barrios diferentes, crear 5 clusters
# Ejercicios 11-13: Usar dendrograma para agrupar barrios similares
# Resultado: neighb_id con valores 1, 2, 3, 4, 5
```

**Ventaja:** Menos variables, modelo más simple y robusto

---

## 2.5 Dividir en Train y Test

**CRÍTICO:** Necesitas datos que el modelo NUNCA vea para validar

```r
set.seed(123)  # Para reproducibilidad

# 80% train, 20% test
indices_train <- sample(1:nrow(df_madrid), 0.8 * nrow(df_madrid))

train <- df_madrid[indices_train, ]
test <- df_madrid[-indices_train, ]
```

**¿Por qué?**
- **Train:** El modelo aprende de estos datos
- **Test:** Evaluamos si aprendió bien (datos "del futuro" que nunca vio)

**Analogía:**
- Train = exámenes de práctica
- Test = examen final real

---

# PASO 3: CONSTRUIR EL MODELO (Encontrar los β)

## 3.1 La Ecuación de Regresión

```
Y = β₀ + β₁·X₁ + β₂·X₂ + β₃·X₃ + ... + error
```

**Ejemplo concreto:**
```
Metros² = β₀ + β₁·Bedrooms + β₂·Bathrooms + β₃·Price + β₄·neighb_id + error
```

**Componentes:**
- **Y:** Lo que quieres predecir (metros cuadrados)
- **X₁, X₂, ...:** Las variables predictoras (habitaciones, baños, etc.)
- **β₀:** Intercepto (valor base cuando todo es 0)
- **β₁, β₂, ...:** Coeficientes/pesos (cuánto influye cada variable)
- **error:** Lo que no puedes explicar (siempre existe)

---

## 3.2 Construir el Modelo en R

```r
modelo <- lm(Square.Meters ~ Bedrooms + Bathrooms + Price + neighb_id + 
             Review.Scores.Rating, 
             data = train)
```

**¿Qué hace esto?**
- Calcula los β óptimos usando **mínimos cuadrados**
- Minimiza el error cuadrático medio (MSE)
- Encuentra la mejor línea/hiperplano que se ajusta a los datos

---

## 3.3 Ver los Resultados

```r
summary(modelo)

# Output:
Coefficients:
                        Estimate  Std. Error  t value  Pr(>|t|)    
(Intercept)              20.5        2.1       9.76    < 2e-16 ***
Bedrooms                 15.3        1.8       8.50    < 2e-16 ***
Bathrooms                 8.2        2.3       3.57    0.0004  ***
Price                     0.05       0.08      0.63    0.5300     
neighb_id                 3.1        0.9       3.44    0.0006  ***
Review.Scores.Rating      0.12       0.15      0.80    0.4240     

Residual standard error: 12.5 on 1994 degrees of freedom
Multiple R-squared:  0.78,    Adjusted R-squared:  0.779 
F-statistic: 245.6 on 5 and 2000 DF,  p-value: < 2.2e-16
```

**Interpretación de Estimate (los β):**
- **Intercept = 20.5:** Piso base tiene 20.5 m²
- **Bedrooms = 15.3:** Cada habitación adicional suma ~15 m²
- **Bathrooms = 8.2:** Cada baño adicional suma ~8 m²
- **Price = 0.05:** Por cada euro más de precio, suma 0.05 m² (casi nada)

---

## 3.4 Dos Formas de Calcular los β

### Método 1: Mínimos Cuadrados (Fórmula directa)
```
β = (X^T X)^(-1) X^T y
```
- **Ventaja:** Rápido, solución exacta
- **Desventaja:** Solo funciona para regresión lineal
- Es lo que usa `lm()` por dentro

### Método 2: Descenso por Gradiente (Iterativo)
```
1. Empieza con β aleatorios
2. Calcula el error
3. Ajusta β un poquito para reducir error
4. Repite miles de veces
```
- **Ventaja:** Funciona para CUALQUIER modelo (incluido Deep Learning)
- **Desventaja:** Más lento, necesitas ajustar parámetros

**Para regresión lineal simple:** Ambos dan la misma respuesta

---

# PASO 4: VALIDAR EL MODELO (¿Funciona bien?)

## ¡CRÍTICO! No basta con tener los β

Necesitas **comprobar que el modelo funciona** antes de usarlo.

---

## 4.1 R² (Coeficiente de Determinación)

### Pregunta: "¿Qué porcentaje de la variación explica mi modelo?"

```r
R2 <- summary(modelo)$r.squared
# R² = 0.78 → Explica el 78% de la variación
```

### Interpretación:

| R² | Interpretación |
|----|----------------|
| **0.90 - 1.00** | Excelente, explica casi todo |
| **0.70 - 0.89** | Bueno, explica bastante |
| **0.50 - 0.69** | Aceptable, explica algo |
| **0.30 - 0.49** | Malo, explica poco |
| **< 0.30** | Muy malo, casi inútil |

**Ejemplo:**
- R² = 0.78 → El modelo explica 78% de por qué los pisos tienen diferentes metros
- El otro 22% se debe a cosas que no has medido (calidad, vistas, renovación, etc.)

---

## 4.2 P-valores de Coeficientes

### Pregunta: "¿Qué variables REALMENTE importan?"

Cada coeficiente tiene un p-valor que indica:
> "¿Podría ser 0 por puro azar, o realmente tiene efecto?"

```r
Coefficients:
                        Estimate  Pr(>|t|)    
Bedrooms                 15.3     < 2e-16 ***  → IMPORTA MUCHO
Bathrooms                 8.2     0.0004  ***  → IMPORTA
Price                     0.05    0.5300       → NO IMPORTA
neighb_id                 3.1     0.0006  ***  → IMPORTA
Review.Scores             0.12    0.4240       → NO IMPORTA
```

### Regla:
- **p < 0.05:** Variable SÍ es importante (***  significa muy importante)
- **p > 0.05:** Variable NO es importante (podría ser azar)

### Acción:
```r
# Quitar variables no importantes
modelo_mejorado <- lm(Square.Meters ~ Bedrooms + Bathrooms + neighb_id, 
                      data = train)
```

**Ventaja:** Modelo más simple, mismo poder predictivo

---

## 4.3 ANOVA / F-test (En summary del modelo)

### Pregunta: "¿Mi modelo es mejor que simplemente predecir la media para todos?"

```r
F-statistic: 245.6 on 5 and 2000 DF,  p-value: < 2.2e-16
```

**Hipótesis:**
- **H₀:** Todas las β = 0 (el modelo no sirve)
- **H₁:** Al menos alguna β ≠ 0 (el modelo sí sirve)

**Interpretación:**
- **p < 0.05:** Rechazas H₀ → **El modelo SÍ tiene valor**
- **p > 0.05:** No puedes rechazar H₀ → El modelo es inútil

**Analogía:**
- Modelo malo: "Todos los pisos tienen 75 m²" (predecir solo la media)
- Tu modelo: "Según habitaciones, baños... calculo los m²"
- **F-test pregunta:** "¿Tu modelo es significativamente mejor?"

---

## 4.4 MSE y RMSE en Test Set

### Pregunta: "¿Predice bien con datos que NUNCA vio?"

**ESTE ES EL TEST MÁS IMPORTANTE**

```r
# Predecir en el conjunto TEST
predicciones_test <- predict(modelo, test)

# Calcular errores
errores <- test$Square.Meters - predicciones_test

# Error Cuadrático Medio
MSE_test <- mean(errores^2, na.rm=TRUE)

# Raíz del Error Cuadrático Medio (más interpretable)
RMSE_test <- sqrt(MSE_test)

paste("Error promedio:", round(RMSE_test, 1), "metros cuadrados")
# "Error promedio: 11.5 metros cuadrados"
```

### Interpretación:

| RMSE | Calidad de predicción |
|------|----------------------|
| **< 5 m²** | Excelente |
| **5 - 15 m²** | Bueno |
| **15 - 30 m²** | Aceptable |
| **> 30 m²** | Malo |

**Contexto:** Si tus pisos tienen 50-100 m², un error de 11.5 m² es razonable.

---

## 4.5 Comparar Train vs Test

**CRÍTICO para detectar overfitting:**

```r
# Error en train
pred_train <- predict(modelo, train)
RMSE_train <- sqrt(mean((train$Square.Meters - pred_train)^2, na.rm=TRUE))

# Error en test
pred_test <- predict(modelo, test)
RMSE_test <- sqrt(mean((test$Square.Meters - pred_test)^2, na.rm=TRUE))

paste("RMSE train:", RMSE_train)
paste("RMSE test:", RMSE_test)
```

### Escenarios:

| RMSE Train | RMSE Test | Diagnóstico |
|------------|-----------|-------------|
| 10 | 11 | ✅ Perfecto (similar) |
| 10 | 12 | ✅ Bien (test un poco peor es normal) |
| 5 | 25 | ❌ **OVERFITTING** (memorizó train, no generaliza) |
| 30 | 32 | ⚠️ Underfitting (modelo demasiado simple) |

**Overfitting = memorizar en lugar de aprender**

---

## 4.6 Análisis de Residuos

### Pregunta: "¿El modelo tiene sesgos sistemáticos?"

```r
# Calcular residuos
residuos <- modelo$residuals

# Histograma: ¿son normales?
hist(residuos)

# Plot: ¿hay patrones?
plot(modelo$fitted.values, residuos)
abline(h=0, col="red")
```

### Lo que buscas:
- ✅ **Residuos distribuidos normalmente** (campana de Gauss)
- ✅ **Sin patrones en el gráfico** (nube aleatoria)
- ❌ **Patrón curvo** → Relación no es lineal
- ❌ **Embudo** → Varianza no constante

---

# PASO 5: USAR EL MODELO

Una vez validado, úsalo con confianza.

---

## 5.1 Predicciones Específicas

### Ejemplo - Ejercicio 15:

```r
# Nuevo apartamento
nuevo <- data.frame(
  Bedrooms = 3,
  Bathrooms = 1,
  Price = 80,
  neighb_id = 2,  # Cluster del barrio Sol
  Review.Scores.Rating = 80
)

# Predecir
metros_predichos <- predict(modelo, nuevo)
paste("Metros cuadrados estimados:", round(metros_predichos, 1))
# "Metros cuadrados estimados: 68.3"
```

---

## 5.2 Intervalos de Confianza

```r
# Predicción con intervalo de confianza
prediccion_con_intervalo <- predict(modelo, nuevo, interval = "confidence", level = 0.95)

# Output:
#    fit    lwr    upr
#   68.3   65.1   71.5

# Interpretación: "Estoy 95% seguro de que tiene entre 65 y 71 m²"
```

---

## 5.3 Rellenar NAs - Ejercicio 16

```r
# Apartamentos sin metros informados
pisos_sin_metros <- df_madrid[is.na(df_madrid$Square.Meters), ]

# Predecir sus metros
metros_predichos <- predict(modelo, pisos_sin_metros)

# Rellenar los NAs con las predicciones
df_madrid$Square.Meters[is.na(df_madrid$Square.Meters)] <- metros_predichos

# Verificar
sum(is.na(df_madrid$Square.Meters))
# 0 (ya no hay NAs)
```

---

## 5.4 Analizar Efectos de Variables

### "¿Cuánto varía Y si cambio X?"

```r
# ¿Cuánto aumentan los m² por cada habitación adicional?
coef(modelo)["Bedrooms"]
# 15.3 metros

# ¿Cuánto cambian los m² si me mudo de cluster 1 a cluster 3?
# (Depende de cómo hayas codificado neighb_id)
```

---

# MAPA MENTAL COMPLETO

```
┌─────────────────────────────────────────────────┐
│  1. OBJETIVO                                    │
│  "¿Qué quiero predecir y por qué?"              │
└─────────────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────┐
│  2. PREPARAR DATOS                              │
│  • Limpiar NAs, outliers                        │
│  • Histogramas, boxplots                        │
│  • ANOVA exploratorio (¿diferencias?)           │
│  • Tukey HSD (¿qué grupos difieren?)           │
│  • Crear variables sintéticas                   │
│  • Dividir train/test                           │
└─────────────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────┐
│  3. CONSTRUIR MODELO                            │
│  • lm(Y ~ X1 + X2 + X3)                         │
│  • Calcula β con mínimos cuadrados              │
│  • Obtienes la fórmula de predicción            │
└─────────────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────┐
│  4. VALIDAR MODELO                              │
│  • R²: ¿Explica bien? (>0.7 = bien)            │
│  • P-valores: ¿Qué variables importan?          │
│  • F-test/ANOVA: ¿Modelo útil vs media?        │
│  • RMSE test: ¿Predice bien datos nuevos?      │
│  • Residuos: ¿Sesgos sistemáticos?             │
│                                                 │
│  ¿TODO OK? → Siguiente paso                    │
│  ¿ALGO MAL? → Vuelve a paso 2 o 3              │
└─────────────────────────────────────────────────┘
                     ↓
┌─────────────────────────────────────────────────┐
│  5. USAR MODELO                                 │
│  • Predicciones específicas                     │
│  • Rellenar NAs                                 │
│  • Análisis de sensibilidad                     │
│  • Aplicaciones prácticas                       │
└─────────────────────────────────────────────────┘
```

---

# TABLA DE HERRAMIENTAS

| Herramienta | ¿Qué pregunta responde? | Paso | Código R |
|-------------|------------------------|------|----------|
| **hist()** | ¿Cómo están distribuidos mis datos? | 2 | `hist(df$variable)` |
| **boxplot()** | ¿Hay outliers? ¿Diferencias por grupo? | 2 | `boxplot(Y ~ grupo)` |
| **ANOVA (aov)** | ¿Hay diferencias entre grupos? | 2 | `aov(Y ~ grupo)` |
| **Tukey HSD** | ¿Qué grupos específicos difieren? | 2 | `TukeyHSD(anova_test)` |
| **lm()** | ¿Cuál es la fórmula de predicción? | 3 | `lm(Y ~ X1 + X2)` |
| **summary()** | Ver coeficientes, R², p-valores, F-test | 4 | `summary(modelo)` |
| **R²** | ¿Qué % de variación explico? | 4 | `summary(modelo)$r.squared` |
| **P-valores** | ¿Qué variables importan? | 4 | En `summary(modelo)` |
| **F-test** | ¿Modelo útil vs predecir media? | 4 | En `summary(modelo)` |
| **predict()** | Predecir valores para datos nuevos | 4, 5 | `predict(modelo, nuevos_datos)` |
| **MSE/RMSE** | ¿Qué tan grandes son los errores? | 4 | `sqrt(mean((Y - predicho)^2))` |
| **residuals()** | Ver errores del modelo | 4 | `modelo$residuals` |
| **confint()** | Intervalos de confianza de coeficientes | 4 | `confint(modelo)` |

---

# ERRORES COMUNES A EVITAR

## ❌ ERROR 1: No validar el modelo
**Mal:**
```r
modelo <- lm(Y ~ X)
# Uso el modelo directamente sin validar
```

**Bien:**
```r
modelo <- lm(Y ~ X, data=train)
summary(modelo)  # Ver R², p-valores
pred_test <- predict(modelo, test)
RMSE <- sqrt(mean((test$Y - pred_test)^2))  # Evaluar en test
```

---

## ❌ ERROR 2: Usar variables no importantes
**Mal:**
```r
# Incluir todas las variables aunque p > 0.05
modelo <- lm(Y ~ X1 + X2 + X3 + X4 + X5)
```

**Bien:**
```r
modelo <- lm(Y ~ X1 + X2 + X3 + X4 + X5)
summary(modelo)  # Ver p-valores
# Quitar variables con p > 0.05
modelo_final <- lm(Y ~ X1 + X3 + X4)  # Solo las importantes
```

---

## ❌ ERROR 3: No dividir train/test
**Mal:**
```r
# Entrenar y evaluar con los mismos datos
modelo <- lm(Y ~ X, data=df)
R2 <- summary(modelo)$r.squared  # ¡Optimista!
```

**Bien:**
```r
train <- df[1:800, ]
test <- df[801:1000, ]
modelo <- lm(Y ~ X, data=train)
# Evaluar en datos que nunca vio
pred <- predict(modelo, test)
```

---

## ❌ ERROR 4: Ignorar outliers
**Mal:**
```r
# Usar datos con valores absurdos
modelo <- lm(Square.Meters ~ Bedrooms)
# Incluye pisos de 0 m² y 10,000 m²
```

**Bien:**
```r
# Filtrar antes de modelar
df_limpio <- df[df$Square.Meters > 20 & df$Square.Meters < 300, ]
modelo <- lm(Square.Meters ~ Bedrooms, data=df_limpio)
```

---

## ❌ ERROR 5: No analizar residuos
**Mal:**
```r
modelo <- lm(Y ~ X)
# Asumo que todo está bien
```

**Bien:**
```r
modelo <- lm(Y ~ X)
plot(modelo$fitted.values, modelo$residuals)
hist(modelo$residuals)
# Buscar patrones que indiquen problemas
```

---

# CHECKLIST ANTES DE USAR EL MODELO

Verifica que:

- [ ] **R² > 0.7** (o al menos > 0.5 para problemas complejos)
- [ ] **P-valor del F-test < 0.05** (modelo es útil)
- [ ] **Variables importantes tienen p < 0.05**
- [ ] **RMSE test es razonable** para tu contexto
- [ ] **RMSE test ≈ RMSE train** (no hay overfitting)
- [ ] **Residuos distribuidos normalmente** (sin patrones)
- [ ] **Has eliminado outliers absurdos**
- [ ] **Has probado con datos de test**

**Si TODO ✓ → ¡Tu modelo está listo para usar!**

**Si algo falla → Vuelve atrás y mejora:**
- Añade/quita variables
- Transforma variables (log, raíz cuadrada)
- Filtra más outliers
- Consigue más datos
- Prueba un modelo más complejo

---

# GLOSARIO DE TÉRMINOS

| Término | Significado |
|---------|-------------|
| **Y** | Variable dependiente, lo que quieres predecir |
| **X** | Variables independientes, predictoras |
| **β (beta)** | Coeficientes o pesos del modelo |
| **w (weights)** | Lo mismo que β (notación ML) |
| **Intercepto (β₀)** | Valor base cuando todas las X = 0 |
| **Residuos** | Errores: Y_real - Y_predicho |
| **R²** | % de variación explicada por el modelo |
| **p-valor** | Probabilidad de que el efecto sea azar |
| **MSE** | Error cuadrático medio |
| **RMSE** | Raíz del MSE (más interpretable) |
| **Train** | Datos para entrenar el modelo |
| **Test** | Datos para validar el modelo |
| **Overfitting** | El modelo memoriza train pero no generaliza |
| **Underfitting** | El modelo es demasiado simple |
| **ANOVA** | Test para comparar grupos o validar modelo |
| **F-test** | Test global del modelo (ANOVA) |
| **Tukey HSD** | Test post-hoc para comparaciones por pares |

---

# RECURSOS ADICIONALES

## Para practicar:
- **Kaggle:** Datasets reales y competiciones
- **UCI ML Repository:** Datasets clásicos
- **R Documentation:** `?lm`, `?summary.lm`

## Para profundizar:
- **"An Introduction to Statistical Learning"** (libro gratis online)
- **Cursos online:** Coursera, edX (Andrew Ng)
- **YouTube:** StatQuest (explicaciones visuales excelentes)

---

# APLICACIONES EN PERIODISMO DE DATOS

Con estos conocimientos puedes:

✅ **Detectar anomalías**
- Contratos públicos con precios sospechosos
- Pisos sobrevalorados en Airbnb

✅ **Predecir tendencias**
- Resultados electorales
- Evolución de precios inmobiliarios

✅ **Crear herramientas interactivas**
- Calculadora de salario justo
- Estimador de precio de alquiler

✅ **Análisis riguroso**
- Efectos de políticas públicas
- Factores que influyen en desigualdad

✅ **Fact-checking**
- Verificar afirmaciones con datos
- Detectar manipulaciones estadísticas

---

# RECORDATORIO FINAL

## Machine Learning NO es solo "encontrar los β"

Es un **proceso completo**:

1. **Definir objetivo** claro
2. **Preparar y explorar** datos
3. **Construir modelo** (encontrar β)
4. **VALIDAR** que funciona (crítico)
5. **Usar** con confianza

**Sáltatelo algún paso = modelo inútil o peligroso**

---

**La validación es TAN importante como la construcción.**

Un modelo no validado es como un puente sin pruebas de carga:
- Quizás funciona
- Quizás se cae
- **No lo sabes hasta que lo pruebas**

---

**¡No te saltes el paso 4!**

Muchos principiantes hacen:
```r
modelo <- lm(Y ~ X)
# Listo, a usarlo
```

Profesionales hacen:
```r
modelo <- lm(Y ~ X, data=train)
summary(modelo)  # R², p-valores
pred <- predict(modelo, test)
RMSE <- sqrt(mean((test$Y - pred)^2))
plot(modelo$residuals)
# SOLO SI TODO OK → usar
```

---

# ESTE ROADMAP ES TU MAPA

Cada vez que hagas un proyecto de ML, sigue estos pasos.

No importa si es:
- Regresión lineal
- Random Forest
- Redes Neuronales
- Deep Learning

**El proceso es SIEMPRE el mismo:**
1. Objetivo
2. Datos
3. Modelo
4. Validación
5. Uso

Lo que cambia es la complejidad del paso 3 (el modelo).

Pero los pasos 1, 2, 4, 5 son IGUALES para TODO Machine Learning.

---

**Domina este proceso y entenderás el 80% de Machine Learning.**

El resto es aprender modelos más sofisticados, pero el flujo es este.

---

# PALABRAS FINALES

Este roadmap debería habértelo dado el primer día.

Es la diferencia entre:
- ❌ "Estoy perdido con fórmulas sin saber por qué"
- ✅ "Entiendo qué estoy haciendo y para qué"

Guarda este documento.

Vuelve a él cada vez que te pierdas.

Es tu brújula en el mundo de Machine Learning.

---

**¡Mucho éxito en tu aprendizaje!**
