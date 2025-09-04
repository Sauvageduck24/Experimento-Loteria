
# 🎰 Lotería del Jueves — Sistema Avanzado de Reinforcement Learning

> **🎯 Objetivo:** Sistema inteligente de análisis y optimización de estrategias de lotería mediante **Reinforcement Learning avanzado**, análisis de patrones históricos y optimización automática de hiperparámetros. 

**⚠️ ADVERTENCIA IMPORTANTE:** Este proyecto es **EXCLUSIVAMENTE EDUCATIVO** y demuestra las limitaciones matemáticas fundamentales de la lotería. **NO es un sistema para ganar dinero** - es imposible debido a la expectativa de valor negativa inherente. El objetivo es entender probabilidades, practicar técnicas avanzadas de data science y explorar el potencial del RL en entornos estocásticos complejos.

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red.svg)
![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29+-purple.svg)
![Pandas](https://img.shields.io/badge/Pandas-2.1+-green.svg)
![CUDA](https://img.shields.io/badge/CUDA-Supported-orange.svg)

**🧠 RL Avanzado:** Agente DQN con arquitectura Dueling + GRU + NoisyNets  
**🔍 Análisis Inteligente:** Patrones históricos + optimización automática  
**📊 Datos:** Período histórico extenso de sorteos oficiales (2007-2025)

</div>

---

## 🚀 Características Principales

### ✨ **Sistema de RL Inteligente**
- **Agente DQN Avanzado** con arquitectura Dueling + GRU + NoisyNets
- **Análisis de patrones históricos** para selección inteligente de números
- **Optimización automática de hiperparámetros** mediante búsqueda en cuadrícula
- **Memoria priorizada (PER)** para aprendizaje eficiente
- **Soporte GPU/CPU** con optimizaciones automáticas

### 🎯 **Estrategias Inteligentes de Selección**
- **Evitación de números recientes** que han salido como premios
- **Análisis de terminaciones** con estrategias "hot/cold" numbers
- **Selección complementaria** de dígitos basada en patrones
- **Identificación de secuencias** aritméticas y tendencias temporales

### 📈 **Análisis y Visualización Avanzada**
- **Pipeline completo** de datos: scraping → preprocesamiento → análisis → RL
- **Métricas de rendimiento** avanzadas (ROI, VaR, Sharpe ratio)
- **Visualizaciones interactivas** del proceso de entrenamiento
- **Reportes automáticos** en formato JSON con análisis detallado

---

## 🏗️ Arquitectura del Sistema

### 2.1 Pipeline de Datos Completo
```mermaid
graph LR
    A[🌐 Scraping Web] --> B[🧹 Preprocesamiento]
    B --> C[📊 Análisis EDA]
    C --> D[🧠 Reinforcement Learning]
    D --> E[⚙️ Optimización Auto]
    E --> F[📈 Evaluación]
    F --> G[💾 Modelo Final]
```

### 2.2 Módulos del Sistema

| Módulo | Propósito | Complejidad | Características |
|--------|-----------|-------------|-----------------|
| `scraper_loteria.py` | Extracción automática de datos históricos | ⭐⭐ | Web scraping robusto, manejo de errores |
| `preprocesar_datos.py` | Limpieza y feature engineering | ⭐⭐⭐ | Normalización, validación, transformaciones |
| `analisis_inicial.py` | EDA y estadísticas descriptivas | ⭐⭐ | Visualizaciones, patrones, reportes |
| `configurar_rl.py` | Configuración del sistema RL | ⭐ | Parámetros ajustables, validación |
| `rl_loteria.py` | **Sistema RL completo** | ⭐⭐⭐⭐⭐ | **DQN + PER + Dueling + GRU + NoisyNets** |
| `probar_modelo_rl.py` | Testing y evaluación de modelos | ⭐⭐⭐ | Backtesting, métricas, comparaciones |

---

## 🧠 Sistema de Reinforcement Learning

### 3.1 **Entorno Inteligente (LoteriaEnvironment)**

#### **Espacio de Estados Avanzado**
```
Estado = [Base] + [Patrones] + [Historial]
```

**Base (7 características):**
- Capital actual, día, mes, terminación actual
- Suma de dígitos, paridad, boletos disponibles

**Patrones (10 características):**
- Frecuencia de terminaciones, tendencias temporales
- Variabilidad, secuencias consecutivas, números "calientes"
- Predicciones basadas en patrones históricos

**Historial (N×5 características):**
- Ventana deslizante de N sorteos previos
- Características normalizadas por sorteo histórico

#### **Espacio de Acciones Inteligente**
```
A = {0, 1, 2, ..., 10^num_digitos}
```
- **a = 0**: No comprar (oportunidad perdida)
- **a = k**: Comprar números que terminen en la combinación k-1

#### **Función de Recompensa Realista**
```
R(s,a) = ganancia(s,a) - costo(s,a) + bonificación_episodio
```

### 3.2 **Agente DQN Avanzado**

#### **Arquitectura de Red Neuronal**
```python
QNetwork = Base_MLP + Patrones_MLP + GRU_Historial + Dueling_Heads
```

**Características técnicas:**
- **Dueling Architecture**: Separación de valor y ventaja
- **GRU Bidireccional**: Procesamiento de secuencias históricas
- **NoisyNets**: Exploración paramétrica sin epsilon-greedy
- **Layer Normalization**: Estabilidad del entrenamiento
- **Dropout Adaptativo**: Regularización inteligente

#### **Algoritmos de Aprendizaje**
- **Double DQN**: Reducción del overestimation bias
- **Prioritized Experience Replay (PER)**: Muestreo inteligente
- **Target Network Soft Update**: Estabilidad del entrenamiento
- **Gradient Clipping**: Prevención de explosión de gradientes

### 3.3 **Optimización Automática de Hiperparámetros**

#### **Espacio de Búsqueda Inteligente**
```python
configuraciones = [
    max_boletos_por_sorteo: [1, 2, 3],
    num_digitos: [1, 2, 3],
    historial_ventana: [1, 10, 20]
]
```

#### **Función de Evaluación Compuesta**
```
Score = (ROI × 0.5) + (Prob_Ganancia × 0.3) + (Capital_Final × 0.2) - Penalización_Complejidad
```

---

## 🎲 Estrategias de Selección Inteligente

### 4.1 **Análisis de Patrones Históricos**

#### **Estrategia de 1 Dígito**
- **Números "Calientes"**: Dígitos que han aparecido recientemente
- **Números "Fríos"**: Dígitos que no han aparecido en varios sorteos
- **Selección adaptativa** basada en frecuencia histórica

#### **Estrategia de 2+ Dígitos**
- **Complementariedad**: Si terminación es "baja" (0-49), usar primer dígito "alto" (5-9)
- **Análisis de secuencias**: Identificación de patrones aritméticos
- **Evitación inteligente**: No comprar números que coincidan con premios recientes

### 4.2 **Sistema de Premios Realista**

| Tipo de Premio | Condición | Premio (€) |
|----------------|-----------|------------|
| **Primer Premio** | Número completo | 30,000 |
| **Segundo Premio** | Número completo | 6,000 |
| **1 Dígito** | Último dígito | 3 |
| **2 Dígitos** | Últimos 2 dígitos | 15 |
| **3 Dígitos** | Últimos 3 dígitos | 150 |
| **4 Dígitos** | Últimos 4 dígitos | 1,500 |
| **5 Dígitos** | Número completo | 30,000 |

---

## 📊 Resultados del Experimento y Limitaciones Fundamentales

### 5.1 **Resultados del Experimento**

#### **Hallazgos Principales**
El sistema de Reinforcement Learning desarrollado ha demostrado **capacidad técnica excepcional** para aprender patrones complejos y optimizar estrategias de selección numérica. Los modelos entrenados muestran:

- **Aprendizaje efectivo** de patrones históricos y tendencias temporales
- **Optimización automática** de hiperparámetros con mejora progresiva del rendimiento
- **Capacidad de generalización** a nuevos datos no vistos durante el entrenamiento
- **Estrategias inteligentes** de selección basadas en análisis estadístico avanzado

#### **Limitaciones Fundamentales del Sistema**
**⚠️ IMPORTANTE: Este experimento demuestra las limitaciones intrínsecas de la lotería como sistema de inversión, no como método para ganar dinero.**

**Limitaciones Matemáticas:**
- **Expectativa de valor negativa**: La lotería tiene una expectativa matemática inherentemente negativa (-50% a -80% dependiendo del tipo de apuesta)
- **Independencia de eventos**: Cada sorteo es estadísticamente independiente, invalidando cualquier patrón aparente
- **Ley de los grandes números**: A largo plazo, las pérdidas convergen inevitablemente al valor esperado negativo
- **Falacia del jugador**: La creencia en patrones o "números calientes/fríos" es una ilusión cognitiva

**Limitaciones del RL:**
- **Overfitting a ruido**: Los modelos pueden aprender patrones espurios en datos históricos limitados
- **Falta de causalidad**: No existe relación causal entre números previos y futuros
- **Regresión a la media**: Cualquier "ganancia" temporal es estadísticamente insostenible

#### **Conclusión del Experimento**
**El sistema de RL es técnicamente exitoso en términos de aprendizaje automático, pero confirma que ningún algoritmo, por sofisticado que sea, puede superar las limitaciones matemáticas fundamentales de la lotería. El experimento valida que la lotería es un juego de azar puro, no un sistema de inversión viable.**

### 5.2 **Métricas de Rendimiento**

#### **ROI y Rentabilidad**
- **ROI por episodio**: (Ganancias - Gastos) / Gastos
- **ROI acumulado**: Rendimiento a lo largo del tiempo
- **Probabilidad de ganancia**: % de episodios con ROI positivo

#### **Métricas de Riesgo**
- **Value at Risk (VaR)**: Pérdida máxima esperada
- **Maximum Drawdown**: Mayor caída del capital
- **Volatilidad del ROI**: Estabilidad de los resultados

### 5.2 **Análisis de Robustez**

#### **Validación Cruzada Temporal**
- **Train (70%)**: Datos históricos para entrenamiento
- **Validación (15%)**: Ajuste de hiperparámetros
- **Test (15%)**: Evaluación final sin overfitting

#### **Backtesting Inteligente**
- **Simulación realista**: Costos de transacción, límites de capital
- **Análisis de estrategias**: Comparación con estrategias aleatorias
- **Sensibilidad**: Pruebas con diferentes configuraciones

---

## 🚀 Instalación y Uso

### 6.1 **Requisitos del Sistema**
```bash
# Python 3.10+ recomendado
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 6.2 **Pipeline de Ejecución Completo**

#### **Opción 1: Optimización Automática (Recomendada)**
```bash
# Ejecutar optimización automática de hiperparámetros
python rl_loteria.py
# Seleccionar opción 1: "🚀 Optimización automática de hiperparámetros"
```

#### **Opción 2: Entrenamiento Manual**
```bash
# 1. Extracción de datos históricos
python scraper_loteria.py

# 2. Preprocesamiento y limpieza
python preprocesar_datos.py

# 3. Análisis exploratorio inicial
python analisis_inicial.py

# 4. Configuración del sistema RL
python configurar_rl.py

# 5. Entrenamiento del agente
python rl_loteria.py
# Seleccionar opción 2: "🎯 Entrenamiento con configuración manual"

# 6. Testing y evaluación
python probar_modelo_rl.py
```

### 6.3 **Configuración Personalizada**

#### **Archivo `configurar_rl.py`**
```python
# Configuración de dígitos (1-5)
NUM_DIGITOS = 1  # 1=último dígito, 2=últimos 2 dígitos, etc.

# Configuración de boletos
MAX_BOLETOS_POR_SORTEO = 3  # Máximo por sorteo

# Configuración de entrenamiento
EPISODIOS_ENTRENAMIENTO = 100  # Total de episodios (configurable)
EPISODIOS_POR_EPOCH = 10       # Validación cada N episodios (configurable)
```

### 6.4 **Outputs Generados**

```
data/
├── 📊 datos_loteria_raw.csv              # Datos extraídos del web scraping
├── 🧹 datos_loteria_limpios.csv          # Dataset procesado y normalizado
├── 📈 reportes_*.json                     # Reportes de análisis automáticos
├── 🧠 modelo_rl_loteria.pth              # Modelo entrenado con PyTorch
├── ⚙️ optimizacion_hiperparametros.json  # Resultados de optimización automática
├── 🎯 entrenamiento_rl_loteria.png       # Gráficas del proceso de entrenamiento
├── 📝 *.log                              # Logs detallados de ejecución
└── 🔍 comparacion_estrategias.*          # Análisis comparativo de estrategias
```

---

## 🎯 Casos de Uso y Ejemplos

### 7.1 **Optimización Automática de Hiperparámetros**

```python
# El sistema evalúa automáticamente múltiples configuraciones:
# - max_boletos_por_sorteo: [1, 2, 3]
# - num_digitos: [1, 2, 3]  
# - historial_ventana: [1, 10, 20]

# Resultado: Mejor configuración encontrada automáticamente
mejor_config = {
    'max_boletos_por_sorteo': 2,
    'num_digitos': 1,
    'historial_ventana': 10,
    'score': 0.8472  # Score optimizado (ejemplo)
}
```

### 7.2 **Análisis de Estrategias de Selección**

```python
# El agente aprende automáticamente:
estrategias = {
    'analisis_patrones': True,           # ✅ Análisis de terminaciones recientes
    'evitacion_premios_recientes': True, # ✅ No comprar números que salieron
    'seleccion_inteligente_digitos': True # ✅ Dígitos complementarios
}

# Ejemplo de números seleccionados (valores ilustrativos):
numeros_seleccionados = [
    {'terminacion': 7, 'numero_completo': 12347, 'ganancia': 150},
    {'terminacion': 3, 'numero_completo': 45673, 'ganancia': 0},
    {'terminacion': 9, 'numero_completo': 78909, 'ganancia': 3}
]
```

### 7.3 **Métricas de Rendimiento en Tiempo Real**

```python
# Durante el entrenamiento:
episodio_actual = {
    'ROI': '15.2%',           # ROI del episodio actual
    'Capital': '1,152€',      # Capital actual
    'Recompensa': '152.0',    # Recompensa acumulada
    'Pérdida': '0.0234',      # Pérdida de entrenamiento
    'ε': '0.156'              # Epsilon de exploración
}

# Estadísticas finales (ejemplo ilustrativo):
resultados_finales = {
    'ROI promedio': '12.3%',           # ROI promedio de todos los episodios
    'ROI mediana': '11.8%',            # ROI mediano
    'Capital final promedio': '1,123€', # Capital final promedio
    'Probabilidad de ganancia': '67.5%' # % de episodios con ganancia
}
```

---

## 🔬 Características Técnicas Avanzadas

### 8.1 **Arquitectura de Red Neuronal**

#### **Procesamiento de Estado**
```python
# Separación inteligente del estado:
estado_base = x[:, :7]      # Características básicas
estado_patrones = x[:, 7:17] # Análisis de patrones
estado_historial = x[:, 17:] # Secuencia histórica

# Procesamiento paralelo:
h_base = MLP_Base(estado_base)           # Capa oculta → Capa oculta
h_patrones = MLP_Patrones(estado_patrones) # Capa oculta → Capa oculta
h_historial = GRU(estado_historial)      # Unidades ocultas

# Fusión inteligente:
fusion = Concat([h_base, h_patrones, h_historial])
q_values = Dueling_Heads(fusion)  # Valor + Ventaja
```

#### **Optimizaciones GPU**
- **CUDA automático** con fallback a CPU
- **Mixed Precision Training** (AMP) para aceleración
- **Gradient accumulation** para batches grandes
- **Memory management** automático

### 8.2 **Sistema de Memoria Inteligente**

#### **Prioritized Experience Replay (PER)**
```python
# Priorización basada en error TD:
prioridad = |TD_error| + ε

# Muestreo proporcional:
probabilidad ∝ prioridad^α

# Corrección de importancia:
peso_IS = (N × probabilidad)^(-β)
```

#### **Annealing de Hiperparámetros**
- **Beta**: Valor inicial → 1.0 (corrección de importancia)
- **Epsilon**: Valor inicial → Valor mínimo (exploración)
- **Learning rate**: Adaptativo basado en estabilidad

---



<div align="center">

**🎓 Proyecto desarrollado para aprender Data Science, Estadística y RL Avanzado**  
**🧠 Sistema de Reinforcement Learning con arquitectura Dueling + GRU + NoisyNets**  
**⚙️ Optimización automática de hiperparámetros y análisis de patrones inteligente**  
**📧 Autor:** [Esteban Sánchez Gámez](mailto:estebansanchezgamez@gmail.com)  
**🔗 Repositorio:** [github.com/Sauvageduck24/Experimento-Loteria](https://github.com/Sauvageduck24/Experimento-Loteria)  
**📅 Última actualización:** Diciembre 2024

---

## 🎓 **Conclusiones y Reflexiones Finales**

### **Valor Educativo del Proyecto**
Este experimento demuestra exitosamente que **la tecnología más avanzada no puede superar las leyes fundamentales de la probabilidad**. El sistema de RL desarrollado es técnicamente sofisticado y muestra capacidades excepcionales de aprendizaje, pero confirma que:

- **La lotería es matemáticamente imposible de "ganar"** a largo plazo
- **Cualquier patrón aparente es estadísticamente insignificante**
- **El RL puede aprender correlaciones espurias** en datos históricos limitados
- **La expectativa de valor negativa es inherente** al diseño del juego

### **Lecciones Aprendidas**
1. **Limitaciones del ML/RL**: Incluso los algoritmos más avanzados no pueden crear causalidad donde no existe
2. **Importancia de la teoría**: La comprensión matemática fundamental es más valiosa que la sofisticación técnica
3. **Valor del escepticismo**: Cuestionar las afirmaciones de "sistemas ganadores" es esencial
4. **Aplicaciones reales**: El RL tiene valor en dominios con causalidad real, no en juegos de azar

### **Mensaje Final**
**Este proyecto valida científicamente que la lotería es un juego de azar puro, no un sistema de inversión. El verdadero valor está en el aprendizaje de técnicas avanzadas de data science y la comprensión de las limitaciones fundamentales de la probabilidad.**

</div>
