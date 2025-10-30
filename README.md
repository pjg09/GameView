# GameView - Sistema de Análisis de Reseñas de Videojuegos

## Descripción del Proyecto

**GameView** es un sistema de análisis de reseñas de videojuegos que utiliza técnicas de **aprendizaje automático no supervisado** (clustering K-Means) y **Procesamiento de Lenguaje Natural (NLP)** para agrupar y analizar opiniones de jugadores extraídas de Steam.

Este proyecto fue desarrollado como proyecto final para la materia de Inteligencia Artificial, integrando dos temas principales:
- **Clustering No Supervisado** (K-Means)
- **Procesamiento de Lenguaje Natural** (NLP con NLTK)

## Características Principales

**Extracción Automática de Datos:** 300 reseñas por juego desde Steam API  
**Preprocesamiento NLP Completo:** Pipeline de limpieza, tokenización y lematización  
**Vectorización TF-IDF:** Transformación de texto a representación numérica  
**Clustering Optimizado:** Selección automática del número óptimo de clusters  
**Visualizaciones Profesionales:** Gráficas del Elbow Method, Silhouette Score, t-SNE y WordClouds  
**Dashboard Interactivo:** Interfaz web con Streamlit para exploración de resultados  

## Tecnologías Utilizadas

- **Python 3.x**
- **NLTK** - Procesamiento de lenguaje natural
- **Scikit-learn** - Clustering y vectorización
- **Streamlit** - Dashboard interactivo
- **Matplotlib / Seaborn** - Visualizaciones
- **WordCloud** - Nubes de palabras
- **Pandas / NumPy** - Manipulación de datos
- **Requests** - Consumo de Steam API

## Estructura del Proyecto
GameView/
│
├── data/                       # Datos precargados (20 juegos)
│   ├── counter_strike_2/
│   ├── stardew_valley/
│   └── ... (18 juegos más)
│
├── src/                        # Código fuente modular
│   ├── extraccion_datos.py    # Extracción desde Steam API
│   ├── preprocesamiento.py    # Pipeline NLP
│   ├── clustering.py          # K-Means y optimización
│   └── visualizaciones.py     # Gráficas y WordClouds
│
├── precarga_juegos.py         # Script de precarga (ejecutar UNA VEZ)
├── app.py                     # Dashboard Streamlit
├── requirements.txt           # Dependencias
└── README.md                  # Documentación

---

## Instalación y Configuración

### **Paso 1: Clonar o descargar el proyecto**

Descarga todos los archivos del proyecto en una carpeta llamada `GameView`.

### **Paso 2: Crear entorno virtual (recomendado)**

python -m venv venv

**Activar el entorno virtual:**

**Windows (CMD):**

venv\Scripts\activate

### **Paso 3: Instalar dependencias**

pip install -r requirements.txt

### **Paso 4: Descargar recursos de NLTK**

Ejecuta Python y descarga los recursos necesarios:

import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

## Uso del Sistema

### **1. Precarga de Datos (EJECUTAR UNA VEZ)**

Este script extraerá y procesará las reseñas de los 20 juegos seleccionados:

python precarga_juegos.py


**Tiempo estimado:** 20 - 40 minutos
**Resultado:** Carpetas con todos los datos procesados en `data/`

**Nota:** Este paso solo se ejecuta una vez. Después, todos los datos estarán disponibles instantáneamente.

### **2. Ejecutar el Dashboard**

Una vez completada la precarga, ejecuta el dashboard:

streamlit run app.py

El dashboard se abrirá automáticamente en tu navegador en `http://localhost:8501`

## Juegos Incluidos

El proyecto incluye 20 juegos populares distribuidos en 4 géneros:

### **Shooters (5)**
- Counter-Strike 2
- Apex Legends
- Rainbow Six Siege
- Team Fortress 2
- Left 4 Dead 2

### **RPGs (5)**
- Elden Ring
- Baldur's Gate 3
- Cyberpunk 2077
- The Elder Scrolls V: Skyrim
- The Witcher 3

### **Indie/Casual (5)**
- Stardew Valley
- Hades
- Hollow Knight
- Celeste
- Terraria

### **Multijugador/Social (5)**
- Dota 2
- Among Us
- Fall Guys
- PUBG
- Rust

## Metodología

### **Pipeline de Procesamiento**

1. **Extracción de Datos**
   - Fuente: Steam API
   - Cantidad: 700 reseñas por juego
   - Filtros: Mínimo 2 horas jugadas, solo inglés

2. **Preprocesamiento NLP**
   - Conversión a minúsculas
   - Remoción de URLs, emojis y caracteres especiales
   - Tokenización
   - Eliminación de stopwords
   - Lematización
   - Filtro de mínimo 3 palabras

3. **Vectorización TF-IDF**
   - max_features=1500
   - ngram_range=(1,2)
   - norm='l2'
   - sublinear_tf=True

4. **Clustering K-Means**
   - Rango de k: 3 a 6
   - Métricas: Elbow Method + Silhouette Score
   - Selección: k con mayor Silhouette Score

5. **Visualizaciones**
   - Gráficas de optimización (Elbow, Silhouette)
   - Distribución de clusters
   - t-SNE 2D
   - WordClouds por cluster

---

## Interpretación de Resultados

### **Métricas Clave**

- **Silhouette Score:**
  - **0.15 - 0.30**: Clustering aceptable para análisis de texto (lo más común en este proyecto)
  - **0.05 - 0.15**: Estructura débil pero interpretable (esperado en reseñas)
  - **< 0.05**: Clusters muy difusos (indica alta variabilidad en datos)

**IMPORTANTE:** En análisis de reseñas de videojuegos, Silhouette Scores bajos (0.05-0.25) son **normales y esperados** debido a:
- Alta dimensionalidad del texto
- Overlap semántico entre reseñas
- Naturaleza multifacética de las opiniones

**Lo relevante es la interpretabilidad de los clusters**, no el score absoluto.

- **Inercia:**
  - Suma de distancias al cuadrado de cada punto a su centroide
  - Menor inercia = clusters más compactos
  - Se usa para el Método del Codo

### **Clusters Típicos Encontrados**

Los clusters suelen representar:
- Reseñas enfocadas en aspectos positivos generales
- Críticas sobre bugs o problemas técnicos
- Análisis de mecánicas de gameplay
- Comentarios sobre historia y narrativa
- Opiniones sobre relación calidad-precio
- Evaluaciones de gráficos y arte

## Notas Importantes

**Limitaciones de Steam API:**
- Rate limits: ~200 peticiones por 5 minutos
- El script de precarga incluye pausas automáticas

**Requisitos de Hardware:**
- Mínimo 4GB RAM
- Espacio en disco: ~500MB para los 20 juegos

**Tiempo de Ejecución:**
- Precarga: 2-3 horas
- Dashboard: Instantáneo (< 1 segundo por juego)             