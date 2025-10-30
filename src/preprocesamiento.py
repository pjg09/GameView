"""
Módulo de preprocesamiento de texto con NLP
"""

import re
import os
import json
import nltk

from typing import List, Dict
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Inicializar componentes de NLTK
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Añadir palabras comunes de gaming que no aportan valor
stop_words_custom = stop_words.union({
    'game', 'play', 'played', 'playing', 'player', 'get', 'got', 'one', 'would', 'could', 'like', 'really'
})


def limpiar_texto(texto: str) -> str:
    """
    Limpia el texto removiendo URLs, emojis y caracteres especiales
    
    Args:
        texto: Texto original de la reseña
    
    Returns:
        str: Texto limpio
    """
    
    # Convertir a minúsculas
    texto = texto.lower()
    
    # Remover URLs
    texto = re.sub(r'http\S+|www\S+|https\S+', '', texto, flags=re.MULTILINE)
    
    # Remover menciones y hashtags
    texto = re.sub(r'@\w+|#\w+', '', texto)
    
    # Remover emojis (rango Unicode)
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # símbolos & pictogramas
        "\U0001F680-\U0001F6FF"  # transporte & símbolos
        "\U0001F1E0-\U0001F1FF"  # banderas
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE
    )
    texto = emoji_pattern.sub(r'', texto)
    
    # Remover caracteres especiales pero mantener letras y espacios
    texto = re.sub(r'[^a-z\s]', ' ', texto)
    
    # Remover espacios múltiples
    texto = re.sub(r'\s+', ' ', texto)
    
    return texto.strip()


def tokenizar_y_lematizar(texto: str) -> List[str]:
    """
    Tokeniza el texto y aplica lematización
    
    Args:
        texto: Texto limpio
    
    Returns:
        list: Lista de tokens lematizados
    """
    
    # Tokenizar
    tokens = word_tokenize(texto)
    
    # Remover stopwords y lematizar (MENOS AGRESIVO)
    tokens_procesados = []
    
    for token in tokens:
        # Verificar que el token tenga al menos 2 caracteres y no sea stopword muy común
        if len(token) >= 2 and token not in stop_words_custom:
            # Lematizar
            token_lematizado = lemmatizer.lemmatize(token)
            tokens_procesados.append(token_lematizado)
    
    return tokens_procesados


def preprocesar_resena(texto: str, min_palabras: int = 3) -> str:
    """
    Pipeline completo de preprocesamiento
    
    Args:
        texto: Texto original de la reseña
        min_palabras: Número mínimo de palabras después del preprocesamiento
    
    Returns:
        str: Texto preprocesado unido o string vacío si no cumple criterios
    """
    
    # Validación inicial: descartar reseñas extremadamente cortas
    if len(texto.strip()) < 10:  # Menos de 10 caracteres
        return ""
    
    # Paso 1: Limpiar texto
    texto_limpio = limpiar_texto(texto)
    
    if not texto_limpio or len(texto_limpio) < 5:
        return ""
    
    # Paso 2: Tokenizar y lematizar
    tokens = tokenizar_y_lematizar(texto_limpio)
    
    # Paso 3: Filtrar por cantidad mínima de palabras
    if len(tokens) < min_palabras:
        return ""
    
    # Filtrar tokens extremadamente cortos o largos
    tokens = [t for t in tokens if 2 <= len(t) <= 25]
    
    # Verificar nuevamente después del filtro
    if len(tokens) < min_palabras:
        return ""
    
    # Paso 4: Unir tokens de nuevo en string
    texto_procesado = ' '.join(tokens)
    
    return texto_procesado


def preprocesar_todas_resenas(data: Dict, min_palabras: int = 3) -> Dict:
    """
    Preprocesa todas las reseñas de un juego
    
    Args:
        data: Diccionario con reseñas crudas
        min_palabras: Número mínimo de palabras después del preprocesamiento
    
    Returns:
        dict: Diccionario con reseñas preprocesadas
    """
    
    print(f"Preprocesando reseñas de {data['juego']}...")
    
    resenas_procesadas = []
    resenas_descartadas = 0
    
    for resena in data['resenas']:
        texto_original = resena['texto']
        texto_procesado = preprocesar_resena(texto_original, min_palabras)
        
        if texto_procesado:
            # Crear copia de la reseña con texto procesado
            resena_procesada = resena.copy()
            resena_procesada['texto_original'] = texto_original
            resena_procesada['texto_procesado'] = texto_procesado
            resenas_procesadas.append(resena_procesada)
        else:
            resenas_descartadas += 1
    
    resultado = {
        'juego': data['juego'],
        'app_id': data['app_id'],
        'total_resenas': len(resenas_procesadas),
        'resenas_descartadas': resenas_descartadas,
        'resenas': resenas_procesadas
    }
    
    print(f"Procesadas: {len(resenas_procesadas)} | Descartadas: {resenas_descartadas}")
    print(f"Tasa de retención: {(len(resenas_procesadas) / len(data['resenas']) * 100):.1f}%")
    
    return resultado


def guardar_resenas_procesadas(data: Dict, nombre_juego: str, ruta_base: str = 'data') -> str:
    """
    Guarda las reseñas preprocesadas en formato JSON
    
    Args:
        data: Diccionario con reseñas procesadas
        nombre_juego: Nombre del juego
        ruta_base: Carpeta base donde guardar
    
    Returns:
        str: Ruta del archivo guardado
    """
    
    nombre_carpeta = nombre_juego.lower().replace(' ', '_').replace(':', '')
    ruta_juego = os.path.join(ruta_base, nombre_carpeta)
    os.makedirs(ruta_juego, exist_ok=True)
    
    ruta_archivo = os.path.join(ruta_juego, 'reviews_processed.json')
    
    with open(ruta_archivo, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"Reseñas procesadas guardadas en: {ruta_archivo}")
    
    return ruta_archivo


def cargar_resenas_procesadas(nombre_juego: str, ruta_base: str = 'data') -> Dict:
    """
    Carga reseñas procesadas previamente guardadas
    
    Args:
        nombre_juego: Nombre del juego
        ruta_base: Carpeta base donde buscar
    
    Returns:
        dict: Datos cargados
    """
    
    nombre_carpeta = nombre_juego.lower().replace(' ', '_').replace(':', '')
    ruta_archivo = os.path.join(ruta_base, nombre_carpeta, 'reviews_processed.json')
    
    with open(ruta_archivo, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data