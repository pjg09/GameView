"""
Módulo de ingeniería de características avanzada
Combina TF-IDF con features adicionales para mejorar clustering
"""

import numpy as np

from typing import List, Dict, Tuple
from scipy.sparse import hstack, csr_matrix
from sklearn.preprocessing import StandardScaler

def extraer_features_adicionales(resenas_data: List[Dict]) -> np.ndarray:
    """
    Extrae features adicionales de metadata de reseñas
    
    Args:
        resenas_data: Lista de reseñas con metadata
    
    Returns:
        ndarray: Matriz de features adicionales normalizadas
    """
    
    print(f"Extrayendo features adicionales...")
    
    features = []
    
    for resena in resenas_data:
        # Feature 1: Sentimiento (positivo=1, negativo=-1)
        sentimiento = 1.0 if resena['votado_positivo'] else -1.0
        
        # Feature 2: Horas jugadas (normalizada logarítmicamente)
        horas = resena['horas_jugadas']
        horas_log = np.log1p(horas)  # log(1 + horas) para evitar log(0)
        
        # Feature 3: Longitud del texto procesado
        longitud = len(resena['texto_procesado'].split())
        longitud_log = np.log1p(longitud)
        
        # Feature 4: Longitud del texto original
        longitud_original = len(resena['texto_original'])
        longitud_original_log = np.log1p(longitud_original)
        
        # Feature 5: Ratio de texto conservado (indica spam/low-effort)
        ratio_conservado = longitud / max(len(resena['texto_original'].split()), 1)
        
        features.append([
            sentimiento,
            horas_log,
            longitud_log,
            longitud_original_log,
            ratio_conservado
        ])
    
    features = np.array(features)
    
    # Normalizar features
    scaler = StandardScaler()
    features_normalized = scaler.fit_transform(features)
    
    print(f"Features adicionales extraídas: {features_normalized.shape}")
    
    return features_normalized


def detectar_palabras_tema(texto: str) -> Dict[str, float]:
    """
    Detecta la presencia de temas específicos en el texto
    
    Args:
        texto: Texto procesado
    
    Returns:
        dict: Scores por tema
    """
    
    # Definir palabras clave por tema
    temas = {
        'bugs_tecnico': ['bug', 'crash', 'glitch', 'broken', 'fix', 'issue', 'problem', 'error', 'fps', 'lag', 'performance'],
        'gameplay': ['gameplay', 'mechanic', 'control', 'combat', 'fight', 'weapon', 'skill', 'level', 'difficulty', 'challenge'],
        'historia': ['story', 'plot', 'character', 'narrative', 'quest', 'dialogue', 'ending', 'lore', 'world'],
        'grafico': ['graphic', 'visual', 'art', 'design', 'beautiful', 'animation', 'style', 'aesthetic'],
        'precio': ['price', 'worth', 'money', 'value', 'cheap', 'expensive', 'sale', 'discount'],
        'multijugador': ['multiplayer', 'online', 'server', 'matchmaking', 'team', 'pvp', 'coop', 'community'],
        'contenido': ['content', 'hour', 'length', 'short', 'long', 'replay', 'dlc', 'update'],
        'diversion': ['fun', 'enjoy', 'love', 'great', 'amazing', 'awesome', 'boring', 'tedious', 'addictive']
    }
    
    palabras = texto.lower().split()
    scores = {}
    
    for tema, keywords in temas.items():
        count = sum(1 for palabra in palabras if palabra in keywords)
        # Normalizar por longitud del texto
        scores[tema] = count / max(len(palabras), 1)
    
    return scores


def extraer_features_temas(resenas_data: List[Dict]) -> np.ndarray:
    """
    Extrae features basadas en temas para cada reseña
    
    Args:
        resenas_data: Lista de reseñas
    
    Returns:
        ndarray: Matriz de features de temas
    """
    
    print(f"Extrayendo features de temas...")
    
    features_temas = []
    
    for resena in resenas_data:
        scores = detectar_palabras_tema(resena['texto_procesado'])
        # Mantener orden consistente
        features_temas.append([
            scores['bugs_tecnico'],
            scores['gameplay'],
            scores['historia'],
            scores['grafico'],
            scores['precio'],
            scores['multijugador'],
            scores['contenido'],
            scores['diversion']
        ])
    
    features_temas = np.array(features_temas)
    
    # Normalizar
    scaler = StandardScaler()
    features_normalized = scaler.fit_transform(features_temas)
    
    print(f"Features de temas extraídas: {features_normalized.shape}")
    
    return features_normalized


def combinar_features(tfidf_matrix, features_adicionales: np.ndarray, features_temas: np.ndarray, 
                      peso_tfidf: float = 1.0, peso_metadata: float = 2.0, peso_temas: float = 3.0):
    """
    Combina TF-IDF con features adicionales y temas
    
    Args:
        tfidf_matrix: Matriz TF-IDF
        features_adicionales: Features de metadata
        features_temas: Features de temas
        peso_tfidf: Peso para TF-IDF
        peso_metadata: Peso para metadata
        peso_temas: Peso para temas (MÁS ALTO = más influencia)
    
    Returns:
        sparse matrix: Matriz combinada
    """
    
    print(f"Combinando todas las features...")
    print(f"Pesos: TF-IDF={peso_tfidf}, Metadata={peso_metadata}, Temas={peso_temas}")
    
    # Escalar features adicionales
    features_adicionales_scaled = features_adicionales * peso_metadata
    features_temas_scaled = features_temas * peso_temas
    
    # Escalar TF-IDF
    tfidf_scaled = tfidf_matrix * peso_tfidf
    
    # Convertir a sparse matrix
    features_adicionales_sparse = csr_matrix(features_adicionales_scaled)
    features_temas_sparse = csr_matrix(features_temas_scaled)
    
    # Concatenar horizontalmente
    X_combined = hstack([tfidf_scaled, features_temas_sparse, features_adicionales_sparse])
    
    print(f"Matriz combinada: {X_combined.shape}")
    
    return X_combined