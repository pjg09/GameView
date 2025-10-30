"""
Módulo de clustering con K-Means y optimización
"""
import os
import json
import pickle
import numpy as np

from scipy.sparse import issparse
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from typing import Dict, List, Tuple
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import Normalizer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

def vectorizar_resenas(textos_procesados: List[str]) -> Tuple[np.ndarray, TfidfVectorizer]:
    """
    Vectoriza los textos usando TF-IDF con parámetros específicos
    
    Args:
        textos_procesados: Lista de textos preprocesados
    
    Returns:
        tuple: (matriz TF-IDF, vectorizador entrenado)
    """
    
    print(f"Vectorizando {len(textos_procesados)} reseñas con TF-IDF...")
    
    # Configurar vectorizador TF-IDF optimizado para mejorar clustering
    vectorizer = TfidfVectorizer(
        max_features=1500,         # AUMENTADO para más vocabulario
        min_df=2,                  # REDUCIDO: más flexible
        max_df=0.85,               # AUMENTADO: permitir más palabras
        ngram_range=(1, 3),        # AMPLIADO: incluir trigramas para más contexto
        norm='l2',                 # Normalización L2
        use_idf=True,              # Usar IDF
        sublinear_tf=True,         # Escala logarítmica
        smooth_idf=True,           # Suavizar IDF
        token_pattern=r'\b[a-z]{2,}\b'  # Solo tokens alfabéticos de 2+ letras
    )
    
    # Ajustar y transformar
    tfidf_matrix = vectorizer.fit_transform(textos_procesados)
    
    print(f"Matriz TF-IDF creada: {tfidf_matrix.shape}")
    print(f"Vocabulario: {len(vectorizer.vocabulary_)} términos únicos")
    print(f"Densidad de la matriz: {(tfidf_matrix.nnz / (tfidf_matrix.shape[0] * tfidf_matrix.shape[1])) * 100:.2f}%")
    
    return tfidf_matrix, vectorizer


def reducir_dimensionalidad_lsa(X, n_components: int = 150) -> Tuple[np.ndarray, TruncatedSVD]:
    """
    Reduce dimensionalidad usando LSA (Latent Semantic Analysis) con TruncatedSVD
    
    Args:
        X: Matriz de features (puede ser sparse o densa)
        n_components: Número de componentes
    
    Returns:
        tuple: (matriz reducida, modelo SVD)
    """
    
    print(f"Aplicando LSA para reducción dimensional...")
    
    # Convertir a formato adecuado si es necesario
    if not issparse(X):
        X = csr_matrix(X)
    
    # Ajustar n_components
    max_components = min(X.shape[0], X.shape[1]) - 1
    n_components = min(n_components, max_components)
    
    # Aplicar TruncatedSVD
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=42,
        algorithm='randomized',
        n_iter=15  # Más iteraciones para mejor precisión
    )
    
    X_reduced = svd.fit_transform(X)
    
    # Normalizar
    normalizer = Normalizer(copy=False)
    X_reduced = normalizer.fit_transform(X_reduced)
    
    varianza_explicada = svd.explained_variance_ratio_.sum()
    
    print(f"Dimensionalidad reducida: {X.shape} → {X_reduced.shape}")
    print(f"Varianza explicada: {varianza_explicada*100:.2f}%")
    
    return X_reduced, svd


def encontrar_k_optimo(X: np.ndarray, k_min: int = 3, k_max: int = 6) -> Dict:
    """
    Encuentra el número óptimo de clusters usando Elbow Method y Silhouette Score
    
    Args:
        X: Matriz de features (ya reducida con LSA)
        k_min: Valor mínimo de k a evaluar
        k_max: Valor máximo de k a evaluar
    
    Returns:
        dict: Resultados de la optimización
    """
    
    print(f"Evaluando k óptimo (rango: {k_min} a {k_max})...")
    
    inercias = []
    silhouette_scores = []
    k_values = list(range(k_min, k_max + 1))
    
    for k in k_values:
        # Entrenar K-Means con más inicializaciones
        kmeans = KMeans(
            n_clusters=k,
            init='k-means++',
            n_init=30,              # AUMENTADO: más inicializaciones
            max_iter=500,
            random_state=42,
            algorithm='lloyd'
        )
        
        labels = kmeans.fit_predict(X)
        
        # Calcular inercia (Elbow Method)
        inercia = kmeans.inertia_
        inercias.append(inercia)
        
        # Calcular Silhouette Score
        if k > 1:
            silhouette = silhouette_score(X, labels, sample_size=min(5000, len(X)))
            silhouette_scores.append(silhouette)
        else:
            silhouette_scores.append(0)
        
        print(f"   k={k} | Inercia: {inercia:.2f} | Silhouette: {silhouette_scores[-1]:.4f}")
    
    # Seleccionar k óptimo: el que tiene mayor Silhouette Score
    k_optimo_idx = np.argmax(silhouette_scores)
    k_optimo = k_values[k_optimo_idx]
    silhouette_optimo = silhouette_scores[k_optimo_idx]
    
    resultados = {
        'k_values': k_values,
        'inercias': inercias,
        'silhouette_scores': silhouette_scores,
        'k_optimo': k_optimo,
        'silhouette_optimo': silhouette_optimo
    }
    
    print(f"K óptimo seleccionado: {k_optimo} (Silhouette: {silhouette_optimo:.4f})")
    
    return resultados


def entrenar_kmeans_final(X: np.ndarray, k: int) -> KMeans:
    """
    Entrena el modelo K-Means final con el k óptimo
    
    Args:
        X: Matriz de features reducida
        k: Número de clusters
    
    Returns:
        KMeans: Modelo entrenado
    """
    
    print(f"Entrenando K-Means final con k={k}...")
    
    kmeans = KMeans(
        n_clusters=k,
        init='k-means++',
        n_init=50,              # AUMENTADO 
        max_iter=1000,          # AUMENTADO
        random_state=42,
        algorithm='lloyd',
        tol=1e-5                # Tolerancia más estricta
    )
    
    kmeans.fit(X)
    
    print(f"Modelo K-Means entrenado")
    print(f"Inercia final: {kmeans.inertia_:.2f}")
    print(f"Iteraciones: {kmeans.n_iter_}")
    
    return kmeans


def extraer_caracteristicas_clusters(
    tfidf_matrix: np.ndarray,
    vectorizer: TfidfVectorizer,
    kmeans: KMeans,
    resenas_data: List[Dict],
    X_reduced: np.ndarray,
    top_n: int = 12
) -> List[Dict]:
    """
    Extrae características de cada cluster (palabras clave y reseñas ejemplo)
    
    Args:
        tfidf_matrix: Matriz TF-IDF original
        vectorizer: Vectorizador entrenado
        kmeans: Modelo K-Means entrenado
        resenas_data: Lista de reseñas con metadata
        X_reduced: Matriz reducida usada para clustering
        top_n: Número de palabras clave por cluster
    
    Returns:
        list: Lista de diccionarios con info de cada cluster
    """
    
    print(f"Extrayendo características de {kmeans.n_clusters} clusters...")
    
    labels = kmeans.labels_
    centroids = kmeans.cluster_centers_
    feature_names = vectorizer.get_feature_names_out()
    
    clusters_info = []
    
    for cluster_id in range(kmeans.n_clusters):
        # Obtener índices de reseñas en este cluster
        cluster_indices = np.where(labels == cluster_id)[0]
        
        # Calcular tamaño del cluster
        tamano = len(cluster_indices)
        porcentaje = (tamano / len(labels)) * 100
        
        # Obtener palabras clave usando la matriz TF-IDF ORIGINAL
        # Calcular el promedio de TF-IDF para este cluster
        cluster_tfidf = tfidf_matrix[cluster_indices]
        cluster_avg = np.asarray(cluster_tfidf.mean(axis=0)).flatten()
        
        # Ordenar por score
        top_indices = cluster_avg.argsort()[-top_n:][::-1]
        
        palabras_clave = []
        for idx in top_indices:
            palabra = feature_names[idx]
            score = cluster_avg[idx]
            palabras_clave.append({
                'palabra': palabra,
                'score': float(score)
            })
        
        # Obtener 5 reseñas más cercanas al centroide en espacio reducido
        if len(cluster_indices) > 0:
            # Calcular distancias al centroide en espacio reducido
            centroid = centroids[cluster_id]
            cluster_vectors = X_reduced[cluster_indices]
            distancias = np.linalg.norm(cluster_vectors - centroid, axis=1)
            
            # Obtener índices de las 5 más cercanas
            num_ejemplos = min(5, len(cluster_indices))
            top_local_indices = distancias.argsort()[:num_ejemplos]
            top_global_indices = cluster_indices[top_local_indices]
            
            resenas_ejemplo = []
            for idx in top_global_indices:
                resena = resenas_data[idx]
                resenas_ejemplo.append({
                    'texto_original': resena['texto_original'],
                    'texto_procesado': resena['texto_procesado'],
                    'votado_positivo': resena['votado_positivo'],
                    'horas_jugadas': resena['horas_jugadas']
                })
        else:
            resenas_ejemplo = []
        
        cluster_info = {
            'cluster_id': int(cluster_id),
            'tamano': int(tamano),
            'porcentaje': round(porcentaje, 2),
            'palabras_clave': palabras_clave,
            'resenas_ejemplo': resenas_ejemplo
        }
        
        clusters_info.append(cluster_info)
        
        print(f"   Cluster {cluster_id}: {tamano} reseñas ({porcentaje:.1f}%)")
    
    return clusters_info


def reducir_dimensionalidad_tsne(X: np.ndarray) -> np.ndarray:
    """
    Reduce dimensionalidad a 2D usando t-SNE para visualización
    
    Args:
        X: Matriz de features (ya reducida con LSA)
    
    Returns:
        ndarray: Coordenadas 2D
    """
    
    print(f"Reduciendo dimensionalidad con t-SNE...")
    
    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=min(50, len(X) - 1),  # Ajustar según tamaño
        max_iter=1500,
        learning_rate=200.0,
        init='pca',
        n_jobs=-1
    )
    
    coordenadas_2d = tsne.fit_transform(X)
    
    print(f"Reducción completada: {coordenadas_2d.shape}")
    
    return coordenadas_2d


def guardar_resultados_clustering(
    kmeans: KMeans,
    vectorizer: TfidfVectorizer,
    tfidf_matrix: np.ndarray,
    X_reduced: np.ndarray,
    svd_model: TruncatedSVD,
    optimizacion_results: Dict,
    clusters_info: List[Dict],
    coordenadas_tsne: np.ndarray,
    nombre_juego: str,
    ruta_base: str = 'data'
) -> None:
    """
    Guarda todos los resultados del clustering
    """
    
    nombre_carpeta = nombre_juego.lower().replace(' ', '_').replace(':', '')
    ruta_juego = os.path.join(ruta_base, nombre_carpeta)
    os.makedirs(ruta_juego, exist_ok=True)
    
    # Guardar modelo K-Means
    with open(os.path.join(ruta_juego, 'model.pkl'), 'wb') as f:
        pickle.dump(kmeans, f)
    
    # Guardar vectorizador
    with open(os.path.join(ruta_juego, 'vectorizer.pkl'), 'wb') as f:
        pickle.dump(vectorizer, f)
    
    # Guardar matriz TF-IDF
    with open(os.path.join(ruta_juego, 'tfidf_matrix.pkl'), 'wb') as f:
        pickle.dump(tfidf_matrix, f)
    
    # Guardar matriz reducida y modelo SVD
    with open(os.path.join(ruta_juego, 'X_reduced.pkl'), 'wb') as f:
        pickle.dump(X_reduced, f)
    
    with open(os.path.join(ruta_juego, 'svd_model.pkl'), 'wb') as f:
        pickle.dump(svd_model, f)
    
    # Guardar k óptimo
    with open(os.path.join(ruta_juego, 'optimal_k.json'), 'w') as f:
        json.dump({
            'k': optimizacion_results['k_optimo'],
            'silhouette': optimizacion_results['silhouette_optimo'],
            'k_values': optimizacion_results['k_values'],
            'inercias': optimizacion_results['inercias'],
            'silhouette_scores': optimizacion_results['silhouette_scores']
        }, f, indent=2)
    
    # Guardar información de clusters
    with open(os.path.join(ruta_juego, 'clusters.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'clusters': clusters_info,
            'labels': kmeans.labels_.tolist()
        }, f, ensure_ascii=False, indent=2)
    
    # Guardar coordenadas t-SNE
    with open(os.path.join(ruta_juego, 'tsne_coordinates.pkl'), 'wb') as f:
        pickle.dump(coordenadas_tsne, f)
    
    print(f"Resultados de clustering guardados en: {ruta_juego}")


def cargar_resultados_clustering(nombre_juego: str, ruta_base: str = 'data') -> Dict:
    """
    Carga todos los resultados del clustering
    
    Args:
        nombre_juego: Nombre del juego
        ruta_base: Carpeta base
    
    Returns:
        dict: Diccionario con todos los resultados
    """
    
    nombre_carpeta = nombre_juego.lower().replace(' ', '_').replace(':', '')
    ruta_juego = os.path.join(ruta_base, nombre_carpeta)
    
    # Cargar modelo
    with open(os.path.join(ruta_juego, 'model.pkl'), 'rb') as f:
        kmeans = pickle.load(f)
    
    # Cargar vectorizador
    with open(os.path.join(ruta_juego, 'vectorizer.pkl'), 'rb') as f:
        vectorizer = pickle.load(f)
    
    # Cargar matriz TF-IDF
    with open(os.path.join(ruta_juego, 'tfidf_matrix.pkl'), 'rb') as f:
        tfidf_matrix = pickle.load(f)
    
    # Cargar k óptimo
    with open(os.path.join(ruta_juego, 'optimal_k.json'), 'r') as f:
        optimal_k = json.load(f)
    
    # Cargar clusters
    with open(os.path.join(ruta_juego, 'clusters.json'), 'r', encoding='utf-8') as f:
        clusters_data = json.load(f)
    
    # Cargar coordenadas t-SNE
    with open(os.path.join(ruta_juego, 'tsne_coordinates.pkl'), 'rb') as f:
        coordenadas_tsne = pickle.load(f)
    
    return {
        'kmeans': kmeans,
        'vectorizer': vectorizer,
        'tfidf_matrix': tfidf_matrix,
        'optimal_k': optimal_k,
        'clusters': clusters_data,
        'coordenadas_tsne': coordenadas_tsne
    }