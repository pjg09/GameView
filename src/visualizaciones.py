"""
Módulo de visualizaciones (gráficas y WordClouds)
"""

import os
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from typing import Dict, List
from wordcloud import WordCloud
from sklearn.feature_extraction.text import TfidfVectorizer

# Configurar estilo de gráficas
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 10


def grafica_elbow_method(
    k_values: List[int],
    inercias: List[float],
    k_optimo: int,
    nombre_juego: str,
    ruta_base: str = 'data'
) -> str:
    """
    Genera y guarda la gráfica del Método del Codo (Elbow Method)
    
    Args:
        k_values: Lista de valores de k evaluados
        inercias: Lista de inercias correspondientes
        k_optimo: Valor de k óptimo seleccionado
        nombre_juego: Nombre del juego
        ruta_base: Carpeta base
    
    Returns:
        str: Ruta del archivo guardado
    """
    
    print(f"Generando gráfica Elbow Method...")
    
    plt.figure(figsize=(10, 6))
    
    # Graficar línea de inercia
    plt.plot(k_values, inercias, 'bo-', linewidth=2, markersize=8)
    
    # Línea vertical en k óptimo
    plt.axvline(x=k_optimo, color='red', linestyle='--', linewidth=2, label=f'k óptimo = {k_optimo}')
    
    # Etiquetas y título
    plt.xlabel('Número de Clusters (k)', fontsize=12, fontweight='bold')
    plt.ylabel('Inercia (Within-cluster sum of squares)', fontsize=12, fontweight='bold')
    plt.title('Método del Codo (Elbow Method)', fontsize=14, fontweight='bold')
    plt.xticks(k_values)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Guardar
    nombre_carpeta = nombre_juego.lower().replace(' ', '_').replace(':', '')
    ruta_juego = os.path.join(ruta_base, nombre_carpeta)
    ruta_archivo = os.path.join(ruta_juego, 'elbow_plot.png')
    
    plt.savefig(ruta_archivo, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Gráfica Elbow guardada en: {ruta_archivo}")
    
    return ruta_archivo


def grafica_silhouette_score(
    k_values: List[int],
    silhouette_scores: List[float],
    k_optimo: int,
    silhouette_optimo: float,
    nombre_juego: str,
    ruta_base: str = 'data'
) -> str:
    """
    Genera y guarda la gráfica de Silhouette Score
    
    Args:
        k_values: Lista de valores de k evaluados
        silhouette_scores: Lista de silhouette scores correspondientes
        k_optimo: Valor de k óptimo seleccionado
        silhouette_optimo: Silhouette score óptimo
        nombre_juego: Nombre del juego
        ruta_base: Carpeta base
    
    Returns:
        str: Ruta del archivo guardado
    """
    
    print(f"Generando gráfica Silhouette Score...")
    
    plt.figure(figsize=(10, 6))
    
    # Graficar línea de silhouette
    plt.plot(k_values, silhouette_scores, 'go-', linewidth=2, markersize=8)
    
    # Línea vertical en k óptimo
    plt.axvline(x=k_optimo, color='red', linestyle='--', linewidth=2, label=f'k óptimo = {k_optimo}')
    
    # Línea horizontal en score óptimo
    plt.axhline(y=silhouette_optimo, color='red', linestyle=':', linewidth=1.5, alpha=0.7)
    
    # Etiquetas y título
    plt.xlabel('Número de Clusters (k)', fontsize=12, fontweight='bold')
    plt.ylabel('Silhouette Score', fontsize=12, fontweight='bold')
    plt.title('Silhouette Score por k', fontsize=14, fontweight='bold')
    plt.xticks(k_values)
    plt.ylim(0, 1)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Guardar
    nombre_carpeta = nombre_juego.lower().replace(' ', '_').replace(':', '')
    ruta_juego = os.path.join(ruta_base, nombre_carpeta)
    ruta_archivo = os.path.join(ruta_juego, 'silhouette_plot.png')
    
    plt.savefig(ruta_archivo, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Gráfica Silhouette guardada en: {ruta_archivo}")
    
    return ruta_archivo


def visualizacion_tsne(
    coordenadas_2d: np.ndarray,
    labels: np.ndarray,
    nombre_juego: str,
    ruta_base: str = 'data'
) -> str:
    """
    Genera visualización t-SNE 2D de los clusters
    
    Args:
        coordenadas_2d: Coordenadas 2D de t-SNE
        labels: Etiquetas de cluster para cada punto
        nombre_juego: Nombre del juego
        ruta_base: Carpeta base
    
    Returns:
        str: Ruta del archivo guardado
    """
    
    print(f"Generando visualización t-SNE 2D...")
    
    plt.figure(figsize=(12, 8))
    
    # Obtener colores únicos para cada cluster
    n_clusters = len(np.unique(labels))
    colores = plt.cm.tab10(np.linspace(0, 1, n_clusters))
    
    # Graficar cada cluster
    for cluster_id in range(n_clusters):
        mask = labels == cluster_id
        plt.scatter(
            coordenadas_2d[mask, 0],
            coordenadas_2d[mask, 1],
            c=[colores[cluster_id]],
            label=f'Cluster {cluster_id}',
            alpha=0.6,
            s=50,
            edgecolors='black',
            linewidths=0.5
        )
    
    # Etiquetas y título
    plt.xlabel('t-SNE Dimensión 1', fontsize=12, fontweight='bold')
    plt.ylabel('t-SNE Dimensión 2', fontsize=12, fontweight='bold')
    plt.title('Visualización de Clusters (t-SNE)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10, loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Guardar
    nombre_carpeta = nombre_juego.lower().replace(' ', '_').replace(':', '')
    ruta_juego = os.path.join(ruta_base, nombre_carpeta)
    ruta_archivo = os.path.join(ruta_juego, 'clusters_2d.png')
    
    plt.savefig(ruta_archivo, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualización t-SNE guardada en: {ruta_archivo}")
    
    return ruta_archivo


def generar_wordcloud_cluster(
    tfidf_matrix: np.ndarray,
    vectorizer: TfidfVectorizer,
    cluster_id: int,
    labels: np.ndarray,
    nombre_juego: str,
    ruta_base: str = 'data',
    max_words: int = 50
) -> str:
    """
    Genera WordCloud para un cluster específico
    
    Args:
        tfidf_matrix: Matriz TF-IDF
        vectorizer: Vectorizador TF-IDF
        cluster_id: ID del cluster
        labels: Etiquetas de cluster
        nombre_juego: Nombre del juego
        ruta_base: Carpeta base
        max_words: Número máximo de palabras en el WordCloud
    
    Returns:
        str: Ruta del archivo guardado
    """
    
    print(f"Generando WordCloud para Cluster {cluster_id}...")
    
    # Obtener índices del cluster
    cluster_indices = np.where(labels == cluster_id)[0]
    
    # Obtener vectores del cluster
    cluster_vectors = tfidf_matrix[cluster_indices]
    
    # Sumar scores TF-IDF de todas las reseñas del cluster
    tfidf_sum = np.asarray(cluster_vectors.sum(axis=0)).flatten()
    
    # Obtener nombres de features
    feature_names = vectorizer.get_feature_names_out()
    
    # Crear diccionario palabra: score
    word_scores = {feature_names[i]: tfidf_sum[i] for i in range(len(feature_names))}
    
    # Crear WordCloud
    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='white',
        colormap='viridis',
        max_words=max_words,
        relative_scaling=0.5,
        min_font_size=10
    ).generate_from_frequencies(word_scores)
    
    # Crear figura
    plt.figure(figsize=(12, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(f'Cluster {cluster_id} - Top Palabras Clave', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    
    # Guardar
    nombre_carpeta = nombre_juego.lower().replace(' ', '_').replace(':', '')
    ruta_juego = os.path.join(ruta_base, nombre_carpeta)
    ruta_archivo = os.path.join(ruta_juego, f'wordcloud_cluster_{cluster_id}.png')
    
    plt.savefig(ruta_archivo, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"WordCloud guardado en: {ruta_archivo}")
    
    return ruta_archivo


def grafica_distribucion_clusters(
    clusters_info: List[Dict],
    nombre_juego: str,
    ruta_base: str = 'data'
) -> str:
    """
    Genera gráfica de distribución de reseñas por cluster (pie chart)
    
    Args:
        clusters_info: Información de clusters
        nombre_juego: Nombre del juego
        ruta_base: Carpeta base
    
    Returns:
        str: Ruta del archivo guardado
    """
    
    print(f"Generando gráfica de distribución de clusters...")
    
    # Extraer datos
    cluster_ids = [c['cluster_id'] for c in clusters_info]
    tamanos = [c['tamano'] for c in clusters_info]
    porcentajes = [c['porcentaje'] for c in clusters_info]
    
    # Crear pie chart
    plt.figure(figsize=(10, 8))
    
    colores = plt.cm.tab10(np.linspace(0, 1, len(cluster_ids)))
    
    wedges, texts, autotexts = plt.pie(
        tamanos,
        labels=[f'Cluster {i}\n({p:.1f}%)' for i, p in zip(cluster_ids, porcentajes)],
        colors=colores,
        autopct='%d',
        startangle=90,
        textprops={'fontsize': 11, 'fontweight': 'bold'}
    )
    
    # Mejorar formato de texto
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    
    plt.title('Distribución de Reseñas por Cluster', fontsize=14, fontweight='bold', pad=20)
    plt.axis('equal')
    plt.tight_layout()
    
    # Guardar
    nombre_carpeta = nombre_juego.lower().replace(' ', '_').replace(':', '')
    ruta_juego = os.path.join(ruta_base, nombre_carpeta)
    ruta_archivo = os.path.join(ruta_juego, 'distribucion_clusters.png')
    
    plt.savefig(ruta_archivo, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Gráfica de distribución guardada en: {ruta_archivo}")
    
    return ruta_archivo


def generar_todas_visualizaciones(
    optimal_k_data: Dict,
    clusters_info: List[Dict],
    tfidf_matrix: np.ndarray,
    vectorizer: TfidfVectorizer,
    labels: np.ndarray,
    coordenadas_tsne: np.ndarray,
    nombre_juego: str,
    ruta_base: str = 'data'
) -> None:
    """
    Genera todas las visualizaciones requeridas
    
    Args:
        optimal_k_data: Datos de optimización de k
        clusters_info: Información de clusters
        tfidf_matrix: Matriz TF-IDF
        vectorizer: Vectorizador
        labels: Etiquetas de cluster
        coordenadas_tsne: Coordenadas t-SNE
        nombre_juego: Nombre del juego
        ruta_base: Carpeta base
    """
    
    print(f"Generando todas las visualizaciones para {nombre_juego}...")
    
    # 1. Gráfica Elbow Method
    grafica_elbow_method(
        optimal_k_data['k_values'],
        optimal_k_data['inercias'],
        optimal_k_data['k_optimo'],
        nombre_juego,
        ruta_base
    )
    
    # 2. Gráfica Silhouette Score
    grafica_silhouette_score(
        optimal_k_data['k_values'],
        optimal_k_data['silhouette_scores'],
        optimal_k_data['k_optimo'],
        optimal_k_data['silhouette_optimo'],
        nombre_juego,
        ruta_base
    )
    
    # 3. Visualización t-SNE
    visualizacion_tsne(
        coordenadas_tsne,
        labels,
        nombre_juego,
        ruta_base
    )
    
    # 4. WordClouds por cluster
    n_clusters = len(clusters_info)
    for cluster_id in range(n_clusters):
        generar_wordcloud_cluster(
            tfidf_matrix,
            vectorizer,
            cluster_id,
            labels,
            nombre_juego,
            ruta_base
        )
    
    # 5. Distribución de clusters
    grafica_distribucion_clusters(
        clusters_info,
        nombre_juego,
        ruta_base
    )
    
    print(f"Todas las visualizaciones generadas para {nombre_juego}")