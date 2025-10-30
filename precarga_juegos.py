"""
Script de precarga de datos para GameView
Ejecutar UNA VEZ antes de la presentación
Autor: GameView Project
"""

import sys
import time

from src.visualizaciones import generar_todas_visualizaciones
from src.extraccion_datos import extraer_resenas_steam, guardar_resenas_raw, JUEGOS_PRECARGAR
from src.preprocesamiento import preprocesar_todas_resenas, guardar_resenas_procesadas
from src.feature_engineering import (
    extraer_features_adicionales,
    extraer_features_temas,
    combinar_features
)
from src.clustering import (
    vectorizar_resenas,
    reducir_dimensionalidad_lsa,
    encontrar_k_optimo,
    entrenar_kmeans_final,
    extraer_caracteristicas_clusters,
    reducir_dimensionalidad_tsne,
    guardar_resultados_clustering
)

def procesar_juego(juego_info: dict) -> bool:
    """
    Procesa un juego completo con feature engineering avanzado
    """
    
    nombre = juego_info['nombre']
    app_id = juego_info['app_id']
    
    print(f"\n{'='*80}")
    print(f"PROCESANDO: {nombre} (App ID: {app_id})")
    print(f"{'='*80}\n")
    
    try:
        # PASO 1: Extraer reseñas
        print(f"PASO 1/8: Extracción de reseñas")
        data_raw = extraer_resenas_steam(app_id, nombre, horas_minimas=2, max_resenas=700)
        
        if data_raw['total_resenas'] < 100:
            print(f"ADVERTENCIA: Solo se extrajeron {data_raw['total_resenas']} reseñas")
            print(f"Saltando {nombre}...")
            return False
        
        guardar_resenas_raw(data_raw, nombre)
        time.sleep(2)
        
        # PASO 2: Preprocesamiento NLP
        print(f"\nPASO 2/8: Preprocesamiento NLP")
        data_procesada = preprocesar_todas_resenas(data_raw, min_palabras=3)
        
        if data_procesada['total_resenas'] < 100:
            print(f"Solo quedaron {data_procesada['total_resenas']} reseñas")
            print(f"Saltando {nombre}...")
            return False
        
        guardar_resenas_procesadas(data_procesada, nombre)
        
        # PASO 3: Vectorización TF-IDF
        print(f"\nPASO 3/8: Vectorización TF-IDF")
        textos_procesados = [r['texto_procesado'] for r in data_procesada['resenas']]
        tfidf_matrix, vectorizer = vectorizar_resenas(textos_procesados)
        
        # PASO 4: Feature Engineering (NUEVO)
        print(f"\nPASO 4/8: Feature Engineering Avanzado")
        features_adicionales = extraer_features_adicionales(data_procesada['resenas'])
        features_temas = extraer_features_temas(data_procesada['resenas'])
        
        # Combinar todas las features con pesos
        X_combined = combinar_features(
            tfidf_matrix, 
            features_adicionales, 
            features_temas,
            peso_tfidf=1.0,
            peso_metadata=3.0,  # Aumentado
            peso_temas=5.0      # Peso MUY alto para temas
        )
        
        # PASO 5: Reducción dimensional con LSA
        print(f"\nPASO 5/8: Reducción dimensional con LSA")
        X_reduced, svd_model = reducir_dimensionalidad_lsa(X_combined, n_components=150)
        
        # PASO 6: Optimización y clustering
        print(f"\nPASO 6/8: Optimización de k y clustering")
        optimal_k_results = encontrar_k_optimo(X_reduced, k_min=3, k_max=6)  # AJUSTADO
        k_optimo = optimal_k_results['k_optimo']
        
        kmeans = entrenar_kmeans_final(X_reduced, k_optimo)
        
        # PASO 7: Extracción de características
        print(f"\nPASO 7/8: Extracción de características de clusters")
        clusters_info = extraer_caracteristicas_clusters(
            tfidf_matrix,
            vectorizer,
            kmeans,
            data_procesada['resenas'],
            X_reduced,
            top_n=12
        )
        
        coordenadas_tsne = reducir_dimensionalidad_tsne(X_reduced)
        
        # Guardar resultados
        guardar_resultados_clustering(
            kmeans,
            vectorizer,
            tfidf_matrix,
            X_reduced,
            svd_model,
            optimal_k_results,
            clusters_info,
            coordenadas_tsne,
            nombre
        )
        
        # PASO 8: Visualizaciones
        print(f"\nPASO 8/8: Generación de visualizaciones")
        generar_todas_visualizaciones(
            optimal_k_results,
            clusters_info,
            tfidf_matrix,
            vectorizer,
            kmeans.labels_,
            coordenadas_tsne,
            nombre
        )
        
        print(f"\n{nombre} procesado exitosamente!")
        return True
        
    except Exception as e:
        print(f"\nERROR al procesar {nombre}: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Función principal"""
    
    print("""
                                                
               GAMEVIEW - PRECARGA CON FEATURE ENGINEERING         
                                                                          
      Estrategia Híbrida Avanzada:                                       
        • TF-IDF para contenido textual                                  
        • Features de temas específicos (bugs, gameplay, etc.)           
        • Features de metadata (sentimiento, horas, longitud)            
        • LSA para reducción dimensional                                 
        • K-Means optimizado                                                                                       

    """)
    
    respuesta = input("¿Deseas continuar? (s/n): ")
    
    if respuesta.lower() != 's':
        print("Precarga cancelada")
        return
    
    inicio = time.time()
    exitos = 0
    fallos = 0
    
    for i, juego in enumerate(JUEGOS_PRECARGAR, 1):
        print(f"\nProgreso: {i}/{len(JUEGOS_PRECARGAR)} juegos")
        
        if procesar_juego(juego):
            exitos += 1
        else:
            fallos += 1
        
        if i < len(JUEGOS_PRECARGAR):
            print(f"\nPausa de 5 segundos...")
            time.sleep(5)
    
    fin = time.time()
    duracion = (fin - inicio) / 60
    
    print(f"\n{'='*80}")
    print(f"PRECARGA COMPLETADA")
    print(f"{'='*80}")
    print(f"Exitosos: {exitos} | Fallos: {fallos}")
    print(f"Tiempo: {duracion:.1f} min")
    print(f"{'='*80}\n")
    
    if exitos > 0:
        print("¡Listo! Ejecuta: streamlit run app.py")


if __name__ == "__main__":
    main()