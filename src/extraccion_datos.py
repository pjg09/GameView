"""
Módulo de extracción de reseñas desde Steam API
"""

import os
import json
import time
import requests

from typing import Dict, List, Optional

def extraer_resenas_steam(app_id: int, nombre_juego: str, horas_minimas: int = 2, max_resenas: int = 700) -> Dict:
    """
    Extrae reseñas de Steam para un juego específico
    
    Args:
        app_id: ID del juego en Steam (ej: 413150 para Stardew Valley)
        nombre_juego: Nombre del juego para guardar archivos
        horas_minimas: Horas mínimas jugadas para considerar la reseña
        max_resenas: Número máximo de reseñas a extraer
    
    Returns:
        dict: Reseñas procesadas con metadata
    """
    
    print(f"Extrayendo reseñas de {nombre_juego} (App ID: {app_id})...")
    
    # URL base de la API de Steam
    base_url = "https://store.steampowered.com/appreviews/"
    
    # Parámetros de la petición
    params = {
        'json': 1,
        'filter': 'recent',  # Reseñas recientes
        'language': 'english',  # Solo inglés
        'num_per_page': 100,  # Máximo por petición
        'purchase_type': 'all',
        'cursor': '*'  # Cursor para paginación
    }
    
    resenas_validas = []
    cursor = '*'
    intentos = 0
    max_intentos = 20  # Aumentado para obtener 700 reseñas
    
    while len(resenas_validas) < max_resenas and intentos < max_intentos:
        params['cursor'] = cursor
        
        try:
            # Realizar petición
            response = requests.get(f"{base_url}{app_id}", params=params, timeout=10)
            
            if response.status_code != 200:
                print(f"Error en petición: Status {response.status_code}")
                break
            
            data = response.json()
            
            if not data.get('success', False):
                print(f"API retornó success=False")
                break
            
            reviews = data.get('reviews', [])
            
            if not reviews:
                print(f"No hay más reseñas disponibles")
                break
            
            # Filtrar reseñas según criterios
            for review in reviews:
                # Verificar horas jugadas
                horas_jugadas = review['author']['playtime_forever'] / 60  # Convertir minutos a horas
                
                if horas_jugadas >= horas_minimas:
                    # Extraer información relevante
                    resena_data = {
                        'review_id': review['recommendationid'],
                        'texto': review['review'],
                        'votado_positivo': review['voted_up'],
                        'horas_jugadas': round(horas_jugadas, 1),
                        'num_juegos_cuenta': review['author']['num_games_owned'],
                        'fecha': review['timestamp_created'],
                        'votos_utiles': review['votes_up'],
                        'votos_graciosos': review['votes_funny']
                    }
                    
                    resenas_validas.append(resena_data)
                    
                    if len(resenas_validas) >= max_resenas:
                        break
            
            # Obtener siguiente cursor
            cursor = data.get('cursor', None)
            if not cursor:
                break
            
            intentos += 1
            
            print(f"Reseñas válidas extraídas: {len(resenas_validas)}/{max_resenas}")
            
            # Esperar un poco para no saturar la API
            time.sleep(1.5)  # Aumentado el tiempo de espera
            
        except Exception as e:
            print(f"Error al extraer reseñas: {str(e)}")
            break
    
    # Limitar a exactamente max_resenas
    resenas_validas = resenas_validas[:max_resenas]
    
    resultado = {
        'juego': nombre_juego,
        'app_id': app_id,
        'total_resenas': len(resenas_validas),
        'resenas': resenas_validas
    }
    
    print(f"Total extraído: {len(resenas_validas)} reseñas de {nombre_juego}")
    
    return resultado


def guardar_resenas_raw(data: Dict, nombre_juego: str, ruta_base: str = 'data') -> str:
    """
    Guarda las reseñas extraídas en formato JSON
    
    Args:
        data: Diccionario con las reseñas
        nombre_juego: Nombre del juego (se usará como carpeta)
        ruta_base: Carpeta base donde guardar
    
    Returns:
        str: Ruta del archivo guardado
    """
    
    # Crear carpeta del juego si no existe
    nombre_carpeta = nombre_juego.lower().replace(' ', '_').replace(':', '')
    ruta_juego = os.path.join(ruta_base, nombre_carpeta)
    os.makedirs(ruta_juego, exist_ok=True)
    
    # Guardar archivo
    ruta_archivo = os.path.join(ruta_juego, 'reviews_raw.json')
    
    with open(ruta_archivo, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"Reseñas guardadas en: {ruta_archivo}")
    
    return ruta_archivo


def cargar_resenas_raw(nombre_juego: str, ruta_base: str = 'data') -> Optional[Dict]:
    """
    Carga reseñas previamente guardadas
    
    Args:
        nombre_juego: Nombre del juego
        ruta_base: Carpeta base donde buscar
    
    Returns:
        dict o None: Datos cargados o None si no existe
    """
    
    nombre_carpeta = nombre_juego.lower().replace(' ', '_').replace(':', '')
    ruta_archivo = os.path.join(ruta_base, nombre_carpeta, 'reviews_raw.json')
    
    if not os.path.exists(ruta_archivo):
        return None
    
    with open(ruta_archivo, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data


# Lista de juegos a precargar
JUEGOS_PRECARGAR = [
    # Shooters
    {'nombre': 'Counter-Strike 2', 'app_id': 730, 'genero': 'Shooter'},
    {'nombre': 'Apex Legends', 'app_id': 1172470, 'genero': 'Shooter'},
    {'nombre': 'Rainbow Six Siege', 'app_id': 359550, 'genero': 'Shooter'},
    {'nombre': 'Team Fortress 2', 'app_id': 440, 'genero': 'Shooter'},
    {'nombre': 'Left 4 Dead 2', 'app_id': 550, 'genero': 'Shooter'},
    
    # RPGs
    {'nombre': 'Elden Ring', 'app_id': 1245620, 'genero': 'RPG'},
    {'nombre': 'Baldurs Gate 3', 'app_id': 1086940, 'genero': 'RPG'},
    {'nombre': 'Cyberpunk 2077', 'app_id': 1091500, 'genero': 'RPG'},
    {'nombre': 'Skyrim', 'app_id': 72850, 'genero': 'RPG'},
    {'nombre': 'The Witcher 3', 'app_id': 292030, 'genero': 'RPG'},
    
    # Indies/Casual
    {'nombre': 'Stardew Valley', 'app_id': 413150, 'genero': 'Indie'},
    {'nombre': 'Hades', 'app_id': 1145360, 'genero': 'Indie'},
    {'nombre': 'Hollow Knight', 'app_id': 367520, 'genero': 'Indie'},
    {'nombre': 'Celeste', 'app_id': 504230, 'genero': 'Indie'},
    {'nombre': 'Terraria', 'app_id': 105600, 'genero': 'Indie'},
    
    # Multijugador/Social
    {'nombre': 'Dota 2', 'app_id': 570, 'genero': 'Multiplayer'},
    {'nombre': 'Among Us', 'app_id': 945360, 'genero': 'Multiplayer'},
    {'nombre': 'Fall Guys', 'app_id': 1097150, 'genero': 'Multiplayer'},
    {'nombre': 'PUBG', 'app_id': 578080, 'genero': 'Multiplayer'},
    {'nombre': 'Rust', 'app_id': 252490, 'genero': 'Multiplayer'},
]