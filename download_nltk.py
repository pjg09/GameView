import nltk

print("Descargando recursos de NLTK")

nltk.download('punkt')          # Tokenizador
nltk.download('stopwords')      # Palabras vacías
nltk.download('wordnet')        # Lematizador
nltk.download('omw-1.4')        # Mapeos multilingües

print("Recursos descargados exitosamente")