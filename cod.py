import json
import re
import http.server
import socketserver
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer


def descargar_recursos():
    recursos = [
        ("punkt", "tokenizers"),
        ("punkt_tab", "tokenizers"),
        ("stopwords", "corpora"),
        ("wordnet", "corpora"),
        ("omw-1.4", "corpora"),
    ]

    for recurso, carpeta in recursos:
        try:
            nltk.data.find(f"{carpeta}/{recurso}")
        except LookupError:
            nltk.download(recurso, quiet=True)


def normalizar_texto(tokens):
    # Entiende siglas en mayúsculas, minúsculas o mixtas y las normaliza de forma uniforme.
    expansiones = {
        "onu": "organización_de_las_naciones_unidas",
        "ue": "unión_europea",
        "otn": "organización_del_tratado_del_norte",
        "otan": "organización_del_tratado_del_atlántico_norte",
        "eeuu": "estados_unidos_de_américa",
        "usa": "estados_unidos_de_américa",
        "oms": "organización_mundial_de_la_salud",
        "omc": "organización_mundial_del_comercio",
        "oea": "organización_de_los_estados_americanos",
        "fmi": "fondo_monetario_internacional",
        "bm": "banco_mundial",
        "bid": "banco_interamericano_de_desarrollo",
        "unesco": "organización_de_las_naciones_unidas_para_la_educación_la_ciencia_y_la_cultura",
        "unicef": "fondo_de_las_naciones_unidas_para_la_infancia",
        "pnuma": "programa_de_las_naciones_unidas_para_el_medio_ambiente",
        "mercosur": "mercado_común_del_sur",
        "tlcan": "tratado_de_libre_comercio_de_américa_del_norte",
        "nasa": "administración_nacional_de_aeronáutica_y_el_espacio",
        "esa": "agencia_espacial_europea",
        "cia": "agencia_central_de_inteligencia",
        "fbi": "oficina_federal_de_investigación",
        "interpol": "organización_internacional_de_policía_criminal",
        "ong": "organización_no_gubernamental",
        "pib": "producto_interno_bruto",
        "ipc": "índice_de_precios_al_consumidor",
        "tlc": "tratado_de_libre_comercio",
        "adn": "ácido_desoxirribonucleico",
        "arn": "ácido_ribonucleico",
        "tic": "tecnologías_de_la_información_y_la_comunicación",
        "ia": "inteligencia_artificial",
        "led": "diodo_emisor_de_luz",
        "laser": "amplificación_de_luz_por_emisión_estimulada_de_radiación",
        "ovni": "objeto_volador_no_identificado",
        "rae": "real_academia_española",
        "isv": "impuesto_sobre_el_valor_agregado",
        "iva": "impuesto_al_valor_agregado",
        "epn": "escuela_politécnica_nacional",
        
    }

    normalizado = []
    for word in tokens:
        word_norm = word.lower()
        word_norm = re.sub(r"[^a-záéíóúñü]", "", word_norm)
        if not word_norm:
            continue

        if word_norm in expansiones:
            normalizado.append(expansiones[word_norm])
        else:
            normalizado.append(word_norm)

    return normalizado


def procesar_texto(texto):
    tokens = word_tokenize(texto)
    tokens_normalizados = normalizar_texto(tokens)

    lematizador = WordNetLemmatizer()
    lemas = [lematizador.lemmatize(word) for word in tokens_normalizados]

    stemmer = PorterStemmer()
    stem_words = [stemmer.stem(word) for word in tokens_normalizados]

    return tokens, tokens_normalizados, lemas, stem_words


def procesar_una_opcion(texto, accion):
    tokens, tokens_normalizados, lemas, stem_words = procesar_texto(texto)

    opciones = {
        "tokenizar": tokens,
        "normalizar": tokens_normalizados,
        "lematizar": lemas,
        "stemming": stem_words,
    }

    return opciones.get(accion, tokens)


class PLNHandler(http.server.SimpleHTTPRequestHandler):
    def send_cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_cors_headers()
        self.end_headers()

    def do_GET(self):
        if self.path in {"/", "/index.html"}:
            self.path = "/alter.html"
        return super().do_GET()

    def do_POST(self):
        if self.path != "/process":
            return self.send_error(404, "Ruta no encontrada")

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8")
        data = json.loads(body)
        texto = data.get("text", "")
        accion = data.get("action", "tokenizar")

        resultado = procesar_una_opcion(texto, accion)
        respuesta = {"action": accion, "result": resultado}

        self.send_response(200)
        self.send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(json.dumps(respuesta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def main():
    descargar_recursos()

    puerto = 8000
    with socketserver.TCPServer(("127.0.0.1", puerto), PLNHandler) as httpd:
        print(f"Servidor iniciado en http://127.0.0.1:{puerto}")
        print("Abre esa dirección en tu navegador y usa la interfaz.")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
