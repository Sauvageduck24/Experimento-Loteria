"""
Script para extraer datos históricos de la Lotería Nacional Española.
Extrae resultados desde 2007 hasta 2025, tipo jueves.
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time
import json
from datetime import datetime
import logging
import re
import os

# Crear carpeta data si no existe
if not os.path.exists('data'):
    os.makedirs('data')

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data/scraping.log'),
        logging.StreamHandler()
    ]
)

class ScraperLoteria:
    """
    Clase para extraer datos históricos de la Lotería Nacional Española.
    
    Propósito: Automatizar la extracción de resultados históricos de lotería
    desde la web oficial para análisis posterior.
    """
    
    def __init__(self):
        """Inicializa el scraper con configuración básica."""
        self.base_url = "https://loteria.es"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'es-ES,es;q=0.8,en-US;q=0.5,en;q=0.3',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        })
        self.data = []
        
    def extraer_datos_sorteo(self, url_sorteo):
        """
        Extrae los datos detallados de un sorteo específico.
        
        Args:
            url_sorteo (str): URL del sorteo individual
            
        Returns:
            dict: Diccionario con los datos del sorteo
        """
        try:
            response = self.session.get(url_sorteo, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extraer datos del sorteo
            datos_sorteo = {}
            
            # Buscar tabla de resultados
            tabla = soup.find('table', {'class': 'resultados'})
            if not tabla:
                # Buscar cualquier tabla que pueda contener resultados
                tablas = soup.find_all('table')
                for t in tablas:
                    if t.find('tr') and len(t.find_all('tr')) > 1:
                        tabla = t
                        break
            
            if tabla:
                filas = tabla.find_all('tr')
                for fila in filas:
                    celdas = fila.find_all(['td', 'th'])
                    if len(celdas) >= 2:
                        clave = celdas[0].get_text(strip=True)
                        valor = celdas[1].get_text(strip=True)
                        if clave and valor:  # Solo agregar si ambos tienen contenido
                            datos_sorteo[clave] = valor
            
            # Si no se encontraron datos en tablas, buscar en otros elementos
            if not datos_sorteo:
                # Buscar en divs o spans que puedan contener información
                elementos_info = soup.find_all(['div', 'span'], class_=re.compile(r'info|result|premio', re.I))
                for elem in elementos_info:
                    texto = elem.get_text(strip=True)
                    if ':' in texto:
                        partes = texto.split(':', 1)
                        if len(partes) == 2:
                            clave = partes[0].strip()
                            valor = partes[1].strip()
                            if clave and valor:
                                datos_sorteo[clave] = valor
            
            return datos_sorteo
            
        except requests.exceptions.Timeout:
            logging.warning(f"Timeout al extraer sorteo {url_sorteo}")
            return {}
        except requests.exceptions.RequestException as e:
            logging.warning(f"Error de red al extraer sorteo {url_sorteo}: {e}")
            return {}
        except Exception as e:
            logging.warning(f"Error general extrayendo sorteo {url_sorteo}: {e}")
            return {}
    
    def extraer_resultados_anteriores(self, desde_ano=2007, hasta_ano=2025, tipo="Jueves", extraer_detalles=True):
        """
        Extrae todos los resultados anteriores según los filtros especificados.
        
        Args:
            desde_ano (int): Año de inicio para la búsqueda
            hasta_ano (int): Año final para la búsqueda
            tipo (str): Tipo de sorteo (Jueves o Sábado)
            extraer_detalles (bool): Si se deben extraer datos detallados de cada sorteo
            
        Returns:
            list: Lista de diccionarios con los resultados
        """
        logging.info(f"Iniciando extracción desde {desde_ano} hasta {hasta_ano}, tipo: {tipo}, detalles: {extraer_detalles}")
        
        # URL de búsqueda
        url_busqueda = f"{self.base_url}/loteria/?fuseaction=anteriores"
        
        try:
            # Primero obtener la página de búsqueda para ver la estructura
            logging.info("Obteniendo página de búsqueda...")
            response = self.session.get(url_busqueda)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            logging.info(f"Página obtenida. Título: {soup.title.string if soup.title else 'Sin título'}")
            
            # Buscar el formulario de búsqueda
            formulario = soup.find('form')
            if formulario:
                logging.info("Formulario encontrado")
                
                # Preparar datos del formulario
                form_data = {}
                
                # Buscar campos del formulario
                campos = formulario.find_all(['input', 'select'])
                for campo in campos:
                    nombre = campo.get('name')
                    valor = campo.get('value', '')
                    tipo_campo = campo.get('type', 'text')
                    
                    if nombre:
                        logging.info(f"Campo encontrado: {nombre} = {valor} (tipo: {tipo_campo})")
                        
                        # Configurar valores según los parámetros de búsqueda
                        if 'desde' in nombre.lower() and 'temporada' in nombre.lower():
                            form_data[nombre] = str(desde_ano)
                        elif 'hasta' in nombre.lower() and 'temporada' in nombre.lower():
                            form_data[nombre] = str(hasta_ano)
                        elif 'tipo' in nombre.lower() and 'sorteo' in nombre.lower():
                            if tipo == "Jueves":
                                form_data[nombre] = "J"
                            elif tipo == "Sábado":
                                form_data[nombre] = "S"
                        elif nombre == 'fuseaction':
                            form_data[nombre] = 'anteriores'
                        elif tipo_campo == 'submit':
                            continue  # Saltar botones de submit
                        else:
                            form_data[nombre] = valor
                
                logging.info(f"Datos del formulario a enviar: {form_data}")
                
                # Enviar formulario
                logging.info("Enviando formulario de búsqueda...")
                response_post = self.session.post(url_busqueda, data=form_data)
                response_post.raise_for_status()
                
                # Procesar respuesta del formulario
                soup_post = BeautifulSoup(response_post.content, 'html.parser')
                logging.info(f"Respuesta del formulario obtenida. Título: {soup_post.title.string if soup_post.title else 'Sin título'}")
                
                # Buscar tabla de resultados en la respuesta
                self._procesar_tabla_resultados(soup_post, extraer_detalles)
                
            else:
                logging.warning("No se encontró formulario de búsqueda")
                # Intentar extraer datos directamente
                self._procesar_tabla_resultados(soup, extraer_detalles)
            
            logging.info(f"Extracción completada. Total de registros: {len(self.data)}")
            return self.data
            
        except Exception as e:
            logging.error(f"Error en la extracción principal: {e}")
            return []
    
    def _procesar_tabla_resultados(self, soup, extraer_detalles=True):
        """
        Procesa la tabla de resultados para extraer datos de lotería.
        
        Args:
            soup: Objeto BeautifulSoup con el contenido de la página
            extraer_detalles (bool): Si se deben extraer datos detallados
        """
        # Buscar todas las tablas en la página
        tablas = soup.find_all('table')
        logging.info(f"Encontradas {len(tablas)} tablas en la página")
        
        total_filas_procesadas = 0
        total_filas_validas = 0
        
        for i, tabla in enumerate(tablas):
            logging.info(f"Procesando tabla {i+1}")
            
            # Buscar filas en la tabla
            filas = tabla.find_all('tr')
            logging.info(f"Tabla {i+1}: {len(filas)} filas encontradas")
            
            # Debug: mostrar las primeras filas para entender la estructura
            if i == 1 and len(filas) > 0:  # Tabla principal
                logging.info("=== DEBUG: Analizando estructura de la tabla principal ===")
                for debug_j in range(min(5, len(filas))):
                    debug_celdas = filas[debug_j].find_all(['td', 'th'])
                    debug_textos = [celda.get_text(strip=True) for celda in debug_celdas]
                    logging.info(f"Fila {debug_j}: {len(debug_celdas)} celdas - {debug_textos}")
                logging.info("=== FIN DEBUG ===")
            
            # Procesar cada fila
            for j, fila in enumerate(filas):
                celdas = fila.find_all(['td', 'th'])
                total_filas_procesadas += 1
                
                # Verificar si es una fila de encabezado
                if j == 0:
                    texto_celdas = [celda.get_text(strip=True).lower() for celda in celdas]
                    if any(palabra in ' '.join(texto_celdas) for palabra in ['fecha', 'día', 'premio', 'serie']):
                        logging.info(f"Saltando fila de encabezado en tabla {i+1}")
                        continue
                
                # Procesar fila de datos - ser más permisivo con la validación
                if len(celdas) >= 2:  # Mínimo 2 columnas para datos básicos
                    try:
                        # Extraer datos básicos
                        fecha_texto = celdas[0].get_text(strip=True) if len(celdas) > 0 else ""
                        dia = celdas[1].get_text(strip=True) if len(celdas) > 1 else ""
                        primer_premio = celdas[2].get_text(strip=True) if len(celdas) > 2 else ""
                        fraccion = celdas[3].get_text(strip=True) if len(celdas) > 3 else ""
                        serie = celdas[4].get_text(strip=True) if len(celdas) > 4 else ""
                        segundo_premio = celdas[5].get_text(strip=True) if len(celdas) > 5 else ""
                        reintegros = celdas[6].get_text(strip=True) if len(celdas) > 6 else ""
                        
                        # Validación más permisiva - solo verificar que haya fecha y algún dato
                        if self._es_fila_valida_super_permisiva(fecha_texto, primer_premio, dia):
                            # Buscar enlace para datos detallados
                            enlace_detalle = None
                            if len(celdas) > 2:
                                enlace = celdas[2].find('a')
                                if enlace and enlace.get('href'):
                                    href = enlace.get('href')
                                    if href.startswith('http'):
                                        enlace_detalle = href
                                    else:
                                        enlace_detalle = self.base_url + href
                            
                            # Crear registro
                            registro = {
                                'fecha': fecha_texto,
                                'dia': dia,
                                'primer_premio': primer_premio,
                                'fraccion': fraccion,
                                'serie': serie,
                                'segundo_premio': segundo_premio,
                                'reintegros': reintegros,
                                'url_detalle': enlace_detalle
                            }
                            
                            # Extraer datos detallados si hay enlace y está habilitado
                            if enlace_detalle and extraer_detalles:
                                try:
                                    logging.debug(f"Extrayendo datos detallados de: {enlace_detalle}")
                                    datos_detalle = self.extraer_datos_sorteo(enlace_detalle)
                                    if datos_detalle:
                                        registro.update(datos_detalle)
                                    time.sleep(0.1)  # Pausa mínima
                                except Exception as e:
                                    logging.warning(f"No se pudieron extraer datos detallados de {enlace_detalle}: {e}")
                                    # Continuar sin datos detallados
                            
                            self.data.append(registro)
                            total_filas_validas += 1
                            
                            if total_filas_validas % 100 == 0:
                                logging.info(f"Progreso: {total_filas_validas} registros extraídos...")
                            
                            logging.debug(f"Extraído: {fecha_texto} - {primer_premio}")
                        else:
                            # Debug: mostrar por qué se rechazó la fila
                            if total_filas_procesadas <= 10:  # Solo las primeras 10 para no saturar el log
                                logging.info(f"Fila {j+1} rechazada: fecha='{fecha_texto}', premio='{primer_premio}', dia='{dia}'")
                            logging.debug(f"Fila {j+1} de tabla {i+1} no parece contener datos válidos: fecha='{fecha_texto}', premio='{primer_premio}', dia='{dia}'")
                    
                    except Exception as e:
                        logging.error(f"Error procesando fila {j+1} de tabla {i+1}: {e}")
                        continue
        
        logging.info(f"Procesamiento completado: {total_filas_procesadas} filas procesadas, {total_filas_validas} registros válidos extraídos")
    
    def _es_fila_valida_super_permisiva(self, fecha, primer_premio, dia):
        """
        Verifica si una fila contiene datos válidos de lotería (validación super permisiva).
        
        Args:
            fecha (str): Texto de la fecha
            primer_premio (str): Texto del primer premio
            dia (str): Texto del día
            
        Returns:
            bool: True si la fila parece válida
        """
        # Verificar que la fecha tenga algún formato de fecha (muy permisivo)
        if not fecha or len(fecha) < 5:  # Mínimo DD/MM
            return False
        
        # Verificar que haya algún dato de premio o día
        if not primer_premio and not dia:
            return False
        
        # Si hay primer premio, verificar que sea un número (con o sin punto decimal)
        if primer_premio:
            # Aceptar números con puntos (como 23.999) y números normales
            if not re.match(r'^\d+(\.\d+)?$', primer_premio):
                return False
        
        # Si hay día, verificar que tenga sentido
        if dia and len(dia) < 2:
            return False
        
        return True
    
    def _es_fila_valida(self, fecha, primer_premio):
        """
        Verifica si una fila contiene datos válidos de lotería (validación estricta).
        
        Args:
            fecha (str): Texto de la fecha
            primer_premio (str): Texto del primer premio
            
        Returns:
            bool: True si la fila parece válida
        """
        # Verificar que la fecha tenga formato DD/MM/YYYY
        if not re.match(r'\d{2}/\d{2}/\d{4}', fecha):
            return False
        
        # Verificar que el primer premio sea un número de 1-5 dígitos
        if not re.match(r'^\d{1,5}$', primer_premio):
            return False
        
        return True
    
    def guardar_datos(self, nombre_archivo="datos_loteria_raw.json"):
        """
        Guarda los datos extraídos en formato JSON.
        
        Args:
            nombre_archivo (str): Nombre del archivo de salida
        """
        try:
            ruta_completa = os.path.join('data', nombre_archivo)
            with open(ruta_completa, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, ensure_ascii=False, indent=2)
            logging.info(f"Datos guardados en {ruta_completa}")
        except Exception as e:
            logging.error(f"Error guardando datos: {e}")
    
    def guardar_csv(self, nombre_archivo="datos_loteria_raw.csv"):
        """
        Guarda los datos extraídos en formato CSV.
        
        Args:
            nombre_archivo (str): Nombre del archivo de salida
        """
        try:
            ruta_completa = os.path.join('data', nombre_archivo)
            df = pd.DataFrame(self.data)
            df.to_csv(ruta_completa, index=False, encoding='utf-8')
            logging.info(f"Datos guardados en {ruta_completa}")
        except Exception as e:
            logging.error(f"Error guardando CSV: {e}")


def main():
    """Función principal para ejecutar el scraping."""
    scraper = ScraperLoteria()
    
    # Configuración del scraping
    EXTRAER_DETALLES = False  # Cambiar a True si quieres datos detallados (más lento)
    
    # Extraer datos desde 2007 hasta 2025, tipo jueves
    resultados = scraper.extraer_resultados_anteriores(
        desde_ano=2007,
        hasta_ano=2025,
        tipo="Jueves",
        extraer_detalles=EXTRAER_DETALLES
    )
    
    if resultados:
        # Guardar en múltiples formatos
        scraper.guardar_datos()
        scraper.guardar_csv()
        
        print(f"\nExtracción completada exitosamente!")
        print(f"Total de registros extraídos: {len(resultados)}")
        print(f"Extracción de detalles: {'HABILITADA' if EXTRAER_DETALLES else 'DESHABILITADA'}")
        print("Archivos generados en carpeta 'data':")
        print("- data/datos_loteria_raw.json")
        print("- data/datos_loteria_raw.csv")
        print("- data/scraping.log")
        
        # Mostrar algunos ejemplos de datos extraídos
        if len(resultados) > 0:
            print(f"\nPrimer registro extraído:")
            primer_registro = resultados[0]
            for clave, valor in primer_registro.items():
                if valor:  # Solo mostrar campos con valor
                    print(f"  {clave}: {valor}")
    else:
        print("No se pudieron extraer datos. Revisa el archivo data/scraping.log")
        print("El script intentó extraer datos pero no encontró resultados.")
        print("Esto puede deberse a:")
        print("- Cambios en la estructura de la web")
        print("- Protecciones anti-bot")
        print("- La web requiere JavaScript o cookies específicas")
        print("\nSugerencias:")
        print("- Revisa el log para ver qué está pasando")
        print("- Cambia EXTRAER_DETALLES a False para extracción más rápida")
        print("- Verifica que la web esté accesible")


if __name__ == "__main__":
    main() 