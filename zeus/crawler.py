import requests
from bs4 import BeautifulSoup
import time
import re

class CrawlerEducativo:
    def __init__(self):
        # Cabeçalho para parecer um navegador real e não ser bloqueado
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }

    def extrair_texto_url(self, url):
        print(f"--- Lendo: {url} ---")
        try:
            response = requests.get(url, headers=self.headers, timeout=10)
            
            if response.status_code != 200:
                print(f"Erro ao acessar {url}: Status {response.status_code}")
                return None

            soup = BeautifulSoup(response.content, 'html.parser')

            # 1. REMOVER ELEMENTOS INÚTEIS DO HTML
            # Remove tabelas, scripts, estilos, referências e menus laterais
            for item in soup(["script", "style", "header", "footer", "nav", "table", "sup", "span"]):
                item.decompose()

            texto = soup.get_text()

            # 2. LIMPEZA AVANÇADA COM REGEX (A Mágica acontece aqui)
            
            # Remove citações como [1], [30], [nota 1]
            texto = re.sub(r'\[.*?\]', '', texto)
            
            # Remove excesso de espaços e quebras de linha acumuladas
            texto = re.sub(r'\s+', ' ', texto)
            
            # Tenta remover pedaços de código que começam com variaveis comuns (filtro básico)
            # (Isso ajuda a limpar aquele "print_function" que apareceu no seu print)
            texto = re.sub(r'.*?import .*?', '', texto) 
            
            # 3. FILTRO DE FRASES CURTAS (Remove menus que sobraram)
            # Se a frase tem menos de 20 caracteres, provavelmente é lixo (ex: "Editar", "Menu")
            frases = []
            for frase in texto.split('.'):
                if len(frase.strip()) > 30:
                    frases.append(frase.strip())
            
            texto_limpo = '. '.join(frases) + '.'
            
            return texto_limpo

        except Exception as e:
            print(f"Falha ao processar {url}: {e}")
            return None

# --- Área de Teste Rápido ---
if __name__ == "__main__":
    crawler = CrawlerEducativo()
    # Exemplo com uma página da Wikipédia (simulando um artigo educativo)
    artigo = crawler.extrair_texto_url("https://pt.wikipedia.org/wiki/Inteligência_artificial")
    
    if artigo:
        print(f"Sucesso! Extraídos {len(artigo)} caracteres.")
        print("Início do texto:", artigo[:500]) # Mostra os primeiros 500 caracteres