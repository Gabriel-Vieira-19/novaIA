import requests
from bs4 import BeautifulSoup
import re

class CrawlerEducativo:
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }

    def extrair_texto_url(self, url):
        print(f"--- 🕷️ Lendo: {url} ---")
        try:
            response = requests.get(url, headers=self.headers, timeout=10)
            if response.status_code != 200: return None

            soup = BeautifulSoup(response.content, 'html.parser')

            # Pega o conteúdo principal
            content = soup.find(id="bodyContent") or soup.body
            
            texto_final = ""
            
            # Itera apenas sobre parágrafos <p> para garantir estrutura
            # Pega os 10 primeiros parágrafos (geralmente contêm o resumo importante)
            for i, p in enumerate(content.find_all("p")):
                texto_limpo = p.get_text().strip()
                if texto_limpo:
                    # Adiciona duas quebras de linha para marcar fim de parágrafo
                    texto_final += texto_limpo + "\n\n" 
                if i > 10: break

            # Limpezas finais (remove citações [1], etc)
            texto_final = re.sub(r'\[.*?\]', '', texto_final)
            
            return texto_final.strip()

        except Exception as e:
            print(f"Erro no Crawler: {e}")
            return None