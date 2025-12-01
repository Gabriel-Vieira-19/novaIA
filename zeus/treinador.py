from crawler import CrawlerEducativo
from memoria import MemoriaIA
import time

# --- Configurações ---
# Lista de sites para a IA estudar hoje.
# (No futuro, isso pode vir de uma busca automática no Google)
URLS_PARA_APRENDER = [
    "https://pt.wikipedia.org/wiki/Inteligência_artificial",
    "https://pt.wikipedia.org/wiki/Aprendizado_de_máquina",
    "https://pt.wikipedia.org/wiki/Rede_neural_artificial",
    "https://pt.wikipedia.org/wiki/Python_(linguagem_de_programação)",
    "https://pt.wikipedia.org/wiki/Cumprimento",
    "https://www.todamateria.com.br/ortografia-regras-ortograficas-exercicios/"
]

def iniciar_treinamento():
    print("--- 🎓 INICIANDO SESSÃO DE ESTUDO ---")
    
    # 1. Inicializa as ferramentas
    cerebro = MemoriaIA()
    olhos = CrawlerEducativo()
    
    total = len(URLS_PARA_APRENDER)
    
    for i, url in enumerate(URLS_PARA_APRENDER):
        print(f"\n[{i+1}/{total}] Acessando: {url}...")
        
        # 2. Crawler baixa o texto
        texto = olhos.extrair_texto_url(url)
        
        if texto:
            print(f"   > Texto extraído: {len(texto)} caracteres.")
            
            # 3. Quebra em pedaços e salva no Banco Vetorial
            # Vamos usar um ID único baseado na URL e no tempo para não dar conflito
            chunks = cerebro.quebrar_texto(texto)
            
            # Prepara IDs e Metadados
            ids_unicos = [f"{url}_part{idx}_{int(time.time())}" for idx in range(len(chunks))]
            metadados = [{"origem": url, "topico": "educacao"} for _ in range(len(chunks))]
            
            # Inserção no ChromaDB
            cerebro.colecao.add(
                documents=chunks,
                metadatas=metadados,
                ids=ids_unicos
            )
            print("   > ✅ Memória consolidada no banco vetorial.")
        else:
            print("   > ❌ Falha ao ler o site. Pulando...")
            
        # Pausa para não ser bloqueado pelo site (importante!)
        time.sleep(2)

    print("\n--- ✨ TREINAMENTO CONCLUÍDO ---")

if __name__ == "__main__":
    iniciar_treinamento()