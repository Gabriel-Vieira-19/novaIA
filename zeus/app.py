from flask import Flask, render_template, request, jsonify
from memoria import MemoriaIA
from gerador import GeradorNeural
from roteador import RoteadorSemantico

app = Flask(__name__)

print("--- Inicializando Sistemas ---")
cerebro_memoria = MemoriaIA()
cerebro_roteador = RoteadorSemantico()

try:
    cerebro_criativo = GeradorNeural()
except:
    print("⚠️ Cérebro Neural não encontrado. A geração vai falhar.")
    cerebro_criativo = None

print("--- Sistemas Online ---")

def processar_ia(input_usuario):
    # --- 1. Roteador de Intenção (Detecta se é Saudação) ---
    if cerebro_roteador.eh_saudacao(input_usuario):
        # AQUI MUDOU: Removemos a lista fixa (RESPOSTAS_SAUDACAO).
        # Agora, forçamos a IA a gerar texto ao vivo.
        
        # Damos um "empurrãozinho" (semente) para ela começar a frase
        semente = "Olá! " 
        
        if cerebro_criativo:
            # Ela tenta continuar a frase a partir de "Olá! "
            texto_gerado = cerebro_criativo.gerar_texto(inicio_texto=semente, tamanho=100)
            
            # Retornamos o resultado cru, seja ele qual for
            return (
                f"🧠 **Geração Pura (Sem Filtro):**\n"
                f"{semente}{texto_gerado}"
            )
        else:
            return "Estou sem meu arquivo de cérebro (.pth). Não consigo gerar saudação."

    # --- 2. Busca na Memória (Perguntas de Conteúdo) ---
    conhecimentos = cerebro_memoria.recuperar_conhecimento(input_usuario)
    
    trecho_base = ""
    if conhecimentos:
        trecho_base = conhecimentos[0].replace("[editar | editar código]", "")
        if len(trecho_base) > 400:
            trecho_base = trecho_base[:400] + "..."
    
    # --- 3. Geração Neural (Para explicar o conteúdo) ---
    texto_gerado = "..."
    if cerebro_criativo:
        semente = trecho_base[-50:] if trecho_base else input_usuario
        texto_gerado = cerebro_criativo.gerar_texto(inicio_texto=semente, tamanho=150)

    if trecho_base:
        return (
            f"📚 **Fato:** \"{trecho_base}\"\n\n"
            f"🧠 **Continuação Neural:** ...{texto_gerado}"
        )
    else:
        # Se ela não sabe o assunto, tenta improvisar 100%
        return (
            f"🧠 **Não sei nada sobre isso, mas vou tentar inventar:**\n\n"
            f"{cerebro_criativo.gerar_texto(inicio_texto=input_usuario, tamanho=150)}"
        )

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    dados = request.json
    mensagem = dados.get('mensagem')
    resposta = processar_ia(mensagem)
    return jsonify({'resposta': resposta})

if __name__ == '__main__':
    app.run(debug=True, port=5000)