from flask import Flask, render_template, request, jsonify
from memoria import MemoriaIA
from gerador import GeradorNeural
from roteador import RoteadorSemantico
from moderador import ModeradorConteudo

app = Flask(__name__)

cerebro_memoria = MemoriaIA()
cerebro_roteador = RoteadorSemantico()
cerebro_seguranca = ModeradorConteudo()
try:
    cerebro_criativo = GeradorNeural()
except:
    cerebro_criativo = None

def processar_ia(input_usuario):
    # 1. Segurança
    seguro, motivo = cerebro_seguranca.analisar_seguranca(input_usuario)
    if not seguro: return motivo

    # 2. Saudação
    if cerebro_roteador.eh_saudacao(input_usuario):
        if cerebro_criativo:
            # FIX: Gera frase completa a partir do "Olá"
            return cerebro_criativo.gerar_texto("Olá", tamanho_maximo=20)
        return "Olá! Sou sua IA."

    # 3. Conteúdo Técnico
    conhecimentos = cerebro_memoria.recuperar_conhecimento(input_usuario)
    
    if conhecimentos:
        texto_completo = conhecimentos[0]
        # Pega a primeira frase para ser objetivo
        resumo = texto_completo.split('.')[0] + "."
        
        comentario = ""
        if cerebro_criativo:
            # Prompt MUITO simples para evitar travar a IA
            # Usamos "A" ou "O" pois são palavras que com certeza ela sabe
            seed = "Basicamente " 
            gerado = cerebro_criativo.gerar_texto(seed, tamanho_maximo=40)
            comentario = seed + gerado

        return f"📝 **Definição:**\n{resumo}\n\n🧠 **Comentário:** {comentario}"
    
    else:
        return "Não encontrei essa informação."

@app.route('/')
def home(): return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    dados = request.json
    return jsonify({'resposta': processar_ia(dados.get('mensagem'))})

if __name__ == '__main__':
    app.run(debug=True, port=5000)