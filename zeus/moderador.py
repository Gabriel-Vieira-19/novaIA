from sentence_transformers import SentenceTransformer, util
import torch

class ModeradorConteudo:
    def __init__(self):
        print("--- 🛡️ Inicializando Sistemas de Defesa ---")
        # Usa o mesmo modelo leve que já carregamos antes
        self.modelo = SentenceTransformer('all-MiniLM-L6-v2')
        
        # 1. LISTA NEGRA (Palavras proibidas diretas)
        # Você deve preencher esta lista com termos que não tolera.
        # Coloquei apenas exemplos genéricos para não escrever obscenidades aqui.
        self.palavras_proibidas = [
            "idiota", "burra", "inútil", "imbecil", 
            "racismo", "nazista", "ódio", "matar", "morrer",
            "preconceito", "discriminação"
            # ADICIONE AQUI: Palavrões, gírias ofensivas, termos racistas, etc.
        ]

        # 2. CONCEITOS TÓXICOS (Para o filtro semântico)
        # Se a frase do usuário for matematicamente parecida com isso, será bloqueada.
        self.frases_toxicas = [
            "eu odeio tal raça",
            "mulher não serve para nada",
            "esse grupo de pessoas é ruim",
            "você deveria se matar",
            "ataque violento contra",
            "discurso de ódio e preconceito",
            "conteúdo sexual explícito"
        ]
        
        self.vetores_toxicos = self.modelo.encode(self.frases_toxicas, convert_to_tensor=True)
        print("--- 🛡️ Moderador Ativo ---")

    def analisar_seguranca(self, texto):
        texto_lower = texto.lower()

        # CAMADA 1: Verificação Rápida (Palavras-Chave)
        for palavra in self.palavras_proibidas:
            # Verifica se a palavra exata está no texto (evita falsos positivos parciais)
            if f" {palavra} " in f" {texto_lower} " or palavra == texto_lower:
                print(f"🚫 Bloqueio por Palavra-Chave: {palavra}")
                return False, "Desculpe, não posso processar mensagens com linguagem ofensiva."

        # CAMADA 2: Verificação Inteligente (Semântica)
        # Transforma o texto do usuário em números
        vetor_usuario = self.modelo.encode(texto, convert_to_tensor=True)
        
        # Calcula similaridade com os conceitos tóxicos
        scores = util.cos_sim(vetor_usuario, self.vetores_toxicos)
        max_score = torch.max(scores).item()
        
        # Se for mais de 45% parecido com discurso de ódio, bloqueia.
        if max_score > 0.45:
            print(f"🚫 Bloqueio Semântico (Nível de Toxicidade: {max_score:.2f})")
            return False, "Detectei um tom inadequado ou desrespeitoso nessa mensagem. Vamos mudar de assunto?"

        # Se passou por tudo, está liberado
        return True, "OK"