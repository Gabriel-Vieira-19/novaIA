from sentence_transformers import SentenceTransformer, util
import torch

class RoteadorSemantico:
    def __init__(self):
        # Carrega o mesmo modelo leve que usamos na memória
        # Isso garante que ele entenda português e inglês
        print("--- Carregando Roteador Semântico ---")
        self.modelo = SentenceTransformer('all-MiniLM-L6-v2')
        
        # --- ÂNCORAS DE INTENÇÃO ---
        # Não precisamos colocar TODAS as gírias. 
        # Basta colocar exemplos variados que representam a IDEIA de saudação.
        self.frases_saudacao = [
            "olá", "bom dia", "boa tarde", "oi tudo bem", 
            "e aí amigo", "fala meu chefe", "hello", "hi there", 
            "salve", "opa", "começar conversa"
        ]
        
        # Transformamos essas frases em números (vetores) e guardamos na RAM
        self.vetores_saudacao = self.modelo.encode(self.frases_saudacao, convert_to_tensor=True)
        print("--- Roteador Calibrado ---")

    def eh_saudacao(self, texto_usuario, limiar=0.5):
        # 1. Converte o que o usuário digitou em vetor
        vetor_usuario = self.modelo.encode(texto_usuario, convert_to_tensor=True)
        
        # 2. Calcula a similaridade com TODAS as frases de saudação de uma vez
        # cosine_similarity retorna um valor entre 0 (nada a ver) e 1 (igual)
        scores = util.cos_sim(vetor_usuario, self.vetores_saudacao)
        
        # 3. Pega a maior nota (a frase que mais se pareceu)
        max_score = torch.max(scores).item()
        
        # Depuração: Mostra no terminal o quanto ele achou parecido (0.0 a 1.0)
        # print(f"Nível de saudação detectado: {max_score:.2f}")
        
        # Se a similaridade for maior que o limiar (ex: 50%), é saudação!
        if max_score > limiar:
            return True
        return False