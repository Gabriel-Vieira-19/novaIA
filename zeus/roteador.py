from sentence_transformers import SentenceTransformer, util
import torch

class RoteadorSemantico:
    def __init__(self):
        print("--- Carregando Roteador ---")
        self.modelo = SentenceTransformer('all-MiniLM-L6-v2')
        # Frases base
        self.frases_saudacao = ["olá", "bom dia", "boa tarde", "oi", "e aí", "opa"]
        self.vetores_saudacao = self.modelo.encode(self.frases_saudacao, convert_to_tensor=True)

    def eh_saudacao(self, texto_usuario, limiar=0.6):
        texto_lower = texto_usuario.lower()
        
        # --- TRAVA DE SEGURANÇA ---
        # Se tiver cara de pergunta técnica, NÃO é saudação.
        termos_proibidos = [
            "o que", "quem", "como", "onde", "qual", "porque", "por que",
            "defina", "explique", "significa", "python", "ia", "machine"
        ]
        
        for termo in termos_proibidos:
            if termo in texto_lower:
                return False

        # Verificação vetorial
        vetor_usuario = self.modelo.encode(texto_usuario, convert_to_tensor=True)
        scores = util.cos_sim(vetor_usuario, self.vetores_saudacao)
        max_score = torch.max(scores).item()
        
        if max_score > limiar:
            return True
        return False