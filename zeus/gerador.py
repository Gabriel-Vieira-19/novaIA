import torch
import torch.nn.functional as F
import numpy as np
from meu_modelo import MinhaIAGenerativa

# Configurações
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class GeradorNeural:
    def __init__(self, caminho_modelo='minha_ia.pth'):
        self.modelo = None
        self.int2char = {}
        self.char2int = {}
        self.carregar_modelo(caminho_modelo)

    def carregar_modelo(self, caminho):
        try:
            print(f"--- Carregando modelo neural de {caminho} ---")
            checkpoint = torch.load(caminho, map_location=DEVICE)
            
            # Recupera os dicionários (Números <-> Letras)
            self.int2char = checkpoint['int2char']
            self.char2int = checkpoint['char2int']
            
            # Recria a estrutura da rede
            vocab_size = len(self.int2char)
            self.modelo = MinhaIAGenerativa(vocab_size, 128, 256).to(DEVICE)
            
            # Carrega os pesos treinados
            self.modelo.load_state_dict(checkpoint['model_state'])
            self.modelo.eval() # Modo de avaliação (desliga aprendizado)
            print("--- Modelo carregado com sucesso! ---")
            
        except FileNotFoundError:
            print("ERRO: Arquivo 'minha_ia.pth' não encontrado. Rode o treinamento.py primeiro!")

    def prever_proxima_letra(self, modelo, char_input, h, temperatura=0.8):
        # Transforma letra em tensor
        x = np.array([[self.char2int[char_input]]])
        x = torch.from_numpy(x).to(DEVICE)
        
        # Passa pela rede
        out, h = modelo(x, h)
        
        # APLICA A TEMPERATURA
        # Temperatura alta (1.0+) = Texto louco e criativo
        # Temperatura baixa (0.2) = Texto repetitivo e seguro ("de a de a")
        prob = F.softmax(out / temperatura, dim=1).data
        
        # Sorteia com base nas probabilidades ajustadas
        p, top_ch = prob.topk(3)
        top_ch = top_ch.cpu().numpy().squeeze()
        p = p.cpu().numpy().squeeze()
        
        # Normaliza para garantir que a soma seja 1
        p = p / p.sum()
        
        char_index = np.random.choice(top_ch, p=p)
        
        return self.int2char[char_index], h

    def gerar_texto(self, inicio_texto, tamanho=100):
        if not self.modelo:
            return "[Erro: Cérebro não encontrado]"

        modelo = self.modelo
        h = modelo.inicializar_estados(1, DEVICE)
        
        # "Aquecimento": Passa o texto inicial pela rede para ela pegar o contexto
        # Se o texto inicial tiver caracteres que a IA nunca viu, ignoramos
        frase_atual = []
        for ch in inicio_texto:
            if ch in self.char2int:
                _, h = self.prever_proxima_letra(modelo, ch, h)
                frase_atual.append(ch)
        
        # Se não sobrou nada (ex: caracteres estranhos), começa com espaço
        if not frase_atual:
            frase_atual = [' ']

        # Geração de fato (O futuro)
        proxima_letra = frase_atual[-1]
        texto_gerado = []
        
        for _ in range(tamanho):
            proxima_letra, h = self.prever_proxima_letra(modelo, proxima_letra, h)
            texto_gerado.append(proxima_letra)

        return "".join(texto_gerado)