import torch
import torch.nn.functional as F
import numpy as np
from meu_modelo import MinhaIAGenerativa
import re

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class GeradorNeural:
    def __init__(self, caminho_modelo='minha_ia.pth'):
        self.modelo = None
        self.word2int = {}
        self.int2word = {}
        self.carregar_modelo(caminho_modelo)

    def carregar_modelo(self, caminho):
        try:
            checkpoint = torch.load(caminho, map_location=DEVICE)
            self.word2int = checkpoint['word2int']
            self.int2word = checkpoint['int2word']
            self.vocab_size = checkpoint['vocab_size']
            
            self.modelo = MinhaIAGenerativa(self.vocab_size, 128, 256).to(DEVICE)
            self.modelo.load_state_dict(checkpoint['model_state'])
            self.modelo.eval()
        except:
            print("Aviso: Modelo não carregado.")

    def tokenizar(self, texto):
        return re.findall(r"\w+|[^\w\s]", texto.lower(), re.UNICODE)

    def prever_proxima_palavra(self, modelo, words_input, h, temperatura=0.5):
        # Se a lista vier vazia, usa <UNK>
        last_word = words_input[-1] if words_input else "<UNK>"
        
        # Se a palavra não existe no dicionário, usa o código do <UNK>
        idx = self.word2int.get(last_word, self.word2int.get("<UNK>", 0))
        
        x = np.array([[idx]])
        x = torch.from_numpy(x).to(DEVICE)
        
        out, h = modelo(x, h)
        prob = F.softmax(out / temperatura, dim=1).data
        
        p, top_idx = prob.topk(3)
        top_idx = top_idx.cpu().numpy().squeeze()
        p = p.cpu().numpy().squeeze()
        p = p / p.sum()
        
        word_idx = np.random.choice(top_idx, p=p)
        return self.int2word[word_idx], h

    def gerar_texto(self, inicio_texto, tamanho_maximo=50):
        if not self.modelo: return ""

        modelo = self.modelo
        h = modelo.inicializar_estados(1, DEVICE)
        
        # Tokeniza o prompt inicial
        tokens = self.tokenizar(inicio_texto)
        
        # Aquecimento: passa as palavras iniciais
        for w in tokens:
            if w in self.word2int: # Só passa se conhecer a palavra
                _, h = self.prever_proxima_palavra(modelo, [w], h)
        
        palavras_geradas = []
        # Garante que tem algo para começar
        ultima_palavra = tokens[-1] if tokens and tokens[-1] in self.word2int else "."

        for i in range(tamanho_maximo):
            proxima, h = self.prever_proxima_palavra(modelo, [ultima_palavra], h)
            
            if proxima == "<UNK>": continue # Pula desconhecidos
            
            palavras_geradas.append(proxima)
            ultima_palavra = proxima
            
            if proxima in ['.', '!', '?', '\n']:
                break

        # Reconstrói a frase cuidando da pontuação
        texto = ""
        for w in palavras_geradas:
            if w in ['.', ',', '!', '?', ':', ';']:
                texto = texto.rstrip() + w + " "
            else:
                texto += w + " "
                
        return texto.strip()