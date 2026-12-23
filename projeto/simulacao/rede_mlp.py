"""MLP fixa 28-10-6, com evolução própria de pesos e vieses.

Partilha seleção, especiação e cruzamento com o NEAT manual. Os nós iniciais
têm identidades comuns. A configuração proíbe mutações estruturais.
"""
from simulacao.neat_manual import GenomaNEAT


class GenomaMLP(GenomaNEAT):
    def __init__(self, key):
        super().__init__(key, tipo_rede='mlp')
