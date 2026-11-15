"""Ligação à neat-python: criação da população e ajuste automático do limiar."""
import neat
from simulacao.rede_neuronal import carregar_config, zerar_genoma

ESPECIES_ALVO = 5          # a neat-python tem limiar de compatibilidade fixo; aqui adapta-se
FATOR_DESCER = 1.10        # baixa devagar quando há espécies a menos
FATOR_SUBIR = 1.60         # sobe depressa quando há espécies a mais
LIMIAR_MINIMO = 1e-3
LIMIAR_MAXIMO = 10.0


class AjusteLimiar(neat.reporting.BaseReporter):
    """Mantém ~ESPECIES_ALVO espécies, ajustando o limiar de compatibilidade.

    A distância da neat-python é normalizada pelo tamanho do genoma, logo a
    escala do limiar depende da topologia: um valor fixo ou daria uma só espécie
    ou uma por genoma. Corre depois de cada avaliação e vale para a especiação
    seguinte. Nota: a neat-python não funde espécies ao subir o limiar (cada uma
    guarda o seu representante), por isso sobe-se depressa para travar novas
    divisões; o excesso só desaparece por estagnação.
    """

    def __init__(self, alvo=ESPECIES_ALVO):
        self.alvo = alvo

    def post_evaluate(self, config, population, species, best_genome):
        cfg = config.species_set_config
        n = len(species.species)
        if n < self.alvo:
            cfg.compatibility_threshold = max(LIMIAR_MINIMO, cfg.compatibility_threshold / FATOR_DESCER)
        elif n > self.alvo:
            cfg.compatibility_threshold = min(LIMIAR_MAXIMO, cfg.compatibility_threshold * FATOR_SUBIR)


def criar_populacao(tamanho, semente=2026):
    """População neat-python em que o indivíduo 0 é neutro (== Combinado).

    Devolve (população, config, chave_do_genoma_neutro).
    """
    if tamanho < 4:
        raise ValueError('A população tem de ter pelo menos 4 genomas.')
    config = carregar_config(tamanho)
    populacao = neat.Population(config, seed=semente)
    chave_neutro = min(populacao.population)
    zerar_genoma(populacao.population[chave_neutro])
    populacao.add_reporter(AjusteLimiar())
    return populacao, config, chave_neutro
