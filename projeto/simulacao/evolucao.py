"""População NEAT própria: especiação, sharing, seleção, elitismo e reprodução.

A aleatoriedade evolutiva usa random.Random privado. As sementes e chamadas
random do simulador não alteram a sequência de reprodução. O estado temporal
recorrente pertence ao fenótipo do agente e nunca entra no genoma.
"""
import math
import random
from dataclasses import dataclass, field
from simulacao.neat_manual import GenomaNEAT, RegistroInovacoes
from simulacao.rede_mlp import GenomaMLP
from simulacao.rede_neuronal import carregar_config, zerar_genoma


@dataclass
class Especie:
    key: int
    representative: GenomaNEAT
    created: int
    last_improved: int
    best_fitness: float = -math.inf
    members: dict = field(default_factory=dict)
    fitness: float = -math.inf


class ConjuntoEspecies:
    def __init__(self):
        self.species = {}
        self.proxima_chave = 0

    def especiar(self, populacao, config, geracao):
        """Associa ao representante compatível mais próximo.

        Cada espécie sobrevivente escolhe primeiro um representante na nova
        população, o mais próximo do antigo, preservando a sua identidade e
        histórico de estagnação. Os restantes indivíduos são depois agrupados.
        """
        cfg = config.genome_config
        limiar = config.species_set_config.compatibility_threshold
        restantes = dict(populacao)
        novas = {}
        for chave, especie in sorted(self.species.items()):
            if not restantes:
                break
            representante = min(restantes.values(), key=lambda g: (
                g.distancia(especie.representative, cfg), g.key))
            restantes.pop(representante.key)
            especie.representative = representante.copiar()
            especie.members = {representante.key: representante}
            novas[chave] = especie
        for genoma in sorted(restantes.values(), key=lambda g: g.key):
            candidatas = [(genoma.distancia(s.representative, cfg), k)
                          for k, s in novas.items()]
            candidatas = [(d, k) for d, k in candidatas if d < limiar]
            if candidatas:
                _, chave = min(candidatas)
                novas[chave].members[genoma.key] = genoma
            else:
                chave = self.proxima_chave
                self.proxima_chave += 1
                novas[chave] = Especie(chave, genoma.copiar(), geracao, geracao,
                                      members={genoma.key: genoma})
        self.species = novas

    def registar_fitness(self, geracao):
        for especie in self.species.values():
            especie.fitness = max(g.fitness for g in especie.members.values())
            if especie.fitness > especie.best_fitness:
                especie.best_fitness = especie.fitness
                especie.last_improved = geracao


class PopulacaoNEAT:
    def __init__(self, config, seed=2026):
        self.config = config
        self.rng = random.Random(seed)
        cfg = config.genome_config
        self.inovacoes = RegistroInovacoes(cfg.num_outputs + cfg.num_hidden)
        self.proxima_chave = 0
        self.population = {}
        self.species = ConjuntoEspecies()
        self.reporters = []
        self.generation = 0
        self.best_genome = None
        for _ in range(config.pop_size):
            chave = self._chave()
            genoma = GenomaMLP(chave) if config.tipo_rede == 'mlp' else GenomaNEAT(
                chave, tipo_rede=config.tipo_rede)
            genoma.ajuda_temporal = config.ajuda_temporal
            genoma.configure_new(cfg, self.inovacoes, self.rng)
            self.population[chave] = genoma

    def _chave(self):
        chave = self.proxima_chave
        self.proxima_chave += 1
        return chave

    def add_reporter(self, reporter):
        self.reporters.append(reporter)

    def _notificar(self, evento, *args):
        for reporter in self.reporters:
            funcao = getattr(reporter, evento, None)
            if funcao is not None:
                funcao(*args)

    def _ajustar_limiar(self):
        cfg = self.config.species_set_config
        quantidade = len(self.species.species)
        if quantidade < cfg.target_species:
            cfg.compatibility_threshold = max(
                cfg.threshold_min, cfg.compatibility_threshold / cfg.threshold_decrease)
        elif quantidade > cfg.target_species:
            cfg.compatibility_threshold = min(
                cfg.threshold_max, cfg.compatibility_threshold * cfg.threshold_increase)

    def _reproduzir(self):
        cfg = self.config
        r, est = cfg.reproduction_config, cfg.stagnation_config
        especies = sorted(self.species.species.values(), key=lambda s: (-s.fitness, s.key))
        protegidas = {s.key for s in especies[:est.species_elitism]}
        especies = [s for s in especies if s.key in protegidas
                    or self.generation - s.last_improved < est.max_stagnation]
        # Se houver espécies a mais, preserva as melhores que cabem na população.
        # O campeão global pertence necessariamente a uma destas espécies.
        especies = especies[:cfg.pop_size // r.min_species_size]
        if not especies:
            raise RuntimeError('A população ficou sem espécies sobreviventes.')
        self.species.species = {s.key: s for s in especies}
        todos = [g.fitness for s in especies for g in s.members.values()]
        minimo = min(todos)
        escala = max(1.0, max(todos) - minimo)
        # Fitness sharing: cada indivíduo contribui fitness normalizada / |espécie|.
        # A soma dessas contribuições é a média normalizada da espécie.
        pesos = [sum((g.fitness - minimo) / escala for g in s.members.values())
                 / len(s.members) for s in especies]
        if sum(pesos) <= 0.0:
            pesos = [1.0] * len(especies)
        livres = cfg.pop_size - len(especies) * r.min_species_size
        quotas = [livres * peso / sum(pesos) for peso in pesos]
        extras = [math.floor(q) for q in quotas]
        ordem = sorted(range(len(especies)), key=lambda i: (-(quotas[i] - extras[i]), especies[i].key))
        for i in ordem[:livres - sum(extras)]:
            extras[i] += 1
        nova = {}
        for especie, extra in zip(especies, extras):
            quantidade = r.min_species_size + extra
            membros = sorted(especie.members.values(), key=lambda g: (-g.fitness, g.key))
            elites = membros[:min(r.elitism, quantidade)]
            for elite in elites:
                nova[elite.key] = elite.copiar()
            corte = min(len(membros), max(2, math.ceil(r.survival_threshold * len(membros))))
            pais = membros[:corte]
            for _ in range(quantidade - len(elites)):
                chave = self._chave()
                pai = self.rng.choice(pais)
                if len(pais) > 1 and self.rng.random() < r.crossover_rate:
                    mae = self.rng.choice([g for g in pais if g.key != pai.key])
                    filho = GenomaNEAT.cruzar(pai, mae, chave, cfg.genome_config, r, self.rng)
                else:
                    filho = pai.copiar(chave)
                filho.mutar(cfg.genome_config, self.inovacoes, self.rng)
                nova[chave] = filho
        return nova

    def run(self, avaliar, geracoes):
        if geracoes < 1:
            raise ValueError('Gerações deve ser >= 1.')
        if not self.species.species:
            self.species.especiar(self.population, self.config, self.generation)
        for indice in range(geracoes):
            self._notificar('start_generation', self.generation)
            avaliar(list(self.population.items()), self.config)
            if any(g.fitness is None or not math.isfinite(g.fitness) for g in self.population.values()):
                raise ValueError('O avaliador deve atribuir uma fitness finita a todos os genomas.')
            melhor = max(self.population.values(), key=lambda g: (g.fitness, -g.key))
            if self.best_genome is None or melhor.fitness > self.best_genome.fitness:
                self.best_genome = melhor.copiar()
            self.species.registar_fitness(self.generation)
            self._notificar('post_evaluate', self.config, self.population, self.species, melhor)
            p = self.config.population_config
            terminou = not p.no_fitness_termination and melhor.fitness >= p.fitness_threshold
            if terminou or indice == geracoes - 1:
                break
            self._ajustar_limiar()
            self.population = self._reproduzir()
            self.generation += 1
            self.species.especiar(self.population, self.config, self.generation)
        return self.best_genome.copiar()


def criar_populacao(tamanho, semente=2026, tipo_rede='neat', ajuda_temporal='com'):
    config = carregar_config(tamanho, tipo_rede, ajuda_temporal)
    populacao = PopulacaoNEAT(config, seed=semente)
    chave_neutro = min(populacao.population)
    zerar_genoma(populacao.population[chave_neutro])
    return populacao, config, chave_neutro
