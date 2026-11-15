"""Testes da ligação à neat-python (sem simulações).  Executar: python testar_neat.py"""
import copy
import tempfile
from pathlib import Path
import neat
import numpy as np
from simulacao.evolucao import criar_populacao
from simulacao.rede_neuronal import (ENTRADAS, SAIDAS, RedeNeuronal, carregar_config,
                                     carregar_genoma, genoma_neutro, guardar_genoma,
                                     resumo_genoma)


def main():
    rng = np.random.default_rng(0)

    # 1. Genoma neutro -> saídas exatamente nulas nos dois modos.
    rede = RedeNeuronal(genoma_neutro())
    for transporta in (False, True):
        assert not np.any(rede.prever(rng.normal(size=ENTRADAS), transporta))

    # 2. A rede NumPy coincide com a FeedForwardNetwork da neat-python, também
    #    depois de muitas mutações estruturais (nós ocultos, conexões novas).
    config = carregar_config()
    config.genome_config.innovation_tracker = neat.InnovationTracker()
    config.genome_config.node_add_prob = 0.5
    config.genome_config.conn_add_prob = 0.5
    config.genome_config.enabled_mutate_rate = 0.1
    config.genome_config.weight_mutate_rate = 0.8
    genoma = config.genome_type(1)
    genoma.configure_new(config.genome_config)
    cres = 0
    for _ in range(40):
        genoma.mutate(config.genome_config)
        for cg in genoma.connections.values():
            cg.weight *= 3.0                       # sinais maiores, longe de zero
            cg.weight = float(np.clip(cg.weight, -3, 3))
        referencia = neat.nn.FeedForwardNetwork.create(genoma, config)
        minha = RedeNeuronal(genoma)
        for _ in range(3):
            x = rng.normal(size=ENTRADAS)
            esperado = np.asarray(referencia.activate(list(x)))
            obtido = minha._propagar(x)
            assert np.allclose(esperado, obtido, atol=1e-9), (esperado, obtido)
        cres = max(cres, sum(1 for k in genoma.nodes if k >= SAIDAS))
    assert cres > 0, 'a topologia nunca cresceu'

    # 3. Guardar e carregar preserva a função da rede.
    with tempfile.TemporaryDirectory() as pasta:
        ficheiro = Path(pasta) / 'g.pkl'
        guardar_genoma(ficheiro, genoma, fitness=1.0)
        outro = carregar_genoma(ficheiro)
        (Path(pasta) / 'mau.pkl').write_bytes(b'nao e um genoma')
        try:
            carregar_genoma(Path(pasta) / 'mau.pkl')
            raise AssertionError('devia recusar ficheiros inválidos')
        except ValueError:
            pass
    x = rng.normal(size=ENTRADAS)
    assert np.allclose(RedeNeuronal(genoma)._propagar(x), RedeNeuronal(outro)._propagar(x))
    assert 'nós ocultos' in resumo_genoma(outro)

    # 4. Ciclo evolutivo completo com fitness falsa: o limiar adapta-se, surgem
    #    espécies e a topologia cresce; o genoma 0 começa neutro.
    pop, config, chave = criar_populacao(16, semente=1)
    assert not any(c.weight for c in pop.population[chave].connections.values())
    config.genome_config.node_add_prob = 0.4
    config.genome_config.conn_add_prob = 0.4
    limiar0 = config.species_set_config.compatibility_threshold
    vistas = set()

    def falso(genomas, _):
        for _, g in genomas:
            g.fitness = float(rng.random() * 100)

    class Espia(neat.reporting.BaseReporter):
        def post_evaluate(self, c, p, species, best):
            vistas.add(len(species.species))

    pop.add_reporter(Espia())
    pop.run(falso, 12)
    assert len(pop.population) == 16
    assert config.species_set_config.compatibility_threshold != limiar0, 'limiar não se adaptou'
    assert max(vistas) >= 2, 'nunca houve mais de uma espécie'
    assert max(sum(1 for k in g.nodes if k >= SAIDAS) for g in pop.population.values()) > 0
    print('OK: neat-python (rede equivalente, guardar/carregar, evolução e especiação).')


if __name__ == '__main__':
    main()
