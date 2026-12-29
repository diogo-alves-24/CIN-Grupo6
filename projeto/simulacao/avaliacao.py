"""Fitness da Neuroevolução e medição reproduzível das simulações.

Entradas/decisões da MLP continuam estritamente LOCAIS. Só o avaliador pode
medir cobertura global do mapa e energia total do enxame.

Os termos secundários estão em [0, 1] e os pesos absolutos somam 990.
Por isso, uma entrega extra (+1000) vale sempre mais do que quaisquer ganhos
nos critérios secundários. Os pesos e escalas são propostas experimentais,
não parâmetros otimizados cientificamente.
"""
import os
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
import math
import numpy as np
from simulacao.configuracao import (VELOCIDADE_MAXIMA, CUSTO_ENERGIA_DISTANCIA,
                                    PENALIZACAO_VELOCIDADE, CUSTO_ENERGIA_TEMPO,
                                    POSICAO_NINHO)
from simulacao.protocolo import VERSAO_AVALIACAO
from simulacao.mundo import Simulacao
from simulacao.controladores import MODOS_NEURONAIS

PESO_ENTREGA = 1000.0

PESO_RAPIDEZ = 350.0
PESO_TRANSPORTE = 100.0  # duração recolha -> entrega, só cargas entregues
PESO_CONCLUSAO = 150.0  # bónus pelo tempo até à última entrega
PESO_PROGRESSO_REGRESSO = 35.0  # progresso FINAL, não acumulado (evita loops)
PESO_COBERTURA = 80.0
PESO_ENERGIA = 120.0
PESO_COLISOES = 70.0
PESO_PARES = 35.0
PESO_TEMPO_BLOQUEADO = 50.0

# Uma colisão com obstáculo conta como 1; contacto de borda como 0.25.
PESO_CONTATO_BORDA = 0.25
# Normalização fixa por agente e duração (independente do controlador):
REFERENCIA_COLISOES_POR_AGENTE_30S = 1.0


def limitar01(valor):
    return max(0.0, min(1.0, float(valor)))


def calcular_aptidao(tempos_entrega, duracao, energia, colisoes, colisoes_borda,
                     tempo_bloqueado, cobertura, num_agentes, num_recursos,
                     progresso_regresso=0.0, tempos_transporte=None, colisoes_agentes=0):
    """Devolve (fitness, métricas normalizadas); não consulta dados globais da MLP.

    Escalas constantes para um mesmo cenário e duração, sem normalização por
    candidato. Energia de referência: todos os agentes a VELOCIDADE_MAXIMA até T.
    Contactos: 1 colisão por agente a cada 30 segundos de duração limite.
    Tempo bloqueado: proporção do máximo de agentes * duração limite.
    """
    if duracao <= 0 or num_agentes <= 0 or num_recursos <= 0:
        raise ValueError('Duração, número de agentes e recursos têm de ser positivos.')

    entregues = len(tempos_entrega)
    rapidez = limitar01(sum(max(0.0, 1.0 - t / duracao)
                            for t in tempos_entrega) / num_recursos)
    # O denominador é o total de recursos, não o nº de entregas. Assim,
    # entregar mais uma carga nunca reduz este bónus. Cargas em curso não
    # ganham recompensa por acabarem de ser recolhidas perto do limite.
    transportes = [] if tempos_transporte is None else list(tempos_transporte)
    if tempos_transporte is not None and len(transportes) != entregues:
        raise ValueError('É necessário um tempo de transporte por entrega.')
    if any(not math.isfinite(t) or t < 0 for t in transportes):
        raise ValueError('Os tempos de transporte têm de ser finitos e não negativos.')
    rapidez_transporte = limitar01(sum(max(0.0, 1.0 - t / duracao)
                                       for t in transportes) / num_recursos)
    cobertura = limitar01(cobertura)
    # Só conta se TODAS as entregas foram efetuadas, nunca numa simulação incompleta.
    conclusao = limitar01(1.0 - max(tempos_entrega) / duracao) if entregues == num_recursos else 0.0
    progresso_regresso = limitar01(progresso_regresso)

    # O denominador não depende de quanto tempo um controlador precisou para
    # terminar: todos são comparados com a mesma duração limite.
    energia_limite = num_agentes * duracao * (
        VELOCIDADE_MAXIMA * CUSTO_ENERGIA_DISTANCIA
        * (1.0 + PENALIZACAO_VELOCIDADE) + CUSTO_ENERGIA_TEMPO
    )
    energia_n = limitar01(energia / energia_limite)
    eventos = max(0.0, colisoes) + PESO_CONTATO_BORDA * max(0.0, colisoes_borda)
    escala_colisoes = num_agentes * max(1.0, duracao / 30.0) * REFERENCIA_COLISOES_POR_AGENTE_30S
    pares_n = limitar01(colisoes_agentes / escala_colisoes)
    colisoes_n = limitar01(eventos / escala_colisoes)
    bloqueado_n = limitar01(tempo_bloqueado / (num_agentes * duracao))

    pontuacao = (
        PESO_ENTREGA * entregues
        + PESO_RAPIDEZ * rapidez
        + PESO_TRANSPORTE * rapidez_transporte
        + PESO_CONCLUSAO * conclusao
        + PESO_PROGRESSO_REGRESSO * progresso_regresso
        + PESO_COBERTURA * cobertura
        - PESO_ENERGIA * energia_n
        - PESO_COLISOES * colisoes_n
        - PESO_PARES * pares_n
        - PESO_TEMPO_BLOQUEADO * bloqueado_n
    )
    componentes = {
        'rapidez': rapidez,
        'rapidez_transporte': rapidez_transporte,
        'conclusao_rapida': conclusao,
        'progresso_regresso': progresso_regresso,
        'cobertura': cobertura,
        'energia_norm': energia_n,
        'colisoes_norm': colisoes_n,
        'pares_norm': pares_n,
        'bloqueado_norm': bloqueado_n,
    }
    return float(pontuacao), componentes


def simular(modo, semente, duracao, passo=0.05, genoma=None, cenario='variado',
            num_agentes=18, perfil_obstaculos='original', ruido=0.0, falha=0.0):
    """Executa uma avaliação sem janela, devolvendo métricas físicas e fitness."""
    if duracao <= 0 or passo <= 0:
        raise ValueError('Duração e passo têm de ser positivos.')
    sim = Simulacao(modo, semente=int(semente),
                    genoma=genoma if modo in MODOS_NEURONAIS else None,
                    cenario=cenario, num_agentes=num_agentes,
                    perfil_obstaculos=perfil_obstaculos, ruido=ruido, falha=falha)
    while sim.tempo_decorrido < duracao - 1e-9 and not sim.terminada:
        sim.atualizar(min(passo, duracao - sim.tempo_decorrido))

    n = len(sim.recursos)
    tempos = sorted(t for agente in sim.agentes for t in agente.tempos_entrega)
    entregues = len(tempos)
    energia = sum(agente.energia for agente in sim.agentes)
    colisoes = sum(agente.colisoes for agente in sim.agentes)
    bordas = sum(agente.colisoes_borda for agente in sim.agentes)
    bloqueios = sum(agente.bloqueios for agente in sim.agentes)
    tempo_bloqueado = sum(agente.tempo_bloqueado for agente in sim.agentes)
    transportes_entregues = [t for agente in sim.agentes for t in agente.tempos_transporte]
    transportes = list(transportes_entregues)
    transportes += [agente.relogio - agente.instante_recolha
                   for agente in sim.agentes if agente.transporta_recurso]
    metade = math.ceil(n / 2)
    t50 = tempos[metade - 1] if entregues >= metade else duracao
    t100 = tempos[n - 1] if entregues >= n else duracao

    # O progresso da carga é medido apenas no FINAL de cada simulação.
    # Se a formiga voltar a afastar-se, perde o progresso: não se pode
    # acumular recompensa andando para a frente e para trás.
    progresso_carga = sum(
        limitar01((a.distancia_recolha_ninho - a.posicao.distance_to(
            POSICAO_NINHO)) / max(1.0, a.distancia_recolha_ninho))
        for a in sim.agentes if a.transporta_recurso
    ) / n
    pontuacao, componentes = calcular_aptidao(
        tempos, duracao, energia, colisoes, bordas, tempo_bloqueado,
        sim.cobertura, len(sim.agentes), n,
        progresso_regresso=progresso_carga, tempos_transporte=transportes_entregues,
        colisoes_agentes=sim.contactos.total
    )
    return dict(
        num_recursos=n,
        fitness=pontuacao,
        tempo_simulado=float(sim.tempo_decorrido),
        entregues=float(entregues),
        t50=float(t50),
        t100=float(t100),
        t_transp=float(np.mean(transportes)) if transportes else 0.0,
        t_transp_entregues=float(np.mean(transportes_entregues)) if transportes_entregues else 0.0,
        bordas=float(bordas),
        energia=float(energia),
        colisoes=float(colisoes),
        colisoes_agentes=float(sim.contactos.total),
        colisoes_por_agente=2*sim.contactos.total/len(sim.agentes),
        percurso_obstaculos=sim.movimento.percurso if sim.movimento else 0.0,
        bloqueios=float(bloqueios),
        tempo_bloqueado=float(tempo_bloqueado),
        concluiu=float(sim.terminada),
        cenario=sim.cenario,
        **componentes,
    )


def agregar_resultados(resultados, peso_piores=0.20, fracao_piores=0.25):
    """Média das métricas e fitness robusta (média + pior quartil).

    Com quatro sementes e o perfil original, o pior quartil corresponde ao pior episódio.
    Não confundir fitness robusta (seleção durante treino) com a fitness
    individual apresentada no benchmark das sementes de teste.
    """
    if not resultados:
        raise ValueError('É necessária pelo menos uma avaliação.')
    if not 0 <= peso_piores <= 1 or not 0 < fracao_piores <= 1:
        raise ValueError('Peso dos piores e fração dos piores fora de intervalo.')
    medias = {chave: float(np.mean([r[chave] for r in resultados]))
              for chave in resultados[0] if chave not in ('fitness_robusta', 'cenario')}
    valores = sorted(float(r['fitness']) for r in resultados)
    quantos = max(1, math.ceil(fracao_piores * len(valores)))
    media_piores = float(np.mean(valores[:quantos]))
    medias['fitness_piores'] = media_piores
    medias['fitness_robusta'] = (1.0 - peso_piores) * medias['fitness'] + peso_piores * media_piores
    return medias


def avaliar(genoma, sementes, duracao, passo=0.05, modo='Neuroevolução',
           peso_piores=0.20, fracao_piores=0.25, cenario='variado', perfis=('original',)):
    """Usa sementes idênticas para todos os genomas da mesma geração."""
    if not sementes:
        raise ValueError('É preciso indicar pelo menos uma semente.')
    resultados = [simular(modo, s, duracao, passo, genoma, cenario, perfil_obstaculos=perfil)
                  for perfil in perfis for s in sementes]
    return agregar_resultados(resultados, peso_piores, fracao_piores)


def _tarefa(args):
    return avaliar(*args)
