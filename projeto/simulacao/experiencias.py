"""Condições de teste: mapas inéditos e perturbações locais reproduzíveis."""
import math
import random
import pygame
from simulacao.configuracao import (LARGURA, ALTURA, POSICAO_NINHO, RAIO_NINHO,
                                    ALCANCE_SENSORES, MAX_FEROMONA)
from simulacao.agente import Obstaculo

PERFIS_OBSTACULOS = ('original', 'deslocados', 'densos', 'moveis')
PERFIS_SENSORES = (('normal', 0.0, 0.0), ('ruido_10', .10, 0.0),
                   ('ruido_20', .20, 0.0), ('falhas_10', 0.0, .10),
                   ('falhas_30', 0.0, .30), ('combinado', .10, .10))


def criar_obstaculos_teste(originais, recursos, perfil, semente):
    """Mantém recursos/ninho; novos círculos não os cobrem nem se sobrepõem."""
    if perfil not in PERFIS_OBSTACULOS:
        raise ValueError('Perfil de obstáculos desconhecido.')
    if perfil == 'original':
        return originais
    if perfil == 'moveis':
        perfil = 'deslocados'  # par fixo/móvel com geometria inicial idêntica
    rng = random.Random(f'obstaculos:{semente}:{perfil}')
    resultado = list(originais) if perfil == 'densos' else []
    quantidade = 3 if perfil == 'densos' else max(4, len(originais))
    for _ in range(quantidade):
        for _ in range(5000):
            raio = rng.uniform(25, 48)
            centro = pygame.Vector2(rng.uniform(raio+35, LARGURA-raio-35),
                                    rng.uniform(raio+35, ALTURA-raio-35))
            if centro.distance_to(POSICAO_NINHO) < raio + RAIO_NINHO + 50:
                continue
            if any(centro.distance_to(r.posicao) < raio+22 for r in recursos):
                continue
            if any(centro.distance_to(o.centro) < raio+o.raio+30 for o in resultado):
                continue
            resultado.append(Obstaculo(centro, raio))
            break
        else:
            raise RuntimeError('Não foi possível construir o mapa de teste.')
    return resultado


class PerturbadorSensores:
    """Falha independente por grupo/passo; ruído angular e de amplitude.

    Cada agente tem um gerador separado da física/mapa. Consome o mesmo número
    de sorteios em cada passo, mesmo quando não há deteções. Sem falsos positivos.
    Estados internos (carga, memória) e métricas verdadeiras não são corrompidos.
    """
    def __init__(self, semente, numero, ruido=0.0, falha=0.0):
        if not math.isfinite(ruido) or not 0 <= ruido <= 1 or not math.isfinite(falha) or not 0 <= falha <= 1:
            raise ValueError('Ruído e probabilidade de falha devem estar entre 0 e 1.')
        self.ruido, self.falha = ruido, falha
        self.rng = random.Random(f'sensores:{semente}:{numero}')

    def aplicar(self, obs):
        # Grupos: obstáculos/paredes, recursos, casa, comida, ninho.
        for grupo in range(5):
            falhou = self.rng.random() < self.falha
            angulo = self.rng.gauss(0, 90 * self.ruido)
            erro = self.rng.gauss(0, self.ruido)
            if grupo == 0:
                if falhou:
                    obs.direcao_obstaculo = pygame.Vector2()
                    obs.distancia_obstaculo = ALCANCE_SENSORES
                elif obs.direcao_obstaculo.length_squared():
                    obs.direcao_obstaculo = obs.direcao_obstaculo.rotate(angulo)
                    obs.distancia_obstaculo = max(0, min(ALCANCE_SENSORES,
                        obs.distancia_obstaculo + erro * ALCANCE_SENSORES))
            elif grupo == 1:
                if falhou:
                    obs.direcao_recurso = pygame.Vector2()
                    obs.recursos = 0
                elif obs.recursos:
                    obs.direcao_recurso = obs.direcao_recurso.rotate(angulo)
                    obs.recursos = max(0, int(round(obs.recursos + erro * 4)))
            elif grupo in (2, 3):
                nome = 'casa' if grupo == 2 else 'comida'
                vetor = getattr(obs, 'direcao_' + nome)
                intensidade = getattr(obs, 'feromona_' + nome)
                setattr(obs, 'direcao_' + nome, pygame.Vector2() if falhou else vetor.rotate(angulo))
                setattr(obs, 'feromona_' + nome, 0.0 if falhou else
                        max(0, min(MAX_FEROMONA, intensidade + erro * MAX_FEROMONA)) if intensidade > 0 else 0.0)
                if grupo == 3:
                    obs.contraste_comida_lateral = 0.0 if falhou else max(-1, min(1,
                        obs.contraste_comida_lateral + erro))
            elif falhou:
                obs.ninho_visivel = False
                obs.direcao_ninho = pygame.Vector2()
            elif obs.ninho_visivel:
                obs.direcao_ninho = obs.direcao_ninho.rotate(angulo)
        return obs
