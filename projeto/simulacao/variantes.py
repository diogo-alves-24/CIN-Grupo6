"""Ablação dos seis descritores temporais explícitos fornecidos às redes.

A variante sem ajuda mascara estes sinais desde o treino até à inferência.
Mantém 28 entradas, os sensores instantâneos, o estado de carga, a fitness,
os temporizadores internos do controlador base e a memória ambiental das
feromonas. Não significa remover toda a memória do sistema híbrido.
"""

AJUDAS = ('com', 'sem')
VERSAO_ABLACAO = 'entradas_temporais_v1'

# Índices Python, a partir de zero; posições humanas: 19, 20, 25, 26, 27, 28.
ENTRADAS_TEMPORAIS = {
    18: 'progresso_local',
    19: 'tempo_sem_recursos',
    24: 'tempo_com_recurso',
    25: 'indice_ciclo',
    26: 'rotacao_recente',
    27: 'progresso_recente',
}
INDICES_TEMPORAIS = tuple(ENTRADAS_TEMPORAIS)


def validar_ajuda(ajuda):
    if ajuda not in AJUDAS:
        raise ValueError(f'Ajuda temporal inválida: {ajuda!r}; usa com ou sem.')
    return ajuda


def ajuda_genoma(genoma):
    # Modelos anteriores a esta ablação foram treinados com os seis sinais.
    return validar_ajuda(getattr(genoma, 'ajuda_temporal', 'com'))
