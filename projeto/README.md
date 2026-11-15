# Forrageamento Espacial — Neuroevolução NEAT (sem Boids)

Simulador de formigas em **Python + Pygame + NumPy**. Mantém três modos:

- **Aleatório:** Random Walk, sem coordenação.
- **Combinado:** procura e regresso com feromonas, sensores locais e fuga de ciclos. **Não usa Boids.** O nome é mantido para facilitar a comparação com as versões anteriores.
- **Neuroevolução:** uma rede neuronal evoluída por **NEAT**, através da biblioteca [neat-python](https://neat-python.readthedocs.io/) (topologia e pesos), com 6 saídas — 3 para a procura e 3 para o regresso — que ajustam direção e velocidade do controlador Combinado. Substitui as duas MLP fixas 28–10–3 da versão anterior.

## Instalação

```bash
python -m pip install -r requirements.txt
python main.py
```

Modo Neuroevolução só aparece operacional depois de executar `python treinar.py` nesta versão. Os genomas das versões anteriores (MLP) são **incompatíveis** com o formato NEAT e são recusados com mensagem clara.

**Controlos:** `1/2/3` selecionam o modo; `P` velocidade (1x, 2x, 4x, 8x), `T` tipo de feromona, `F` visibilidade das feromonas, `S` sensores, `H` painel, `Espaço` pausa, `R` reinicia, `C` alterna cenário e reinicia, `M` menu, `ESC` sai.

## Neuroevolução com NEAT (neat-python)

A evolução é feita pela biblioteca **neat-python** (≥ 2.0). Configuração em `neat_config.ini`; ligação ao projeto em `simulacao/evolucao.py` e `simulacao/rede_neuronal.py`.

| Componente | Decisão |
| --- | --- |
| Genoma | 28 entradas locais (chaves -1..-28), 6 saídas `tanh` (chaves 0..5): 0–2 na procura, 3–5 no regresso; só redes *feedforward* |
| Topologia inicial | `full_direct`: entradas ligadas às saídas, pesos e viéses ≈ N(0, 0,05). O indivíduo 0 é o **genoma neutro** (tudo a zero = Combinado) |
| Mutação | pesos/viéses (taxa 0,15; σ 0,10), adicionar conexão (0,15), adicionar nó (0,05), ativar/desativar (0,01) |
| Seleção | especiação da neat-python, elitismo de 1 por espécie, sobrevivência 30 %, estagnação de 15 gerações (protege 2 espécies) |
| Limiar de compatibilidade | adaptado por geração (`AjusteLimiar`) para manter ~5 espécies, porque a distância da neat-python é normalizada pelo tamanho do genoma |
| Rede em simulação | o genoma é convertido numa rede NumPy equivalente (a `FeedForwardNetwork` da biblioteca é Python puro e seria o gargalo). A equivalência é testada em `testar_neat.py` |

Mantêm-se: fitness multiobjetivo, avaliação robusta (80 % média + 20 % pior quartil) e avaliação dos genomas em paralelo.

## Alterações da versão v8

### 1. Boids retirados completamente

Removidos os cálculos de **separação, alinhamento e coesão**, tanto do controlador Combinado como dos sensores e da entrada neuronal. A interação descentralizada assenta agora em **feromonas**. Continua a existir desvio local de obstáculos, que não é flocking/Boids.

As entradas da rede continuam a ser 28 sinais locais: as posições usadas para sinais de Boids foram substituídas por **direção de fuga** e **contraste da feromona de comida entre esquerda e direita**. Os sinais de memória da trajetória são locais; não fornecem a posição global do ninho ou recursos. A visualização/avaliador conhecem o mapa, mas a rede não.

### 2. Quatro cenários reproduzíveis

| Cenário | Características |
| --- | --- |
| `proximo` | Comida relativamente próxima do ninho; sem obstáculos |
| `agrupado` | Mapa original, com quatro aglomerados e cinco obstáculos |
| `disperso` | Recursos espalhados pela arena; cinco obstáculos |
| `distante` | Recursos próximos dos quatro cantos; seis obstáculos |

`variado` escolhe o cenário por `semente % 4` na ordem `proximo`, `agrupado`, `disperso`, `distante`. Isto **não** é uma decisão de um agente: é preparação do cenário pelo avaliador, antes de cada simulação. Todos os candidatos são avaliados nas mesmas sementes e condições.

Na interface o cenário inicial é `agrupado`. Usa `C` para alternar durante a demonstração. No treino e no benchmark, o padrão é `variado`.

### 3. Fitness com tempo de conclusão, energia e progresso real

Para cada cenário:

```text
fitness = 1000 * entregas
        + 350 * rapidez_das_entregas
        + 150 * conclusao_rapida
        +  35 * progresso_regresso
        +  80 * cobertura
        - 120 * energia_normalizada
        -  70 * colisoes_normalizadas
        -  50 * tempo_bloqueado_normalizado
```

- **Entregas:** recursos efetivamente entregues (0–36).
- **Rapidez:** soma normalizada de `(1 - instante_entrega/duracao)`. Recompensa entregas antecipadas, mesmo que faltem outras.
- **Conclusão rápida:** só se foram entregues **todos** os recursos, recebe `(1 - t100/duracao)`. Diferencia explicitamente o tempo para terminar tudo.
- **Progresso de regresso:** apenas para formigas que estão **a carregar comida no final**. Compara distância ao ninho no momento da recolha com a distância final, normalizada. Recompensa final, **não** incrementos positivos a cada passo, para não explorar ciclos de aproximação/afastamento. Esta distância global é calculada **só pelo avaliador**; a rede não a recebe.
- **Cobertura:** fração de regiões diferentes visitadas pelo enxame; uma região conta apenas uma vez.
- **Energia:** custo por distância percorrida e velocidade, mais custo basal por tempo.
- **Colisões e bloqueios:** penalizam contacto com obstáculos/bordas e períodos de movimento improdutivo.

Os termos auxiliares estão em `[0,1]` e os seus pesos absolutos somam **855**, menos de 1000. Assim uma entrega adicional domina qualquer combinação de diferenças nos termos auxiliares da mesma avaliação. Os pesos são experimentais, não garantias de maior desempenho.

### 4. Deteção de ciclos

Mantém a memória de 5 segundos de deslocamento/rotação, e deteta bloqueio por deslocamento líquido reduzido **ou** órbita recente persistente. Ativa fuga local durante um intervalo curto. Enquanto uma formiga com comida está em fuga, **não deposita feromona de comida**, para não reforçar um trilho circular. O sistema não usa teletransporte nem coordenação centralizada.

### 5. Evolução (ver secção NEAT acima)

- **Avaliação robusta:** 80% da fitness média + 20% da média do pior quartil das sementes (com 4 sementes, a pior).
- Treino sem Pygame a desenhar e com vários processos (`--processos`).

## Testes rápidos

```bash
python testar_fitness.py
python testar_projeto.py
python testar_neat.py
```

Estes testes validam a execução e propriedades do código (por exemplo, que a rede NumPy coincide com a da neat-python), **não** demonstram melhoria face ao Combinado.

## Treinar o modelo

```bash
python treinar.py --geracoes 40 --populacao 50 --duracao 180 --processos 4
```

Opcionalmente podes escolher as sementes de treino (por omissão `101 102 103 104`, que dão um mapa de cada cenário, porque o cenário é `semente % 4`):

```bash
python treinar.py --geracoes 40 --populacao 50 --duracao 180 --processos 4 \
  --sementes 101 102 103 104 105 106 107 108
```

Todos os genomas são avaliados nas mesmas sementes em todas as gerações. Cada geração custa `população × nº de sementes` simulações. Não uses sementes que vais usar no benchmark (por omissão 7001–7020). As restantes escolhas estão fixas: os pesos da seleção nas constantes de `treinar.py` e os parâmetros evolutivos em `neat_config.ini`.

São gerados `melhor_genoma.pkl` (melhor genoma de sempre, versão `neatpython_v1`) e `historico_treino.json`. Não há conjunto de validação: o genoma guardado pode estar sobreajustado às arenas das sementes de treino, por isso mede o ganho real com o benchmark.

## Benchmark com sementes nunca usadas

```bash
python avaliar.py --duracao 180 --sementes 7001 7002 7003 7004 7005 7006 7007 7008 --processos 4
```

O benchmark faz comparações emparelhadas entre Random Walk, Combinado e Neuroevolução, com **as mesmas sementes e cenários**, e produz diferenças e intervalos de confiança bootstrap. Também podes forçar `--cenario agrupado` para medir só o mapa original.

**Importante:** compara sempre treino e benchmark com a mesma duração e os mesmos pesos de fitness. Genomas (`.npz` MLP ou NEAT próprio) e pontuações de versões anteriores devem ser tratados como experiências separadas. O facto de o código executar corretamente não demonstra que o modelo neuronal já supera o Combinado; são necessários resultados em sementes novas.
