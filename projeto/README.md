# Forrageamento espacial com robótica de enxame

Abre [tabela.html](tabela.html) no navegador para consultar os oito controladores.
A página funciona offline e já inclui as 1 600 simulações guardadas. Não é preciso
instalar Python, treinar ou avaliar para ver os resultados.

A primeira tabela mostra as médias da condição selecionada. A segunda dá o mesmo
peso às dez condições e destaca o modelo com maior *fitness* média. As variantes
com e sem ajuda temporal têm linhas separadas. A ordenação das linhas mantém-se
quando mudas de condição.

## Onde está cada coisa

| Local | Conteúdo |
|---|---|
| `simulacao/` | Ambiente, agentes, sensores, feromonas, controladores e evolução. Os caminhos dos modelos e das configurações estão em `caminhos.py`. |
| `configuracoes/` | Os três ficheiros INI de entrada para novos treinos. |
| `modelos/` | Os seis modelos treinados que deram origem à avaliação incluída. |
| `resultados/` | Registos das simulações, médias, comparações por semente e manifesto do treino. |
| `../artigo/` | Relatório e apresentação originais do grupo. |

Cada arquitetura tem duas variantes. Por exemplo, em `modelos/mlp/com_ajuda/`
encontras `genoma.pkl` com os pesos e a estrutura da rede, `historico.json`
com a evolução ao longo das gerações e `config.ini` com os parâmetros usados
nesse treino. As outras variantes seguem a mesma organização.

```text
modelos/
├── mlp/
│   ├── com_ajuda/
│   └── sem_ajuda/
├── neat/
│   ├── com_ajuda/
│   └── sem_ajuda/
└── neat_recorrente/
    ├── com_ajuda/
    └── sem_ajuda/
```

O passeio aleatório e o controlador com feromonas usam regras programadas em
`simulacao/controladores.py`. Por isso, não precisam de ficheiros de treino.

## Abrir o simulador

Usa Python 3.10 ou superior. Executa os comandos a partir da pasta `projeto`.
Se já tens um ambiente Python com as dependências instaladas, basta o segundo comando.

```bash
python -m pip install -r requirements.txt
python main.py
```

O menu carrega automaticamente as redes da pasta `modelos/`. As teclas 1 e 2
selecionam os controladores manuais. As teclas 3, 4 e 5 selecionam NEAT, MLP e
NEAT recorrente com ajuda. As teclas 6, 7 e 8 selecionam as variantes sem ajuda.

| Teclas | Função |
|---|---|
| Espaço, P, R, M | Pausa, velocidade de reprodução, repetir o mapa, voltar ao menu |
| C, O, N, A, B | Mudar cenário, obstáculos, semente, número de agentes ou perturbação sensorial |
| H, F, S, T | Mostrar o painel, as feromonas ou os sensores e alternar o tipo de feromona |

## Atualizar a página a partir de dados guardados

```bash
python tabela.py
```

Este comando lê `resultados/resultados.json` e escreve `tabela.html` na pasta
do projeto. Usa apenas a biblioteca padrão de Python. Para outro estudo, indica
o respetivo JSON. A página fica ao lado desse ficheiro, a menos que escolhas outro
destino com `--saida`.

```bash
python tabela.py resultados/novo_estudo/resultados.json
```

## Avaliar os modelos

Para uma experiência curta com os oito controladores, apenas na condição nominal,
usa duas sementes e limita cada episódio a 60 segundos.

```bash
python avaliar.py --ajudas com sem --testes desempenho --sementes 9001 9002 --duracao 60 --saida resultados/ensaio
```

Para repetir o protocolo da tabela incluída, o comando completo é o seguinte.

```bash
python avaliar.py --ajudas com sem --sementes 9001 9002 9003 9004 9005 9006 9007 9008 9009 9010 9011 9012 9013 9014 9015 9016 9017 9018 9019 9020 --duracao 300 --passo 0.05 --processos 6
```

Sem `--saida`, cada avaliação cria uma pasta com data e hora dentro de
`resultados/`. Aí ficam o seu próprio `tabela.html`, os dados, os gráficos e o
relatório estático. A página principal continua ligada ao estudo incluído.
Para usar uma pasta específica, escolhe um destino sem resultados anteriores.
Por omissão, `avaliar.py` inclui apenas as três redes com ajuda e os dois
controladores manuais. A opção `--ajudas com sem` inclui as seis redes.

## Treinar novas redes

O treino individual e o treino em lote usam a mesma estrutura de pastas. Por
omissão, cada treino fica num diretório novo dentro de `modelos/treinos/`.
Os exemplos abaixo usam nomes explícitos para facilitar a seleção posterior.

```bash
python treinar.py --rede mlp --ajuda sem --pasta-saida modelos/treinos/mlp_exemplo
python treinar_todas.py --geracoes 50 --populacao 50 --duracao 200 --processos 6 --pasta-saida modelos/treinos/lote_2
```

Para visualizar ou avaliar um treino, indica a pasta do lote. Para um treino
individual, seleciona apenas a rede e a variante que treinaste.

```bash
python main.py --pasta-modelos modelos/treinos/lote_2
python avaliar.py --pasta-modelos modelos/treinos/lote_2 --ajudas com sem
python avaliar.py --pasta-modelos modelos/treinos/mlp_exemplo --redes mlp --ajudas sem --testes desempenho
```

O treino em lote guarda também os logs, as configurações de entrada e um manifesto.
O carregamento aceita os nomes antigos de ficheiros de uma pasta de treino indicada
com `--pasta-modelos`. Os caminhos individuais `--genoma`, `--genoma-mlp` e
`--genoma-recorrente`, e as variantes com sufixo `-sem-ajuda`, continuam disponíveis.

## Interpretar os resultados

- O estudo guardado usa 20 sementes de teste de 9001 a 9020. Há cinco mapas de
  cada cenário por modelo e condição. O treino usou as sementes 101 a 104 e
  a semente evolutiva 2026. Foi feito um treino por variante.
- A condição nominal usa 18 agentes. As restantes condições alteram o número
  de agentes para 10, 50 ou 200, a disposição ou densidade dos obstáculos,
  o ruído para 10% ou 20% ou as falhas sensoriais para 10% ou 30%.
  Os obstáculos são estáticos e o stock permanece em 36 recursos.
- O T100 atribui 300 s às simulações incompletas neste estudo. Lê esse tempo
  juntamente com a taxa de conclusão. A energia por entrega exclui episódios
  sem entregas. A tabela global exige uma média válida em cada condição.
- A *fitness* dá prioridade ao número de entregas. Uma diferença pequena na
  média global não garante uma vantagem consistente em todos os mapas.
- A variante sem ajuda oculta seis indicadores temporais explícitos durante o
  treino e a avaliação. Mantém as feromonas, as regras de base e, no NEAT
  recorrente, a memória interna de cada agente.

Consulta `simulacoes.csv` para cada episódio, `resumo.csv` para estatísticas por
modelo e condição e `comparacoes.csv` para diferenças emparelhadas por semente.
Os intervalos de 95% usam bootstrap com 10 000 reamostragens. Os ficheiros
`resultados_benchmark.json` e `resultados_benchmark.meta.json` guardam a referência
nominal no formato anterior.

Os resultados incluídos foram medidos antes da reorganização. O campo
`codigo_sha256` identifica a implementação usada nessa avaliação. Os caminhos
dos modelos em `resultados.json` e em `manifesto_treino.json` são relativos à
pasta `projeto/`. Os genomas, os históricos e os valores medidos foram conservados.
