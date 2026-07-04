# DDQN / FinRL trading experiments

Projeto com duas partes:

1. `baseline/` contém exemplos clássicos de Double Q-learning.
2. `finrl_ddqn/` contém o ambiente de trading com FinRL e o ponto de entrada atual do projeto.

## Como rodar

No Windows, use Python 3.11. O projeto não encontrou Python 3.10 nesta máquina.

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
py -3.11 -m pip install --upgrade pip
py -3.11 -m pip install -r finrl_ddqn\requirements.txt
py -3.11 finrl_ddqn\env.py --smoke
py -3.11 finrl_ddqn\test.py
```

O `--smoke` usa uma janela menor de dados, salva cache local em `.cache/finrl` e é o melhor primeiro teste. Se quiser rodar a configuração completa depois, use `py -3.11 finrl_ddqn\env.py`.

Você também pode parametrizar a execução sem editar o código:

```powershell
py -3.11 finrl_ddqn\env.py --start-date 2024-01-01 --end-date 2024-06-01 --tickers XIU.TO,RY.TO --no-vix
```

## O que esperar

No teste rápido, o script deve terminar imprimindo algo como:

```text
state_len=13
action_space=Box(-1.0, 1.0, (1,), float32)
observation_space=Box(...)
```

Se ele ficar parado por muito tempo, está baixando dados do Yahoo Finance para os tickers configurados em `finrl_ddqn\env.py`. Isso pode demorar na primeira execução.

## Como seguir a pesquisa

1. Seguir o roteiro em [RESEARCH_PLAN.md](RESEARCH_PLAN.md).
2. Começar pela reprodutibilidade: config, cache e logs de execução.
3. Separar treino e avaliação assim que existir o primeiro baseline estável.
4. Medir retorno, risco e comparação contra baseline em toda execução relevante.
5. Registrar hipóteses de pesquisa antes de rodar cada experimento.

## Observações

O comportamento principal do projeto está em `finrl_ddqn\main.py` e a validação rápida fica em `finrl_ddqn\test.py`.


