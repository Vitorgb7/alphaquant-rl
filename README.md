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
```

O `--smoke` usa uma janela menor de dados e é o melhor primeiro teste. Se quiser rodar a configuração completa depois, use `py -3.11 finrl_ddqn\env.py`.

## O que esperar

No teste rápido, o script deve terminar imprimindo algo como:

```text
state_len=13
action_space=Discrete(1)
observation_space=Box(...)
```

Se ele ficar parado por muito tempo, está baixando dados do Yahoo Finance para os tickers configurados em `finrl_ddqn\env.py`. Isso pode demorar na primeira execução.

## Observações

O arquivo `finrl_ddqn\main.py` está vazio hoje. O comportamento efetivo do projeto está em `finrl_ddqn\env.py`.

