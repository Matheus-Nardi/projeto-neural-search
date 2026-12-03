# Pendências para avaliar (pausa de 26/11/2026)

Sugestões do orquestrador ainda **não decididas**. Quando decidir, registrar no diário e apagar daqui.

## Decisões

| # | Sugestão | Por quê | Recomendação | Seções |
|---|---|---|---|---|
| 2 | Quatro itens duvidosos: `B0721GGGS9`, `B002BSA298`, `B0030H8I4K`, `B003MQMD2W` (detalhes em `notas/T13.md`) | consoles ou sensor com jogo incluído e um estojo com descrição de jogo | não marcar só por virem em pacote; registrar o critério | 7 |
| 3 | Conferir à mão uma amostra dos itens marcados | a conferência foi do agente; 33 jogos reais em 249; limiar de inclusão não uniforme entre categorias | a dupla conferir antes de citar os números | 7 |
| 4 | Fixar versões no `requirements.txt` | reprodutibilidade | antes da T11 | código |

## A fazer

- Revisar em dupla a aba "Comparar texto" e a página `/metricas` (integradas em 27/11).
- BGE-M3 na `/metricas`: rodar `avaliar` com `bge` e `bge_reviews`; falta o IC pareado sem x com reviews.
- Italo (se for usar a aba): rodar `python -m src.dados.segmentos` ou receber `segmentos.parquet`.

- Escopo de 27/11 (sem e com reviews; BGE-M3): levar às seções 2, 3, 5, 6 e 7, incluindo a limitação do `helpful_vote` e o prejuízo aos itens novos.
- Italo: enviar `catalogo_com_reviews.zip` e rodar o BGE-M3 nos dois catálogos (I01).

- Acabamento visual e detalhes integrados no `main` e enviados ao GitHub (26/11): conferir no navegador o efeito do mouse, os botões de método, a busca pela barra do topo e os blocos recolhidos dos detalhes.
- Seção 5: usar os baselines ajustados (diário, "Ajuste final adotado").
- Seção 3 (no Docs e em `relatorio/03-metodos.md`): revisar em dupla; fazer o fluxograma; preencher o neural e o híbrido; conferir as quebras de página das Tabelas 10 e 11.
- Stopwords de 318 palavras removem "call" e "fire": declarar na seção 7 (ou testar uma lista com exceções, só na validação).

- **Explicar no relatório e na apresentação** (pedido de Matheus, 26/11) quais campos dos metadados e das reviews são usados e para quê: a busca compara o texto da review (consulta) só com título + features + descrição do catálogo; o jogo avaliado é o gabarito. Na comparação principal as reviews não são indexadas; na variante "com reviews" (27/11) entram só reviews do treino. Incluir um exemplo real e um diagrama (seções 1, 2 e 3). Em 01/12, a figura do exemplo (`figuras/06_exemplo_consulta.png`) saiu da seção 1 e vai para a 3, junto do BM25, com título descritivo; faltam as seções 2 e 3 e a apresentação.

- Seção 2 do relatório: declarar as 40/42 consultas abaixo de 100 caracteres após limpar o HTML.
- Google Docs: atualizar o sumário; padronizar "reviews"/"avaliações" e a linha "Fonte"; enxugar repetições entre 1.1, 1.3, 2.1, 2.3 e 2.4.
- Seção 7: incluir a mudança nas notas, o pré-treino do BLaIR (`sample_pretraining_data.py`), o efeito da popularidade e o ruído do catálogo (itens retirados da antiga 3.11 do Docs).
- Revisar o rascunho da seção 1 (`relatorio/01-caso-de-uso.md`) e fechar os itens [PENDENTE]: limite de latência e modelo neural.
- Italo: enviar `artefatos/sem_cola/consultas_val_sem_cola.parquet` para medir o neural sem o título; levar a T09 às seções 5 e 7.
- Declarar na seção 7 a limitação dos itens que não são jogos (rascunho: o catálogo usa a categoria "Games" do dataset, que tem erros; os itens foram sinalizados por regra incompleta e não removidos).
- Google Docs: inserir à mão as Figuras 7 a 9 (`figuras/web/`) nos marcadores da 3.6; refazer as capturas quando o neural e o híbrido entrarem na tela.
- Italo: conferir se aceitou o convite e recebeu o recado sobre a I01 (arquivos enviados em 26/11; coluna `id` nos `_ids.parquet`).
- Confirmar com a professora se a demo conta para a nota.
- Fluxogramas (D02): avaliar e aplicar depois o https://archify.si/ (sugestão de Italo, 01/12). Ainda não testado.
- Seção 7 (saiu do Quadro 2 em 01/12, precisa entrar nas ameaças): avaliação escrita depois do uso; textos de nota 1 a 3 não avaliados; consultas curtas fora; outros jogos adequados contam como erro; 9,0% dos jogos só com título; 21,3% sem avaliação elegível; `helpful_vote` inclui votos posteriores ao treino; mesmo par usuário-jogo no treino e no teste com textos diferentes.
- Seção 7 (saiu da 2.1 em 01/12): itens de categoria incompleta (jogos e consoles) somariam 28% a mais de consultas possíveis no teste; classificador de títulos (n-gramas de caracteres e regressão logística, 92,8% de acurácia) indicou 3.776 jogos entre os sem categoria, cerca de 3% a mais de consultas (comentário da professora sobre classificar); 792 itens do catálogo (1,7%) marcados como suspeitos por regra e conferência manual, sinalizados na demo e não removidos.
- Fluxograma da avaliação (sugestão de Matheus, 01/12): review do teste → só o texto vai para a busca → comparação com os 46.533 jogos → lista de até 100 → conferência da posição do jogo avaliado (gabarito) → média por método. Candidato à seção 1.
- Google Docs: atualizar o sumário; na revisão da seção 3, renumerar Tabelas 10 e 11 para 2 e 3 e Figuras 7 a 9 para 3 a 5 (**substituído:** numeração nova da seção 3 em 01/12, Figuras 3 a 6 e Quadros 3 a 5; a tabela de ajuste saiu, então a próxima tabela é a 2).
- Figuras do relatório (01/12): TikZ em `figuras/relatorio/tex/` (gerar com `sh gerar.sh`). Archify não foi testado. Ao inserir, atualizar os títulos das Figuras 1 e 2 no Docs. A arquitetura e o fluxo mostram BGE-M3 e híbrido como parte do desenho: retirar se não forem implementados.
- Seção 7 aplicada com os 792 itens suspeitos citados **sem a conferência da dupla** (ver decisão 3). A Figura 7 (`figuras/web/06_metricas_resumo.png`) será renumerada se as seções 4 a 6 ganharem figuras.
- Seção 3, Quadro 3: **remover a coluna "Situação"** quando o neural e o híbrido estiverem definidos.

## Próximas tarefas liberadas

| Tarefa | Depende de | Observação |
|---|---|---|
| T05 exata x ANN | nada | pode começar com vetores sintéticos ou MiniLM (exigiria instalar a parte neural) |
| D01 seções 1 e 7 | nada | redação |
| T08 comparar e métricas (web) | T03, T04 (prontas) | demo |
| T06 e T07 neural e híbrido | entrega de Italo | bloqueadas |
