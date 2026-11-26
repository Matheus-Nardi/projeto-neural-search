# Pendências para avaliar (pausa de 26/11/2026)

Sugestões do orquestrador ainda **não decididas**. Quando decidir, registrar no diário e apagar daqui.

## Decisões

| # | Sugestão | Por quê | Recomendação | Seções |
|---|---|---|---|---|
| 2 | Quatro itens duvidosos: `B0721GGGS9`, `B002BSA298`, `B0030H8I4K`, `B003MQMD2W` (detalhes em `notas/T13.md`) | consoles ou sensor com jogo incluído e um estojo com descrição de jogo | não marcar só por virem em pacote; registrar o critério | 7 |
| 3 | Conferir à mão uma amostra dos itens marcados | a conferência foi do agente; 33 jogos reais em 249; limiar de inclusão não uniforme entre categorias | a dupla conferir antes de citar os números | 7 |
| 4 | Fixar versões no `requirements.txt` | reprodutibilidade | antes da T11 | código |

## A fazer

- **Página de detalhes** (pedido de Matheus, 26/11; fazer junto com a T08): detalhes do produto em destaque; explicação só do método usado na busca; comparação entre métodos como opção (recolhida ou em aba), com espaço para o neural (similaridade, sem peso por palavra).
- Seções 3 e 5: usar os baselines ajustados (diário, "Ajuste final adotado"); citar o BM25 como variante com IDF na consulta.
- Stopwords de 318 palavras removem "call" e "fire": declarar na seção 7 (ou testar uma lista com exceções, só na validação).

- **Explicar no relatório e na apresentação** (pedido de Matheus, 26/11) quais campos dos metadados e das reviews são usados e para quê: a busca compara o texto da review (consulta) só com título + features + descrição do catálogo; o jogo avaliado é o gabarito; reviews não são indexadas. Incluir um exemplo real e um diagrama (seções 1, 2 e 3).

- Atualizar na seção 2 do relatório: 1,9% de citação do título (medido agora: 1,58% no teste completo e 2,72% nas consultas de teste), 40/42 consultas abaixo de 100 caracteres após limpar o HTML e o classificador dos 3.776 jogos (n-gramas de caracteres, 92,8%).
- Declarar na seção 7 a limitação dos itens que não são jogos (rascunho: o catálogo usa a categoria "Games" do dataset, que tem erros; os itens foram sinalizados por regra incompleta e não removidos).
- Refazer as capturas em `figuras/web/` (ainda mostram o nome antigo e o motor falso).
- Italo: conferir se aceitou o convite e recebeu o recado sobre a I01 (arquivos enviados em 26/11; coluna `id` nos `_ids.parquet`).
- Confirmar com a professora se a demo conta para a nota.

## Próximas tarefas liberadas

| Tarefa | Depende de | Observação |
|---|---|---|
| T05 exata x ANN | nada | pode começar com vetores sintéticos ou MiniLM (exigiria instalar a parte neural) |
| T09 modo "sem cola" | T02, T03 (prontas) | mede o efeito do título; ajuste dos baselines já adotado |
| D01 seções 1 e 7 | nada | redação |
| T08 comparar e métricas (web) | T03, T04 (prontas) | demo |
| T06 e T07 neural e híbrido | entrega de Italo | bloqueadas |
