# Passagem: finalizar o relatório (03/12/2026, apresentação em 04/12)

## Fluxo combinado com Matheus
1. O agente **escreve** uma seção em `docs/relatorio/` e mostra o texto no chat.
2. Matheus **lê e revisa**.
3. Só depois do "ok" dele, o agente **aplica no Google Docs**. Uma seção por vez. Nada vai ao Docs sem aprovação.

Docs: "Amazontins - Projeto A2", id `1Tg9KARq9csf_bYV7V2kjYdkIgIruySNwLwQQvoc__Ng`. Ler antes de editar (o Docs é a versão vigente). Figuras são inseridas à mão por Matheus: deixar título, fonte e o caminho do arquivo.

## Estilo
Relatório enxuto (cerca de 14 páginas de texto no total), impessoal, vírgula decimal, "avaliações" no texto, ABNT em `docs/abnt-rules.md`, no tom das seções 1, 2, 3 e 7 já no Docs. Explicar as escolhas a Matheus ligando à disciplina: ele precisa defender cada número.

## Nomes (iguais aos das telas)
BGE-M3 base = **neural original**; F2 = **neural ajustado**; F2_rev = neural ajustado + treino extra com avaliações; BM25 ajustado = BM25 com pesos aprendidos; H3 = **híbrido simples** (o da demo, sem avaliações); H7 = **híbrido de 3 listas** (o do teste: neural ajustado sem e com avaliações + BM25 com todas); rodadas A, T1, T2, T4, T6, F, F2 = versões 1 a 7. Não usar os códigos internos no relatório.
"Ajustado" = avaliações do treino ensinam o modelo; "com avaliações" = até 10 entram no texto do jogo.

## Situação no Docs (lido em 03/12)
- Prontas: 1 e 2. Vazias: **4, 5, 6 e 8**.
- 3: [PENDENTE] no Quadro 3 (tirar a coluna "Situação"), no Quadro 5 e no híbrido; a 3.1 diz que não há segundo modelo de ranqueamento (o reranker foi testado e ficou fora do teste); falta explicar o ajuste fino.
- 7: manter a versão do Docs (`07-ameacas-ab.md`), com [PENDENTE] no Quadro 6, na 7.2 e na Tabela 3.
- Fim: renumerar tabelas e figuras, sumário, referências novas.

## Fontes do Italo (já no `main`)
- `docs/relatorio/04-ann.md`, `05-resultados.md`, `06-beneficios.md`, `07-ameacas.md`, `08-conclusao.md`: rascunhos a enxugar.
- Seção 3 longa dele: `git show ced5d29:docs/relatorio/03-metodos.md`.
- Números: `docs/notas/T11-teste.md` (teste), `I01.md`, `I02.md`, `I03.md`, `I03b.md`, `I03-rodadas.md`.
- Figuras: `docs/figuras/ann_recall_latencia.png`, `docs/figuras/relatorio/`, `docs/figuras/web/`. As capturas `05_metricas.png` e `10_experimentos.png` mostram nomes antigos: pedir novas ao Italo.

## Cuidados
- Teste A/B, segundo a professora: comparação entre algoritmos com grau de certeza. A tabela de diferenças pareadas do teste já atende; o A/B com usuários do rascunho do Italo não é o pedido (no máximo uma frase).
- O rascunho da 5 chama o híbrido do teste de "ajustado + BM25": está impreciso (são 3 listas). O 0,628 não é o do híbrido da demo.
- A latência da seção 4 (16 ms exata, 0,7 ms HNSW) **não inclui vetorizar a consulta**; a referência da seção 1 é 100 ms. Só há uma captura da demo com 74,5 ms no total. Pedir ao Italo a mediana de cerca de 100 consultas; até lá, [PENDENTE]. Não inventar.
- 7.2 sem o título: o neural original está na `I01.md` (0,792 → 0,305 nas 456 consultas); para o ajustado não há a mesma medida. A `I03b.md` usa outro critério de remoção e não é comparável.
- Declarar na 7: um jogo sem texto aparecia em 1º em cerca de 31% das buscas do neural ajustado na validação; mantido na avaliação, oculto só na demo.
- 83 variações, pesos aprendidos no BM25 e grade de híbridos: no máximo uma ou duas frases.
- Conferido aqui: popularidade, TF-IDF e BM25 no teste. Os números neurais não foram recalculados nesta máquina (vetores só com o Italo).
- História central: BM25 → neural original perde → neural ajustado ganha → HNSW deixa rápido → o teste confirma.

Ordem sugerida: 5, 4, 3, 6, 7, 8, acabamento. Matheus pode mudar.
