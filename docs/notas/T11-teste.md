# T11 — Teste final (rodado uma única vez)

Italo, 2026-12-02 20:46:44. 12085 consultas de teste (6299 de jogos novos, 52.1%). Lista travada antes em `I02-plano-execucao.md` (D8, E1; reranker fora pela D7). Código: `src/avaliacao/teste_final.py`; saídas em `artefatos/teste/`. Conferência: o top 10 da I03 reproduz 100% os arquivos oficiais/exportados de BM25, BGE-M3 base, F2 e F2 + reviews.

| Método | Recall@100 | NDCG@10 | Recall@10 | MRR@10 | Novos R@100 | Conhecidos R@100 | R@100 × F2 [IC 95%] | R@100 × BM25 [IC 95%] |
|---|---:|---:|---:|---:|---:|---:|---|---|
| Popularidade | 0,055 | 0,008 | 0,016 | 0,005 | 0,000 | 0,115 | −0,565 [−0,574; −0,556] | −0,341 [−0,350; −0,331] |
| TF-IDF | 0,361 | 0,108 | 0,180 | 0,086 | 0,398 | 0,321 | −0,259 [−0,267; −0,250] | −0,035 [−0,040; −0,030] |
| BM25 | 0,396 | 0,140 | 0,220 | 0,115 | 0,445 | 0,343 | −0,224 [−0,233; −0,215] | referência |
| BM25 + 10 reviews | 0,440 | 0,158 | 0,247 | 0,131 | 0,431 | 0,450 | −0,180 [−0,188; −0,172] | +0,044 [+0,039; +0,049] |
| BM25 ajustado | 0,415 | 0,148 | 0,236 | 0,121 | 0,462 | 0,365 | −0,205 [−0,213; −0,197] | +0,019 [+0,015; +0,023] |
| BM25 ajustado + 10 reviews | 0,447 | 0,164 | 0,256 | 0,135 | 0,452 | 0,443 | −0,172 [−0,180; −0,165] | +0,052 [+0,046; +0,057] |
| BM25 + todas as reviews (reforçado) | 0,461 | 0,175 | 0,267 | 0,147 | 0,409 | 0,517 | −0,159 [−0,167; −0,151] | +0,065 [+0,058; +0,071] |
| BGE-M3 base | 0,329 | 0,134 | 0,198 | 0,114 | 0,358 | 0,298 | −0,291 [−0,298; −0,282] | −0,067 [−0,073; −0,060] |
| BGE-M3 base + 10 reviews | 0,294 | 0,109 | 0,167 | 0,091 | 0,235 | 0,359 | −0,326 [−0,334; −0,316] | −0,102 [−0,110; −0,093] |
| BGE-M3 ajustado (F2) | 0,620 | 0,287 | 0,422 | 0,244 | 0,633 | 0,606 | referência | +0,224 [+0,215; +0,233] |
| F2 + 10 reviews | 0,615 | 0,275 | 0,409 | 0,233 | 0,635 | 0,593 | −0,005 [−0,008; −0,002] | +0,219 [+0,211; +0,227] |
| Híbrido: F2 + F2 com reviews + BM25 com todas | 0,628 | 0,282 | 0,420 | 0,239 | 0,635 | 0,619 | +0,008 [+0,005; +0,010] | +0,232 [+0,223; +0,240] |
| Híbrido com popularidade: F2 + BM25 com todas | 0,636 | 0,279 | 0,415 | 0,237 | 0,597 | 0,679 | +0,016 [+0,011; +0,021] | +0,240 [+0,232; +0,248] |

## Achados

- **Vi** que a F2 tem 0,620 / 0,287 contra 0,396 / 0,140 do BM25 (+0,224 [+0,215; +0,233] de Recall@100) e 0,329 / 0,134 do BGE-M3 base. → **Pergunta 1:** a busca neural vence as alternativas simples **só depois do ajuste ao domínio**; o BGE-M3 sem ajuste perde para o BM25 também no teste (−0,067). *(seções 5, 8)*
- **Vi** que os números do teste ficam perto da validação (F2 0,629 → 0,620; BM25 0,381 → 0,396), apesar de o teste começar 11 meses depois do treino e ter 52% de jogos novos (37% na validação). → A escolha na validação não inflou o resultado de forma relevante. *(seção 7)*
- **Vi** que, nos jogos **novos**, a F2 (0,633) supera a si mesma nos conhecidos (0,606), enquanto o BM25 com todas as reviews cai (0,409 × 0,517). → O ajuste aprendeu a ler os metadados como uma review; quem depende de reviews não tem o que ler num jogo novo. *(seções 5, 6)*
- **Vi** que os híbridos ganham pouco Recall@100 sobre a F2 (H7 +0,008; H8, com popularidade, +0,016) e **perdem NDCG@10** (−0,005 e −0,008, IC abaixo de zero); o H8 derruba os novos (0,633 → 0,597). → O híbrido amplia um pouco a cobertura do top 100, mas piora o topo da lista; a F2 sozinha é o método recomendado. *(seções 5, 6)*
- **Vi** que o BM25 ajustado rende +0,019 sobre o BM25 e as reviews +0,044; os dois juntos, +0,052. → O ganho léxico possível é uma fração do neural (+0,224). *(seção 6)*
