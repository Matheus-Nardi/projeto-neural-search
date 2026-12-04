# 1 Caso de uso e pergunta base aplicada

> **Status:** versão enxuta, aplicada no Google Docs em 01/12.
> **Convenções:** vírgula decimal; texto impessoal; remissões no formato "(ver seção 7)".

O caso de uso é uma plataforma de descoberta de jogos eletrônicos: o visitante descreve em texto livre o que procura e recebe uma lista ordenada de jogos. A pergunta base da disciplina, como escolher poucos itens relevantes num catálogo grande com rapidez suficiente para que o usuário não espere, assume aqui a seguinte forma: **dado um texto livre, como selecionar, entre 46.533 jogos, uma lista curta que contenha o jogo adequado, em tempo compatível com uma busca interativa?** Adota-se como referência o tempo de 100 ms por consulta, abaixo do qual a resposta é percebida como instantânea (NIELSEN, 1993).

Para medir se a lista está correta, é preciso saber qual jogo cada busca procurava. Como não há registros de buscas reais para o catálogo, as consultas são simuladas: o texto de uma avaliação do Amazon Reviews 2023 (McAULEY LAB, 2024) faz o papel do texto digitado, e o jogo avaliado é considerado a única resposta correta. O procedimento é adaptado do Amazon-C4, conjunto de teste em que avaliações de nota 5 são reescritas pelo ChatGPT como consultas, sem o nome do produto (HOU *et al.*, 2024). Neste trabalho, o texto não é reescrito: usam-se avaliações originais de jogos com nota 4 ou 5 e pelo menos 100 caracteres. Por exemplo, o texto "Monopoly is cool. Tried playing risk. [...] Trivial pursuit is ok… a little boring." é uma consulta cuja resposta correta é *Hasbro Game Night* (Nintendo Switch). Na versão base, a busca compara a consulta com o título, as *features* e a descrição de cada jogo; a avaliação que originou a consulta não faz parte do texto pesquisado.

Comparam-se a popularidade, o TF-IDF (*Term Frequency–Inverse Document Frequency*), o BM25 (*Best Matching 25*), a busca neural por *embeddings* com o modelo BGE-M3, na versão original e na ajustada com avaliações de jogos, e a busca híbrida, que combina listas. Os métodos que leem a consulta também são testados com avaliações do período de treino no texto do jogo. O estudo é organizado como uma série de testes A/B: em cada comparação, dois métodos recebem as mesmas consultas, e verifica-se se a diferença entre eles é maior que a esperada pelo acaso (ver seção 7). O Quadro 1 mostra como o estudo é avaliado.

**Quadro 1** — Perguntas de avaliação do estudo, evidências usadas para respondê-las e seções em que são tratadas

| Pergunta | Evidência | Seções |
|---|---|---|
| A busca neural recupera itens mais relevantes do que as alternativas simples? | Recall@100, NDCG@10, MRR e qualidade da lista | 5 e 6 |
| Quanto se perde com a busca aproximada (ANN) e quanto se ganha em velocidade? | *ANN Recall* e latência | 4 |
| Os resultados podem estar inflados por vazamento, viés ou métrica? | divisão temporal, segmentos e remoção do título | 2, 5 e 7 |

Fonte: elaborado pelos autores.

Quanto ao escopo, a plataforma não tem autenticação, perfil nem histórico de usuário. O estudo mede a capacidade de associar um texto ao jogo que ele descreve, e não a satisfação do usuário ou a intenção de compra. Outros jogos adequados à consulta contam como erro, e uma avaliação, escrita depois do uso, pode diferir de uma busca real. Além disso, o texto original pode citar o título do jogo, o que facilita o acerto. A seção 7 trata dessas limitações.

## Referências desta seção

HOU, Yupeng *et al.* **Bridging language and items for retrieval and recommendation**: benchmarking LLMs as semantic encoders. arXiv, 2024. DOI: 10.48550/arXiv.2403.03952. Disponível em: https://arxiv.org/abs/2403.03952. Acesso em: 19 nov. 2026.

McAULEY LAB. **Amazon Reviews 2023**. San Diego: University of California San Diego, 2024. Disponível em: https://amazon-reviews-2023.github.io/. Acesso em: 19 nov. 2026.

NIELSEN, Jakob. **Usability engineering**. Boston: Academic Press, 1993.
