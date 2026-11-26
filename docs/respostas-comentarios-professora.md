# Textos para o Documento de Escopo — comentários da professora (13/11/2026)

Cada bloco diz onde o texto entra no Google Doc "01 - Documento de Escopo".
Fonte dos números: `docs/diario-exploracao.md`, seção de 13/11.

## Comentário 1 — "Contextualização do dataset?"

**Onde:** seção "Definição do dataset", fundido com a frase que já existia (escolha do dataset). **Inserido no Google Doc em 19/11/2026**, junto com a seção "Referências".

> O dataset escolhido para a realização do projeto da A2 foi o Amazon Reviews 2023 (https://amazon-reviews-2023.github.io/), no recorte de produtos da categoria “Video Games”. Ele foi coletado pelo McAuley Lab, da Universidade da Califórnia em San Diego (UCSD), e publicado com o artigo de Hou et al. (2024), o mesmo que apresenta o modelo BLaIR. A base completa tem 571,54 milhões de reviews, 54,51 milhões de usuários e 48,19 milhões de itens em 33 categorias, de maio de 1996 a setembro de 2023 (McAULEY LAB, 2024). O recorte Video Games tem 4,6 milhões de reviews, 2,8 milhões de usuários e 137,2 mil itens. Desses itens, 46,5 mil são jogos, o catálogo adotado no projeto.
>
> O dataset atende à pergunta base por três características. O catálogo é grande o bastante para comparar a busca exata com a busca aproximada (ANN). Os itens e as reviews têm texto, que é o que os modelos de embedding vetorizam. E cada review tem data e hora, o que permite a divisão temporal entre treino e teste.

**Onde (referências):** seção "Referências" ao final do documento (criar, se não existir). Ver o bloco "Referências (ABNT)" no fim deste arquivo.

## Comentário 2 — "12,7% de nota 1 é uma porcentagem considerável, o que avaliar disso?"

**Onde (a):** seção "Distribuição das notas", como novos itens da lista.

> - A nota 1 se concentra fora dos jogos: 68% das reviews de nota 1 são de acessórios e hardware. A taxa de nota 1 é de 11,2% nos jogos e chega a 19% em controles.
> - Nos jogos, a taxa de nota 1 muda com o tempo: 10,8% no treino, 17,2% na validação e 16,0% no teste. A alta aparece tanto nos itens que já existiam no treino (16,8%) quanto nos itens novos (16,4%).
> - No conjunto de onde saem as consultas do teste (jogos, reviews com 100 caracteres ou mais), 20,0% das reviews têm nota 1.

**Onde (b):** tabela "Decisões em aberto", linha "Definição de relevância", ao final da coluna "Decisão tomada". *(A confirmar pela dupla.)*

> As consultas de nota 1 são avaliadas à parte, como teste de sensibilidade: se o modelo recupera o jogo com a mesma taxa de acerto nas reviews de nota 1 e nas de nota 5, ele casa a descrição do jogo, e não a satisfação do usuário. A diferença da taxa de nota 1 entre treino e teste entra nas ameaças à validade.

## Comentário 3 — "e por que não classificar?"

**Onde:** tabela "Decisões em aberto", linha "Escopo do catálogo", ao final da coluna "Decisão tomada". **Inserido no Google Doc em 19/11/2026.**

> Os 12,6 mil itens sem categoria somam 3,0% das reviews, e 57,1% deles têm só o título. Para avaliar a classificação, foram testados classificadores que usam só o título. O melhor, uma regressão logística sobre TF-IDF, teve 93% de acurácia e 88% de precisão num teste com 24,8 mil itens rotulados. Ele indicou que cerca de 30% dos itens sem categoria são jogos (3,8 mil itens). Esses jogos acrescentariam só cerca de 3% às consultas de teste (452 de 14.726), e trariam junto algumas centenas de acessórios classificados por engano. A análise dos erros também mostrou que a própria categoria da Amazon é imperfeita: cerca de 5,7 mil itens têm a categoria incompleta (por exemplo, "Video Games > PC", sem o nível "Games"), e há consoles e acessórios marcados como jogo. Por isso, optou-se por manter como catálogo os itens que a Amazon categoriza como jogo (46,5 mil) e não incluir itens classificados automaticamente. O ganho seria pequeno e viria com ruído. Como todos os métodos comparados usam o mesmo catálogo, essa escolha não favorece nenhum deles. Os itens deixados de fora e o ruído da categoria serão discutidos nas ameaças à validade.

## Comentário 4 — "não seria interessante exibir os links?"

**Onde:** tabela "Decisões em aberto", linha "Texto que representa cada item", ao final da coluna "Decisão tomada".

> A saída da recomendação exibe, para cada item, o título e o link do produto na Amazon, montado a partir do parent_asin (https://www.amazon.com/dp/{parent_asin}). O link serve só para exibição e não entra no texto vetorizado.

## Referências (ABNT NBR 6023:2018)

**Onde:** seção "Referências", ao final do Documento de Escopo, em ordem alfabética. Na ABNT, o título em negrito é o destaque.

> HOU, Yupeng *et al.* **Bridging language and items for retrieval and recommendation**: benchmarking LLMs as semantic encoders. arXiv, 2024. DOI: 10.48550/arXiv.2403.03952. Disponível em: https://arxiv.org/abs/2403.03952. Acesso em: 19 nov. 2026.
>
> McAULEY LAB. **Amazon Reviews 2023**. San Diego: University of California San Diego, 2024. Disponível em: https://amazon-reviews-2023.github.io/. Acesso em: 19 nov. 2026.

Observações:
- Citação no texto (sistema autor-data): fora dos parênteses, "Hou et al. (2024)"; dentro, "(HOU et al., 2024)" e "(McAULEY LAB, 2024)".
- O artigo do BLaIR tem 7 autores (Hou, Li, Fu, He, Yan, Chen, McAuley). A ABNT permite "*et al.*" a partir de 4 autores.
- O título do arXiv ganhou o subtítulo "Benchmarking LLMs as Semantic Encoders" na v2 (20/04/2026), e o artigo foi aceito na ACL 2026. Se os anais da ACL 2026 já estiverem publicados, trocar esta referência pela dos anais.
