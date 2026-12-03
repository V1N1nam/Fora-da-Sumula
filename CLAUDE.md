# CLAUDE.md, Fora da Súmula

## O que é
Site de probabilidade e estatística do Brasileirão. Elo + Davidson
para empate + Monte Carlo, calibrado e validado contra 2023-2025.
NÃO é hub de estatística avançada (xG, posse, passe). Essa ideia
foi descartada por falta de fonte gratuita estável. Ver
"Fontes descartadas" abaixo antes de sugerir qualquer API nova.

## Regras que já foram violadas uma vez, não repetir

- **Nunca contornar proteção anti-bot.** FBref e ESPN bloquearam
  o projeto por scraping/IP de datacenter. Não sugerir Selenium,
  undetected-chromedriver, proxy, ou qualquer bypass.
- **Rating usado em cada jogo é sempre o vigente NA DATA do jogo**,
  nunca o rating final/atual. Já causou bug real no xpts_forca e
  no zebras. Sempre processar em ordem cronológica. Hoje isso é
  garantido pelo `match_ratings` de `derived.py` (rating pré-jogo,
  ordem cronológica contínua, sem resetar entre temporadas):
  métrica nova que percorra jogos deve consumir ele, não recalcular.
- **"Próxima rodada" nunca é `matchday.min()` entre agendados.**
  Jogos adiados (POSTPONED) sem nova data quebram isso. Sempre
  filtrar por `utc_date >= cutoff`, nunca por número de rodada
  cru. Bug real, corrigido em dois lugares, e continuam sendo só
  dois: `build_form_and_next` (build_site.py:100) e
  `zebra_provavel_proxima_rodada` (derived.py:502). O terceiro
  consumidor, `build_proxima_rodada` (build_site.py:387), lê o
  parquet que o derived já gerou e herda o corte correto. Não
  duplique a lógica lá. Checar se apareceu um quarto lugar antes
  de adicionar feature nova de "próximo jogo".
- **`status_raw` da API é inconsistente** (já veio com timestamp
  no lugar do enum). Nunca confiar só nele para decisão de "jogo
  encerrado". Usar `score.fullTime` preenchido como critério.
  O `ingest.py` já faz isso, guarda `status_raw` ao lado só para
  auditoria, e marca `status_anomalo`; `_report_anomalias()` avisa
  se a taxa passar de 20% (sinal de que a API mudou de comportamento).
- **`Path.read_text()` não aceita `newline=`**, já causou falha
  real no Actions. É argumento de `open()`, não de `read_text()`;
  o parâmetro só existe em `read_text()` a partir do Python 3.13 e
  o workflow roda **3.12**. `write_text(..., newline="\n")` é
  válido (existe desde 3.10) e é o que o build usa na escrita.

## Fonte de dados

- **football-data.org** (plano grátis) é a fonte principal.
  Cobre só placar, rodada, tabela. SEM xG, posse, passe,
  escalação. Uso "não comercial" no free tier. Se o site algum
  dia tiver anúncio, assinatura, ou patrocínio pago vinculado ao
  conteúdo dele, reavaliar com eles antes. O rodapé do site
  ("Uso não comercial") depende disso continuar verdade.
- Plano grátis cobre 2023 em diante; 2020-2022 respondem 403.
  Só a temporada corrente (`CURRENT_SEASON`) é re-raspada; as
  anteriores ficam congeladas e não geram request.
- **dadosfutebol.com.br** (R$99/mês, ainda não assinado) tem
  estatística avançada real (posse, xG, escalação, eventos),
  fonte SofaScore por trás. Cogitado, não contratado. Critério
  de quando assinar: 10 mil seguidores no TikTok com views
  consistentes (é a única das redes com RPM documentado e
  alcançável no Brasil).

## Fontes descartadas, não sugerir de novo

FBref (Cloudflare), ESPN API interna (Akamai bloqueia
datacenter), Sportmonks (€48+/mês), API-Football (sem xG),
SofaScore direto (ToS proíbe scraping), Stathead (ferramenta de
busca, não API), Big Balls Data (não cobre Brasil), StatsHub
(widget da Sportradar, não API), Opta/Stats Perform direto
(enterprise, sem self-service).

**Resíduo da era FBref:** `config.py` teve `SHOT_SCRAPE_DELAY`,
`BIG_CHANCE_XG` e `MAX_GOALS`, sobras da ideia de xG, nunca lidas
por módulo nenhum. Removidos. Não recriar: não existe pipeline de
chute/xG, e constante órfã em `config.py` só faz parecer que existe.

## Fonte histórica avaliada e adiada: openfootball/south-america

Avaliado em 2026-09-11, **não integrado**. Objetivo era saber se
vale estender o histórico do Elo antes de 2023 (a football-data.org
bloqueia 2020-2022 no plano grátis) usando `brazil/2020_br1.txt` do
[openfootball/south-america](https://github.com/openfootball/south-america),
formato `.txt` próprio (não é o `football.json` das ligas
europeias), 380 partidas de 2020 com placar completo, pasta do
Brasil atualizada semanalmente (não é repo parado).

**Testes rodados** (fora do pipeline, script descartável, nada
disso está commitado como módulo):

1. *"5º split"*, 20 jogos de 2020 colhidos à mão, avaliados com
   rating aquecido em 2023-2025 (mesma lógica leave-one-out do
   `calibrate_elo.py`). log-loss 1.0513 vs. média oficial dos 3
   splits 1.0308 ± 0.0125 (desvio já documentado: 0.0184), ficou
   **fora** da faixa, mas o teste é confundido: rating de 2023-2025
   não é uma boa proxy da força dos times *em 2020* (elenco troca
   muito em 3-5 anos), então a diferença pode ser só "time mudou de
   força", não "a liga mudou de padrão". Amostra de 20 jogos também
   é pequena demais pra separar as duas hipóteses.
2. *Walk-forward dentro da própria temporada*, as 380 partidas de
   2020 completas, rating começando flat em 1500 **sem nenhuma
   mistura com rating de 2023+** (isola o confundidor do teste 1).
   Cortando a primeira metade (efeito de "chute inicial" com rating
   ainda não convergido, o mesmo problema que qualquer split tem no
   início) e olhando só o returno (jogos 191-380, rating já rodou
   190 partidas): log-loss **1.0358** (diferença de +0.0050 sobre a
   média oficial, **dentro** da faixa de ruído de 0.0184) e taxa de
   empate prevista 26.3% vs. real 25.8% (praticamente em cima). Com
   a temporada inteira incluindo o chute inicial: log-loss 1.0548
   (+0.0240, fora da faixa, mas isso é viés de aquecimento, não
   sinal de mudança de padrão).

**Conclusão do teste 2 (o mais limpo): o modelo generaliza bem pra
2020** uma vez removido o viés de aquecimento. Não há sinal de que
o Brasileirão mudou de padrão (mais empate, mando diferente) entre
2020 e 2023-2025 a ponto de justificar recalibração.

**Decisão: não escrever o parser do `.txt` nem o mapa de
reconciliação de nome→`team_id` agora**, mesmo com o resultado
limpo. O risco real não é se o modelo generaliza (já testado, gerou
não), é o mapa nome→`team_id` feito à mão errando **em silêncio**:
fundir dois clubes homônimos, perder um rebranding de patrocínio
(ex.: "Red Bull Bragantino" vs. o nome que a football-data.org usa
hoje), ou um trema/acento divergente que quebra o join sem lançar
erro nenhum. Validar essa reconciliação direito é um projeto à
parte, não uma tarde de trabalho, e só compensa se o site crescer a
ponto de precisar de calibração mais robusta de verdade, não por
curiosidade acadêmica de saber se generaliza. Item de backlog no
`README.md` ("Histórico pré-2023 via openfootball/south-america").

## Calibração do modelo (não recalibrar sem motivo)

K=20, HFA=65, ν(Davidson)=0.7404522613065327, escolhidos por
robustez (platô no grid search), não por argmin. O argmin era
K=32/HFA=110, mas o ganho de log-loss (0.0076) ficou abaixo do
desvio entre splits (0.0184), e o HFA estimado direto dos dados
deu 79, perto de 65, longe de 110.

Se recalibrar, o que **não** precisa de trabalho manual: os
números do painel "Como funciona" e do simulador de confronto no
JS. Eles são injetados no build a partir de `config.py`, na linha
`const HFA=..., NU=..., ELO_K=..., NSIM=...; /*__ELO__*/` do
template (`fora-da-sumula-v3.html`), substituída por
`build_site.render()`, que dá `assert` se a sentinela sumir.
Não hardcode esses valores no template.

O que **continua manual** depois de recalibrar: propagar o
resultado de `validate_elo.py`. Ver a regra abaixo.

## Resultado de validate_elo.py mora em dois lugares, atualizar os dois no mesmo commit

`src/validate_elo.py` é manual (não está no Actions) e roda quando
K, HFA, ν ou o bootstrap de placar de `elo.py` mudarem. O número
que ele imprime é copiado à mão para **dois** lugares, e nada no
build compara um com o outro:

1. `const V = {sim, lo, hi, reais}` em
   `fora-da-sumula-v3.html:1901`, desenha a faixa de validação da
   ficha. É a única coisa daquela seção que não vem do payload.
2. A tabela da seção "Limitações conhecidas" do `README.md`.

**Sempre que `validate_elo.py` rodar de novo com resultado
diferente, os dois vão no mesmo commit.** Não existe sentinela,
assert ou teste que pegue divergência aqui, ao contrário de
`/*__ELO__*/` e `/*__DATA__*/`, que quebram o build alto se
sumirem. Se só um for atualizado, README e site passam a afirmar
validações diferentes do mesmo modelo, em silêncio, e a única
forma de descobrir é alguém comparar na mão. Atualizar um sem o
outro é pior que não atualizar nenhum.

## Camada ao vivo (`src/ao_vivo.py`), separada do pipeline de proposito

Acompanhamento da rodada em tempo real. Tres separacoes que NAO podem
ser desfeitas por conveniencia:

- **Nao grava parquet.** Le a API direto e so escreve
  `docs/ao-vivo.json`. Se placar parcial entrasse em
  `data/raw/matches.parquet`, o criterio "encerrado = placar nao-nulo"
  daria um jogo de 1-0 aos 20 minutos como resultado final e isso
  contaminaria o Elo e o historico inteiro, em silencio. O `ingest.py`
  continua intocado e dono do historico.
- **Nao regera o site.** `docs/index.html` tem ~290 KB; republicar a
  cada minuto estouraria o limite de ~10 builds/hora do GitHub Pages.
  O JSON vai pro branch orfao `ao-vivo` (force-push, um commit so) e o
  site busca por `raw.githubusercontent.com`, que serve branch sem
  build. Mudou o nome do repo ou do branch, mude `AOVIVO_URLS` no
  template.
- **Nao recalibra nada.** Mesmo K/HFA/nu, mesmo balde de placares,
  mesmo Monte Carlo de `elo.py`. A unica coisa nova e
  `elo.live_score_weights`.

**Como o jogo em andamento entra na simulacao:** reponderacao bayesiana
do balde de placares que ja existe, nao modelo de gol novo. Prior = o
balde 2023-2025 com peso de classe vindo do Davidson pre-jogo;
verossimilhanca = Binomial(gols finais, fracao do jogo corrida) avaliada
no placar atual, assumindo gol aproximadamente uniforme no tempo. Os
extremos caem sozinhos: `frac=0` devolve a probabilidade pre-jogo
intacta, `frac=1` colapsa no placar atual. Isso e testado em
`live_score_weights` e nao deve ser trocado por blend ad-hoc entre
"prob pre-jogo" e "placar atual", que nao tem essa propriedade.

**`frac` vem do minuto da API quando ele existe, senao do relogio de
parede** (105 min de duracao, 90 + intervalo). O plano gratis da
football-data.org pode nao mandar `minute`, e pode nao mandar placar
parcial nenhum -- nesse caso a pagina ainda funciona, so que as
projecoes andam a cada jogo que ENCERRA, nao a cada gol. Conferir com
`python src/ao_vivo.py --once -v`, que imprime o cru da API por jogo em
campo, antes de concluir que tem bug no condicionamento.

**`simulate_remainder` ganhou `live=` opcional**, e o laco dele agora
itera `(match_id, home, away)`. Sem `live`, comportamento identico ao
de antes -- o pipeline normal passa direto. A media sobre simulacoes
(`p_home.mean()`) usada no ramo ao vivo so e valida porque jogo em
andamento e o PRIMEIRO da lista cronologica de restantes, entao o
rating ainda e igual em todas as simulacoes. Se um dia algo reordenar
`remaining`, essa premissa cai.

## Pipeline (ordem importa)

ingest.py → elo.py → derived.py → build_site.py
(derived.py lê elo_probabilidades.parquet, por isso vem depois)

`calibrate_elo.py` e `validate_elo.py` são one-off manuais, fora do
workflow. O Actions roda o pipeline segunda e quinta às 09:00 UTC e
commita `data/` e `docs/`.

`build_site.py` gera **duas** saídas do mesmo payload:
`docs/index.html` (site) e `docs/export/index.html` (ferramenta
interna de export de imagem pra redes). Mudança no formato do
payload pode quebrar a segunda em silêncio. Conferir as duas.

## Card de imagem com IA (`src/card_confronto.py`)

Único ponto do projeto que chama um modelo generativo, e o limite é
rígido: **a IA pinta só o fundo abstrato**. Texto, número, escudo,
nome de clube e legenda são desenhados pelo Pillow a partir do dado.
Não pedir pro modelo escrever placar, nome ou escudo: erra acento e
identidade visual, e quebraria a regra de que todo card sai do dado.

O módulo **não recalcula nada**: lê o payload que `build_site.py` já
gravou em `docs/export/index.html`, pela mesma sentinela
`/*__DATA__*/`, e `confronto_prob()` é transcrição literal de
`confrontoProb()` do template de export. Se precisar de um número
novo no card, o caminho é botá-lo no payload de export primeiro, não
reler parquet aqui. Senão vira um terceiro lugar onde a mesma conta
mora, com o mesmo risco silencioso do `validate_elo.py`.

Custo: o fundo é cacheado em `cards/bg/` por chave que inclui
`PROMPT_VERSION`. **Mexeu no texto do prompt, suba `PROMPT_VERSION`**
, senão o cache antigo continua sendo servido e parece que a API
ignorou a mudança. `--sem-ia` desenha degradê procedural e não chama
API nenhuma; é com ele que se itera layout.

Fora do workflow do Actions, como `calibrate_elo.py` e
`validate_elo.py`.

## Card de Status Semanal (`src/card_status.py`)

Mesma divisão de trabalho do Card de Confronto (payload de
`docs/export/index.html` → template Python → Pillow), só que sem IA
no fundo por padrão nas iterações de layout (`--sem-ia`). Regras de
conteúdo, não de modelo — o Elo/Monte Carlo não muda:

- **"Confirmado"/"descartado" nos cenários acumulados é limiar de
  simulação, não eliminação matemática por combinatória de pontos
  restantes.** A probabilidade do Monte Carlo bate exatamente 0% ou
  100% dentro da resolução de `ELO_N_SIMULATIONS=10_000`
  (1/10.000 = 0,01%) — ver `derived.cenarios()`. Por isso o rótulo no
  card fala "chance de X abaixo de 0,01%"/"acima de 99,99%" em vez de
  "descartado"/"salvo" seco, que sugeriria uma certeza combinatória
  que o pipeline não calcula (`CENARIO_LABELS` em `card_status.py`).
- **Maior alta/maior queda da semana só vira KPI se o módulo bater
  2 p.p.** (`VARIACAO_MIN_PP`), considerando os 3 mercados (título,
  G4, Z4 juntos, não só título). Abaixo disso é ruído esperado de 10
  mil simulações por rodada, não mudança real de força — o card mostra
  "Semana sem grandes mudanças" em vez de inflar ruído como manchete.
- **Escala das barras de magnitude é fixa (10 p.p. = largura máxima,
  `BAR_SCALE_PP`), não relativa ao maior delta da própria semana.**
  Uma variação de 2 p.p. tem que parecer pequena na barra mesmo numa
  semana parada, não "pequena só comparada com a outra barra".
- **No cenário de Z4, só lista clube da 9ª posição pra baixo**
  (`Z4_POSICAO_MIN`). Time do G6 "salvo" do rebaixamento não é
  informação — é óbvio — e só apareceria porque o corte de
  confirmado/descartado do Monte Carlo não sabe a posição na tabela.
- **Nenhum travessão (— ou –) em texto do card**, mesma regra do
  resto do site (commit `c2ce495`). Usa "·" ou quebra de linha.

## Convenções

- Comentários e nomes de coluna em português informal, código em
  inglês/padrão.
- Todo card/manchete no site é gerado do dado, nunca escrito à
  mão. Mesmo texto de legenda de rede social usa template com
  variação, sem LLM.
- Regra de amostra pequena: métrica com menos de 3-4
  temporadas/jogos de base não aparece com a mesma confiança
  visual que uma com histórico completo (ver o ramo
  `mando_temporadas < 3` no template).
