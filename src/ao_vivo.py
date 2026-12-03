"""Acompanhamento ao vivo da rodada: le a API, roda UMA simulacao do
restante da temporada ja com os placares parciais em campo, e grava um
JSON pequeno (docs/ao-vivo.json) que o site busca de minuto em minuto.

Por que fora do pipeline normal (ingest -> elo -> derived -> build_site):

1. **Nao toca em data/raw.** O pipeline decide "partida encerrada" por
   placar nao-nulo (ver CLAUDE.md). Se um jogo em andamento entrasse no
   matches.parquet com 1-0 aos 20 minutos, ele viraria resultado final
   pro Elo e pro historico inteiro, em silencio. Este script le a API
   direto e nao grava parquet nenhum: o pipeline continua dono do
   historico, este aqui so enxerga o presente.
2. **Nao reescreve o site.** docs/index.html tem ~1 MB; regerar e
   commitar isso a cada minuto encheria o historico e estouraria o
   limite de builds do GitHub Pages. O site e estatico e so busca este
   JSON (~15 KB) por fetch.
3. **Nao recalibra nada.** Mesmo K/HFA/nu do config.py, mesmo balde de
   placares de elo.py, mesmo Monte Carlo. A unica coisa nova e o
   condicionamento do placar parcial, que mora em elo.live_score_weights.

Baseline dos deltas: as probabilidades da ultima rodada ja fechada,
lidas de elo_probabilidades.parquet (o pipeline normal gravou). Ou seja,
"desde o inicio da rodada", nao "desde o minuto passado".

Uso:
    python src/ao_vivo.py --once        # uma passada, imprime e grava
    python src/ao_vivo.py --once -v     # mostra o cru da API por jogo
    python src/ao_vivo.py --loop 60     # fica rodando a cada 60s
"""

from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    COMPETITION, CURRENT_SEASON, ELO_DRAW_NU, ELO_HFA, ELO_K,
    ELO_N_SIMULATIONS, PROCESSED, RAW, ROOT,
)
import numpy as np  # noqa: E402

from calibrate_elo import davidson_probs  # noqa: E402
from elo import (  # noqa: E402
    build_score_pools, live_score_weights, played_through_round, simulate_remainder,
    warm_up_ratings,
)
from ingest import _get  # noqa: E402

OUT = ROOT / "docs" / "ao-vivo.json"

# Duracao de parede de uma partida: 90 de bola rolando + 15 de intervalo,
# sem contar acrescimo. E dai que sai a fracao de jogo corrida quando a
# API nao manda o minuto.
# shortcut: ignora acrescimo (ate ~10 min num jogo apertado); corrigir
# exige minuto oficial, que o plano gratis pode nao dar.
DURACAO_PAREDE_MIN = 105.0

# Status da football-data.org que significam "bola rolando ou intervalo".
EM_CAMPO = {"IN_PLAY", "PAUSED", "LIVE"}
# Status que significam "nao vai acontecer agora".
FORA = {"POSTPONED", "CANCELLED", "SUSPENDED", "AWARDED"}

SHORT_NAME_OVERRIDES = {1766: "Atlético-MG", 1768: "Athletico-PR"}


def agora() -> datetime:
    return datetime.now(timezone.utc)


def fracao_corrida(kickoff: datetime, minuto_api: int | None, status: str) -> float:
    """Quanto do jogo ja passou, de 0 a 1.

    Prefere o minuto oficial quando a API manda. Quando nao manda (o
    plano gratis pode omitir), cai no relogio de parede desde o apito
    inicial. Os dois extremos importam mais que a precisao do meio:
    0 devolve a probabilidade pre-jogo intacta, 1 congela o placar atual.
    """
    if minuto_api is not None:
        return min(max(minuto_api / 90.0, 0.0), 1.0)
    if status == "PAUSED":  # intervalo: metade do jogo, sem ambiguidade
        return 0.5
    decorrido = (agora() - kickoff).total_seconds() / 60.0
    return min(max(decorrido / DURACAO_PAREDE_MIN, 0.0), 1.0)


def buscar_rodada(verbose: bool = False) -> tuple[pd.DataFrame, str]:
    """Estado atual da temporada corrente, direto da API. Uma requisicao.

    Devolve o DataFrame de todas as partidas de 2026 com tres colunas a
    mais que o parquet do pipeline: `estado` (encerrado/ao_vivo/agendado
    /fora), `gm`/`gv` (placar visivel agora, parcial ou final) e `frac`.
    """
    data = _get(f"/competitions/{COMPETITION}/matches", params={"season": CURRENT_SEASON})
    linhas = []
    for m in data["matches"]:
        ft = m["score"]["fullTime"]
        gm, gv = ft.get("home"), ft.get("away")
        if gm is None or gv is None:  # alguns feeds so preenchem o parcial no halfTime
            ht = m["score"].get("halfTime") or {}
            gm, gv = ht.get("home"), ht.get("away")
        status = str(m.get("status") or "")
        kickoff = datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00"))
        tem_placar = gm is not None and gv is not None

        if status in EM_CAMPO:
            estado = "ao_vivo"
        elif status in FORA:
            estado = "fora"
        elif tem_placar and agora() >= kickoff + timedelta(minutes=DURACAO_PAREDE_MIN):
            # Placar preenchido E tempo de jogo ja vencido. O criterio
            # primario continua sendo o placar (status da API ja veio
            # quebrado antes, ver CLAUDE.md); o relogio so impede que um
            # jogo rolando com status estranho seja dado como encerrado
            # e contamine o rating.
            estado = "encerrado"
        elif tem_placar:
            estado = "ao_vivo"
        else:
            estado = "agendado"

        minuto = m.get("minute")
        minuto = int(minuto) if isinstance(minuto, (int, str)) and str(minuto).isdigit() else None

        if verbose and (estado == "ao_vivo" or status in EM_CAMPO):
            print(f"  [cru] {m['homeTeam']['name']} x {m['awayTeam']['name']}: "
                  f"status={status!r} fullTime={ft} minute={m.get('minute')!r}")

        linhas.append({
            "match_id": m["id"],
            "matchday": m["matchday"],
            "utc_date": m["utcDate"],
            "kickoff": kickoff,
            "home_team_id": m["homeTeam"]["id"],
            "home_team": m["homeTeam"]["shortName"] or m["homeTeam"]["name"],
            "away_team_id": m["awayTeam"]["id"],
            "away_team": m["awayTeam"]["shortName"] or m["awayTeam"]["name"],
            "gm": gm, "gv": gv,
            "estado": estado,
            "status_raw": status,
            "minuto": minuto,
            "frac": fracao_corrida(kickoff, minuto, status) if estado == "ao_vivo" else 0.0,
        })

    df = pd.DataFrame(linhas).sort_values("utc_date").reset_index(drop=True)
    df["season"] = CURRENT_SEASON
    # Plano B manual: entra ANTES de derivar home_goals, senao o placar
    # digitado nao chegaria na tabela nem na simulacao.
    aplicar_placares_manuais(df)
    # home_goals/away_goals so existem pra jogo ENCERRADO: e o que
    # played_through_round() consome pra montar rating e tabela reais.
    encerrado = df["estado"] == "encerrado"
    df["home_goals"] = df["gm"].where(encerrado)
    df["away_goals"] = df["gv"].where(encerrado)
    df["date"] = pd.to_datetime(df["utc_date"])
    return df, data["matches"][0]["competition"]["name"] if data["matches"] else "Brasileirão"


PLACARES = ROOT / "placares.txt"
LINHA_PLACAR = re.compile(r"^(.+?)\s+(\d+)\s*[-x]\s*(\d+)\s+(.+?)(?:\s+(\d+))?$", re.I)


def _casa_nome(alvo: str, df: pd.DataFrame) -> set[int]:
    """Ids de clube cujo nome contem o texto digitado, sem acento e sem
    caixa. 'gremio', 'Grêmio' e 'GREMIO FBPA' batem no mesmo clube."""
    def limpa(s: str) -> str:
        s = unicodedata.normalize("NFKD", str(s))
        return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()

    alvo_l = limpa(alvo)
    ids = set()
    for col_id, col_nome in (("home_team_id", "home_team"), ("away_team_id", "away_team")):
        for tid, nome in zip(df[col_id], df[col_nome]):
            # O nome popular tambem conta: a API chama os dois Atleticos
            # de "Mineiro" e "Paranaense", e ninguem digita isso.
            candidatos = [limpa(nome)]
            apelido = SHORT_NAME_OVERRIDES.get(int(tid))
            if apelido:
                candidatos.append(limpa(apelido))
            if alvo_l and any(alvo_l in n or n in alvo_l for n in candidatos):
                ids.add(int(tid))
    return ids


def aplicar_placares_manuais(df: pd.DataFrame, caminho: Path = PLACARES) -> int:
    """Plano B de quando a API nao entrega placar durante o jogo.

    Le um arquivo de texto com uma linha por partida:

        Gremio 1-0 Mirassol
        Internacional 0-2 Flamengo 55

    O numero solto no fim, se vier, e o minuto. Linha vazia ou comecando
    com # e ignorada. Nome bate por pedaco, sem acento e sem caixa, nos
    dois clubes da MESMA partida -- se o texto casar com zero ou mais de
    uma partida, a linha e recusada com aviso em vez de chutar qual era.

    Placar digitado aqui SEMPRE ganha do que a API disse, inclusive
    marcando como em andamento um jogo que a API ainda da como agendado.
    Jogo que a API ja deu por encerrado nao e tocado: resultado oficial
    vale mais que digitacao.
    """
    if not caminho.exists():
        return 0
    aplicados = 0
    for n, linha in enumerate(caminho.read_text(encoding="utf-8").splitlines(), 1):
        linha = linha.strip()
        if not linha or linha.startswith("#"):
            continue
        m = LINHA_PLACAR.match(linha)
        if not m:
            print(f"  placares.txt linha {n}: nao entendi {linha!r}, ignorando")
            continue
        casa_txt, gm, gv, fora_txt, minuto = m.groups()
        casa, fora = _casa_nome(casa_txt, df), _casa_nome(fora_txt, df)
        alvo = df[
            df["home_team_id"].isin(casa) & df["away_team_id"].isin(fora)
            & (df["estado"] != "encerrado")
        ]
        if len(alvo) != 1:
            print(f"  placares.txt linha {n}: {linha!r} casou com {len(alvo)} partidas, ignorando")
            continue
        i = alvo.index[0]
        df.loc[i, ["gm", "gv", "estado"]] = [int(gm), int(gv), "ao_vivo"]
        df.loc[i, "minuto"] = int(minuto) if minuto else None
        frac = fracao_corrida(df.loc[i, "kickoff"], int(minuto) if minuto else None, "IN_PLAY")
        if not minuto and (int(gm) or int(gv)) and frac < 0.5:
            # Digitou placar com gol, mas o relogio de parede ainda diz
            # "mal comecou" (jogo atrasou, ou ele esta adiantando o
            # placar). Sem minuto, fracao perto de zero faria o modelo
            # tratar o placar como final, que e forte demais. Metade do
            # jogo e o palpite menos comprometido.
            # shortcut: chute fixo; some assim que a linha vier com minuto.
            frac = 0.5
        df.loc[i, "frac"] = frac
        aplicados += 1
    if aplicados:
        print(f"  {aplicados} placar(es) de placares.txt aplicados por cima da API")
    return aplicados


def rodada_em_foco(df: pd.DataFrame) -> int:
    """A rodada que o site deve mostrar: a que tem jogo em campo agora;
    sem nenhum em campo, a proxima a comecar; sem proxima, a ultima
    jogada. Nunca por matchday.min() entre agendados -- jogo adiado sem
    data nova quebra isso (CLAUDE.md)."""
    ao_vivo = df[df["estado"] == "ao_vivo"]
    if len(ao_vivo):
        return int(ao_vivo["matchday"].mode().iloc[0])
    futuros = df[(df["estado"] == "agendado") & (df["kickoff"] >= agora())]
    if len(futuros):
        return int(futuros.sort_values("kickoff")["matchday"].iloc[0])
    encerrados = df[df["estado"] == "encerrado"]
    return int(encerrados.sort_values("kickoff")["matchday"].iloc[-1]) if len(encerrados) else 1


def tabela_ao_vivo(df: pd.DataFrame, nomes: dict[int, str]) -> dict[int, dict]:
    """Classificacao contando o que ja esta em campo: jogo em andamento
    entra com o placar do momento. E a tabela que o torcedor ve na TV,
    nao a oficial (que so muda no apito final)."""
    linhas: dict[int, dict] = {}
    for tid, nome in nomes.items():
        linhas[tid] = {"team_id": tid, "nome": nome, "pts": 0, "j": 0, "v": 0, "e": 0, "d": 0, "gp": 0, "gc": 0}
    for row in df[df["estado"].isin(["encerrado", "ao_vivo"])].itertuples(index=False):
        if pd.isna(row.gm) or pd.isna(row.gv):
            continue
        gm, gv = int(row.gm), int(row.gv)
        for tid, pro, contra in ((int(row.home_team_id), gm, gv), (int(row.away_team_id), gv, gm)):
            t = linhas.setdefault(tid, {"team_id": tid, "nome": str(tid), "pts": 0, "j": 0, "v": 0, "e": 0, "d": 0, "gp": 0, "gc": 0})
            t["j"] += 1
            t["gp"] += pro
            t["gc"] += contra
            if pro > contra:
                t["pts"] += 3
                t["v"] += 1
            elif pro == contra:
                t["pts"] += 1
                t["e"] += 1
            else:
                t["d"] += 1
    for t in linhas.values():
        t["sg"] = t["gp"] - t["gc"]
    ordenada = sorted(linhas.values(), key=lambda t: (-t["pts"], -t["v"], -t["sg"], -t["gp"]))
    for i, t in enumerate(ordenada, 1):
        t["pos"] = i
    return {t["team_id"]: t for t in ordenada}


def baseline_probs() -> dict[int, dict[str, float]]:
    """Probabilidades da ultima rodada fechada que o pipeline simulou.
    E contra isso que o delta "desde o inicio da rodada" e medido."""
    p = pd.read_parquet(PROCESSED / "elo_probabilidades.parquet")
    ultima = p[p["round"] == p["round"].max()]
    return {
        int(r.team_id): {"titulo": float(r.titulo_prob), "g4": float(r.g4_prob), "z4": float(r.z4_prob)}
        for r in ultima.itertuples(index=False)
    }


def simular(df: pd.DataFrame) -> tuple[dict[int, dict[str, float]], int]:
    """Uma rodada de Monte Carlo do restante, com os jogos em andamento
    condicionados ao placar parcial. Mesmo motor do pipeline."""
    historico = pd.read_parquet(RAW / "matches.parquet")
    historico["date"] = pd.to_datetime(historico["utc_date"])
    anteriores = historico[historico["season"] < CURRENT_SEASON]

    pools = build_score_pools(historico)
    base_ratings = warm_up_ratings(anteriores, sorted(anteriores["season"].unique()), ELO_K, ELO_HFA)

    times = sorted(int(t) for t in pd.unique(pd.concat([df["home_team_id"], df["away_team_id"]])))
    # matchday alto de proposito: aqui o corte e "ja encerrou", nao numero
    # de rodada -- home_goals so esta preenchido pra jogo encerrado.
    ratings, stats = played_through_round(df, 99, ELO_K, ELO_HFA, base_ratings)

    restantes = df[df["estado"].isin(["ao_vivo", "agendado"])].sort_values("date")
    live = {
        int(r.match_id): (
            0 if pd.isna(r.gm) else int(r.gm),
            0 if pd.isna(r.gv) else int(r.gv),
            float(r.frac),
        )
        for r in restantes.itertuples(index=False) if r.estado == "ao_vivo"
    }
    probs, _ = simulate_remainder(
        ratings, stats, restantes, times, pools,
        ELO_K, ELO_HFA, ELO_DRAW_NU, ELO_N_SIMULATIONS, live=live,
    )
    return probs, len(restantes), ratings, pools


def prob_do_jogo(
    ratings: dict[int, float], pools: dict[str, np.ndarray], row, 
) -> list[float]:
    """Chance de vitoria do mandante, empate e vitoria do visitante NESTE
    momento. Antes da bola rolar e o Davidson puro; com o jogo em campo,
    e a mesma distribuicao condicionada ao placar parcial que a simulacao
    usa -- os dois numeros nunca divergem porque saem da mesma funcao."""
    rh = np.array([ratings.get(int(row.home_team_id), 1500.0)])
    ra = np.array([ratings.get(int(row.away_team_id), 1500.0)])
    ph, pe, pa = davidson_probs(rh, ra, ELO_HFA, ELO_DRAW_NU)
    ph, pe, pa = float(ph[0]), float(pe[0]), float(pa[0])
    if row.estado != "ao_vivo":
        return [round(ph, 4), round(pe, 4), round(pa, 4)]
    gm = 0 if pd.isna(row.gm) else int(row.gm)
    gv = 0 if pd.isna(row.gv) else int(row.gv)
    placares, w = live_score_weights(pools, ph, pe, pa, gm, gv, float(row.frac))
    casa = float(w[placares[:, 0] > placares[:, 1]].sum())
    empate = float(w[placares[:, 0] == placares[:, 1]].sum())
    return [round(casa, 4), round(empate, 4), round(1.0 - casa - empate, 4)]


def montar_payload(verbose: bool = False) -> dict:
    df, _ = buscar_rodada(verbose=verbose)
    rodada = rodada_em_foco(df)

    nomes = {}
    for row in df.itertuples(index=False):
        nomes[int(row.home_team_id)] = SHORT_NAME_OVERRIDES.get(int(row.home_team_id), row.home_team)
        nomes[int(row.away_team_id)] = SHORT_NAME_OVERRIDES.get(int(row.away_team_id), row.away_team)

    probs, n_restantes, ratings, pools = simular(df)
    antes = baseline_probs()
    tabela = tabela_ao_vivo(df, nomes)

    da_rodada = df[df["matchday"] == rodada].sort_values("kickoff")
    jogos = []
    for row in da_rodada.itertuples(index=False):
        jogos.append({
            "mandante": nomes[int(row.home_team_id)],
            "visitante": nomes[int(row.away_team_id)],
            "mandante_id": str(int(row.home_team_id)),
            "visitante_id": str(int(row.away_team_id)),
            "gm": None if pd.isna(row.gm) else int(row.gm),
            "gv": None if pd.isna(row.gv) else int(row.gv),
            "estado": row.estado,
            "minuto": row.minuto,
            "frac": round(float(row.frac), 3),
            "hora": row.utc_date,
            "p": prob_do_jogo(ratings, pools, row),
        })

    times = []
    for tid, t in tabela.items():
        p = probs.get(tid, {})
        b = antes.get(tid, {})
        times.append({
            "id": str(tid),
            "nome": t["nome"],
            "pos": t["pos"], "pts": t["pts"], "j": t["j"], "sg": t["sg"],
            "titulo": round(p.get("titulo_prob", 0.0), 4),
            "g4": round(p.get("g4_prob", 0.0), 4),
            "z4": round(p.get("z4_prob", 0.0), 4),
            "d_titulo": round(p.get("titulo_prob", 0.0) - b.get("titulo", 0.0), 4),
            "d_g4": round(p.get("g4_prob", 0.0) - b.get("g4", 0.0), 4),
            "d_z4": round(p.get("z4_prob", 0.0) - b.get("z4", 0.0), 4),
        })
    times.sort(key=lambda t: t["pos"])

    em_campo = int((da_rodada["estado"] == "ao_vivo").sum())
    encerrados = int((da_rodada["estado"] == "encerrado").sum())
    if em_campo:
        estado = "ao_vivo"
    elif encerrados == len(da_rodada) and len(da_rodada):
        estado = "encerrada"
    else:
        estado = "antes"

    # Vale continuar acompanhando? Tem jogo em campo, ou o proximo apito
    # inicial esta perto. E o que o workflow le pra saber se encerra a
    # execucao -- assim ele nao precisa de uma chamada extra na API.
    futuros = df[(df["estado"] == "agendado") & (df["kickoff"] >= agora())]
    proximo = futuros["kickoff"].min() if len(futuros) else None
    seguir = bool(em_campo) or (
        proximo is not None and (proximo - agora()) <= timedelta(minutes=120)
    )

    return {
        "ts": agora().replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "rodada": rodada,
        "estado": estado,
        "seguir": seguir,
        "em_campo": em_campo,
        "jogos_restantes": n_restantes,
        "nsim": ELO_N_SIMULATIONS,
        "jogos": jogos,
        "times": times,
    }


def gravar(payload: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8", newline="\n",
    )


def uma_passada(verbose: bool = False) -> dict:
    payload = montar_payload(verbose=verbose)
    gravar(payload)
    lider = payload["times"][0] if payload["times"] else {}
    print(
        f"{payload['ts']} | rodada {payload['rodada']} ({payload['estado']}, "
        f"{payload['em_campo']} em campo) | lider {lider.get('nome', '?')} "
        f"{lider.get('pts', 0)} pts, titulo {100 * lider.get('titulo', 0):.1f}% "
        f"({payload['jogos_restantes']} jogos restantes) -> {OUT.name}"
    )
    return payload


def main() -> None:
    verbose = "-v" in sys.argv or "--verbose" in sys.argv
    if "--loop" in sys.argv:
        i = sys.argv.index("--loop")
        intervalo = int(sys.argv[i + 1]) if len(sys.argv) > i + 1 and sys.argv[i + 1].isdigit() else 60
        while True:
            try:
                uma_passada(verbose=verbose)
            except Exception as e:  # noqa: BLE001 -- loop ao vivo nao pode morrer por um 500 da API
                print(f"{agora():%H:%M:%S} erro: {type(e).__name__}: {e}", flush=True)
            time.sleep(intervalo)
    else:
        uma_passada(verbose=verbose)


if __name__ == "__main__":
    main()
