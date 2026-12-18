"""Classifica o tom de cada comunicado do Copom com um LLM (API do Groq).

- Respostas em cache em data/interim/llm_tone.jsonl (uma linha por reunião, modelo e rodada).
- Uso de tokens e latência em data/interim/llm_usage.csv.
- Retomável: só chama a API para o que falta. Ao bater o limite diário do plano gratuito,
  para sem erro e continua na próxima execução.
- Fallback: se o Groq estourar a cota diária no papel "principal", os comunicados restantes
  são classificados pelo Gemini (GEMINI_API_KEY, GEMINI_MODEL). Cada registro guarda o
  modelo efetivamente usado e o papel (principal / alternativo).
- Sem chaves de API, apenas usa o cache (útil em PRs e para reprodução sem custo).

Uso:
  python -m copom.llm_tone                 # modelo principal, rodada 0
  python -m copom.llm_tone --alt           # modelo alternativo (concordância)
  python -m copom.llm_tone --stability 30  # rodada 1 numa amostra (estabilidade)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime

import pandas as pd
from dotenv import load_dotenv

from copom.config import INTERIM, MODEL_START, ROOT

CACHE = INTERIM / "llm_tone.jsonl"
USAGE = INTERIM / "llm_usage.csv"
PROMPT_VERSION = "v1"
TONES = ["brando", "neutro", "duro"]

SYSTEM = """Você é um economista especializado em política monetária brasileira.
Sua tarefa é ler um comunicado do Comitê de Política Monetária (Copom) e avaliar a
orientação que ele sinaliza para as PRÓXIMAS decisões sobre a taxa Selic.

Regras:
- Baseie-se somente no texto fornecido. Não use conhecimento sobre o que aconteceu depois.
- Avalie a sinalização futura (orientação, balanço de riscos, ênfase em inflação ou em
  atividade), não apenas a decisão anunciada no próprio comunicado.
- "duro" (hawkish): sinaliza aperto ou manutenção prolongada de juros altos por
  preocupação com inflação. "brando" (dovish): sinaliza cortes ou flexibilização.
  "neutro": sem direção clara.
- score: inteiro de -2 (muito brando) a +2 (muito duro).
- proximo_passo: o que o texto sugere para a próxima reunião: "subir", "manter",
  "cortar" ou "indefinido".
- justificativa: no máximo 40 palavras, em português, citando expressões do texto.

Responda apenas com um objeto JSON com as chaves: tom, score, proximo_passo, justificativa."""


def warn(msg: str) -> None:
    """Aviso visível no log local e como anotação no GitHub Actions."""
    prefix = "::warning::" if os.getenv("GITHUB_ACTIONS") else "AVISO: "
    print(f"{prefix}{msg}")


def with_roles(cache: pd.DataFrame) -> pd.DataFrame:
    """Registros antigos sem a coluna papel: deduz pelo modelo configurado."""
    if "papel" not in cache:
        cache["papel"] = pd.NA
    alt = os.getenv("GROQ_MODEL_ALT", "qwen/qwen3.8-27b")
    missing = cache.papel.isna()
    cache.loc[missing, "papel"] = cache.loc[missing, "modelo"].map(
        lambda m: "alternativo" if m == alt else "principal"
    )
    return cache


def load_cache() -> pd.DataFrame:
    if not CACHE.exists():
        return pd.DataFrame(columns=["reuniao", "modelo", "rodada", "tom", "score"])
    return pd.read_json(CACHE, lines=True)


def parse_response(content: str) -> dict:
    """Valida e normaliza a resposta JSON do modelo."""
    start, end = content.find("{"), content.rfind("}")
    data = json.loads(content[start : end + 1])
    tom = str(data["tom"]).strip().lower()
    if tom not in TONES:
        raise ValueError(f"tom inválido: {tom}")
    score = int(round(float(data["score"])))
    if not -2 <= score <= 2:
        raise ValueError(f"score fora do intervalo: {score}")
    passo = str(data.get("proximo_passo", "indefinido")).strip().lower()
    if passo not in {"subir", "manter", "cortar", "indefinido"}:
        passo = "indefinido"
    return {
        "tom": tom,
        "score": score,
        "proximo_passo": passo,
        "justificativa": str(data.get("justificativa", "")).strip(),
    }


class DailyLimitReached(Exception):
    pass


GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def classify_gemini(model: str, text: str) -> tuple[dict, dict]:
    """Mesma tarefa via API REST do Gemini (fallback quando o Groq estoura a cota)."""
    import requests

    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": [{"text": f'Comunicado:\n"""\n{text}\n"""'}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    headers = {"x-goog-api-key": os.environ["GEMINI_API_KEY"]}
    for attempt in range(6):
        t0 = time.perf_counter()
        try:
            resp = requests.post(
                GEMINI_URL.format(model=model), json=body, headers=headers, timeout=180
            )
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(5 * (attempt + 1))
            continue
        latency = time.perf_counter() - t0
        if resp.status_code == 429:
            if attempt >= 3:  # cota esgotada também no Gemini
                raise DailyLimitReached(resp.text[:300])
            time.sleep(30 * (attempt + 1))
            continue
        if resp.status_code >= 500:
            time.sleep(2**attempt)
            continue
        resp.raise_for_status()
        data = resp.json()
        try:
            content = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = parse_response(content)
        except (KeyError, IndexError, ValueError, json.JSONDecodeError):
            time.sleep(1)
            continue
        meta = data.get("usageMetadata", {})
        usage = {
            "prompt_tokens": meta.get("promptTokenCount", 0),
            "completion_tokens": meta.get("candidatesTokenCount", 0)
            + meta.get("thoughtsTokenCount", 0),
            "latencia_s": round(latency, 2),
        }
        return parsed, usage
    raise RuntimeError("Falha ao obter resposta válida do Gemini")


def classify(client, model: str, text: str) -> tuple[dict, dict]:
    import groq

    kwargs = dict(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f'Comunicado:\n"""\n{text}\n"""'},
        ],
        temperature=0,
        response_format={"type": "json_object"},
        max_completion_tokens=1500,
    )
    if "gpt-oss" in model:
        kwargs["reasoning_effort"] = "low"
    elif "qwen" in model:
        kwargs["reasoning_effort"] = "none"

    for attempt in range(6):
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(**kwargs)
        except groq.RateLimitError as exc:
            wait = float(exc.response.headers.get("retry-after", 60))
            if wait > 120:  # limite diário: retoma na próxima execução
                raise DailyLimitReached(str(exc)) from exc
            time.sleep(wait + 1)
            continue
        except groq.APIStatusError as exc:
            if exc.status_code >= 500 or exc.status_code == 400:
                time.sleep(2**attempt)
                continue
            raise
        latency = time.perf_counter() - t0
        try:
            parsed = parse_response(resp.choices[0].message.content or "")
        except (ValueError, KeyError, json.JSONDecodeError):
            time.sleep(1)
            continue
        usage = {
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "latencia_s": round(latency, 2),
        }
        return parsed, usage
    raise RuntimeError("Falha ao obter resposta válida do modelo")


def _save(reuniao: int, model: str, papel: str, rodada: int, parsed: dict, usage: dict):
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    record = {
        "reuniao": reuniao,
        "modelo": model,
        "papel": papel,
        "rodada": rodada,
        "prompt_versao": PROMPT_VERSION,
        "gerado_em": stamp,
        **parsed,
    }
    with CACHE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    usage_row = pd.DataFrame(
        [{"reuniao": reuniao, "modelo": model, "rodada": rodada, "gerado_em": stamp, **usage}]
    )
    write_header = not USAGE.exists()
    usage_row.to_csv(USAGE, mode="a", header=write_header, index=False)


def run(
    model: str,
    papel: str = "principal",
    rodada: int = 0,
    reunioes: list[int] | None = None,
    limit: int | None = None,
    fallback: str | None = None,
):
    load_dotenv(ROOT / ".env")
    com = pd.read_csv(INTERIM / "comunicados.csv", parse_dates=["data"])
    com = com[com.data >= MODEL_START].sort_values("reuniao", ascending=False)
    if reunioes is not None:
        com = com[com.reuniao.isin(reunioes)]

    cache = with_roles(load_cache())
    done = set(cache.loc[(cache.papel == papel) & (cache.rodada == rodada), "reuniao"])
    todo = com[~com.reuniao.isin(done)]
    if limit:
        todo = todo.head(limit)
    print(f"[{papel} / {model} rodada {rodada}] em cache: {len(done)} | faltam: {len(todo)}")
    if todo.empty:
        return

    use_groq = bool(os.getenv("GROQ_API_KEY"))
    use_gemini = bool(fallback and os.getenv("GEMINI_API_KEY"))
    if not use_groq and not use_gemini:
        print("Sem chaves de API: usando apenas o cache.")
        return
    client = None
    if use_groq:
        from groq import Groq

        client = Groq()

    n = {"groq": 0, "gemini": 0}
    for _, row in todo.iterrows():
        reuniao = int(row.reuniao)
        if use_groq:
            try:
                parsed, usage = classify(client, model, row.texto)
                _save(reuniao, model, papel, rodada, parsed, usage)
                n["groq"] += 1
                continue
            except Exception as exc:  # cota diária, modelo descontinuado ou API fora do ar
                use_groq = False
                if isinstance(exc, DailyLimitReached):
                    print(f"Groq: cota diária atingida após {n['groq']} chamadas.")
                else:
                    warn(f"Groq {model} indisponível ({exc}).")
                if not use_gemini:
                    break
                print(f"Seguindo com o fallback {fallback}.")
        try:
            parsed, usage = classify_gemini(fallback, row.texto)
        except DailyLimitReached:
            print("Gemini: cota atingida; continua na próxima execução.")
            break
        except Exception as exc:  # fornecedor indisponível não derruba o pipeline
            warn(f"Fallback {fallback} indisponível ({exc}); seguindo só com o cache.")
            break
        _save(reuniao, fallback, papel, rodada, parsed, usage)
        n["gemini"] += 1
    print(f"Classificados agora: {n}")


def stability_sample(k: int, seed: int = 42) -> list[int]:
    com = pd.read_csv(INTERIM / "comunicados.csv", parse_dates=["data"])
    com = com[com.data >= MODEL_START]
    return com.sample(n=min(k, len(com)), random_state=seed).reuniao.tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alt", action="store_true", help="usa GROQ_MODEL_ALT")
    ap.add_argument("--stability", type=int, default=0, help="tamanho da amostra da rodada 1")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    fallback = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    if args.alt:
        # Sem fallback: a concordância entre modelos exige o mesmo modelo alternativo
        run(os.getenv("GROQ_MODEL_ALT", "qwen/qwen3.8-27b"), papel="alternativo", limit=args.limit)
    elif args.stability:
        run(
            os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            rodada=1,
            reunioes=stability_sample(args.stability),
            limit=args.limit,
        )  # sem fallback: estabilidade exige repetir o mesmo modelo
    else:
        run(os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), limit=args.limit, fallback=fallback)


if __name__ == "__main__":
    main()
