"""Serverless endpoint /api/chat na Vercel para a assistente virtual da LB Tec.

Porta a lógica de agenda, LLMs (Gemini / Claude / OpenAI com fallback simulado),
extração de [[PEDIDO_PRONTO:{...}]] e notificações (E-mail SMTP + Webhook) para
funcionar em sistema de arquivos somente-leitura na Vercel.
"""

from __future__ import annotations

import html as html_lib
import json
import os
import re
import smtplib
import time
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

import requests

DATA_DIR = Path(__file__).resolve().parent / "_data"
BAHIA_TZ = timezone(timedelta(hours=-3))

DIAS = ["seg", "ter", "qua", "qui", "sex", "sab", "dom"]
CACHE_TTL = 60
_CACHE: dict[str, tuple[float, dict]] = {}

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-5"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

_ORDER_RE = re.compile(r"\[\[\s*PEDIDO_PRONTO\s*:?\s*(\{.*?\})\s*\]\]", re.S)
# A página do chat mostra texto puro: tira o negrito em Markdown (**x** / __x__) que a IA às vezes usa.
_MARKDOWN_BOLD = re.compile(r"\*\*(.+?)\*\*|__(.+?)__", re.S)


def _sem_markdown(texto: str) -> str:
    return _MARKDOWN_BOLD.sub(lambda m: m.group(1) or m.group(2) or "", texto).replace("**", "")


_BAD_UNICODE_ESCAPE = re.compile(r"\\u[0-9a-fA-F]{0,3}(?![0-9a-fA-F])")
_GENERIC_NAMES = {
    "",
    "cliente",
    "nome",
    "nome do cliente",
    "seu nome",
    "-",
    "—",
    "n/a",
    "nao informado",
    "não informado",
}


class LLMError(RuntimeError):
    pass


def now_bahia() -> datetime:
    """Horário atual em Salvador-BA (UTC-3) como datetime ingênuo."""
    return datetime.now(BAHIA_TZ).replace(tzinfo=None)


def load_config() -> dict:
    return json.loads((DATA_DIR / "bot_config.json").read_text(encoding="utf-8"))


def load_system_prompt(config: dict) -> str:
    prompt_file = DATA_DIR / "prompt.md"
    if prompt_file.exists():
        return prompt_file.read_text(encoding="utf-8").strip()
    return str(config.get("system_prompt", ""))


# --- Agenda (somente leitura no disco; escrita vai para a planilha via AGENDA_URL) ---

def _minutes(hhmm: str) -> int:
    h, m = str(hhmm).strip().split(":")[:2]
    return int(h) * 60 + int(m)


def _hhmm(total: int) -> str:
    return f"{total // 60:02d}:{total % 60:02d}"


def _faixa(item) -> tuple[str, bool]:
    if isinstance(item, dict):
        return str(item.get("faixa", "")), bool(item.get("so_remoto"))
    return str(item), False


def has_remote_only(agenda_data: dict) -> bool:
    itens = [i for faixas in (agenda_data.get("semana") or {}).values() for i in faixas or []]
    itens += [i for e in agenda_data.get("excecoes") or [] for i in e.get("faixas") or []]
    return any(_faixa(i)[1] for i in itens)


def _day_ranges(agenda_data: dict, day: datetime) -> list:
    iso = day.strftime("%Y-%m-%d")
    for exc in agenda_data.get("excecoes") or []:
        if str(exc.get("data")) == iso:
            tipo = str(exc.get("tipo", "")).strip().lower()
            if tipo == "folga":
                return []
            if tipo == "especial":
                return list(exc.get("faixas") or [])
    return list((agenda_data.get("semana") or {}).get(DIAS[day.weekday()]) or [])


def _taken(agenda_data: dict, booked: Iterable[tuple[str, str]]) -> set[tuple[str, str]]:
    taken = {(str(o.get("data")), str(o.get("horario"))) for o in agenda_data.get("ocupados") or []}
    taken.update((str(d), str(h)) for d, h in booked)
    return taken


def free_slots(
    agenda_data: dict,
    now: datetime,
    booked: Iterable[tuple[str, str]] = (),
    dias: int | None = None,
    remoto: bool = False,
) -> dict[str, list[str]]:
    dur = int(agenda_data.get("duracao_min") or 60)
    limite = now + timedelta(hours=float(agenda_data.get("antecedencia_horas") or 0))
    total_dias = int(dias if dias is not None else agenda_data.get("dias_a_frente") or 30)
    taken = _taken(agenda_data, booked)

    result: dict[str, list[str]] = {}
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for offset in range(total_dias):
        day = start + timedelta(days=offset)
        iso = day.strftime("%Y-%m-%d")
        livres: list[str] = []
        for item in _day_ranges(agenda_data, day):
            faixa, so_remoto = _faixa(item)
            if so_remoto and not remoto:
                continue
            ini, fim = (p.strip() for p in faixa.split("-"))
            t = _minutes(ini)
            while t + dur <= _minutes(fim):
                hora = _hhmm(t)
                if day + timedelta(minutes=t) >= limite and (iso, hora) not in taken:
                    livres.append(hora)
                t += dur
        if livres:
            result[iso] = sorted(set(livres))
    return result


def is_slot_free(
    agenda_data: dict,
    data: str,
    horario: str,
    now: datetime,
    booked: Iterable[tuple[str, str]] = (),
    remoto: bool = False,
) -> bool:
    return horario in free_slots(agenda_data, now, booked, remoto=remoto).get(data, [])


def _label(iso: str) -> str:
    d = datetime.strptime(iso, "%Y-%m-%d")
    return f"{DIAS[d.weekday()]} {d.strftime('%d/%m')}"


def format_slots(slots: dict[str, list[str]], max_dias: int = 7) -> list[str]:
    return [f"{_label(iso)} ({iso}): {', '.join(horas)}" for iso, horas in list(slots.items())[:max_dias]]


_SEM_HORARIO = (
    "Não há horários livres nos próximos dias. Diga isso com naturalidade e ofereça anotar o "
    "contato para o responsável retornar."
)


def _lista(slots: dict[str, list[str]], max_dias: int) -> str:
    linhas = format_slots(slots, max_dias)
    return "\n".join(f"- {l}" for l in linhas) if linhas else _SEM_HORARIO


def slots_prompt_block(
    slots: dict[str, list[str]],
    now: datetime,
    max_dias: int = 7,
    slots_remoto: dict[str, list[str]] | None = None,
) -> str:
    hoje = f"{DIAS[now.weekday()]} {now.strftime('%d/%m/%Y %H:%M')}"
    if slots_remoto is None:
        listas = f"Horários livres:\n{_lista(slots, max_dias)}\n"
    else:
        listas = (
            "Horários livres para atendimento Presencial (trazer no local / domicílio):\n"
            f"{_lista(slots, max_dias)}\n\n"
            "Horários livres para atendimento Remoto (AnyDesk), que incluem também os da noite:\n"
            f"{_lista(slots_remoto, max_dias)}\n"
            "- Use a lista certa para a modalidade escolhida. Horário que só aparece na segunda lista "
            "serve apenas para atendimento a distância.\n"
        )
    return (
        "## Agenda real (atualizada automaticamente, REGRA INTERNA)\n"
        f"Agora: {hoje}.\n"
        f"{listas}\n"
        "- Se o cliente pedir um período (manhã, tarde, noite) ou um dia, responda listando os horários "
        "livres desse período. Nunca responda só \"entendi\".\n"
        "- Ofereça SOMENTE horários desta lista, 2 ou 3 opções por vez. Nunca invente horário.\n"
        '- Quando o cliente escolher, inclua no PEDIDO_PRONTO os campos "data" (a data entre '
        'parênteses, no formato AAAA-MM-DD, com o ano certo) e "horario" (HH:MM), copiados da lista.\n'
        "- No PEDIDO_PRONTO, escreva os acentos normalmente (ex.: Domicílio), sem códigos como \\u00ed."
    )


def agenda_prompt_block(
    agenda_data: dict, now: datetime, booked: Iterable[tuple[str, str]] = (), max_dias: int = 7
) -> str:
    booked = list(booked)
    presencial = free_slots(agenda_data, now, booked)
    if not has_remote_only(agenda_data):
        return slots_prompt_block(presencial, now, max_dias)
    return slots_prompt_block(presencial, now, max_dias, free_slots(agenda_data, now, booked, remoto=True))


def _agenda_url(config: dict) -> str:
    return os.getenv("AGENDA_URL", "").strip() or str(config.get("agenda_url") or "").strip()


def _fetch_remote(url: str, timeout: float = 10) -> dict:
    params = {"token": os.getenv("AGENDA_TOKEN", "").strip()}
    resp = requests.get(url, params=params, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}")
    data = resp.json()
    if not isinstance(data, dict) or "semana" not in data:
        raise RuntimeError("resposta inesperada da planilha")
    return data


def load_agenda(config: dict) -> dict | None:
    """Lê a planilha remota (cache 60s) ou cai para _data/disponibilidade.json somente-leitura."""
    url = _agenda_url(config)
    if url:
        cached = _CACHE.get(url)
        if cached and time.time() - cached[0] < CACHE_TTL:
            return dict(cached[1], _online=True)
        try:
            data = _fetch_remote(url)
            _CACHE[url] = (time.time(), data)
            return dict(data, _online=True)
        except Exception as exc:
            print(f"[agenda] planilha indisponivel, usando copia local: {exc}")
    local = DATA_DIR / "disponibilidade.json"
    if local.exists():
        try:
            return json.loads(local.read_text(encoding="utf-8"))
        except ValueError as exc:
            print(f"[agenda] disponibilidade.json invalido: {exc}")
    return None


def reserve_remote(url: str, pedido: dict, timeout: float = 15) -> tuple[bool, str]:
    body = {"token": os.getenv("AGENDA_TOKEN", "").strip(), "acao": "reservar", "pedido": pedido}
    try:
        resp = requests.post(url, json=body, timeout=timeout)
        data = resp.json() if resp.status_code == 200 else {}
    except Exception as exc:
        return False, f"erro: {exc}"
    if data.get("ok"):
        _CACHE.pop(url, None)
        return True, "ok"
    return False, str(data.get("motivo") or f"HTTP {resp.status_code}")


# --- Provedores de IA ---

# Um orçamento completo passa de 14 mensagens; com uma janela curta o bot "esquecia"
# as primeiras respostas (aparelho, problema) e perguntava de novo.
MAX_MENSAGENS = 60


def janela_conversa(messages: list[dict], limite: int = MAX_MENSAGENS) -> list[dict]:
    """Últimas `limite` mensagens, sempre começando por uma fala do cliente."""
    janela = list(messages[-limite:])
    while janela and janela[0].get("role") == "assistant":
        janela.pop(0)
    return janela


def call_gemini(system_prompt: str, messages: list[dict], api_key: str, timeout: float = 22) -> str:
    model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    contents = [
        {
            "role": "model" if m.get("role") == "assistant" else "user",
            "parts": [{"text": str(m.get("content", ""))}],
        }
        for m in janela_conversa(messages)
    ]
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.6, "maxOutputTokens": 1024},
    }
    resp = requests.post(url, params={"key": api_key}, json=payload, timeout=timeout)
    if resp.status_code != 200:
        raise LLMError(f"Gemini HTTP {resp.status_code}")
    data = resp.json()
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError) as exc:
        raise LLMError(f"Resposta inesperada do Gemini: {exc}") from exc
    text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    if not text:
        raise LLMError("Gemini devolveu resposta vazia")
    return text


def call_claude(system_prompt: str, messages: list[dict], api_key: str, timeout: float = 22) -> str:
    model = os.getenv("ANTHROPIC_MODEL", DEFAULT_CLAUDE_MODEL).strip() or DEFAULT_CLAUDE_MODEL
    payload = {
        "model": model,
        "max_tokens": 1024,
        "system": system_prompt,
        "messages": [
            {"role": "assistant" if m.get("role") == "assistant" else "user", "content": str(m.get("content", ""))}
            for m in janela_conversa(messages)
        ],
    }
    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json=payload,
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise LLMError(f"Claude HTTP {resp.status_code}")
    data = resp.json()
    try:
        return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text").strip()
    except (KeyError, TypeError) as exc:
        raise LLMError(f"Resposta inesperada do Claude: {exc}") from exc


def call_openai(system_prompt: str, messages: list[dict], api_key: str, timeout: float = 22) -> str:
    model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
    chat_msgs = [{"role": "system", "content": system_prompt}] + [
        {"role": "assistant" if m.get("role") == "assistant" else "user", "content": str(m.get("content", ""))}
        for m in janela_conversa(messages)
    ]
    resp = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "messages": chat_msgs, "temperature": 0.6, "max_tokens": 1024},
        timeout=timeout,
    )
    if resp.status_code != 200:
        raise LLMError(f"OpenAI HTTP {resp.status_code}")
    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError) as exc:
        raise LLMError(f"Resposta inesperada da OpenAI: {exc}") from exc


def _first_options(slots: dict[str, list[str]], limit: int) -> list[str]:
    out: list[str] = []
    for iso, horas in slots.items():
        d = datetime.strptime(iso, "%Y-%m-%d")
        for h in horas:
            out.append(f"{DIAS[d.weekday()]} {d.strftime('%d/%m')} às {h}")
            if len(out) >= limit:
                return out
    return out


def _nearest_options(slots: dict[str, list[str]], iso: str, hora: str, limit: int) -> list[str]:
    alvo = datetime.strptime(f"{iso} {hora}", "%Y-%m-%d %H:%M")

    def distancia(item: tuple[str, str]) -> tuple[int, int]:
        quando = datetime.strptime(f"{item[0]} {item[1]}", "%Y-%m-%d %H:%M")
        dias = abs((quando.date() - alvo.date()).days)
        minutos = abs((quando.hour * 60 + quando.minute) - (alvo.hour * 60 + alvo.minute))
        return dias, minutos

    try:
        todos = [(d, h) for d, horas in slots.items() for h in horas]
        escolhidos = sorted(sorted(todos, key=distancia)[:limit])
    except ValueError:
        return _first_options(slots, limit)
    return [
        f"{DIAS[datetime.strptime(d, '%Y-%m-%d').weekday()]} {datetime.strptime(d, '%Y-%m-%d').strftime('%d/%m')} às {h}"
        for d, h in escolhidos
    ]


def simulated_reply(config: dict, messages: list[dict], slots: dict[str, list[str]] | None = None) -> str:
    last = str(messages[-1].get("content", "") if messages else "").lower()
    for rule in config.get("fallback_replies") or []:
        if any(w in last for w in rule.get("keywords", [])):
            return str(rule.get("reply", ""))
    nome = config.get("nome", "LB Tec")
    telefone = config.get("telefone") or "nosso WhatsApp"
    if any(w in last for w in ("agend", "horár", "horar", "marc")):
        opcoes = _first_options(slots or {}, 3)
        if opcoes:
            return (
                f"Com certeza! Os próximos horários livres são: {', '.join(opcoes)}. "
                "Qual fica melhor pra você e qual seu nome para eu confirmar?"
            )
        return (
            "Atendemos de segunda a sábado: 13h às 18h (no local, domicílio ou remoto) e "
            "19h às 22h (somente remoto via AnyDesk). Qual dia e horário prefere?"
        )
    if any(w in last for w in ("endereç", "enderec", "onde", "local")):
        return (
            "Atendemos em Salvador-BA (entrega no local com endereço informado após o orçamento, "
            f"domicílio/busca ou remoto via AnyDesk). Também falamos pelo {telefone}. Qual serviço você precisa?"
        )
    return (
        f"Olá! Sou o atendente da {nome}. Posso ajudar com formatação, limpeza, upgrade de PC "
        "ou criação de sites. O que está acontecendo com seu computador?"
    )


def generate_reply(config: dict, messages: list[dict], requested_provider: str = "auto") -> tuple[str, str]:
    system_prompt = load_system_prompt(config)
    now = now_bahia()
    agenda_data = load_agenda(config)
    slots: dict[str, list[str]] | None = None
    if agenda_data is not None:
        slots = free_slots(agenda_data, now)
        system_prompt = f"{system_prompt}\n\n{agenda_prompt_block(agenda_data, now)}"

    keys = {
        "gemini": os.getenv("GEMINI_API_KEY", "").strip(),
        "claude": os.getenv("ANTHROPIC_API_KEY", "").strip(),
        "openai": os.getenv("OPENAI_API_KEY", "").strip(),
    }
    callers = {"gemini": call_gemini, "claude": call_claude, "openai": call_openai}
    order = [requested_provider] if requested_provider in callers else ["gemini", "claude", "openai"]

    errors: list[str] = []
    for name in order:
        key = keys.get(name, "")
        if not key:
            continue
        try:
            reply = callers[name](system_prompt, messages, key)
            return reply, name
        except (LLMError, requests.RequestException) as exc:
            print(f"[chat] erro no provedor {name}: {exc}")
            errors.append(name)

    reason = "simulado (sem chave)" if not errors else f"simulado (fallback: {errors[0]})"
    return simulated_reply(config, messages, slots), reason


# --- Extração de pedido e notificações ---

def _data_amigavel(iso: str) -> str:
    try:
        d = datetime.strptime(str(iso), "%Y-%m-%d")
    except ValueError:
        return str(iso)
    return f"{DIAS[d.weekday()]} {d.strftime('%d/%m')}"


def _parse_order_json(raw: str) -> dict:
    for text in (raw, _BAD_UNICODE_ESCAPE.sub("", raw)):
        try:
            data = json.loads(text)
        except ValueError:
            continue
        return data if isinstance(data, dict) else {"resumo": raw}
    return {"resumo": raw}


def _fix_year(iso: str, now: datetime) -> str:
    try:
        d = datetime.strptime(iso, "%Y-%m-%d").date()
    except ValueError:
        return iso
    hoje = now.date()
    if d >= hoje:
        return iso
    for ano in (hoje.year, hoje.year + 1):
        try:
            cand = d.replace(year=ano)
        except ValueError:
            continue
        if cand >= hoje:
            return cand.isoformat()
    return iso


def _is_remote(order: dict) -> bool:
    mod = str(order.get("modalidade", "")).lower()
    return "remot" in mod or "anydesk" in mod


def _slot_taken_reply(order: dict, slots: dict[str, list[str]]) -> str:
    d = datetime.strptime(str(order["data"]), "%Y-%m-%d")
    quando = f"{d.strftime('%d/%m')} às {order['horario']}"
    opcoes = _nearest_options(slots, str(order["data"]), str(order["horario"]), 3)
    if opcoes:
        return (
            f"Poxa, o horário de {quando} acabou de ser preenchido. Ainda tenho livre: "
            f"{', '.join(opcoes)}. Qual fica melhor pra você?"
        )
    return (
        f"Poxa, o horário de {quando} acabou de ser preenchido e não tenho outro livre nos próximos dias. "
        "Posso anotar seu contato para o responsável te chamar?"
    )


def extract_and_save_order(
    reply: str, config: dict, now: datetime | None = None
) -> tuple[str, dict | None, str]:
    match = _ORDER_RE.search(reply)
    if not match:
        return _sem_markdown(reply), None, ""

    clean_reply = _sem_markdown(_ORDER_RE.sub("", reply)).strip()
    order = _parse_order_json(match.group(1).strip())

    now = now or now_bahia()
    order["criado_em"] = now.strftime("%Y-%m-%d %H:%M")
    order["loja"] = config.get("nome", "LB Tec")

    if str(order.get("cliente", "")).strip().lower() in _GENERIC_NAMES:
        return "Pra eu confirmar tudo certinho, qual é o seu nome?", None, ""

    if order.get("data") and order.get("horario"):
        order["data"], order["horario"] = _fix_year(str(order["data"]), now), str(order["horario"])
        remoto = _is_remote(order)
        agenda_data = load_agenda(config)
        if agenda_data is not None:
            if not is_slot_free(agenda_data, order["data"], order["horario"], now, remoto=remoto):
                slots = free_slots(agenda_data, now, remoto=remoto)
                return _slot_taken_reply(order, slots), None, ""
            url = _agenda_url(config)
            if url:
                ok, motivo = reserve_remote(url, order)
                if not ok and motivo == "ocupado":
                    _CACHE.pop(url, None)
                    slots = free_slots(agenda_data, now, [(order["data"], order["horario"])], remoto=remoto)
                    return _slot_taken_reply(order, slots), None, ""
                order["planilha"] = "sincronizado" if ok else f"pendente ({motivo})"

    phone = re.sub(r"\D", "", str(config.get("whatsapp_destino") or ""))
    wa_url = ""
    if phone:
        msg = (
            f"Olá! Vim pelo atendimento da {order['loja']}.\n"
            f"Nome: {order.get('cliente', '-')}\n"
            f"Serviço: {order.get('servico', '-')}\n"
            f"Modalidade: {order.get('modalidade', '-')}\n"
            + (f"Data: {_data_amigavel(order['data'])} às {order['horario']}\n" if order.get("data") else "")
            + (f"E-mail: {order['email']}\n" if order.get("email") else "")
            + f"Detalhes: {order.get('resumo', '-')}"
        )
        wa_url = f"https://wa.me/{phone}?text={quote(msg)}"
    return clean_reply, order, wa_url


def _client_whatsapp_link(order: dict) -> str:
    digits = re.sub(r"\D", "", str(order.get("contato") or ""))
    if len(digits) < 10:
        return ""
    if not digits.startswith("55"):
        digits = f"55{digits}"
    msg = (
        f"Olá {order.get('cliente', '')}! Recebi seu pedido de orçamento na "
        f"{order.get('loja', 'nossa equipe')} ({order.get('servico', '')}). "
        "Vou te passar os detalhes agora!"
    )
    return f"https://wa.me/{digits}?text={quote(msg)}"


def send_email_notification(order: dict, config: dict) -> str:
    host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip() or "smtp.gmail.com"
    port = int(os.getenv("SMTP_PORT", "587") or 587)
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASS", "").strip()
    to_addr = (
        str(config.get("email_destino") or "").strip()
        or os.getenv("NOTIFY_EMAIL_TO", "").strip()
        or user
    )
    if not user or not password or not to_addr:
        return "ignorado (SMTP não configurado)"

    loja = str(order.get("loja") or "LB Tec")
    cliente = str(order.get("cliente") or "Cliente")
    servico = str(order.get("servico") or "Orçamento")
    modalidade = str(order.get("modalidade") or "—")
    contato = str(order.get("contato") or "—")
    resumo = str(order.get("resumo") or "—")
    criado = str(order.get("criado_em") or "")
    wa_client = _client_whatsapp_link(order)

    msg = EmailMessage()
    msg["Subject"] = f"[Orçamento {loja}] {cliente} — {servico}"
    msg["From"] = user
    msg["To"] = to_addr

    text_body = (
        f"Novo pedido de orçamento recebido ({criado})\n\n"
        f"Loja: {loja}\n"
        f"Cliente: {cliente}\n"
        f"Serviço: {servico}\n"
        f"Modalidade: {modalidade}\n"
        f"Contato: {contato}\n"
        f"Resumo: {resumo}\n"
    )
    if order.get("data"):
        text_body += f"Data: {_data_amigavel(order['data'])} às {order.get('horario', '')}\n"
    if order.get("email"):
        text_body += f"E-mail: {order['email']}\n"
    if wa_client:
        text_body += f"\nChamar cliente no WhatsApp: {wa_client}\n"
    msg.set_content(text_body)

    e_loja = html_lib.escape(loja)
    e_criado = html_lib.escape(criado)
    e_cliente = html_lib.escape(cliente)
    e_servico = html_lib.escape(servico)
    e_modalidade = html_lib.escape(modalidade)
    e_contato = html_lib.escape(contato)
    e_resumo = html_lib.escape(resumo)
    e_wa = html_lib.escape(wa_client, quote=True)

    wa_btn = (
        f'<p style="margin-top:18px"><a href="{e_wa}" style="background:#16a34a;color:#fff;'
        f'padding:10px 16px;border-radius:8px;text-decoration:none;font-weight:bold">'
        f"Responder cliente no WhatsApp</a></p>"
        if wa_client
        else ""
    )
    html_body = f"""<html><body style="font-family:system-ui,sans-serif;color:#0f172a;line-height:1.5">
      <h2 style="margin-bottom:4px">Novo orçamento — {e_loja}</h2>
      <p style="color:#64748b;margin-top:0">{e_criado}</p>
      <table style="border-collapse:collapse;width:100%;max-width:560px">
        <tr><td style="padding:6px 10px;border:1px solid #e2e8f0"><strong>Cliente</strong></td><td style="padding:6px 10px;border:1px solid #e2e8f0">{e_cliente}</td></tr>
        <tr><td style="padding:6px 10px;border:1px solid #e2e8f0"><strong>Serviço</strong></td><td style="padding:6px 10px;border:1px solid #e2e8f0">{e_servico}</td></tr>
        <tr><td style="padding:6px 10px;border:1px solid #e2e8f0"><strong>Modalidade</strong></td><td style="padding:6px 10px;border:1px solid #e2e8f0">{e_modalidade}</td></tr>
        <tr><td style="padding:6px 10px;border:1px solid #e2e8f0"><strong>Contato</strong></td><td style="padding:6px 10px;border:1px solid #e2e8f0">{e_contato}</td></tr>
        <tr><td style="padding:6px 10px;border:1px solid #e2e8f0"><strong>Resumo</strong></td><td style="padding:6px 10px;border:1px solid #e2e8f0">{e_resumo}</td></tr>
      </table>
      {wa_btn}
    </body></html>"""
    msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP(host, port, timeout=12) as smtp:
        smtp.ehlo()
        smtp.starttls()
        smtp.login(user, password)
        smtp.send_message(msg)
    return "enviado"


def send_webhook_notification(order: dict, config: dict, timeout: float = 10) -> str:
    url = str(config.get("webhook_url") or "").strip() or os.getenv("NOTIFY_WEBHOOK_URL", "").strip()
    if not url:
        return "ignorado (webhook não configurado)"
    payload = dict(order)
    payload["whatsapp_cliente_url"] = _client_whatsapp_link(order)
    resp = requests.post(url, json=payload, timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"HTTP {resp.status_code}")
    return f"enviado (HTTP {resp.status_code})"


def dispatch_order_notifications(order: dict, config: dict) -> dict[str, str]:
    status: dict[str, str] = {}
    for channel, fn in (("email", send_email_notification), ("webhook", send_webhook_notification)):
        try:
            status[channel] = fn(order, config)
        except Exception as exc:
            status[channel] = f"erro: {exc}"
    return status


# --- HTTP Handler Vercel ---

class handler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        ai_ok = any(
            bool(os.getenv(k, "").strip())
            for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY")
        )
        agenda_ok = bool(os.getenv("AGENDA_URL", "").strip())
        smtp_ok = bool(os.getenv("SMTP_USER", "").strip() and os.getenv("SMTP_PASS", "").strip())
        self._send_json(
            200,
            {
                "ok": True,
                "service": "lb-tec-chat",
                "ai_configured": ai_ok,
                "agenda_configured": agenda_ok,
                "smtp_configured": smtp_ok,
            },
        )

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": "JSON inválido"})
            return

        if not isinstance(body, dict):
            self._send_json(400, {"error": "Payload inválido"})
            return

        try:
            config = load_config()
            messages = list(body.get("messages") or [])
            requested_provider = str(body.get("provider") or "auto")
            reply, used = generate_reply(config, messages, requested_provider)
            clean_reply, saved_order, wa_url = extract_and_save_order(reply, config)
            notif_status = dispatch_order_notifications(saved_order, config) if saved_order else {}
            self._send_json(
                200,
                {
                    "reply": clean_reply,
                    "provider_used": used,
                    "order_saved": bool(saved_order),
                    "whatsapp_url": wa_url,
                    "notifications": notif_status,
                },
            )
        except Exception as exc:
            print(f"[chat] erro inesperado: {type(exc).__name__}: {exc}")
            self._send_json(500, {"error": "Erro interno ao processar atendimento"})
