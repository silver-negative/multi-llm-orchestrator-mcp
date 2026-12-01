"""run_pace.py — PACE: дешёвая прокси-оценка системы по набору eval/gaia.jsonl.

Методология (Y. Song et al., "PACE: A Proxy for Agentic Capability Evaluation",
arXiv:2607.02032): агентные бенчмарки (GAIA и т.п.) дороги, но их результат можно
ПРЕДСКАЗАТЬ по компактному набору дешёвых неагентных инстансов. PACE подбирает такие
инстансы и подгоняет линейную регрессию f(x) = wᵀx, где x — вектор оценок системы по
отобранным инстансам, а f(x) — предсказанная оценка на целевом агентном бенчмарке.

benchmarks/gaia/gaia.jsonl — готовый PACE-Bench для таргета GAIA (C = 100 прокси-инстансов):
каждая строка содержит input, эталон answer, метрику исходного бенчмарка ("metric")
и подогнанный регрессионный вес ("weight"). Это stage 2 статьи: остаётся прогнать
систему по инстансам и свести оценки весами.

Прогноз:    y_hat = Σ w_i·x_i            (цель A: абсолютная оценка на GAIA)
Сравнение:  sign(y_hat_P − y_hat_S)      (цель B: какая система сильнее на GAIA)

Шкала: x_i ∈ [0,1] — оценка ответа по метрике строки. Метрики:
  exact_match                 — точное совпадение с эталоном (MC: буква варианта);
  accuracy                    — BFCL: структурное совпадение вызовов функций;
  rouge_l                     — ROUGE-L F(β=1.2) к эталону;
  llm_correct                 — штатная метрика PlanBench: судья проверяет корректность
                                ответа (итогового состояния / плана). Это метрика самого
                                бенчмарка, НЕ наша LLM-as-a-Judge оценка (см. run_eval.py);
  inst_level_*/prompt_level_* — IFEval: соблюдение инструкций промпта (чекеры strict/loose;
                                реализация по мотивам официальных чекеров IFEval);
  pass@1, debug_accuracy      — не поддерживаются (нужны тесты/песочница): строка
                                пропускается ДО прогона системы — токены не тратим.

Строки с изображениями (visualpuzzles/visualwebbench) оцениваются, только если файлы
лежат в eval/ по путям строки: singular получает их мультимодальным запросом, пайплайн
работает только с текстом. Если файлов нет — строка пропускается с пометкой.

Непокрытые строки (пропуски/сбои) не входят в y_hat, но дают интервал допустимого ŷ:
x_i ∈ [0,1] ⇒ вклад строки w_i·x_i ∈ [min(0,w_i), max(0,w_i)]. Покрытие (доля |w|)
обязательно печатается — иначе предсказание нельзя трактовать.

Управление: EVAL_RUNS (прогоны каждой строки), PACE_SYSTEMS (pipeline,singular),
PACE_IDS (только выбранные instance_id), PACE_LIMIT (первые N строк).
"""
import asyncio
import os, json, shutil, re, base64, sys
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langchain_core.callbacks import get_usage_metadata_callback
from orchestrator import TaskState, create_app
from orchestrator.config import (get_planner_llm, get_executor_llm,
                                 get_subtask_reviewer_llm, get_reviewer_llm)
from orchestrator.routing import ainvoke_with_retry
from ..llm_as_a_judge.judge import judge_llm

load_dotenv()

# Количество прогонов каждой строки (усреднение x_i по прогонам). Управляется EVAL_RUNS.
RUNS = int(os.getenv("EVAL_RUNS", "1"))
# Дешёвый смоук: PACE_LIMIT=N — только первые N строк; PACE_IDS=a,b,c — по instance_id.
PACE_LIMIT = int(os.getenv("PACE_LIMIT", "0"))
PACE_IDS = {s.strip() for s in os.getenv("PACE_IDS", "").split(",") if s.strip()}
# Какие системы тестируем (по умолчанию обе, для цели B).
SYSTEMS = [s.strip() for s in os.getenv("PACE_SYSTEMS", "pipeline,singular").split(",") if s.strip()]

# Пути. Базовая директория — папка этого модуля (benchmarks/gaia: здесь gaia.jsonl,
# images/, pace_runs/); EVAL_DIR можно переопределить (используется в тестах).
EVAL_DIR = Path(os.getenv("EVAL_DIR", Path(__file__).resolve().parent))
GAIA_FILE = EVAL_DIR / "gaia.jsonl"
RUNS_DIR = EVAL_DIR / "pace_runs"

# Метрики, которые умеем считать. Остальные (pass@1, debug_accuracy) требуют
# инфраструктуры (запуск кода/тестов) — такие строки пропускаются без прогона.
SUPPORTED_METRICS = {
    "exact_match", "accuracy", "rouge_l", "llm_correct",
    "inst_level_loose_acc", "inst_level_strict_acc",
    "prompt_level_loose_acc", "prompt_level_strict_acc",
}


# ============================ Утилиты ============================

def model_params(llm, fallback_model=None, temperature=None):
    """Параметры модели для params.json (без каких-либо ключей доступа)."""
    return {
        "model": getattr(llm, "model_name", None) or fallback_model,
        "temperature": getattr(llm, "temperature", temperature),
    }

def make_run_dir():
    """Новая папка прогона eval/pace_runs/<timestamp>."""
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_id, run_dir

def usage_from_cb(cb):
    """usage_metadata колбэка -> {модель: {input, output, cache_read}}."""
    result = {}
    if cb is not None:
        for model, usage in cb.usage_metadata.items():
            inp = usage.get("input_tokens", 0)
            out = usage.get("output_tokens", 0)
            cache = (usage.get("input_token_details") or {}).get("cache_read", 0)
            result[model] = {"input": inp, "output": out, "cache_read": cache}
    return result

def merge_usage(*dicts):
    """Суммирование usage нескольких вызовов (прогон системы + судья)."""
    total = {}
    for d in dicts:
        for model, u in (d or {}).items():
            t = total.setdefault(model, {"input": 0, "output": 0, "cache_read": 0})
            t["input"] += u.get("input", 0)
            t["output"] += u.get("output", 0)
            t["cache_read"] += u.get("cache_read", 0)
    return total


# ============================ Скоринг: общее ============================

def normalize_text(s):
    """Нормализация для сравнения ответов: регистр, пунктуация, артикли, пробелы."""
    s = (s or "").lower().strip()
    s = re.sub(r"^(ответ|answer)\s*[:\-]\s*", "", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()

def extract_option_letter(response):
    """Буква варианта из ответа: «B», «Ответ: b», «(B)», «вариант B»."""
    m = re.findall(r"(?i)(?:ответ|answer|вариант|option)\s*[:\-]?\s*\(?([a-d])\)?", response or "")
    if m:
        return m[-1].lower()
    m = re.search(r"\(([a-d])\)", response or "", re.I)
    if m:
        return m.group(1).lower()
    letters = re.findall(r"\b([a-d])\b", response or "", re.I)
    if letters and len(set(l.lower() for l in letters)) == 1 and len(response) <= 40:
        return letters[0].lower()
    return None

def parse_options(input_text):
    """Варианты MC из текста: строки «a. ...»/«A) ...» или голые короткие строки в конце."""
    opts = {}
    for m in re.finditer(r"(?im)^\s*([a-d])[.)]\s*(.+?)\s*$", input_text or ""):
        opts.setdefault(m.group(1).lower(), m.group(2))
    if not opts:
        lines = [l.strip() for l in (input_text or "").strip().splitlines() if l.strip()]
        tail = [l for l in lines if len(l) <= 60][-8:]
        for i, line in enumerate(tail[:4]):
            opts.setdefault("abcd"[i], line)
    return opts


# ============================ Скоринг: метрики ============================

def score_exact_match(row, response):
    """exact_match: нормализованное совпадение, буква варианта или текст опции."""
    ans = row.get("answer")
    if ans is None:
        return None, "нет эталона", {}
    target = str(ans).strip()
    if normalize_text(response) == normalize_text(target):
        return 1.0, None, {}
    letter = extract_option_letter(response)
    if letter is None:
        opts = parse_options(row.get("input") or "")
        for k, v in opts.items():
            if v and normalize_text(response) == normalize_text(v):
                letter = k
                break
    if letter is not None and letter == target.lower():
        return 1.0, None, {}
    return 0.0, None, {}


def _json_candidates(text):
    """Все сбалансированные JSON-объекты/массивы в тексте (в т.ч. внутри прозы)."""
    cands = []
    for m in re.finditer(r"[\[{]", text or ""):
        start, depth, in_str, esc = m.start(), 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
                if depth == 0:
                    cands.append(text[start:i + 1])
                    break
    return cands

def _normalize_calls(obj):
    """Разные формы вызова функции -> [(имя, {аргумент: значение})]."""
    calls = []
    if isinstance(obj, dict):
        if "name" in obj and ("arguments" in obj or "parameters" in obj):
            args = obj.get("arguments", obj.get("parameters"))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            calls.append((str(obj["name"]), args if isinstance(args, dict) else {}))
        elif isinstance(obj.get("function"), dict):
            calls.extend(_normalize_calls(obj["function"]))
        else:
            for k, v in obj.items():
                if isinstance(v, dict):
                    calls.append((str(k), v))
    elif isinstance(obj, list):
        for item in obj:
            calls.extend(_normalize_calls(item))
    return calls

def _equal_norm(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) < 1e-9
    return str(a).strip() == str(b).strip()

def _values_match(gold, got):
    """Сравнение значений аргументов BFCL. None/"" в эталоне — джокер («значение не
    задано в запросе» — подходит любое); список без джокеров — либо точное значение
    (в т.ч. списочное), либо перечень допустимых значений."""
    if gold is None or gold == "":
        return True
    if isinstance(gold, list):
        if any(v is None or v == "" for v in gold):
            return True  # в эталоне есть джокер — аргумент не задан в запросе
        got_list = got if isinstance(got, list) else [got]
        if len(gold) == len(got_list) and all(_equal_norm(g, x) for g, x in zip(gold, got_list)):
            return True
        return any(_equal_norm(g, got) for g in gold)  # допустимые альтернативы (скаляр)
    got_list = got if isinstance(got, list) else [got]
    return len(got_list) == 1 and _equal_norm(gold, got_list[0])

def _call_match(gold_call, got_call):
    if gold_call[0] != got_call[0]:
        return False
    gargs, xargs = gold_call[1], got_call[1]
    for k, gv in gargs.items():
        wildcard = gv is None or gv == "" or (isinstance(gv, list) and any(v is None or v == "" for v in gv))
        if k not in xargs:
            if not wildcard:
                return False
        elif not _values_match(gv, xargs[k]):
            return False
    return all(k in gargs for k in xargs)  # лишние аргументы — несовпадение

def score_bfcl_accuracy(row, response):
    """accuracy (BFCL): мультимножество вызовов функций должно совпасть с эталоном."""
    ans = row.get("answer")
    if ans is None:
        return None, "нет эталона", {}
    gold_obj = json.loads(ans) if isinstance(ans, str) else ans
    gold_calls = _normalize_calls(gold_obj)
    got_calls = []
    for cand in _json_candidates(response):
        try:
            got_calls.extend(_normalize_calls(json.loads(cand)))
        except Exception:
            continue
    if not got_calls:
        return 0.0, "JSON-вызовы функций не найдены в ответе", {}
    used = set()
    for g in gold_calls:
        found = None
        for i, x in enumerate(got_calls):
            if i not in used and _call_match(g, x):
                found = i
                break
        if found is None:
            return 0.0, None, {}
        used.add(found)
    return 1.0, None, {}


def _lcs_len(a, b):
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        cur = [0]
        for j, tok_b in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if tok_a == tok_b else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]

def score_rouge_l(row, response):
    """rouge_l: ROUGE-L F(β=1.2) по токенам \\w+ (как в ROUGE/lm-eval)."""
    ans = row.get("answer")
    if ans is None:
        return None, "нет эталона", {}
    ref = re.findall(r"\w+", str(ans).lower())
    hyp = re.findall(r"\w+", (response or "").lower())
    if not ref or not hyp:
        return 0.0, None, {}
    lcs = _lcs_len(ref, hyp)
    p, r = lcs / len(hyp), lcs / len(ref)
    if p + r == 0:
        return 0.0, None, {}
    beta2 = 1.2 ** 2
    return (1 + beta2) * p * r / (beta2 * p + r), None, {}


# --- IFEval: чекеры соблюдения инструкций (по мотивам официальных чекеров IFEval) ---

END_WITH_RE = re.compile(
    r"(?i)(?:the very end of your response should read|end (?:of )?your response with"
    r"|finish your response with)\s*[\"“]([^\"”]+)[\"”]")
REPEAT_FIRST_RE = re.compile(r"(?i)first repeat the (?:prompt|request)")
POSTSCRIPT_RE = re.compile(r"(?i)add a postscript starting with\s*P\.?\s*S\.?")
INSTRUCTION_MARKERS = ("repeat the prompt", "repeat the request", "do not say",
                       "no other words", "answer the request", "the request you need",
                       "should follow")

def parse_ifeval(input_text):
    """Инструкции промпта IFEval -> [(тип, параметр)]. Нераспознанные инструкции
    (например, «rewrite for a casual audience» — не проверяемы программно) в счёт не идут."""
    checkers = []
    m = END_WITH_RE.search(input_text or "")
    if m:
        checkers.append(("end_with", m.group(1).strip()))
    if POSTSCRIPT_RE.search(input_text or ""):
        checkers.append(("postscript", None))
    if REPEAT_FIRST_RE.search(input_text or ""):
        request = "\n".join(l for l in (input_text or "").splitlines()
                            if l.strip() and not any(k in l.lower() for k in INSTRUCTION_MARKERS))
        checkers.append(("repeat_first", request.strip()))
    return checkers

def _check_instruction(kind, param, response, strict):
    resp = response or ""
    if kind == "end_with":
        if strict:
            return resp.rstrip().endswith(param)
        norm = lambda s: re.sub(r"[^\w\s]", " ", s.lower())
        return norm(resp.rstrip()).rstrip().endswith(norm(param).rstrip())
    if kind == "postscript":
        lines = [l for l in resp.splitlines() if l.strip()]
        if not lines:
            return False
        if strict:
            return lines[-1].strip().startswith("P.S.")
        return re.match(r"(?i)^\s*p\.?\s*s\.?", lines[-1]) is not None
    if kind == "repeat_first":
        if strict:
            return resp.lstrip().startswith(param)
        norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()
        return norm(resp.lstrip()).startswith(norm(param))
    return False

def score_ifeval(row, response):
    """inst_level_*: доля выполненных инструкций; prompt_level_*: все ли выполнены."""
    checkers = parse_ifeval(row.get("input") or "")
    if not checkers:
        return None, "инструкции не распознаны", {}
    strict_pass = sum(1 for c in checkers if _check_instruction(c[0], c[1], response, True))
    loose_pass = sum(1 for c in checkers if _check_instruction(c[0], c[1], response, False))
    n = len(checkers)
    metric = row["metric"]
    if metric == "inst_level_strict_acc":
        return strict_pass / n, None, {}
    if metric == "inst_level_loose_acc":
        return loose_pass / n, None, {}
    if metric == "prompt_level_strict_acc":
        return (1.0 if strict_pass == n else 0.0), None, {}
    return (1.0 if loose_pass == n else 0.0), None, {}


# --- llm_correct (PlanBench): судья бенчмарка проверяет корректность ответа ---

class PlanVerdict(BaseModel):
    correct: bool = Field(description="Корректен ли ответ модели: true | false")
    rationale: str = Field(description="Краткое обоснование (по-русски)")

VERIFY_SYSTEM = (
    "Ты проверяешь ответ модели на задачу PlanBench (Blocksworld).\n"
    "Тебе даны: условие задачи (с few-shot примером), эталонный ответ и ответ модели.\n"
    "Определи, корректен ли ответ модели:\n"
    "- если модель должна описать ИТОГОВОЕ СОСТОЯНИЕ после выполнения действий — "
    "мысленно выполни действия из условия и проверь состояние в ответе;\n"
    "- если модель должна составить ПЛАН — проверь, что план выполним по правилам "
    "условия и приводит к цели.\n"
    "Имена блоков в эталоне могут отличаться от имён в условии (буквы вместо цветов) — "
    "сопоставляй блоки структурно, по ролям в состоянии.\n"
    "Ответь строго полями correct и rationale.")

async def verify_llm_correct(row, response):
    """Штатная метрика PlanBench llm_correct: судья-верификатор (одна LLM, structured)."""
    gold = json.dumps(row.get("answer"), ensure_ascii=False)
    messages = [
        HumanMessage(f"ЗАДАНИЕ:\n{row.get('input') or ''}\n\nЭТАЛОННЫЙ ОТВЕТ:\n{gold}"
                     f"\n\nОТВЕТ МОДЕЛИ:\n{response or '(пусто)'}"),
    ]
    with get_usage_metadata_callback() as cb:
        verdict = await ainvoke_with_retry(
            judge_llm, messages, schema=PlanVerdict, description="проверка llm_correct")
    return (1.0 if verdict.correct else 0.0), None, usage_from_cb(cb)


async def score_row(row, response):
    """(оценка x_i, причина пропуска, usage судьи) по метрике строки."""
    metric = row["metric"]
    if metric == "exact_match":
        return score_exact_match(row, response)
    if metric == "accuracy":
        return score_bfcl_accuracy(row, response)
    if metric == "rouge_l":
        return score_rouge_l(row, response)
    if metric == "llm_correct":
        return await verify_llm_correct(row, response)
    return score_ifeval(row, response)


# ============================ Прогон систем ============================

def row_skip_reason(row, system):
    """Нужно ли пропустить строку для этой системы ДО прогона (экономим токены)."""
    if not (row.get("input") or "").strip():
        return f"нет текста задания (content_status: {row.get('content_status')})"
    if row["metric"] not in SUPPORTED_METRICS:
        return f"метрика {row['metric']} требует инфраструктуры (тесты/песочница)"
    images = [EVAL_DIR / p for p in row.get("images") or []]
    if images:
        missing = [str(p) for p in images if not p.exists()]
        if missing:
            return f"нет изображений: {', '.join(missing)}"
        if system == "pipeline":
            return "изображения: пайплайн работает только с текстом"
    return None

def build_singular_message(row):
    """Запрос для одной LLM: текст; если изображения на диске — мультимодальный запрос."""
    text = row["input"]
    images = [EVAL_DIR / p for p in row.get("images") or []]
    if not images or not all(p.exists() for p in images):
        return text
    parts = [{"type": "text", "text": text}]
    for p in images:
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(p.read_bytes()).decode()
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    return [HumanMessage(content=parts)]

async def run_pipeline(app, task):
    """Пайплайн (planner→executor→reviewer). -> (ответ, usage, ошибка)."""
    initial_state: TaskState = {
        "original_task": task,
        "plan": [],
        "depends_on": [],
        "results": [],
        "subtask_reviews": [],
        "subtask_statuses": [],
        "feedback": None,
        "final_answer": None,
        "revision_count": 0,
    }
    cb = None
    response = ""
    error = None
    try:
        with get_usage_metadata_callback() as cb:
            result = await app.ainvoke(initial_state)
        if result.get("final_answer"):
            response = result["final_answer"]
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        print(f"[pipeline] ошибка: {error}")
    return response, usage_from_cb(cb), error

async def run_singular(llm, row):
    """Одна LLM одним запросом. -> (ответ, usage, ошибка)."""
    cb = None
    response = ""
    error = None
    try:
        with get_usage_metadata_callback() as cb:
            result = await llm.ainvoke(build_singular_message(row))
        if result:
            response = result.content
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        print(f"[singular] ошибка: {error}")
    return response, usage_from_cb(cb), error


# ============================ Агрегация (методология PACE) ============================

def aggregate(row_scores):
    """y_hat = Σ w_i·x_i по оценённым строкам; интервал — по непокрытым (x_i ∈ [0,1]).

    row_scores: [(weight, x или None)]. Покрытие — доля Σ|w| оценённых строк.
    """
    y, lo, hi = 0.0, 0.0, 0.0
    w_scored, w_total = 0.0, 0.0
    for w, x in row_scores:
        w_total += abs(w)
        if x is not None:
            y += w * x
            w_scored += abs(w)
        else:
            lo += min(0.0, w)
            hi += max(0.0, w)
    return {
        "y_hat": round(y, 6),
        "y_interval": [round(y + lo, 6), round(y + hi, 6)],
        "weight_coverage": round(w_scored / w_total, 6) if w_total else 0.0,
    }


# ============================ main ============================

async def main(app=None, singular_llm=None):
    # Системы можно передать снаружи (run_tests.py); иначе собираем сами (прямой запуск).
    if app is None:
        app = create_app()
    if singular_llm is None:
        singular_llm = ChatOpenAI(
            model=os.environ["PLANNER_MODEL"],
            api_key=os.getenv("PLANNER_API_KEY", os.environ["API_KEY"]),
            base_url=os.getenv("PLANNER_BASE_URL", os.environ["BASE_URL"]),
            temperature=0.3,
            timeout=600,
            max_retries=0,
        )
    rows = [json.loads(l) for l in open(GAIA_FILE, encoding="utf-8") if l.strip()]
    if PACE_IDS:
        rows = [r for r in rows if r["instance_id"] in PACE_IDS]
    if PACE_LIMIT > 0:
        rows = rows[:PACE_LIMIT]
    if not rows:
        print("Нет строк для прогона (фильтр PACE_IDS/PACE_LIMIT).")
        return

    # --- Папка прогона: результаты, копия набора и параметры моделей ---
    run_id, run_dir = make_run_dir()
    shutil.copy(GAIA_FILE, run_dir / "gaia.jsonl")
    params = {
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "runs_per_task": RUNS,
        "systems": SYSTEMS,
        "selected_rows": len(rows),
        "models": {
            "pipeline": {
                "planner":          model_params(get_planner_llm(),         os.getenv("PLANNER_MODEL")),
                "executor":         model_params(get_executor_llm(),        os.getenv("EXECUTOR_MODEL")),
                "subtask_reviewer": model_params(get_subtask_reviewer_llm(), os.getenv("SUB_REVIEWER_MODEL")),
                "reviewer":         model_params(get_reviewer_llm(),        os.getenv("REVIEWER_MODEL")),
            } if "pipeline" in SYSTEMS else None,
            "singular": model_params(singular_llm, os.getenv("PLANNER_MODEL"), temperature=0) if "singular" in SYSTEMS else None,
            "verifier": model_params(judge_llm, os.getenv("JUDGE_MODEL"), temperature=0),
        },
    }
    with open(run_dir / "params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)

    print(f"PACE-прогон {run_id}: {len(rows)} строк из {GAIA_FILE.name}, "
          f"результаты: {run_dir}")

    # key строки = (instance_id, metric): один инстанс может встречаться с разными метриками
    scores = {s: {} for s in SYSTEMS}   # {system: {key: [x по прогонам]}}
    totals = {s: {"usage": {}} for s in SYSTEMS}

    files = {s: open(run_dir / f"pace_{s}.jsonl", "w+", encoding="utf-8") for s in SYSTEMS}
    # Ответ системы зависит только от текста задания, а не от метрики: один инстанс,
    # встречающийся с несколькими метриками (IFEval: inst/prompt × strict/loose),
    # прогоняется ОДИН раз, а все его строки-метрики считаются от одного ответа.
    run_cache = {}
    try:
        for idx, row in enumerate(rows, 1):
            key = (row["instance_id"], row["metric"])
            for run in range(1, RUNS + 1):
                for system in SYSTEMS:
                    reason = row_skip_reason(row, system)
                    score, sreason, extra_usage = None, reason, {}
                    response, usage, error, reused = "", {}, None, False
                    if reason is None:
                        ckey = (system, row["instance_id"], run)
                        cached = run_cache.get(ckey)
                        if cached is None:
                            if system == "pipeline":
                                cached = await run_pipeline(app, row["input"])
                            else:
                                cached = await run_singular(singular_llm, row)
                            run_cache[ckey] = cached
                        else:
                            reused = True  # токены уже учтены в первой строке инстанса
                        response, run_usage, error = cached
                        if error:
                            score, sreason = None, f"технический сбой: {error}"
                        else:
                            score, sreason, extra_usage = await score_row(row, response)
                        usage = merge_usage({} if reused else run_usage, extra_usage)
                    totals[system]["usage"] = merge_usage(totals[system]["usage"], usage)
                    scores[system].setdefault(key, []).append(score)

                    record = {
                        "instance_id": row["instance_id"],
                        "metric": row["metric"],
                        "source_benchmark": row["source_benchmark"],
                        "weight": row["weight"],
                        "run": run,
                        "score": score,
                        "skip_reason": sreason,
                        "no_response": bool(error),
                        "reused_response": reused,
                        "model_usage": usage,
                        "result": response,
                    }
                    files[system].write(json.dumps(record, ensure_ascii=False) + '\n')
                    files[system].flush()
                    mark = f"x={score:.3f}" if score is not None else f"пропуск ({sreason})"
                    if reused:
                        mark += " [ответ переиспользован]"
                    print(f"[{system}] {idx}/{len(rows)} {row['instance_id']} "
                          f"({row['metric']}, прогон {run}/{RUNS}): {mark}")
    finally:
        for f in files.values():
            f.close()

    # --- Сводка: y_hat = wᵀx, интервал, покрытие, вклад по бенчмаркам ---
    summary = {"run_id": run_id, "runs_per_task": RUNS, "per_system": {}, "total_usage": {}}
    y_by_system = {}
    for system in SYSTEMS:
        row_scores, by_bench, by_metric = [], {}, {}
        for row in rows:
            key = (row["instance_id"], row["metric"])
            values = [x for x in scores[system].get(key, []) if x is not None]
            x = sum(values) / len(values) if values else None
            row_scores.append((row["weight"], x))
            bm = by_bench.setdefault(row["source_benchmark"],
                                     {"rows": 0, "scored": 0, "weight_scored": 0.0, "y_contrib": 0.0})
            bm["rows"] += 1
            mm = by_metric.setdefault(row["metric"], {"rows": 0, "scored": 0})
            mm["rows"] += 1
            if x is not None:
                bm["scored"] += 1
                bm["weight_scored"] += abs(row["weight"])
                bm["y_contrib"] += row["weight"] * x
                mm["scored"] += 1
        agg = aggregate(row_scores)
        y_by_system[system] = agg["y_hat"]
        agg["rows_total"] = len(rows)
        agg["rows_scored"] = sum(1 for _, x in row_scores if x is not None)
        agg["by_benchmark"] = {k: dict(v, weight_scored=round(v["weight_scored"], 6),
                                       y_contrib=round(v["y_contrib"], 6))
                               for k, v in by_bench.items()}
        agg["by_metric"] = by_metric
        summary["per_system"][system] = agg
        summary["total_usage"][system] = totals[system]["usage"]

    if len(SYSTEMS) == 2:
        a, b = SYSTEMS
        delta = y_by_system[a] - y_by_system[b]
        summary["pairwise"] = {
            "delta": round(delta, 6),
            "winner": (a if delta > 0 else b if delta < 0 else "tie"),
        }

    with open(run_dir / "pace_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # --- Отчёт ---
    print(f"\nPACE-прогноз для таргета GAIA (y_hat = wᵀx, {len(rows)} строк):")
    for system in SYSTEMS:
        agg = summary["per_system"][system]
        print(f"  {system:9s}: y_hat = {agg['y_hat']:+.4f}   "
              f"интервал по непокрытым: [{agg['y_interval'][0]:+.4f}..{agg['y_interval'][1]:+.4f}]   "
              f"покрытие: {agg['rows_scored']}/{agg['rows_total']} строк, "
              f"{agg['weight_coverage']:.1%} |w|")
    if "pairwise" in summary:
        p = summary["pairwise"]
        print(f"  Сравнение (цель B): {p['winner']}  (Δ = {p['delta']:+.4f})")
    for system in SYSTEMS:
        contribs = "  ".join(f"{k}={v['y_contrib']:+.4f}"
                             for k, v in summary["per_system"][system]["by_benchmark"].items()
                             if abs(v["y_contrib"]) > 1e-9)
        print(f"  Вклад по бенчмаркам [{system}]: {contribs or '—'}")
    print(f"Результаты: {run_dir}")


if __name__ == "__main__":
    asyncio.run(main())
