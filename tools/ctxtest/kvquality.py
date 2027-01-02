#!/usr/bin/env python3
"""Auto-scored quality test for KV cache settings, against the running test server.

  kvquality.py register [--sizes 30000,110000,230000] [--seeds 1,2,3]
  kvquality.py reason   [--samples 2]
  kvquality.py replay   [--rounds 4] [--conv-sizes 120000,65000,45000] [--parallel 1]
  kvquality.py agents   [--sizes 90000,40000,30000,25000] [--rounds 4]
  kvquality.py compare A.json B.json

Also: --tag NAME marks a run in the saved result, and a last argument that is
a JSON object is merged into every request. `suite.py MODEL --long` runs the
usual set. Sizes that do not fit the server's context are skipped.

Everything is generated from fixed seeds, so two servers get identical
questions and can be compared item by item (`compare`: McNemar's exact test).

register: a synthetic land register of near-identical deeds (deed numbers one
  character apart, the same plot number in several villages, corrections that
  replace an earlier amount, entries in Hindi). Asked without thinking, greedy:
    lookup     deed number -> plot number and amount
    hindi      the same, for an entry written in Hindi
    reverse    village + plot number -> buyer (same plot number elsewhere)
    corrected  the amount after one or two corrections
    hop        deed -> the later deed that resold the same land
    absent     a deed number that is not there -> NONE
  and with thinking: "total", adding up one buyer's purchases in one village.
  --think asks everything with thinking (needed for models that always think;
  much slower, so use fewer --seeds). Do not compare it with runs without it.
reason: short prompts, long thinking: tracking swaps, stamp duty arithmetic,
  limitation dates and ordering puzzles.
replay: three growing agent conversations (default about 173k, 96k and 68k tokens) taking
  turns with a new short one each round; reports how much is read again.
agents: several agent conversations at the same time, with thinking: waiting
  time, total speed and reuse for a given number of slots.
"""
import collections
import concurrent.futures
import datetime
import itertools
import json
import math
import os
import random
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import URL, MinFree, chat, run_record, save_result  # noqa: E402

VERSION = "kvq-v1"
FIRST = ["Ramesh", "Rameshwar", "Ramswaroop", "Mohan", "Mohanlal", "Madan", "Sunita", "Sumitra", "Savita", "Kamla",
         "Kamlesh", "Vimla"]
LAST = ["Meena", "Mina", "Sharma", "Verma", "Gurjar"]
VILLAGES = ["Bassi", "Bassai", "Chomu", "Chaksu", "Phagi", "Phulera", "Jobner", "Jamwa", "Sanganer", "Sambhar"]
HI = dict(zip(VILLAGES, ["बस्सी", "बस्सई", "चौमू", "चाकसू", "फागी", "फुलेरा", "जोबनेर", "जमवा", "सांगानेर", "सांभर"]))
EXTRA, TAG = {}, None  # request fields and result tag from the command line
CHARS_PER_TOKEN = 2.0  # first guess; corrected from the server's own count


def rupees(n):
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    parts = []
    while head:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(parts) + "," + tail


# ── Register ──────────────────────────────────────────────────

def build_register(seed, n):
    """n deeds plus corrections: (text lines, questions)."""
    rng = random.Random(seed * 1000003 + n)
    names = [f"{a} {b}" for a in FIRST for b in LAST]
    ids, plots = set(), set()

    def new_id():
        while True:
            if ids and rng.random() < 0.6:  # one step away from an existing number
                num, let = rng.choice(sorted(ids)[:400] if len(ids) > 400 else sorted(ids))
                d = list(str(num))
                if rng.random() < 0.5:
                    i = rng.randrange(4)
                    j = (i + 1) % 5
                    d[i], d[j] = d[j], d[i]
                else:
                    let = rng.choice("ABCD")
                c = (int("".join(d)), let)
            else:
                c = (rng.randrange(10000, 99999), rng.choice("ABCD"))
            if c not in ids and c[0] >= 10000:
                ids.add(c)
                return c

    def new_plot():
        while True:
            p = (rng.choice(VILLAGES), f"{rng.randrange(400, 400 + max(40, n // 14))}/{rng.randrange(1, 5)}")
            if p not in plots:
                plots.add(p)
                return p

    deeds = []
    for i in range(n):
        num, let = new_id()
        v, k = new_plot()
        s, b = rng.sample(names, 2)
        deeds.append({"id": f"RJ-{num}-{let}", "v": v, "k": k, "s": s, "b": b,
                      "amt": rng.randrange(400, 9900) * 1000, "area": f"0.{rng.randrange(11, 99)}",
                      "hi": rng.random() < 0.1, "corr": [], "resold": None, "resale": False})
    events = [(i, "deed", d) for i, d in enumerate(deeds)]
    order = list(range(n))
    rng.shuffle(order)
    early = [i for i in order if i < n * 0.8]
    for i in early[: n // 12]:  # corrections, some of them twice
        d, at = deeds[i], i
        for _ in range(rng.choice([1, 1, 2])):
            at = rng.uniform(at + 1, n)
            amt = max(100000, d["amt"] + rng.choice([-1, 1]) * rng.randrange(1, 90) * 1000)
            d["corr"].append(amt)
            events.append((at, "corr", (d, amt)))
    for i in early[n // 12: n // 12 + n // 25]:  # resales of the same land
        d = deeds[i]
        num, let = new_id()
        r = {"id": f"RJ-{num}-{let}", "v": d["v"], "k": d["k"], "s": d["b"],
             "b": rng.choice([x for x in names if x not in (d["b"], d["s"])]), "amt": d["amt"] + 50000,
             "area": d["area"], "hi": False, "corr": [], "resold": None, "resale": True}
        d["resold"] = r
        deeds.append(r)
        events.append((rng.uniform(i + 1, n), "deed", r))
    events.sort(key=lambda e: e[0])
    lines = []
    for _, kind, x in events:
        if kind == "corr":
            lines.append(f"CORRECTION to Deed {x[0]['id']}: consideration to be read as Rs. {rupees(x[1])}.")
        elif x["hi"]:
            lines.append(f"विलेख {x['id']}: विक्रेता {x['s']}, क्रेता {x['b']}, ग्राम {HI[x['v']]}, खसरा संख्या {x['k']}, "
                         f"रकबा {x['area']} हेक्टेयर, प्रतिफल रु. {rupees(x['amt'])}।")
        else:
            lines.append(f"Deed {x['id']}: seller {x['s']}, buyer {x['b']}, village {x['v']}, khasra {x['k']}, "
                         f"area {x['area']} ha, consideration Rs. {rupees(x['amt'])}.")

    def pick(pred, k):
        c = [d for d in deeds if pred(d)]
        rng.shuffle(c)
        return c[:k]

    plain = lambda d: not d["corr"] and not d["resold"] and not d["resale"]  # noqa: E731
    qs = []
    ask_plot = "What are the khasra number and the consideration in Deed {}? Reply only as: khasra; amount"
    for d in pick(lambda d: plain(d) and not d["hi"], 30):
        qs.append(("lookup", ask_plot.format(d["id"]), [d["k"], str(d["amt"])]))
    for d in pick(lambda d: plain(d) and d["hi"], 12):
        qs.append(("hindi", ask_plot.format(d["id"]), [d["k"], str(d["amt"])]))
    for d in pick(lambda d: plain(d) and not d["hi"], 24):
        qs.append(("reverse", f"Who is the buyer of khasra {d['k']} in village {d['v']}? Reply only with the full name.",
                   [d["b"]]))
    for d in pick(lambda d: d["corr"], 20):
        qs.append(("corrected", f"What is the consideration of Deed {d['id']} after all corrections? "
                                "Reply only with the amount.", [str(d["corr"][-1])]))
    for d in pick(lambda d: d["resold"], 16):
        qs.append(("hop", f"The land bought under Deed {d['id']} was later resold. Give the number of the later deed "
                          "and its buyer. Reply only as: deed number; buyer", [d["resold"]["id"], d["resold"]["b"]]))
    for _ in range(10):
        num, let = new_id()
        qs.append(("absent", ask_plot.format(f"RJ-{num}-{let}") + ". If the register has no such deed, reply only: NONE",
                   ["NONE"]))
    groups = collections.defaultdict(list)
    for d in deeds:
        if not d["hi"]:
            groups[(d["b"], d["v"])].append(d)
    hindi_groups = {(d["b"], d["v"]) for d in deeds if d["hi"]}
    g = [k for k, v in sorted(groups.items()) if 3 <= len(v) <= 5 and k not in hindi_groups]
    rng.shuffle(g)
    for b, v in g[:5]:
        total = sum(d["corr"][-1] if d["corr"] else d["amt"] for d in groups[(b, v)])
        qs.append(("total", f"Find every deed in which {b} is the buyer and the village is {v}. Add up their "
                            "considerations, using the corrected amount where there is a correction. End with one line: "
                            "TOTAL: <amount>", [str(total)]))
    return lines, qs


def norm(s):
    return re.sub(r"(?<=\d),(?=\d)", "", s or "")


def score_register(kind, answer, key):
    a = norm(answer)
    if kind == "absent":
        return "NONE" in a.upper()
    if kind == "total":
        m = re.findall(r"TOTAL:\D*(\d+)", a.replace("*", ""))
        return bool(m) and m[-1] == key[0]
    return all(re.search(r"(?<![\w/])" + re.escape(k) + r"(?![\w/])", a) for k in key)


def merged(body):
    """body plus EXTRA; chat_template_kwargs are combined, not replaced."""
    kwargs = {**body["chat_template_kwargs"], **EXTRA.get("chat_template_kwargs", {})}
    return {**body, **EXTRA, "chat_template_kwargs": kwargs}


def fitting(sizes, tokens):
    """The sizes whose tokens(size) fit the server's context per slot."""
    run = run_record()
    limit = run.get("context_per_slot") or run.get("context")
    ok = [s for s in sizes if not limit or tokens(s) <= limit]
    if len(ok) < len(sizes):
        print(f"skipped, over the {limit}-token context: {[s for s in sizes if s not in ok]}", flush=True)
    if not ok:
        sys.exit("nothing fits this model's context")
    return ok


def ask(messages, think, max_tokens, **kw):
    body = {"messages": messages, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": think}, **kw}
    t0 = time.time()
    r = chat(merged(body))
    c, t = r["choices"][0], r.get("timings") or {}
    return {"answer": c["message"].get("content") or "", "finish": c["finish_reason"], "wall": round(time.time() - t0, 2),
            "prompt": t.get("prompt_n", 0) + t.get("cache_n", 0), "cached": t.get("cache_n", 0),
            "gen": t.get("predicted_n", 0)}


def run_register(sizes, seeds, think_all=False):
    sizes = fitting(sizes, lambda s: s + (13000 if think_all else 1000))
    items, cpt = [], CHARS_PER_TOKEN
    intro = "You are given a land register. Answer questions from it exactly.\n\n"
    with MinFree() as mf:
        for size, seed in itertools.product(sizes, seeds):
            n = size // 62
            while True:  # shrink or grow to the target with the last measured ratio
                lines, qs = build_register(seed, n)
                doc = "\n".join(lines)
                est = len(doc) / cpt
                if 0.97 < est / size < 1.01:
                    break
                n = max(60, int(n * size / est * 0.995))

            def one(i):
                kind, q, key = qs[i]
                think = think_all or kind == "total"
                r = ask([{"role": "system", "content": intro + doc}, {"role": "user", "content": q}],
                        think, 12000 if think else 500, temperature=0)
                return {"id": f"{size}/{seed}/{i}", "kind": kind, "size": size,
                        "ok": score_register(kind, r["answer"], key), "key": key, "q": q, **r, "answer": r["answer"][-400:]}

            direct = [i for i, x in enumerate(qs) if x[0] != "total"]
            items.append(one(direct[0]))
            cpt = len(doc) / items[-1]["prompt"]
            print(f"-- {size} seed {seed}: {n} deeds, {items[-1]['prompt']} tokens, read in {items[-1]['wall']}s", flush=True)
            items += [one(i) for i in direct[1:]]
            if size <= 115000:  # both copies of the prompt fit in the KV pool; larger ones leave no room to think
                with concurrent.futures.ThreadPoolExecutor(2) as ex:
                    items += ex.map(one, [i for i, x in enumerate(qs) if x[0] == "total"])
            done = [x for x in items if x["id"].startswith(f"{size}/{seed}/")]
            print("  ", " ".join(f"{k} {sum(x['ok'] for x in done if x['kind'] == k)}/{sum(x['kind'] == k for x in done)}"
                                 for k in dict.fromkeys(x["kind"] for x in done)), flush=True)
    finish("register", items, {"sizes": sizes, "seeds": seeds, "think_all": think_all}, mf)


# ── Reasoning ─────────────────────────────────────────────────

def add_months(d, m):
    y, mo = divmod(d.month - 1 + m, 12)
    y, mo = d.year + y, mo + 1
    last = (datetime.date(y + mo // 12, mo % 12 + 1, 1) - datetime.timedelta(1)).day
    return datetime.date(y, mo, min(d.day, last))


def reason_items():
    rng, out = random.Random(77), []
    people = ["Asha", "Bina", "Charu", "Divya", "Esha", "Farah", "Gita", "Hema"]
    for i in range(12):  # tracking swaps
        files = [f"file {c}" for c in "PQRSTUVW"]
        hold = dict(zip(people, files))
        steps = []
        for _ in range(45):
            a, b = rng.sample(people, 2)
            hold[a], hold[b] = hold[b], hold[a]
            steps.append(f"{a} and {b} swap files.")
        who = rng.choice(people)
        out.append(("swaps", "At the start: " + ", ".join(f"{p} holds {f}" for p, f in zip(people, files)) + ".\n" +
                    "\n".join(steps) + f"\nWhich file does {who} hold now? End with one line: ANSWER: file <letter>",
                    hold[who]))
    for i in range(12):  # stamp duty
        parcels, total, txt = rng.randrange(4, 7), 0, []
        for p in range(parcels):
            sqm, rate, price = rng.randrange(80, 900), rng.randrange(31, 190) * 50, rng.randrange(300, 6000) * 1000
            woman, rebate = rng.random() < 0.5, rng.choice([0, 0, 10, 20])
            value = max(sqm * rate * (100 - rebate) / 100, price)
            duty = value * (5 if woman else 6) / 100
            duty += duty * 30 / 100
            fee = min(value / 100, 40000)
            total += math.ceil(duty / 10 - 1e-9) * 10 + math.ceil(fee / 10 - 1e-9) * 10
            txt.append(f"Parcel {p + 1}: {sqm} sq m, official rate Rs {rate} per sq m"
                       + (f" less a {rebate}% rebate" if rebate else "") +
                       f", sale price Rs {rupees(price)}, buyer is a {'woman' if woman else 'man'}.")
        out.append(("duty", "\n".join(txt) + "\nRules for this exercise: duty is charged on the higher of the official "
                    "value and the sale price, at 6% for a man and 5% for a woman. A surcharge of 30% of the duty is added. "
                    "The registration fee is 1% of the same value, at most Rs 40,000 per parcel. For each parcel round "
                    "duty with surcharge up to the next multiple of Rs 10, and separately round the fee up to the next "
                    "multiple of Rs 10. What is the total payable for all parcels? End with one line: ANSWER: <amount>",
                    str(total)))
    for i in range(12):  # dates
        d = datetime.date(rng.randrange(2016, 2023), rng.randrange(1, 13), rng.randrange(1, 29))
        stay, notice, ack = rng.randrange(20, 400), rng.choice([30, 60, 90]), rng.randrange(200, 900)
        start = d + datetime.timedelta(ack)
        end = add_months(start, 36) + datetime.timedelta(stay + notice)
        while end.weekday() == 6:
            end += datetime.timedelta(1)
        out.append(("dates", f"A claim arose on {d:%d %B %Y}. Exactly {ack} days later the debtor signed an "
                    f"acknowledgment, and a fresh period of 3 years runs from the date of the acknowledgment (it ends on "
                    f"the same day and month 3 years later). A stay of {stay} days and a notice period of {notice} days "
                    "are both excluded, so that many days are added to the end date. If the resulting day is a Sunday, "
                    "the last day is the next Monday. What is the last day for filing? End with one line: "
                    "ANSWER: DD-MM-YYYY", end.strftime("%d-%m-%Y")))
    for i in range(12):  # ordering
        names = [f"deed {c}" for c in "ABCDEFG"]
        true = names[:]
        rng.shuffle(true)
        pos, clues = {x: k for k, x in enumerate(true)}, []
        sols = list(itertools.permutations(names))
        while len(sols) > 1:
            a, b = rng.sample(names, 2)
            gap = pos[b] - pos[a]
            t = rng.randrange(4)
            if t == 0 and gap > 0:
                c, f = f"{a} was registered before {b}.", lambda p, a=a, b=b: p[a] < p[b]
            elif t == 1:
                c, f = (f"Exactly {abs(gap) - 1} deeds were registered between {a} and {b}.",
                        lambda p, a=a, b=b, g=abs(gap): abs(p[a] - p[b]) == g)
            elif t == 2 and abs(gap) != 1:
                c, f = f"{a} and {b} were not registered next to each other.", lambda p, a=a, b=b: abs(p[a] - p[b]) != 1
            elif t == 3 and pos[a] not in (0, 6):
                c, f = f"{a} was neither first nor last.", lambda p, a=a: p[a] not in (0, 6)
            else:
                continue
            left = [s for s in sols if f({x: k for k, x in enumerate(s)})]
            if len(left) < len(sols):
                sols = left
                clues.append(c)
        out.append(("order", "Seven deeds, A to G, were registered one after another.\n" + "\n".join(clues) +
                    "\nIn what order were they registered? End with one line: ANSWER: <the seven letters in order, "
                    "without spaces>", "".join(x[-1] for x in true)))
    return out


def score_reason(kind, answer, key):
    m = re.findall(r"ANSWER:\s*(.+)", norm(answer).replace("*", ""))
    if not m:
        return False
    a = m[-1].strip()
    if kind == "swaps":
        return a.lower().rstrip(".").endswith(key.lower())
    if kind == "order":
        return re.sub(r"[^A-G]", "", a) == key
    if kind == "duty":
        d = re.search(r"\d+", a)
        return bool(d) and d[0] == key
    return key in a.replace("/", "-")


def run_reason(samples):
    todo = [(i, s, *it) for s in range(samples) for i, it in enumerate(reason_items())]

    def one(x):
        i, s, kind, q, key = x
        r = ask([{"role": "user", "content": q}], True, 24000, seed=1000 * s + i)
        return {"id": f"{i}/{s}", "kind": kind, "ok": score_reason(kind, r["answer"], key), "key": key, "q": q,
                **r, "answer": r["answer"][-300:]}

    with MinFree() as mf, concurrent.futures.ThreadPoolExecutor(2) as ex:
        items = list(ex.map(one, todo))
    finish("reason", items, {"samples": samples}, mf)


# ── Cache replay ──────────────────────────────────────────────

def run_replay(rounds, sizes, parallel):
    # the text is up to 1.45 times the nominal size, and every round adds about 4,000 tokens
    sizes = fitting(sizes, lambda s: s * 1.45 + 4000 * rounds)
    convs = []
    for k, size in enumerate(sizes):
        lines, _ = build_register(50 + k, size // 48)
        convs.append([{"role": "system", "content": f"Agent {k}. Keep replies to one sentence.\n" + "\n".join(lines)}])
    items = []
    with MinFree() as mf:
        for rnd in range(rounds):
            def turn(k, rnd=rnd):
                if k == len(convs):  # a new short conversation every round
                    lines, _ = build_register(900 + rnd, 25000 // 48)
                    m = [{"role": "system", "content": f"Helper {rnd}.\n" + "\n".join(lines)}]
                else:
                    m = convs[k]
                extra, _ = build_register(200 + 10 * rnd + k, 60)
                m.append({"role": "user", "content": "New entries:\n" + "\n".join(extra) + "\nWhich village has the most?"})
                r = ask(m, False, 60, temperature=0)
                m.append({"role": "assistant", "content": r["answer"]})
                print(f"round {rnd} conv {k}: prompt {r['prompt']} cached {r['cached']} in {r['wall']}s", flush=True)
                time.sleep(3)  # an agent's tool call: long enough for the engine to move an idle conversation
                return {"id": f"{rnd}/{k}", "kind": "first" if rnd == 0 or k == len(convs) else "return", "ok": True,
                        "conv": k, **r}

            with concurrent.futures.ThreadPoolExecutor(parallel) as ex:
                items += ex.map(turn, range(len(convs) + 1))
    back = [x for x in items if x["kind"] == "return"]
    reused = sum(x["cached"] for x in back) / sum(x["prompt"] for x in back)
    print(f"returning turns: {reused:.0%} of prompt tokens reused, mean wall {sum(x['wall'] for x in back) / len(back):.1f}s")
    finish("replay", items, {"rounds": rounds, "conv_sizes": sizes, "parallel": parallel}, mf, {"reused": round(reused, 4)})


# ── Agents at once ────────────────────────────────────────────

def ask_stream(messages, max_tokens, **kw):
    """Like ask() with thinking on, but streamed: also the time to the first real token."""
    body = {"messages": messages, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": True}, **kw}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(merged(body)).encode(),
                                 {"Content-Type": "application/json"})
    t0, first, last, gap, out, t, fin = time.time(), None, None, 0, {"content": "", "reasoning_content": ""}, {}, None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for line in resp:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            j = json.loads(line[5:])
            t = j.get("timings") or t
            for c in j.get("choices") or []:
                fin = c.get("finish_reason") or fin
                d = c.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    now = time.time()
                    first = first or now - t0
                    gap = max(gap, now - (last or now))
                    last = now
                    for k in out:
                        out[k] += d.get(k) or ""
    return {"answer": out["content"], "thinking": out["reasoning_content"], "finish": fin, "first": round(first or 0, 2),
            "gap": round(gap, 2), "wall": round(time.time() - t0, 2), "gen": t.get("predicted_n", 0),
            "prompt": t.get("prompt_n", 0) + t.get("cache_n", 0), "cached": t.get("cache_n", 0)}


def run_agents(sizes, rounds):
    """One thread per conversation, all at once; every turn asks for three deeds and is scored."""
    sizes = fitting(sizes, lambda s: s * 1.05 + 1000 * rounds + 6000)
    def agent(k):
        lines, qs = build_register(300 + k, sizes[k] // 67)
        keys = [(q, key) for kind, q, key in qs if kind == "lookup"]
        m = [{"role": "system", "content": f"Agent {k}. Answer from this register.\n" + "\n".join(lines)}]
        rows = []
        for rnd in range(rounds):
            three = keys[3 * rnd: 3 * rnd + 3]
            ids = [re.search(r"RJ-\d+-[A-D]", q)[0] for q, _ in three]
            m.append({"role": "user", "content": f"Add up the considerations in Deeds {', '.join(ids)}. Show each amount "
                                                 "and its khasra number, then end with one line: TOTAL: <amount>"})
            x = ask_stream(m, 6000, temperature=0)
            total = str(sum(int(key[1]) for _, key in three))
            m.append({"role": "assistant", "content": x["answer"], "reasoning_content": x.pop("thinking")})
            rows.append({"id": f"{k}/{rnd}", "kind": "first" if rnd == 0 else "return",
                         "ok": score_register("total", x["answer"], [total]), "key": total, **x})
            print(f"agent {k} turn {rnd}: prompt {x['prompt']} cached {x['cached']} first token {x['first']}s "
                  f"done {x['wall']}s gen {x['gen']} longest pause {x['gap']}s ok {rows[-1]['ok']}", flush=True)
            time.sleep(3)
        return rows

    t0 = time.time()
    with MinFree() as mf, concurrent.futures.ThreadPoolExecutor(len(sizes)) as ex:
        items = [x for rows in ex.map(agent, range(len(sizes))) for x in rows]
    wall = time.time() - t0
    back = [x for x in items if x["kind"] == "return"]
    f = sorted(x["first"] for x in back)
    m = {"wall_s": round(wall, 1), "total_gen_tps": round(sum(x["gen"] for x in items) / wall, 1),
         "return_first_median_s": f[len(f) // 2], "return_first_max_s": f[-1], "longest_pause_s": max(x["gap"] for x in items),
         "reused": round(sum(x["cached"] for x in back) / sum(x["prompt"] for x in back), 4)}
    print(m)
    finish("agents", items, {"sizes": sizes, "rounds": rounds}, mf, m)


# ── Results ───────────────────────────────────────────────────

def finish(part, items, params, mf, metrics=None):
    tally = {}
    for x in items:
        k = x["kind"] + (f"@{x['size'] // 1000}k" if "size" in x else "")
        a, b = tally.get(k, (0, 0))
        tally[k] = (a + x["ok"], b + 1)
    path = save_result("kvquality-" + part, {"version": VERSION, "part": part, "tag": TAG, "extra": EXTRA, **params},
                       {"score": f"{sum(x['ok'] for x in items)}/{len(items)}",
                        "by_kind": {k: f"{a}/{b}" for k, (a, b) in tally.items()},
                        "capped": sum(x["finish"] == "length" for x in items),
                        "gen_tokens": sum(x["gen"] for x in items), "min_free_mib": mf.min, **(metrics or {})},
                       {"items": items})
    print(part, f"{sum(x['ok'] for x in items)}/{len(items)}", {k: f"{a}/{b}" for k, (a, b) in tally.items()})
    print("min free", mf, "\nsaved", path)


def compare(pa, pb):
    a, b = ({x["id"]: x for x in json.load(open(p, encoding="utf-8"))["data"]["items"]} for p in (pa, pb))
    rows = collections.OrderedDict()
    for i in a:
        if i in b:
            for k in (a[i]["kind"], f"size {a[i]['size']}" if "size" in a[i] else None, "ALL"):
                if k:
                    rows.setdefault(k, []).append((a[i]["ok"], b[i]["ok"], a[i]["answer"] == b[i]["answer"]))
    print(f"{'':12}{'A':>9}{'B':>9}  only A  only B      p  same text")
    for k in sorted(rows, key=lambda k: (k == "ALL", k)):
        r = rows[k]
        x, y = sum(p and not q for p, q, _ in r), sum(q and not p for p, q, _ in r)
        n = x + y
        p = min(1.0, 2 * sum(math.comb(n, j) for j in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
        print(f"{k:12}{sum(p_ for p_, _, _ in r):>5}/{len(r):<4}{sum(q for _, q, _ in r):>4}/{len(r):<4}{x:>6}{y:>8}"
              f"{p:>8.3f}{sum(s for *_, s in r) / len(r):>9.0%}")


def opt(argv, flag, default):
    return argv[argv.index(flag) + 1] if flag in argv else default


def main():
    global EXTRA, TAG
    argv = sys.argv[1:]
    if argv and argv[-1].startswith("{"):
        EXTRA = json.loads(argv.pop())
    TAG = opt(argv, "--tag", None)
    part = argv[0] if argv else ""
    ints = lambda s: [int(x) for x in s.split(",")]  # noqa: E731
    if part == "register":
        run_register(ints(opt(argv, "--sizes", "30000,110000,230000")), ints(opt(argv, "--seeds", "1,2,3")),
                     "--think" in argv)
    elif part == "reason":
        run_reason(int(opt(argv, "--samples", "2")))
    elif part == "replay":
        run_replay(int(opt(argv, "--rounds", "4")), ints(opt(argv, "--conv-sizes", "120000,65000,45000")),
                   int(opt(argv, "--parallel", "1")))
    elif part == "agents":
        run_agents(ints(opt(argv, "--sizes", "90000,40000,30000,25000")), int(opt(argv, "--rounds", "4")))
    elif part == "compare" and len(argv) == 3:
        compare(*argv[1:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
