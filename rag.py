#!/usr/bin/env python3
"""
RAG minimal avec Ollama, sans dépendance externe (Python 3.9+).

Prérequis :
    ollama pull qwen3.5:9b
    ollama pull nomic-embed-text

Usage :
    python3 rag.py ./mes_docs ./instructions.txt                  # mode interactif
    python3 rag.py ./mes_docs ./instructions.txt -q "Ma question"  # une seule question

Paramètres par défaut : config.json. Prompts techniques : prompts/.
"""
import argparse
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "config.json"
PROMPT_FILES = ("rewrite_system", "rewrite_user", "context", "interpretation")
CONFIG_KEYS = (
    "ollama_url", "keep_alive", "model", "temperature", "num_ctx", "think", "history",
    "embed_model", "embed_batch", "embed_prefix_document", "embed_prefix_query",
    "chunk_size", "top_k", "rewrite", "rewrite_temperature", "rewrite_num_predict",
    "rewrite_history_chars",
)

OLLAMA_URL = "http://localhost:11434"            # remplacé par config.json au démarrage


# ---------------------------------------------------------------- Configuration

def load_config(path):
    """Lit config.json (paramètres par défaut, surchargeables en ligne de commande)."""
    path = Path(path)
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        sys.exit(f"Fichier de configuration introuvable : {path}")
    except json.JSONDecodeError as e:
        sys.exit(f"config.json invalide ({path}) : {e}")
    missing = [k for k in CONFIG_KEYS if k not in cfg]
    if missing:
        sys.exit(f"Clés manquantes dans {path} : {', '.join(missing)}")
    cfg["prompts_dir"] = path.parent / cfg.get("prompts_dir", "prompts")
    return cfg


def load_prompts(folder):
    """Charge les prompts techniques (prompts/*.txt) ; les {variables} sont remplies plus tard."""
    prompts = {}
    for name in PROMPT_FILES:
        path = Path(folder) / f"{name}.txt"
        try:
            prompts[name] = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            sys.exit(f"Prompt introuvable : {path}")
    return prompts


# ---------------------------------------------------------------- API Ollama

def post(path, payload, stream=False):
    req = urllib.request.Request(
        OLLAMA_URL + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        resp = urllib.request.urlopen(req)
    except urllib.error.URLError as e:
        if isinstance(e, urllib.error.HTTPError):
            sys.exit(f"Erreur Ollama ({e.code}) : {e.read().decode(errors='replace')}")
        sys.exit(f"Impossible de joindre Ollama sur {OLLAMA_URL}. Est-il lancé ?")
    if stream:
        return resp
    with resp:
        return json.loads(resp.read())


def embed(texts, model):
    """Renvoie un vecteur normalisé par texte (cosinus = simple produit scalaire)."""
    vectors = post("/api/embed", {"model": model, "input": texts})["embeddings"]
    return [normalize(v) for v in vectors]


def normalize(v):
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


# ---------------------------------------------------------------- Affichage de l'attente

class Spinner:
    """Affiche '⠋ <message> 3.2s' sur stderr jusqu'à stop()."""
    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, message):
        self.message = message
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        start, i = time.time(), 0
        while not self._stop.wait(0.1):
            elapsed = time.time() - start
            sys.stderr.write(f"\r{self.FRAMES[i % len(self.FRAMES)]} {self.message} {elapsed:.1f}s ")
            sys.stderr.flush()
            i += 1

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        if not self._stop.is_set():
            self._stop.set()
            self._thread.join()
            sys.stderr.write("\r\033[K")          # efface la ligne du spinner
            sys.stderr.flush()


# ---------------------------------------------------------------- Indexation

def chunk_text(text, size):
    """Découpe en morceaux d'environ `size` caractères, en respectant les paragraphes."""
    pieces = []
    for para in text.split("\n\n"):
        para = para.strip()
        while len(para) > size:                      # paragraphe trop long : on coupe sur un espace
            cut = para.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            pieces.append(para[:cut])
            para = para[cut:].strip()
        if para:
            pieces.append(para)

    chunks, current = [], ""
    for p in pieces:                                 # on regroupe les petits paragraphes
        if current and len(current) + 2 + len(p) > size:
            chunks.append(current)
            current = p
        else:
            current = f"{current}\n\n{p}" if current else p
    if current:
        chunks.append(current)
    return chunks


def doc_title(source):
    """'piscine/tarifs-2024_v2.txt#3' -> 'piscine tarifs 2024 v2' (titre lisible pour l'embedding)."""
    name = source.split("#")[0].rsplit(".", 1)[0]
    for sep in ("/", "\\", "-", "_"):
        name = name.replace(sep, " ")
    return " ".join(name.split())


def build_index(folder, args):
    folder = Path(folder)
    chunks = []
    for path in sorted(folder.rglob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for i, c in enumerate(chunk_text(text, args.chunk_size), 1):
            chunks.append({"source": f"{path.relative_to(folder)}#{i}", "text": c})

    if not chunks:
        sys.exit(f"Aucun texte trouvé dans les .txt de {folder}")

    batch = args.embed_batch
    for start in range(0, len(chunks), batch):
        pct = 100 * start // len(chunks)
        sys.stderr.write(f"\rIndexation : {start}/{len(chunks)} passages ({pct}%)")
        sys.stderr.flush()
        part = chunks[start:start + batch]
        # nomic-embed-text attend ces préfixes pour distinguer documents et requêtes.
        # Le titre du fichier (nettoyé) est ajouté devant chaque passage pour lui redonner son contexte.
        vectors = embed(
            [f"{args.embed_prefix_document}{doc_title(c['source'])}\n{c['text']}" for c in part],
            args.embed_model,
        )
        for c, v in zip(part, vectors):
            c["vec"] = v
    sys.stderr.write(f"\rIndexation : {len(chunks)}/{len(chunks)} passages (100%)\n")
    return chunks


def preload(model, keep_alive):
    """Charge le LLM en mémoire dès le démarrage, pour ne pas payer ce temps à la 1re question."""
    spinner = Spinner(f"Chargement de {model} en mémoire...").start()
    try:
        post("/api/generate", {"model": model, "keep_alive": keep_alive})
    finally:
        spinner.stop()


# ---------------------------------------------------------------- Recherche + génération

def search(index, question, args):
    q = embed([args.embed_prefix_query + question], args.embed_model)[0]
    scored = [(sum(a * b for a, b in zip(q, c["vec"])), c) for c in index]
    scored.sort(key=lambda s: s[0], reverse=True)
    return scored[:args.top_k]


def recent_history(history, turns):
    """Les `turns` derniers échanges (1 échange = 1 question + 1 réponse)."""
    return history[-2 * turns:] if turns > 0 else []


def rewrite_question(question, history, args):
    """Transforme une question de suivi en question autonome, à l'aide du LLM.
    Prompts : prompts/rewrite_system.txt et prompts/rewrite_user.txt."""
    limit = args.rewrite_history_chars
    lines = []
    for m in recent_history(history, args.history):
        who = "Utilisateur" if m["role"] == "user" else "Assistant"
        content = m["content"] if len(m["content"]) < limit else m["content"][:limit] + "…"
        lines.append(f"{who} : {content}")

    payload = {
        "model": args.model,
        "stream": False,
        "think": False,                          # tâche simple : pas besoin de réflexion
        "keep_alive": args.keep_alive,
        "messages": [
            {"role": "system", "content": args.prompts["rewrite_system"]},
            {"role": "user", "content": args.prompts["rewrite_user"].format(
                history="\n".join(lines), question=question)},
        ],
        "options": {
            "temperature": args.rewrite_temperature,
            "num_predict": args.rewrite_num_predict,
            "num_ctx": args.num_ctx,
        },
    }
    out = post("/api/chat", payload).get("message", {}).get("content", "").strip()
    out = out.splitlines()[0].strip().strip('"«» ') if out else ""
    return out or question


def ask(question, index, system_prompt, args, history=None):
    """Pose une question. `history` = messages précédents (user/assistant), modifiés en place.
    Renvoie le texte de la réponse."""
    history = history if history is not None else []

    # Une question de suivi ("et en annuel ?") ne se comprend pas seule : on la fait reformuler
    # en question autonome pour la RECHERCHE. Le modèle qui répond reçoit la question d'origine
    # (il voit l'historique et les documents, il est mieux placé pour la comprendre), avec la
    # reformulation à titre indicatif. L'historique garde la question d'origine : une mauvaise
    # reformulation ne contamine pas les tours suivants.
    search_query = question
    interpretation = ""
    if history and args.history > 0 and args.rewrite:
        spinner = Spinner("Reformulation de la question...").start()
        try:
            standalone = rewrite_question(question, history, args)
        finally:
            spinner.stop()
        if standalone != question:
            print(f"↳ Question comprise : {standalone}\n")
            interpretation = args.prompts["interpretation"].format(rewritten=standalone)
        search_query = standalone
    elif history and args.history > 0:
        # Sans reformulation : on cherche avec la question précédente + la nouvelle.
        previous = [m["content"] for m in history if m["role"] == "user"][-1:]
        search_query = "\n".join(previous + [question])

    spinner = Spinner("Recherche dans les documents...").start()
    try:
        hits = search(index, search_query, args)
    finally:
        spinner.stop()

    context = "\n\n".join(f"[source: {c['source']}]\n{c['text']}" for _, c in hits)
    user_msg = args.prompts["context"].format(
        context=context, question=question, interpretation=interpretation).strip()

    payload = {
        "model": args.model,
        "stream": True,
        "think": args.think,
        "keep_alive": args.keep_alive,
        # L'historique ne contient que les questions et réponses, pas les anciens contextes :
        # seul le dernier message porte les passages, pour ne pas saturer num_ctx.
        "messages": [{"role": "system", "content": system_prompt}]
                    + recent_history(history, args.history)
                    + [{"role": "user", "content": user_msg}],
        "options": {"temperature": args.temperature, "num_ctx": args.num_ctx},
    }

    spinner = Spinner(f"Lecture du contexte ({len(user_msg)} caractères)...").start()
    stats, answer = {}, []
    try:
        with post("/api/chat", payload, stream=True) as resp:
            for line in resp:
                if not line.strip():
                    continue
                data = json.loads(line)
                msg = data.get("message", {})
                if msg.get("thinking"):
                    spinner.message = "Réflexion en cours..."
                text = msg.get("content", "")
                if text:
                    spinner.stop()                # 1er token : on coupe le spinner
                    print(text, end="", flush=True)
                    answer.append(text)
                if data.get("done"):
                    stats = data
                    break
    except KeyboardInterrupt:                     # Ctrl+C : on garde la réponse partielle
        spinner.stop()
        print("\n[interrompu]", end="")
    finally:
        spinner.stop()
    print()

    answer = "".join(answer)
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": answer})

    print("\nSources utilisées :")
    for score, c in hits:
        print(f"  {score:.3f}  {c['source']}")

    if stats.get("eval_duration"):
        ns = 1e9
        print(
            f"\n[contexte : {stats.get('prompt_eval_count', 0)} tokens lus en "
            f"{stats.get('prompt_eval_duration', 0) / ns:.1f}s · réponse : "
            f"{stats.get('eval_count', 0)} tokens à "
            f"{stats['eval_count'] / (stats['eval_duration'] / ns):.1f} tok/s · total "
            f"{stats.get('total_duration', 0) / ns:.1f}s]"
        )
    return answer


# ---------------------------------------------------------------- Main

def parse_args():
    # 1er passage : seulement --config, pour savoir quel fichier fournit les valeurs par défaut.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=str(DEFAULT_CONFIG))
    known, _ = pre.parse_known_args()
    cfg = load_config(known.config)

    p = argparse.ArgumentParser(description="RAG minimal avec Ollama", parents=[pre])
    p.add_argument("docs", help="dossier contenant les fichiers .txt (sous-dossiers inclus)")
    p.add_argument("instructions", help="fichier .txt contenant le prompt système")
    p.add_argument("-q", "--question", help="poser une seule question puis quitter")
    p.add_argument("--model")
    p.add_argument("--embed-model")
    p.add_argument("--top-k", type=int, help="nombre de passages injectés")
    p.add_argument("--chunk-size", type=int, help="taille des passages (caractères)")
    p.add_argument("--num-ctx", type=int)
    p.add_argument("--temperature", type=float)
    p.add_argument("--think", action=argparse.BooleanOptionalAction, help="mode réflexion")
    p.add_argument("--history", type=int,
                   help="nombre d'échanges précédents gardés en mémoire (0 = aucune mémoire)")
    p.add_argument("--rewrite", action=argparse.BooleanOptionalAction,
                   help="reformuler les questions de suivi (--no-rewrite : plus rapide, moins fiable)")
    # Les valeurs de config.json servent de défauts ; la ligne de commande a le dernier mot.
    p.set_defaults(**{k: v for k, v in cfg.items() if k != "prompts_dir"})
    args = p.parse_args()
    args.prompts = load_prompts(cfg["prompts_dir"])
    return args


def main():
    global OLLAMA_URL
    args = parse_args()
    OLLAMA_URL = args.ollama_url.rstrip("/")

    system_prompt = Path(args.instructions).read_text(encoding="utf-8").strip()
    index = build_index(args.docs, args)
    preload(args.model, args.keep_alive)

    if args.question:
        ask(args.question, index, system_prompt, args)
        return

    print("Prêt. Pose ta question (/reset pour effacer la mémoire, ligne vide ou Ctrl+D pour quitter).",
          file=sys.stderr)
    history = []
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        if question == "/reset":
            history.clear()
            print("Mémoire effacée, nouvelle conversation.")
            continue
        try:
            ask(question, index, system_prompt, args, history)
        except KeyboardInterrupt:              # Ctrl+C pendant la recherche
            print("\n[interrompu]")


if __name__ == "__main__":
    main()
