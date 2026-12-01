# Mini RAG local avec Ollama

Un RAG (*Retrieval-Augmented Generation*) minimal en un seul fichier Python, **sans aucune dépendance** : il appelle directement l'API HTTP d'Ollama. Il sert à poser des questions en français sur ses propres fichiers `.txt`, entièrement en local.

## Prérequis

- Python 3.9 ou plus récent
- [Ollama](https://ollama.com) lancé sur `localhost:11434`
- Les modèles :

```bash
ollama pull qwen3.5:9b        # LLM par défaut
ollama pull nomic-embed-text  # embeddings
```

## Utilisation

```bash
# Mode interactif
python3 rag.py docs instructions.txt

# Une seule question
python3 rag.py docs instructions.txt -q "Quel est le tarif de l'aquagym ?"
```

En mode interactif :
- `/reset` efface la mémoire de conversation ;
- une ligne vide ou `Ctrl+D` quitte ;
- `Ctrl+C` interrompt la réponse en cours.

Le dossier `docs/` contient un exemple (tarifs de piscine). Ajoute-y tes propres fichiers `.txt` (sous-dossiers acceptés).

## Organisation

```
rag.py              le script
config.json         paramètres par défaut (modèles, top-k, température, URL d'Ollama…)
instructions.txt    prompt système de la réponse (passé en argument)
prompts/            prompts techniques : reformulation et mise en forme du contexte
docs/               documents à indexer
```

Pour changer un réglage durablement, modifie `config.json`. Pour un essai ponctuel, passe l'option en ligne de commande : elle l'emporte sur `config.json`. Un autre fichier de configuration peut être choisi avec `--config chemin.json`.

## Fonctionnement

1. **Indexation** : lecture récursive des `.txt`, découpage en passages d'environ 1200 caractères qui respectent les paragraphes, chacun tagué `fichier.txt#N`. Le titre du fichier est ajouté devant chaque passage, puis le tout est vectorisé avec `nomic-embed-text` (préfixes `search_document:` / `search_query:`).
2. **Reformulation** : une question de suivi (« et en annuel ? ») est réécrite en question autonome par un appel LLM séparé (prompts dans `prompts/rewrite_*.txt`), et affichée sous la forme `↳ Question comprise : …`. Cette reformulation sert à la **recherche**. Le modèle qui répond reçoit ta question d'origine, avec la reformulation à titre indicatif, et l'historique ne garde que tes questions d'origine : une mauvaise reformulation ne se propage donc pas.
3. **Recherche** : similarité cosinus (produit scalaire entre vecteurs normalisés) et sélection des 5 meilleurs passages.
4. **Génération** : le prompt système vient de `instructions.txt`. Les passages sont injectés avec leur `[source: …]` dans le dernier message, avec les 4 derniers échanges en mémoire.

Après chaque réponse, le script affiche les sources avec leur score, puis les statistiques : tokens lus, débit en tok/s et temps total.

> Les scores sont des similarités cosinus : seul le classement compte, pas leur valeur absolue.

## Options

Les défauts ci-dessous sont ceux de `config.json`, qui contient aussi des réglages plus techniques : préfixes d'embedding, taille des lots, `keep_alive`, paramètres de la reformulation.

| Option | Défaut | Rôle |
|---|---|---|
| `--config` | `config.json` | fichier de paramètres à utiliser |
| `-q`, `--question` | — | poser une seule question puis quitter |
| `--model` | `qwen3.5:9b` | modèle de génération |
| `--embed-model` | `nomic-embed-text` | modèle d'embeddings |
| `--top-k` | `5` | nombre de passages injectés |
| `--chunk-size` | `1200` | taille des passages (caractères) |
| `--num-ctx` | `8192` | taille de la fenêtre de contexte |
| `--temperature` | `0.3` | température de génération |
| `--think` / `--no-think` | désactivé | mode réflexion du modèle |
| `--history` | `4` | échanges gardés en mémoire (0 = aucun) |
| `--rewrite` / `--no-rewrite` | activé | reformulation des questions de suivi |

## Pistes

- Cache de l'index sur disque
- Seuil de score pour ne pas injecter de contexte hors sujet
- Lecture directe des PDF et `.docx`
- Recherche hybride (BM25 + embeddings) ou reranking
- Comparaison de modèles (qwen3.5, hermes3, gemma4…)
