# Mini RAG local avec Ollama

## Tests selon la machine

- **Sur PC (Windows)** : ne lance pas Python (ni `rag.py`, ni `py_compile`, ni faux serveur). Aucun interpréteur n'y fonctionne et Ollama n'y tourne pas : limite-toi à relire le code.
- **Sur Mac (Mac mini M2)** : tu peux exécuter et tester `rag.py`, avec Ollama et les modèles installés (`qwen3.5:9b`, `nomic-embed-text`).

## Conventions

- `rag.py` reste sans dépendance externe (bibliothèque standard uniquement, Python 3.9+).
- Les paramètres vont dans `config.json`, les prompts techniques dans `prompts/`, le prompt de réponse dans `instructions.txt`.
- `docs/` est versionné : ne le supprime pas du dépôt.
- Textes, messages et commentaires en français.
