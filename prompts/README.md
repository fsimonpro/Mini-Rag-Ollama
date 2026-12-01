# Prompts techniques

Ces fichiers sont lus par `rag.py`. Les `{accolades}` sont remplacées à l'exécution.

| Fichier | Rôle | Variables |
|---|---|---|
| `rewrite_system.txt` | prompt système de la reformulation des questions de suivi | — |
| `rewrite_user.txt` | message envoyé pour la reformulation | `{history}`, `{question}` |
| `context.txt` | dernier message de la réponse, avec les passages trouvés | `{context}`, `{question}`, `{interpretation}` |
| `interpretation.txt` | ligne ajoutée sous la question quand elle a été reformulée (vide sinon) | `{rewritten}` |

Le prompt système de la réponse reste dans `instructions.txt`, passé en argument.
