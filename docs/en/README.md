# PiCar-X documentation

[日本語](../ja/README.md)

| Document | Content |
|---|---|
| [ROADMAP.md](ROADMAP.md) | Plans, order of work, completion criteria, decisions, open issues |
| [APPLICATION_SPECIFICATION.md](APPLICATION_SPECIFICATION.md) | The application, conversation agents, the Pi's API, settings, building and starting |
| [E2E_SPECIFICATION.md](E2E_SPECIFICATION.md) | Driving and MLOps specification, commands, checks on the real car, fitting equipment |
| [CALIBRATION_GUIDE.md](CALIBRATION_GUIDE.md) | Calibrating the driving and the output: a procedure usable on other cars, and the values for PiCar-X |
| [CHAT_DESIGN.md](CHAT_DESIGN.md) | Design of the two chat windows and of how answers are kept correct |
| [agentic_ai_architecture_policy.md](agentic_ai_architecture_policy.md) | Target architecture and the reasons behind it |

## Rules for changing documents

`docs/ja` and `docs/en` always have the same content.

1. When you change one, change the other **in the same commit**. The same goes for adding, deleting and renaming documents
2. Do not translate word for word; write what reads naturally in each language. Keep file names, the order and numbers of sections, table rows, code, values and links the same
3. Use the names of the screens as they appear in each language. The robot speaks Japanese, so English documents quote what is said in 「」 or code formatting and add the meaning in English
4. Correct outdated content instead of adding to it. Leave the history to git

`python/tests/test_docs_languages.py` looks for differences in documents, sections, tables, code, values and links. CI stops a pull request that changes only one language. Whether the sentences mean the same cannot be checked automatically, so the person making the change checks it.

The manual in the Control Center also has both versions (`manual.html` and `manual.en.html` in `python/src/gui/web/static`); change them together as well. `python/tests/test_i18n.py` checks their structure.

The operator chat answers about the current specification from the specifications in `docs/ja`.
